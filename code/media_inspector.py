"""One-time cached multimodal MediaInspector for JPG/MP4/carousel creative assets."""

from __future__ import annotations

import copy
import json
import logging
import mimetypes
import os
import re
import sqlite3
import threading
from pathlib import Path
from typing import Any

from google.genai import types

from llm_client import GeminiClient

logger = logging.getLogger(__name__)

DEFAULT_PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "media_inspect.md"

_MIME_OVERRIDES: dict[str, str] = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
}


def _format_mmss(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    mins, secs = divmod(total, 60)
    return f"{mins:02d}:{secs:02d}"


def _format_range_label(start_sec: float, end_sec: float) -> str:
    return f"{_format_mmss(start_sec)}-{_format_mmss(end_sec)}"


def _normalize_window_bounds(window_bounds: tuple[int, int] | None) -> tuple[int, int] | None:
    if window_bounds is None:
        return None
    start_ms = max(0, int(window_bounds[0]))
    end_ms = max(start_ms, int(window_bounds[1]))
    return (start_ms, end_ms)


def _format_window_label(window_bounds: tuple[int, int] | None) -> str:
    if window_bounds is None:
        return "full"
    start_ms, end_ms = window_bounds
    return f"{start_ms / 1000.0:.1f}s-{end_ms / 1000.0:.1f}s"


def _compute_window_bounds_from_segments(
    segments: list[dict[str, Any]],
) -> tuple[int, int] | None:
    starts: list[int] = []
    ends: list[int] = []
    for seg in segments:
        if not isinstance(seg, dict):
            continue
        s_ms = seg.get("segment_start_ms")
        e_ms = seg.get("segment_end_ms")
        if s_ms is not None and e_ms is not None:
            starts.append(int(s_ms))
            ends.append(int(e_ms))
    if not starts or not ends:
        return None
    start_ms = max(0, min(starts))
    end_ms = max(start_ms, max(ends))
    return (start_ms, end_ms)


def _truncate_text(value: Any, max_chars: int) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= max_chars:
        return text
    return text[: max(0, max_chars - 3)].rstrip() + "..."


def _compact_dossier_entry(
    inspection: dict[str, Any],
    default_window_label: str = "full",
) -> dict[str, Any]:
    """Build a bounded, prompt-ready visual dossier entry for a single ad_id."""
    shots_compact: list[dict[str, Any]] = []
    for shot in (inspection.get("shots") or [])[:8]:
        if not isinstance(shot, dict):
            continue
        shots_compact.append(
            {
                "timestamp_label": str(shot.get("timestamp_label") or ""),
                "visual": _truncate_text(shot.get("visual") or "", 200),
                "on_screen_text": _truncate_text(shot.get("on_screen_text") or "", 120),
                "cta_moment": bool(shot.get("cta_moment", False)),
            }
        )

    return {
        "media_type": str(inspection.get("media_type") or "unknown"),
        "visual_summary": _truncate_text(inspection.get("summary") or "", 400),
        "visual_inventory": [
            _truncate_text(item, 100)
            for item in (inspection.get("visual_inventory") or [])[:12]
            if str(item).strip()
        ],
        "on_screen_text": [
            _truncate_text(item, 120)
            for item in (inspection.get("on_screen_text") or [])[:12]
            if str(item).strip()
        ],
        "cta_elements": [
            _truncate_text(item, 120)
            for item in (inspection.get("cta_elements") or [])[:8]
            if str(item).strip()
        ],
        "detected_language": str(inspection.get("detected_language") or "unknown"),
        "window_label": str(inspection.get("window_label") or default_window_label),
        "shots": shots_compact,
    }


def _guess_mime_type(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in _MIME_OVERRIDES:
        return _MIME_OVERRIDES[ext]
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"


def _parse_json_response(text: str) -> dict[str, Any]:
    """Parse JSON from model output, stripping markdown code fences if present."""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        # Attempt to locate outermost JSON object
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(cleaned[start : end + 1])
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass
    return {
        "media_type": "unknown",
        "detected_language": "unknown",
        "summary": cleaned[:500],
        "visual_inventory": [],
        "on_screen_text": [],
        "cta_elements": [],
        "brand_elements": [],
        "duration_sec": None,
        "shots": [],
        "parse_warning": "Model output was not valid JSON",
    }


def _normalize_inspection_payload(raw: dict[str, Any], default_media_type: str) -> dict[str, Any]:
    """Ensure consistent schema keys and normalized shot timestamps."""
    shots_out: list[dict[str, Any]] = []
    for shot in raw.get("shots") or []:
        if not isinstance(shot, dict):
            continue
        start_sec = float(shot.get("start_sec", 0.0) or 0.0)
        end_sec = float(shot.get("end_sec", start_sec) or start_sec)
        label = str(shot.get("timestamp_label") or _format_range_label(start_sec, end_sec))
        shots_out.append(
            {
                "start_sec": start_sec,
                "end_sec": end_sec,
                "timestamp_label": label,
                "visual": str(shot.get("visual") or ""),
                "on_screen_text": str(shot.get("on_screen_text") or ""),
                "audio_or_narration": str(shot.get("audio_or_narration") or ""),
                "cta_moment": bool(shot.get("cta_moment", False)),
            }
        )

    duration_raw = raw.get("duration_sec")
    duration_sec = float(duration_raw) if isinstance(duration_raw, (int, float)) else None

    normalized: dict[str, Any] = {
        "media_type": str(raw.get("media_type") or default_media_type),
        "detected_language": str(raw.get("detected_language") or "unknown"),
        "summary": str(raw.get("summary") or ""),
        "visual_inventory": [str(x) for x in (raw.get("visual_inventory") or [])],
        "on_screen_text": [str(x) for x in (raw.get("on_screen_text") or [])],
        "cta_elements": [str(x) for x in (raw.get("cta_elements") or [])],
        "brand_elements": [str(x) for x in (raw.get("brand_elements") or [])],
        "duration_sec": duration_sec,
        "shots": shots_out,
    }
    if "parse_warning" in raw:
        normalized["parse_warning"] = raw["parse_warning"]
    return normalized


def align_shots_with_segments(
    shots: list[dict[str, Any]],
    video_segments: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Cross-reference video_segment_metrics rows against timestamped shot logs."""
    alignments: list[dict[str, Any]] = []
    for seg in video_segments:
        start_ms = int(seg.get("segment_start_ms", 0) or 0)
        end_ms = int(seg.get("segment_end_ms", 0) or 0)
        seg_start = start_ms / 1000.0
        seg_end = end_ms / 1000.0

        playbacks_start = seg.get("playbacks_at_start")
        playbacks_end = seg.get("playbacks_at_end")
        cta_clicks = seg.get("cta_clicks")

        cta_per_100: float | None = None
        if (
            isinstance(playbacks_start, (int, float))
            and playbacks_start > 0
            and isinstance(cta_clicks, (int, float))
        ):
            cta_per_100 = round((float(cta_clicks) * 100.0) / float(playbacks_start), 2)

        retention_pct: float | None = None
        if (
            isinstance(playbacks_start, (int, float))
            and playbacks_start > 0
            and isinstance(playbacks_end, (int, float))
        ):
            retention_pct = round((float(playbacks_end) * 100.0) / float(playbacks_start), 2)

        overlapping: list[dict[str, Any]] = []
        for shot in shots:
            s_start = float(shot.get("start_sec", 0.0))
            s_end = float(shot.get("end_sec", s_start))
            if (s_end > seg_start and s_start < seg_end) or (
                s_start == s_end and seg_start <= s_start <= seg_end
            ):
                overlapping.append(copy.deepcopy(shot))

        alignments.append(
            {
                "segment_report_id": seg.get("segment_report_id"),
                "delivery_id": seg.get("delivery_id"),
                "segment_start_ms": start_ms,
                "segment_end_ms": end_ms,
                "start_sec": seg_start,
                "end_sec": seg_end,
                "timestamp_label": _format_range_label(seg_start, seg_end),
                "playbacks_at_start": playbacks_start,
                "playbacks_at_end": playbacks_end,
                "cta_clicks": cta_clicks,
                "cta_clicks_per_100_playbacks": cta_per_100,
                "retention_pct": retention_pct,
                "overlapping_shots": overlapping,
            }
        )
    return alignments


class MediaInspector:
    """Inspects JPG/MP4/carousel media assets once via Gemini and persists an atomic JSON atlas."""

    def __init__(
        self,
        client: GeminiClient | None = None,
        cache_path: Path | None = None,
        prompt_path: Path | None = None,
    ) -> None:
        self.client = client
        if cache_path is not None:
            self.cache_path = Path(cache_path)
        elif client is not None:
            self.cache_path = client.config.cache_dir / "media_atlas.json"
        else:
            self.cache_path = Path(__file__).resolve().parent / ".cache" / "media_atlas.json"
        self.prompt_path = Path(prompt_path) if prompt_path is not None else DEFAULT_PROMPT_PATH
        self._lock = threading.Lock()
        self._system_prompt = self._load_prompt()
        self._cache: dict[str, dict[str, Any]] = self._load_cache()

    def _load_prompt(self) -> str:
        if self.prompt_path.exists():
            return self.prompt_path.read_text(encoding="utf-8").strip()
        return (
            "Inspect the attached ad media and return strict JSON with keys: "
            "media_type, detected_language, summary, visual_inventory, on_screen_text, "
            "cta_elements, brand_elements, duration_sec, shots."
        )

    def _load_cache(self) -> dict[str, dict[str, Any]]:
        if not self.cache_path.exists():
            return {}
        try:
            raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return raw
        except Exception as exc:
            logger.warning("Failed to load media cache at %s: %s. Starting fresh.", self.cache_path, exc)
        return {}

    def _persist_cache_locked(self) -> None:
        """Atomically write the cache dictionary to disk using temp file + fsync + os.replace."""
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.cache_path.parent / (
            f".{self.cache_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        serialized = json.dumps(self._cache, ensure_ascii=False, indent=2, sort_keys=True)
        with open(tmp_path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(serialized)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, self.cache_path)

    def _resolve_media_paths(
        self, media_path: Path | str | list[Path | str], media_root: Path | None = None
    ) -> list[Path]:
        if isinstance(media_path, list):
            raw_items = [str(p).strip() for p in media_path if str(p).strip()]
        else:
            raw_items = [line.strip() for line in str(media_path).splitlines() if line.strip()]

        resolved: list[Path] = []
        base_root = (
            Path(media_root)
            if media_root is not None
            else (self.client.config.dataset_dir if self.client is not None else Path.cwd())
        )
        for item in raw_items:
            p = Path(item)
            if p.is_absolute() or p.exists():
                resolved.append(p)
                continue
            cand1 = base_root / item
            if cand1.exists():
                resolved.append(cand1)
                continue
            if item.startswith("media/"):
                cand2 = base_root / item.removeprefix("media/")
                if cand2.exists():
                    resolved.append(cand2)
                    continue
            resolved.append(cand1)
        return resolved

    def _canonical_cache_key(
        self, paths: list[Path], media_root: Path | None = None
    ) -> str:
        candidate_roots: list[Path] = []
        if self.client is not None:
            candidate_roots.append(self.client.config.dataset_dir.resolve())
        if media_root is not None:
            mr = Path(media_root).resolve()
            if mr not in candidate_roots:
                candidate_roots.append(mr)

        parts: list[str] = []
        for p in paths:
            rp = p.resolve()
            rel_str: str | None = None
            for root in candidate_roots:
                try:
                    rel_str = rp.relative_to(root).as_posix()
                    break
                except ValueError:
                    continue
            parts.append(rel_str if rel_str is not None else rp.as_posix())
        return "\n".join(parts)

    def _build_cache_key(
        self,
        paths: list[Path],
        default_media_type: str,
        window_bounds: tuple[int, int] | None,
        media_root: Path | None = None,
    ) -> tuple[str, tuple[int, int] | None]:
        base_key = self._canonical_cache_key(paths, media_root=media_root)
        effective_window = (
            _normalize_window_bounds(window_bounds)
            if default_media_type == "video" and window_bounds is not None
            else None
        )
        if effective_window is not None:
            start_ms, end_ms = effective_window
            return f"{base_key}@{start_ms}-{end_ms}ms", effective_window
        return base_key, None

    def inspect_asset(
        self,
        ad_id: str,
        media_path: Path | str | list[Path | str],
        ad_copy: str | None = None,
        video_segments: list[dict[str, Any]] | None = None,
        case_id: str | None = None,
        window_bounds: tuple[int, int] | None = None,
        media_root: Path | None = None,
    ) -> dict[str, Any]:
        """Inspect a media asset (JPG, MP4, or multi-image carousel) with persistent caching.

        When ``window_bounds`` is supplied as ``(start_ms, end_ms)`` for a video asset,
        the inspection is cached separately under ``f"{rel_media_path}@{start_ms}-{end_ms}ms"``
        and the multimodal prompt focuses on that exact played window. When ``window_bounds``
        is ``None``, full-asset cache keys (e.g. ``"media/starbucks/foo.mp4"``) are used.
        """
        paths = self._resolve_media_paths(media_path, media_root=media_root)
        if not paths:
            return {
                "ad_id": ad_id,
                "media_path": str(media_path),
                "cache_hit": False,
                "error": "Empty media_path",
                "window_bounds": None,
                "window_label": "full",
                "shots": [],
                "segment_alignments": [],
            }

        missing = [str(p) for p in paths if not p.exists()]
        if missing:
            return {
                "ad_id": ad_id,
                "media_path": str(media_path),
                "cache_hit": False,
                "error": f"Media file(s) not found: {', '.join(missing)}",
                "window_bounds": None,
                "window_label": "full",
                "shots": [],
                "segment_alignments": [],
            }

        is_carousel = len(paths) > 1
        first_mime = _guess_mime_type(paths[0])
        default_media_type = (
            "carousel"
            if is_carousel
            else ("video" if first_mime.startswith("video/") else "image")
        )

        cache_key, effective_window = self._build_cache_key(
            paths,
            default_media_type=default_media_type,
            window_bounds=window_bounds,
            media_root=media_root,
        )
        window_label = _format_window_label(effective_window)

        with self._lock:
            cached_entry = self._cache.get(cache_key)
            if cached_entry is not None:
                result = copy.deepcopy(cached_entry)
                result["ad_id"] = ad_id
                result["cache_key"] = cache_key
                result["cache_hit"] = True
                result["error"] = None
                result["window_bounds"] = list(effective_window) if effective_window else None
                result["window_label"] = str(result.get("window_label") or window_label)
                result["segment_alignments"] = (
                    align_shots_with_segments(result.get("shots", []), video_segments)
                    if video_segments
                    else []
                )
                return result

        if self.client is None:
            return {
                "ad_id": ad_id,
                "media_path": str(media_path),
                "cache_key": cache_key,
                "cache_hit": False,
                "error": "Gemini client is disabled/unavailable",
                "window_bounds": list(effective_window) if effective_window else None,
                "window_label": window_label,
                "shots": [],
                "segment_alignments": [],
            }

        # Cache miss: build multimodal parts and invoke Gemini
        contents: list[Any] = []
        prompt_lines = [
            f"Asset identifier: {cache_key}",
            f"Media type hint: {default_media_type} ({len(paths)} file(s))",
        ]
        if effective_window is not None:
            w_start_ms, w_end_ms = effective_window
            w_start_sec = w_start_ms / 1000.0
            w_end_sec = w_end_ms / 1000.0
            prompt_lines.append(
                f"PLAYED WINDOW FOCUS: Specifically describe what appears in the exact played window "
                f"{window_label} ({w_start_sec:.2f}s-{w_end_sec:.2f}s, "
                f"{_format_range_label(w_start_sec, w_end_sec)}). "
                "Detail the framing, camera angle, subject orientation (e.g., forward-facing vs "
                "side-profile or product/app demo), exact product color/finish, item/cup counts, "
                "verbatim on-screen text, badge/button text, CTA, and exact timestamps within this window."
            )
        if ad_copy:
            prompt_lines.append(f"Companion ad copy (context only, do not confuse with on-screen OCR): {ad_copy}")
        if video_segments:
            bounds = []
            for seg in video_segments:
                s_ms = int(seg.get("segment_start_ms", 0) or 0)
                e_ms = int(seg.get("segment_end_ms", 0) or 0)
                bounds.append(f"{s_ms / 1000.0:.2f}s-{e_ms / 1000.0:.2f}s ({_format_range_label(s_ms / 1000.0, e_ms / 1000.0)})")
            prompt_lines.append(
                "Video segment metric windows to align shot boundaries against: " + ", ".join(bounds)
            )
        contents.append("\n".join(prompt_lines))

        for idx, file_path in enumerate(paths, start=1):
            if is_carousel:
                contents.append(f"Slide {idx} of {len(paths)} ({file_path.name}):")
            contents.append(
                types.Part.from_bytes(
                    data=file_path.read_bytes(),
                    mime_type=_guess_mime_type(file_path),
                )
            )

        llm_resp = self.client.generate(
            contents,
            stage="media",
            system_instruction=self._system_prompt,
            response_mime_type="application/json",
            case_id=case_id,
            asset_id=ad_id,
        )

        parsed = _parse_json_response(llm_resp.text)
        normalized = _normalize_inspection_payload(parsed, default_media_type=default_media_type)
        normalized["media_files"] = [p.name for p in paths]
        normalized["model_used"] = llm_resp.model
        if effective_window is not None:
            normalized["window_bounds"] = list(effective_window)
            normalized["window_label"] = window_label

        with self._lock:
            self._cache[cache_key] = copy.deepcopy(normalized)
            self._persist_cache_locked()

        result = copy.deepcopy(normalized)
        result["ad_id"] = ad_id
        result["cache_key"] = cache_key
        result["cache_hit"] = False
        result["error"] = None
        result["window_bounds"] = list(effective_window) if effective_window else None
        result["window_label"] = window_label
        result["segment_alignments"] = (
            align_shots_with_segments(result.get("shots", []), video_segments)
            if video_segments
            else []
        )
        return result

    def inspect_case_media(
        self,
        raw_evidence: dict[str, Any],
        media_root: Path | None = None,
        max_assets: int = 8,
        case_id: str | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Generate a compact per-case visual dossier keyed by ad_id for prompt injection.

        Scans ``raw_evidence["deliveries"]`` (campaign deliveries first), then ``peer_ads``
        if capacity remains under ``max_assets``. For each unique ``ad_id`` with a non-empty
        ``media_path``, computes the played window from ``video_segments`` (min
        ``segment_start_ms`` to max ``segment_end_ms``) when present, calls ``inspect_asset``
        (reusing cache with 0 API calls whenever already cached), and returns bounded entries.
        Missing files or offline/disabled clients are handled gracefully without raising.
        """
        if not isinstance(raw_evidence, dict) or max_assets <= 0:
            return {}

        segments_by_delivery = raw_evidence.get("video_segments") or {}
        if not isinstance(segments_by_delivery, dict):
            segments_by_delivery = {}

        # Collect ordered candidate ads: campaign deliveries first, then other deliveries, then peer ads.
        raw_deliveries = [
            d for d in (raw_evidence.get("deliveries") or []) if isinstance(d, dict)
        ]
        campaign_deliveries = [
            d for d in raw_deliveries if str(d.get("ad_source") or "").lower() == "campaign"
        ]
        other_deliveries = [
            d for d in raw_deliveries if str(d.get("ad_source") or "").lower() != "campaign"
        ]
        ordered_deliveries = campaign_deliveries + other_deliveries

        ad_entries: dict[str, dict[str, Any]] = {}
        ad_order: list[str] = []

        for delivery in ordered_deliveries:
            ad_id = str(delivery.get("ad_id") or "").strip()
            if not ad_id:
                continue
            media_path = str(delivery.get("media_path") or "").strip()
            if ad_id not in ad_entries:
                ad_entries[ad_id] = {
                    "media_path": media_path,
                    "ad_copy": delivery.get("ad_copy"),
                    "segments": [],
                }
                ad_order.append(ad_id)
            elif not ad_entries[ad_id]["media_path"] and media_path:
                ad_entries[ad_id]["media_path"] = media_path

            delivery_id = delivery.get("delivery_id")
            if delivery_id and delivery_id in segments_by_delivery:
                ad_entries[ad_id]["segments"].extend(segments_by_delivery.get(delivery_id) or [])
            if isinstance(delivery.get("video_segments"), list):
                ad_entries[ad_id]["segments"].extend(delivery["video_segments"])

        for peer in raw_evidence.get("peer_ads") or []:
            if not isinstance(peer, dict):
                continue
            ad_id = str(peer.get("ad_id") or "").strip()
            if not ad_id or ad_id in ad_entries:
                continue
            media_path = str(peer.get("media_path") or "").strip()
            peer_segs: list[dict[str, Any]] = []
            for pd in peer.get("deliveries") or []:
                if not isinstance(pd, dict):
                    continue
                if isinstance(pd.get("video_segments"), list):
                    peer_segs.extend(pd["video_segments"])
                pd_id = pd.get("delivery_id")
                if pd_id and pd_id in segments_by_delivery:
                    peer_segs.extend(segments_by_delivery.get(pd_id) or [])
            ad_entries[ad_id] = {
                "media_path": media_path,
                "ad_copy": peer.get("ad_copy"),
                "segments": peer_segs,
            }
            ad_order.append(ad_id)

        dossier: dict[str, dict[str, Any]] = {}
        attempted = 0
        for ad_id in ad_order:
            if attempted >= max_assets:
                break
            entry = ad_entries[ad_id]
            media_path = entry["media_path"]
            if not media_path:
                continue
            attempted += 1
            segs = entry["segments"]
            window_bounds = _compute_window_bounds_from_segments(segs)
            try:
                res = self.inspect_asset(
                    ad_id=ad_id,
                    media_path=media_path,
                    ad_copy=entry["ad_copy"],
                    video_segments=segs or None,
                    case_id=case_id,
                    window_bounds=window_bounds,
                    media_root=media_root,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Skipping media inspection for %s: %s", ad_id, exc)
                continue

            if res.get("error"):
                logger.warning("Media inspection unavailable for %s: %s", ad_id, res["error"])
                continue

            dossier[ad_id] = _compact_dossier_entry(
                res,
                default_window_label=_format_window_label(window_bounds),
            )

        return dossier

    def prewarm_all(self, ads_db_path: Path, media_root: Path) -> dict[str, Any]:
        """Inspect and cache every unique media asset referenced in ads.sqlite."""
        conn = sqlite3.connect(str(ads_db_path))
        try:
            rows = conn.execute(
                "SELECT ad_id, media_path, ad_copy FROM ads WHERE media_path IS NOT NULL AND TRIM(media_path) != '' ORDER BY ad_id"
            ).fetchall()
        finally:
            conn.close()

        unique_assets: dict[str, tuple[str, str, str | None]] = {}
        for ad_id, media_path_raw, ad_copy in rows:
            resolved = self._resolve_media_paths(media_path_raw, media_root=media_root)
            key = self._canonical_cache_key(resolved) if resolved else str(media_path_raw).strip()
            if key not in unique_assets:
                unique_assets[key] = (str(ad_id), str(media_path_raw), ad_copy)

        inspected = 0
        cached = 0
        failed = 0
        errors: dict[str, str] = {}

        for key, (ad_id, media_path_raw, ad_copy) in unique_assets.items():
            resolved = self._resolve_media_paths(media_path_raw, media_root=media_root)
            try:
                res = self.inspect_asset(
                    ad_id=ad_id,
                    media_path=resolved,
                    ad_copy=ad_copy,
                )
                if res.get("error"):
                    failed += 1
                    errors[key] = str(res["error"])
                elif res.get("cache_hit"):
                    cached += 1
                else:
                    inspected += 1
            except Exception as exc:
                failed += 1
                errors[key] = f"{type(exc).__name__}: {exc}"
                logger.error("Failed to prewarm media asset %s (%s): %s", ad_id, key, exc)

        return {
            "total_assets": len(unique_assets),
            "inspected": inspected,
            "cached": cached,
            "failed": failed,
            "errors": errors,
        }
