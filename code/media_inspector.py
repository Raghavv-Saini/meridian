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
        client: GeminiClient,
        cache_path: Path | None = None,
        prompt_path: Path | None = None,
    ) -> None:
        self.client = client
        self.cache_path = Path(cache_path) if cache_path is not None else (
            client.config.cache_dir / "media_atlas.json"
        )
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
        base_root = media_root or self.client.config.dataset_dir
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

    def _canonical_cache_key(self, paths: list[Path]) -> str:
        dataset_root = self.client.config.dataset_dir.resolve()
        parts: list[str] = []
        for p in paths:
            rp = p.resolve()
            try:
                rel = rp.relative_to(dataset_root).as_posix()
                parts.append(rel)
            except ValueError:
                parts.append(rp.as_posix())
        return "\n".join(parts)

    def inspect_asset(
        self,
        ad_id: str,
        media_path: Path | str | list[Path | str],
        ad_copy: str | None = None,
        video_segments: list[dict[str, Any]] | None = None,
        case_id: str | None = None,
    ) -> dict[str, Any]:
        """Inspect a media asset (JPG, MP4, or multi-image carousel) with persistent caching."""
        paths = self._resolve_media_paths(media_path)
        if not paths:
            return {
                "ad_id": ad_id,
                "media_path": str(media_path),
                "cache_hit": False,
                "error": "Empty media_path",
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
                "shots": [],
                "segment_alignments": [],
            }

        cache_key = self._canonical_cache_key(paths)

        with self._lock:
            cached_entry = self._cache.get(cache_key)
            if cached_entry is not None:
                result = copy.deepcopy(cached_entry)
                result["ad_id"] = ad_id
                result["cache_key"] = cache_key
                result["cache_hit"] = True
                result["error"] = None
                result["segment_alignments"] = (
                    align_shots_with_segments(result.get("shots", []), video_segments)
                    if video_segments
                    else []
                )
                return result

        # Cache miss: build multimodal parts and invoke Gemini
        is_carousel = len(paths) > 1
        first_mime = _guess_mime_type(paths[0])
        default_media_type = (
            "carousel"
            if is_carousel
            else ("video" if first_mime.startswith("video/") else "image")
        )

        contents: list[Any] = []
        prompt_lines = [
            f"Asset identifier: {cache_key}",
            f"Media type hint: {default_media_type} ({len(paths)} file(s))",
        ]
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

        with self._lock:
            self._cache[cache_key] = copy.deepcopy(normalized)
            self._persist_cache_locked()

        result = copy.deepcopy(normalized)
        result["ad_id"] = ad_id
        result["cache_key"] = cache_key
        result["cache_hit"] = False
        result["error"] = None
        result["segment_alignments"] = (
            align_shots_with_segments(result.get("shots", []), video_segments)
            if video_segments
            else []
        )
        return result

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
