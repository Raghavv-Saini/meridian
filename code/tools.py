"""Per-case tool registry exposing deterministic helpers to the Gemini Strategist."""

from __future__ import annotations

import inspect
import logging
from typing import Any, Callable

from calculator import calc_test_feasibility, math_scratchpad

logger = logging.getLogger(__name__)


def compute_window_bounds_from_segments(
    segments: list[dict[str, Any]] | None,
) -> tuple[int, int] | None:
    """Return (min_start_ms, max_end_ms) from video_segment_metrics rows, or None."""
    if not segments:
        return None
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


def _format_window_label(window_bounds: tuple[int, int] | None) -> str:
    if window_bounds is None:
        return "full"
    return f"{window_bounds[0] / 1000.0:.1f}s-{window_bounds[1] / 1000.0:.1f}s"


def _truncate(value: Any, max_chars: int) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= max_chars:
        return text
    return text[: max(0, max_chars - 3)].rstrip() + "..."


def _accepts_kwarg(fn: Callable[..., Any], kwarg: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return kwarg in sig.parameters


def _call_inspect_asset(
    media_inspector: Any,
    *,
    ad_id: str,
    media_path: Any,
    ad_copy: Any = None,
    video_segments: list[dict[str, Any]] | None = None,
    case_id: str | None = None,
    window_bounds: tuple[int, int] | None = None,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "ad_copy": ad_copy,
        "video_segments": video_segments,
        "case_id": case_id,
    }
    if window_bounds is not None and _accepts_kwarg(media_inspector.inspect_asset, "window_bounds"):
        kwargs["window_bounds"] = window_bounds
    return media_inspector.inspect_asset(ad_id, media_path, **kwargs)


def compact_creative_inspection(
    inspection: dict[str, Any],
    default_window_label: str = "full",
) -> dict[str, Any]:
    """Compact an inspect_asset payload into a bounded prompt-ready visual summary."""
    shots_compact: list[dict[str, Any]] = []
    for shot in (inspection.get("shots") or [])[:8]:
        if not isinstance(shot, dict):
            continue
        shots_compact.append(
            {
                "timestamp_label": str(shot.get("timestamp_label") or ""),
                "visual": _truncate(shot.get("visual") or "", 200),
                "on_screen_text": _truncate(shot.get("on_screen_text") or "", 120),
                "cta_moment": bool(shot.get("cta_moment", False)),
            }
        )
    return {
        "media_type": str(inspection.get("media_type") or "unknown"),
        "visual_summary": _truncate(
            inspection.get("visual_summary") or inspection.get("summary") or "", 400
        ),
        "visual_inventory": [
            _truncate(item, 100)
            for item in (inspection.get("visual_inventory") or [])[:12]
            if str(item).strip()
        ],
        "on_screen_text": [
            _truncate(item, 120)
            for item in (inspection.get("on_screen_text") or [])[:12]
            if str(item).strip()
        ],
        "cta_elements": [
            _truncate(item, 120)
            for item in (inspection.get("cta_elements") or [])[:8]
            if str(item).strip()
        ],
        "detected_language": str(inspection.get("detected_language") or "unknown"),
        "window_label": str(inspection.get("window_label") or default_window_label),
        "shots": shots_compact,
    }


def inspect_case_creatives(
    raw_evidence: dict[str, Any],
    media_inspector: Any,
    *,
    case_id: str | None = None,
    max_assets: int = 8,
) -> dict[str, dict[str, Any]]:
    """Fallback served-creative inspector using inspect_asset when inspect_case_media is absent."""
    if not isinstance(raw_evidence, dict) or media_inspector is None or max_assets <= 0:
        return {}

    segments_by_delivery = raw_evidence.get("video_segments") or {}
    if not isinstance(segments_by_delivery, dict):
        segments_by_delivery = {}

    raw_deliveries = [d for d in (raw_evidence.get("deliveries") or []) if isinstance(d, dict)]
    campaign_deliveries = [
        d for d in raw_deliveries if str(d.get("ad_source") or "").lower() == "campaign"
    ]
    other_deliveries = [
        d for d in raw_deliveries if str(d.get("ad_source") or "").lower() != "campaign"
    ]

    ad_entries: dict[str, dict[str, Any]] = {}
    ad_order: list[str] = []
    for delivery in campaign_deliveries + other_deliveries:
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
        did = delivery.get("delivery_id")
        if did and did in segments_by_delivery:
            ad_entries[ad_id]["segments"].extend(segments_by_delivery.get(did) or [])
        if isinstance(delivery.get("video_segments"), list):
            ad_entries[ad_id]["segments"].extend(delivery["video_segments"])

    for peer in raw_evidence.get("peer_ads") or []:
        if not isinstance(peer, dict):
            continue
        ad_id = str(peer.get("ad_id") or "").strip()
        if not ad_id or ad_id in ad_entries:
            continue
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
            "media_path": str(peer.get("media_path") or "").strip(),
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
        if not entry["media_path"]:
            continue
        attempted += 1
        segs = entry["segments"]
        window_bounds = compute_window_bounds_from_segments(segs)
        try:
            res = _call_inspect_asset(
                media_inspector,
                ad_id=ad_id,
                media_path=entry["media_path"],
                ad_copy=entry["ad_copy"],
                video_segments=segs or None,
                case_id=case_id,
                window_bounds=window_bounds,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Skipping media inspection for %s: %s", ad_id, exc)
            continue
        if isinstance(res, dict) and not res.get("error"):
            dossier[ad_id] = compact_creative_inspection(
                res, default_window_label=_format_window_label(window_bounds)
            )
    return dossier


class CaseToolset:
    """Binds the five Strategist tools to one case's request, evidence, metrics, and media inspector.

    Every invocation is appended to ``tool_calls`` so the verifier and trace can audit it.
    Tool methods never raise: failures are returned as ``{"error": ...}`` so the model can recover.
    """

    TOOL_NAMES: tuple[str, ...] = (
        "solve_allocation_tool",
        "calc_test_feasibility_tool",
        "math_scratchpad_tool",
        "inspect_creative_tool",
        "get_peer_ads_tool",
    )

    def __init__(
        self,
        request: dict[str, Any],
        raw_evidence: dict[str, Any],
        metrics: list[dict[str, Any]],
        media_inspector: Any,
        inspected_creatives: dict[str, Any] | None = None,
    ) -> None:
        self.request = request
        self.raw_evidence = raw_evidence
        self.metrics = metrics
        self.media_inspector = media_inspector
        self.inspected_creatives: dict[str, Any] = dict(inspected_creatives or {})
        self.tool_calls: list[dict[str, Any]] = []
        self.last_allocation: dict[str, Any] | None = None

    # ------------------------------------------------------------------ helpers
    def _log(self, name: str, args: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
        self.tool_calls.append({"name": name, "args": args, "result": result})
        return result

    def as_callables(self) -> list[Callable[..., dict[str, Any]]]:
        """Return the five tools in a stable order for Gemini function calling."""
        return [getattr(self, name) for name in self.TOOL_NAMES]

    def dispatch(self, name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        """Invoke a tool by name (used when function calls are executed manually)."""
        if name not in self.TOOL_NAMES:
            return {"error": f"Unknown tool: {name}"}
        return getattr(self, name)(**(args or {}))

    # -------------------------------------------------------------------- tools
    def solve_allocation_tool(
        self,
        exclude_scopes: list[str] | None = None,
        exclude_ads: list[str] | None = None,
        extra_scope_caps: dict[str, float] | None = None,
        extra_ad_caps: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Re-solve the budget allocation deterministically with extra constraints taken from prose or placement approval rules.

        Args:
            exclude_scopes: scope_ids that must receive no spend.
            exclude_ads: ad_ids (or "ad_id|scope_id") disqualified by prose or creative/visual/copy/CTA/window rules.
            extra_scope_caps: additional per-scope USD ceilings keyed by scope_id.
            extra_ad_caps: additional per-ad USD ceilings keyed by ad_id.

        Returns allocations, unallocated_budget_usd, and cap_notes.
        """
        args = {
            "exclude_scopes": exclude_scopes,
            "exclude_ads": exclude_ads,
            "extra_scope_caps": extra_scope_caps,
            "extra_ad_caps": extra_ad_caps,
        }
        try:
            import accountant  # lazy: keeps this module importable without the accountant

            result = accountant.solve_allocation(
                self.request,
                self.metrics,
                self.raw_evidence,
                exclude_scopes=exclude_scopes,
                exclude_ads=exclude_ads,
                extra_scope_caps=extra_scope_caps,
                extra_ad_caps=extra_ad_caps,
            )
        except Exception as exc:  # noqa: BLE001 - surfaced to the model
            return self._log("solve_allocation_tool", args, {"error": f"{type(exc).__name__}: {exc}"})
        self.last_allocation = result
        return self._log("solve_allocation_tool", args, result)

    def calc_test_feasibility_tool(
        self,
        arm_media_usd: float,
        num_arms: int = 2,
        setup_fee_usd: float = 0.0,
        available_for_test_usd: float = 0.0,
        required_per_arm: int | None = None,
        available_per_arm: int | None = None,
        daily_per_arm: int | None = None,
        start_date: str | None = None,
        review_days: int | None = None,
        target_deadline: str | None = None,
    ) -> dict[str, Any]:
        """Compute A/B test cost, budget fit, capacity, and calendar feasibility.

        Args:
            arm_media_usd: media price per arm in USD.
            num_arms: number of arms (default 2).
            setup_fee_usd: one-time setup fee in USD.
            available_for_test_usd: budget left for the test after rollout.
            required_per_arm: sample size needed per arm.
            available_per_arm: assignable sample per arm.
            daily_per_arm: daily assignment capacity per arm.
            start_date: ISO date the test starts (day 0).
            review_days: days to wait for the secondary metric to settle.
            target_deadline: ISO date the result is needed by.
        """
        args = {
            "arm_media_usd": arm_media_usd,
            "num_arms": num_arms,
            "setup_fee_usd": setup_fee_usd,
            "available_for_test_usd": available_for_test_usd,
            "required_per_arm": required_per_arm,
            "available_per_arm": available_per_arm,
            "daily_per_arm": daily_per_arm,
            "start_date": start_date,
            "review_days": review_days,
            "target_deadline": target_deadline,
        }
        try:
            result = calc_test_feasibility(**args)
        except Exception as exc:  # noqa: BLE001
            result = {"error": f"{type(exc).__name__}: {exc}"}
        return self._log("calc_test_feasibility_tool", args, result)

    def math_scratchpad_tool(self, expression: str) -> dict[str, Any]:
        """Safely evaluate an arithmetic expression (+ - * / // % ** abs round ceil floor min max)."""
        try:
            result = math_scratchpad(expression)
        except Exception as exc:  # noqa: BLE001
            result = {"expression": expression, "error": f"{type(exc).__name__}: {exc}"}
        return self._log("math_scratchpad_tool", {"expression": expression}, result)

    def _find_ad_record(self, ad_id: str) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
        segments_by_delivery = self.raw_evidence.get("video_segments", {}) or {}
        for d in self.raw_evidence.get("deliveries", []):
            if d.get("ad_id") == ad_id:
                segs: list[dict[str, Any]] = []
                for dd in self.raw_evidence.get("deliveries", []):
                    if dd.get("ad_id") == ad_id:
                        segs.extend(segments_by_delivery.get(dd.get("delivery_id"), []))
                return d, segs
        for peer in self.raw_evidence.get("peer_ads", []):
            if peer.get("ad_id") == ad_id:
                segs = []
                for pd in peer.get("deliveries", []):
                    segs.extend(pd.get("video_segments", []))
                return peer, segs
        return None, []

    def inspect_creative_tool(self, ad_id: str) -> dict[str, Any]:
        """Return the cached visual/OCR/shot-by-shot inspection of an ad's creative (client or peer)."""
        record, segments = self._find_ad_record(ad_id)
        if ad_id in self.inspected_creatives:
            cached = dict(self.inspected_creatives[ad_id])
            cached.setdefault("ad_id", ad_id)
            if record is not None:
                if record.get("ad_copy") is not None:
                    cached.setdefault("ad_copy", record.get("ad_copy"))
                if record.get("cta") is not None:
                    cached.setdefault("cta", record.get("cta"))
                if record.get("media_path"):
                    cached.setdefault("media_path", record.get("media_path"))
            return self._log("inspect_creative_tool", {"ad_id": ad_id}, cached)
        if record is None:
            return self._log("inspect_creative_tool", {"ad_id": ad_id}, {"error": f"Unknown ad_id: {ad_id}"})
        media_path = str(record.get("media_path") or "").strip()
        if not media_path:
            result = {
                "ad_id": ad_id,
                "media_type": "text_only",
                "media_path": "",
                "ad_copy": record.get("ad_copy"),
                "cta": record.get("cta"),
                "summary": "Text-only ad with no attached image or video.",
                "shots": [],
                "segment_alignments": [],
            }
            return self._log("inspect_creative_tool", {"ad_id": ad_id}, result)
        if self.media_inspector is None:
            return self._log(
                "inspect_creative_tool",
                {"ad_id": ad_id},
                {"ad_id": ad_id, "error": "MediaInspector is not configured."},
            )
        window_bounds = compute_window_bounds_from_segments(segments)
        try:
            result = _call_inspect_asset(
                self.media_inspector,
                ad_id=ad_id,
                media_path=media_path,
                ad_copy=record.get("ad_copy"),
                video_segments=segments or None,
                case_id=self.request.get("case_id"),
                window_bounds=window_bounds,
            )
            if isinstance(result, dict):
                result = dict(result)
                result.setdefault("ad_id", ad_id)
                result.setdefault("media_path", media_path)
                if record.get("ad_copy") is not None:
                    result.setdefault("ad_copy", record.get("ad_copy"))
                if record.get("cta") is not None:
                    result.setdefault("cta", record.get("cta"))
        except Exception as exc:  # noqa: BLE001
            result = {"ad_id": ad_id, "error": f"{type(exc).__name__}: {exc}"}
        return self._log("inspect_creative_tool", {"ad_id": ad_id}, result)

    def get_peer_ads_tool(self) -> dict[str, Any]:
        """List peer/competitor ads for this campaign with their visible (as_of) deliveries and metrics."""
        peers = self.raw_evidence.get("peer_ads", []) or []
        return self._log("get_peer_ads_tool", {}, {"peer_ads": peers, "count": len(peers)})
