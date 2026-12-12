"""Per-case tool registry exposing deterministic helpers to the Gemini Strategist."""

from __future__ import annotations

from typing import Any, Callable

from calculator import calc_test_feasibility, math_scratchpad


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
    ) -> None:
        self.request = request
        self.raw_evidence = raw_evidence
        self.metrics = metrics
        self.media_inspector = media_inspector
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
        """Re-solve the budget allocation deterministically with extra constraints taken from the request prose.

        Args:
            exclude_scopes: scope_ids that must receive no spend.
            exclude_ads: ad_ids that must receive no spend.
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
        if record is None:
            return self._log("inspect_creative_tool", {"ad_id": ad_id}, {"error": f"Unknown ad_id: {ad_id}"})
        try:
            result = self.media_inspector.inspect_asset(
                ad_id,
                record.get("media_path", ""),
                ad_copy=record.get("ad_copy"),
                video_segments=segments or None,
                case_id=self.request.get("case_id"),
            )
        except Exception as exc:  # noqa: BLE001
            result = {"ad_id": ad_id, "error": f"{type(exc).__name__}: {exc}"}
        return self._log("inspect_creative_tool", {"ad_id": ad_id}, result)

    def get_peer_ads_tool(self) -> dict[str, Any]:
        """List peer/competitor ads for this campaign with their visible (as_of) deliveries and metrics."""
        peers = self.raw_evidence.get("peer_ads", []) or []
        return self._log("get_peer_ads_tool", {}, {"peer_ads": peers, "count": len(peers)})
