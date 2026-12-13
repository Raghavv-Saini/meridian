"""Tests for the tool registry, deterministic verifier, escalation router, and prose extractor hook."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import Config  # noqa: E402
from prose_extractor import extract_prose_constraints  # noqa: E402
from router import should_escalate  # noqa: E402
from schemas import CasePlan, VerificationResult  # noqa: E402
from tools import CaseToolset  # noqa: E402
from verifier import verify_case_plan  # noqa: E402

AS_OF = "2026-01-10"


def make_request(**over: Any) -> dict[str, Any]:
    req = {
        "case_id": "case_x",
        "campaign_id": "campaign_01",
        "question": "Split the budget across the markets.",
        "as_of": AS_OF,
        "decision_deadline": "2026-01-20",
        "budget_usd": 100.0,
        "objective": "cost_per_outcome",
        "success_event": "order",
        "outcome_value_usd": None,
        "incentive_cost_usd": None,
        "secondary_metric": "uninstall_rate",
        "secondary_operator": "<=",
        "secondary_limit_pct": 10,
    }
    req.update(over)
    return req


def make_evidence() -> dict[str, Any]:
    return {
        "scopes": [
            {"scope_id": "scope_a", "eligible": 1, "max_spend_usd": 80.0},
            {"scope_id": "scope_b", "eligible": 0, "max_spend_usd": 80.0},
            {"scope_id": "scope_c", "eligible": 1, "max_spend_usd": 50.0},
        ],
        "deliveries": [
            {"delivery_id": "del_1", "ad_id": "ad_1", "scope_id": "scope_a", "delivery_date": "2026-01-05"},
            {"delivery_id": "del_2", "ad_id": "ad_2", "scope_id": "scope_a", "delivery_date": "2026-01-05"},
            {"delivery_id": "del_3", "ad_id": "ad_3", "scope_id": "scope_c", "delivery_date": "2026-01-06"},
        ],
        "outcomes_latest": {
            ("del_1", "order"): {"report_id": "outcome-report_1", "reported_on": "2026-01-08"},
            ("del_9", "order"): {"report_id": "outcome-report_future", "reported_on": "2026-02-01"},
        },
        "secondary_latest": {
            ("del_1", "uninstall_rate"): {"report_id": "secondary-report_1", "reported_on": "2026-01-08"},
        },
        "active_ad_limits": {
            ("scope_a", "ad_1"): {
                "limit_id": "ad-limit_1",
                "max_spend_usd": 30.0,
                "effective_on": "2026-01-02",
                "reported_on": "2026-01-02",
                "reason": "Operations cleared up to $30.",
            },
            ("scope_a", "ad_5"): {
                "limit_id": "ad-limit_future",
                "max_spend_usd": 30.0,
                "effective_on": "2026-03-02",
                "reported_on": "2026-01-02",
                "reason": "Future restock.",
            },
        },
        "visible_limit_notes": [],
        "ab_tests": [],
        "video_segments": {},
        "peer_ads": [],
    }


def _metric(ad: str, scope: str, *, cpo: float | None = 5.0, sec: float | None = 4.0,
            meets: bool | None = True, pstatus: str = "confirmed", sstatus: str = "confirmed",
            outcomes: int = 10, spend: float = 50.0, **extra: Any) -> dict[str, Any]:
    return {
        "ad_variant_id": ad,
        "scope_id": scope,
        "spend_usd": spend,
        "qualifying_outcomes": outcomes,
        "primary": {"name": "cost_per_outcome", "value": cpo, "unit": "USD", "status": pstatus},
        "secondary": {
            "name": "uninstall_rate", "value": sec, "unit": "percent", "status": sstatus,
            "operator": "<=", "limit": 10, "meets_limit": meets,
        },
        **extra,
    }


def make_metrics() -> list[dict[str, Any]]:
    return [
        _metric("ad_1", "scope_a"),
        _metric("ad_2", "scope_a", cpo=6.0, sec=3.0),
        _metric("ad_3", "scope_c", cpo=7.0, sec=2.0),
        _metric("ad_4", "scope_a", cpo=4.0, sec=None, meets=None, sstatus="pending"),
        _metric("ad_5", "scope_a", cpo=4.0, sec=15.0, meets=False),
        _metric("ad_6", "scope_a", cpo=None, sec=None, meets=None, pstatus="unavailable",
                sstatus="unavailable", outcomes=0),
        _metric("ad_7", "scope_b"),
    ]


def make_plan(allocs: list[tuple[str, str, float]], unallocated: float | None = None,
              metric_ads: list[tuple[str, str]] | None = None, **over: Any) -> CasePlan:
    metrics = {(m["ad_variant_id"], m["scope_id"]): m for m in make_metrics()}
    total = sum(a[2] for a in allocs)
    pairs = metric_ads if metric_ads is not None else [(a[0], a[1]) for a in allocs]
    data: dict[str, Any] = {
        "case_id": "case_x",
        "allocations": [
            {"ad_variant_id": a, "scope": {"scope_id": s}, "allocation_usd": u} for a, s, u in allocs
        ],
        "unallocated_budget_usd": 100.0 - total if unallocated is None else unallocated,
        "decision_metrics": [
            {
                "ad_variant_id": a,
                "scope": {"scope_id": s},
                "primary": {k: metrics[(a, s)]["primary"][k] for k in ("name", "value", "unit", "status")},
                "secondary": dict(metrics[(a, s)]["secondary"]),
            }
            for a, s in pairs
        ],
        "creative_recommendations": [],
        "comparisons": [],
        "evidence_refs": [{"source_id": "outcome-report_1", "detail": "ok"}],
        "rationale": "Funded the best eligible placements.",
    }
    data.update(over)
    return CasePlan(**data)


def verify(plan: CasePlan, request: dict[str, Any] | None = None,
           evidence: dict[str, Any] | None = None, metrics: list[dict[str, Any]] | None = None) -> VerificationResult:
    return verify_case_plan(
        plan,
        request or make_request(),
        evidence or make_evidence(),
        metrics or make_metrics(),
        [],
    )


def errors_text(res: VerificationResult) -> str:
    return " | ".join(res.hard_errors).lower()


# ---------------------------------------------------------------------------
# Verifier: hard invariants
# ---------------------------------------------------------------------------


def test_valid_plan_passes() -> None:
    res = verify(make_plan([("ad_2", "scope_a", 40.0), ("ad_3", "scope_c", 50.0)]))
    assert res.hard_errors == []
    assert res.passed is True


def test_valid_plan_with_zero_allocations_passes() -> None:
    res = verify(make_plan([], unallocated=100.0))
    assert res.passed, res.hard_errors


def test_rejects_future_source_id_reported_on() -> None:
    plan = make_plan([("ad_2", "scope_a", 40.0)], evidence_refs=[
        {"source_id": "outcome-report_future", "detail": "leak"}])
    res = verify(plan)
    assert not res.passed
    assert "outcome-report_future" in errors_text(res)
    assert "as_of" in errors_text(res)


def test_rejects_future_source_id_effective_on() -> None:
    plan = make_plan([("ad_2", "scope_a", 40.0)], evidence_refs=[
        {"source_id": "ad-limit_future", "detail": "leak"}])
    res = verify(plan)
    assert not res.passed
    assert "ad-limit_future" in errors_text(res)


def test_rejects_unknown_source_id() -> None:
    plan = make_plan([("ad_2", "scope_a", 40.0)], evidence_refs=[
        {"source_id": "made-up_99", "detail": "invented"}])
    res = verify(plan)
    assert not res.passed
    assert "made-up_99" in errors_text(res)


def test_rejects_future_creative_and_comparison_source() -> None:
    plan = make_plan(
        [("ad_2", "scope_a", 40.0)],
        creative_recommendations=[{"element": "hook", "proposed_change": "x", "source_id": "outcome-report_future"}],
    )
    assert not verify(plan).passed


def test_rejects_ineligible_scope() -> None:
    res = verify(make_plan([("ad_7", "scope_b", 10.0)]))
    assert not res.passed
    assert "scope_b" in errors_text(res) and "eligible" in errors_text(res)


def test_rejects_scope_cap_breach_across_two_ads() -> None:
    # scope_a cap = 80; ad_1 cap 30 -> 30 + 60 = 90 > 80
    res = verify(make_plan([("ad_1", "scope_a", 30.0), ("ad_2", "scope_a", 60.0)]))
    assert not res.passed
    assert "scope cap" in errors_text(res)


def test_rejects_ad_limit_breach() -> None:
    res = verify(make_plan([("ad_1", "scope_a", 35.0)]))
    assert not res.passed
    assert "ad limit" in errors_text(res)


def test_rejects_budget_sum_mismatch() -> None:
    res = verify(make_plan([("ad_2", "scope_a", 40.0)], unallocated=10.0))
    assert not res.passed
    assert "budget" in errors_text(res)


def test_budget_within_one_cent_tolerance_passes() -> None:
    res = verify(make_plan([("ad_2", "scope_a", 40.0)], unallocated=60.005))
    assert res.passed, res.hard_errors


def test_rejects_funding_pending_ad() -> None:
    res = verify(make_plan([("ad_4", "scope_a", 10.0)]))
    assert not res.passed
    assert "ad_4" in errors_text(res)


def test_rejects_funding_failing_ad() -> None:
    res = verify(make_plan([("ad_5", "scope_a", 10.0)]))
    assert not res.passed
    assert "ad_5" in errors_text(res)


def test_rejects_funding_unavailable_zero_outcome_ad() -> None:
    res = verify(make_plan([("ad_6", "scope_a", 10.0)]))
    assert not res.passed
    assert "ad_6" in errors_text(res)


def test_rejects_negative_net_value_funding() -> None:
    req = make_request(objective="net_value", outcome_value_usd=10.0, incentive_cost_usd=2.0)
    metrics = make_metrics()
    # ad_2: 10 outcomes * (10 - 2) - 90 spend = -10
    for m in metrics:
        if m["ad_variant_id"] == "ad_2":
            m["spend_usd"] = 90.0
    res = verify(make_plan([("ad_2", "scope_a", 10.0)]), request=req, metrics=metrics)
    assert not res.passed
    assert "net" in errors_text(res)


def test_positive_net_value_funding_ok() -> None:
    req = make_request(objective="net_value", outcome_value_usd=10.0, incentive_cost_usd=2.0)
    res = verify(make_plan([("ad_2", "scope_a", 10.0)]), request=req)
    assert res.passed, res.hard_errors


def test_rejects_wrong_primary_value() -> None:
    plan = make_plan([("ad_2", "scope_a", 40.0)])
    plan.decision_metrics[0].primary.value = 99.0
    res = verify(plan)
    assert not res.passed
    assert "primary" in errors_text(res)


def test_rejects_wrong_secondary_value_and_meets_limit() -> None:
    plan = make_plan([("ad_2", "scope_a", 40.0)])
    plan.decision_metrics[0].secondary.value = 1.0
    plan.decision_metrics[0].secondary.meets_limit = False
    res = verify(plan)
    assert not res.passed
    assert "secondary" in errors_text(res)


def test_rejects_decision_metric_for_unknown_pair() -> None:
    plan = make_plan([("ad_2", "scope_a", 40.0)], metric_ads=[("ad_2", "scope_a"), ("ad_3", "scope_c")])
    plan.decision_metrics[1].ad_variant_id = "ad_zzz"
    res = verify(plan)
    assert not res.passed


def test_rejects_allocated_pair_without_decision_metric() -> None:
    res = verify(make_plan([("ad_2", "scope_a", 40.0)], metric_ads=[]))
    assert not res.passed
    assert "decision_metrics" in errors_text(res)


def test_does_not_mutate_inputs() -> None:
    ev, mt = make_evidence(), make_metrics()
    ev0, mt0 = copy.deepcopy(ev), copy.deepcopy(mt)
    verify(make_plan([("ad_2", "scope_a", 40.0)]), evidence=ev, metrics=mt)
    assert ev == ev0 and mt == mt0


def test_rejects_shared_multi_ad_cap_breach_from_question() -> None:
    req = make_request(
        question=(
            "The shared cap covers ad_1 and ad_2 together. "
            "The shared cap published and effective on 2026-01-01 was $70. "
            "The shared cap published and effective on 2026-01-05 is $50. "
            "The shared cap published and effective on 2026-01-20 is $10."
        )
    )
    # 30 + 30 = 60 > active shared cap 50 (future 2026-01-20 $10 cap ignored)
    bad = verify(make_plan([("ad_1", "scope_a", 30.0), ("ad_2", "scope_a", 30.0)]), request=req)
    assert not bad.passed
    assert "shared" in errors_text(bad)

    # 30 + 20 = 50 <= active shared cap 50 passes
    good = verify(make_plan([("ad_1", "scope_a", 30.0), ("ad_2", "scope_a", 20.0)]), request=req)
    assert good.passed, good.hard_errors


def test_rejects_shared_multi_ad_cap_breach_from_ad_limits_reason() -> None:
    ev = make_evidence()
    ev["active_ad_limits"][("scope_c", "ad_3")] = {
        "limit_id": "ad-limit_shared",
        "scope_id": "scope_c",
        "ad_id": "ad_3",
        "max_spend_usd": 50.0,
        "effective_on": "2026-01-05",
        "reported_on": "2026-01-05",
        "reason": "The shared cap covers ad_1 and ad_3 together. The shared cap effective on 2026-01-05 is $45.",
    }
    bad = verify(make_plan([("ad_1", "scope_a", 25.0), ("ad_3", "scope_c", 25.0)]), evidence=ev)
    assert not bad.passed
    assert "shared" in errors_text(bad)


def test_allows_bounded_pending_when_authorized_and_rejects_unauthorized() -> None:
    mt_auth = make_metrics()
    for m in mt_auth:
        if m["ad_variant_id"] == "ad_4":
            m["bounded_pending_authorized"] = True
            m["bounded_pending_details"] = {"best_case_pct": 0.0, "worst_case_pct": 2.0}
    res_ok = verify(make_plan([("ad_4", "scope_a", 20.0)]), metrics=mt_auth)
    assert res_ok.passed, res_ok.hard_errors

    mt_unauth = make_metrics()
    for m in mt_unauth:
        if m["ad_variant_id"] == "ad_4":
            m["bounded_pending_authorized"] = False
    res_bad = verify(make_plan([("ad_4", "scope_a", 20.0)]), metrics=mt_unauth)
    assert not res_bad.passed
    assert "ad_4" in errors_text(res_bad)


def test_rejects_invented_analyzed_ab_comparison_id_and_arm_ids() -> None:
    ev = make_evidence()
    ev["ab_tests"] = [
        {
            "comparison_id": "ab-test_1",
            "reported_on": "2026-01-08",
            "arms": [
                {"arm_id": "arm_01", "delivery_ids": ["del_1"]},
                {"arm_id": "arm_02", "delivery_ids": ["del_2"]},
            ],
        }
    ]
    valid_plan = make_plan(
        [("ad_2", "scope_a", 40.0)],
        comparisons=[
            {
                "status": "analyzed",
                "comparison_id": "ab-test_1",
                "arms": ["arm_01", "arm_02"],
                "varied": ["copy"],
                "held_fixed": ["audience", "placement"],
                "finding": "arm_01 outperformed arm_02.",
            },
            {
                "status": "proposed",
                "comparison_id": None,
                "arms": ["current hook", "new hook"],
                "varied": ["hook"],
                "held_fixed": ["audience", "placement"],
                "decision_rule": "switch if better",
            },
        ],
    )
    ok = verify(valid_plan, evidence=ev)
    assert ok.passed, ok.hard_errors

    bad_arm_plan = make_plan(
        [("ad_2", "scope_a", 40.0)],
        comparisons=[
            {
                "status": "analyzed",
                "comparison_id": "ab-test_1",
                "arms": ["arm_01", "arm_99"],
                "varied": ["copy"],
                "held_fixed": ["audience"],
                "finding": "invented arm",
            }
        ],
    )
    bad_arm = verify(bad_arm_plan, evidence=ev)
    assert not bad_arm.passed
    assert "arm_99" in errors_text(bad_arm)

    bad_comp_plan = make_plan(
        [("ad_2", "scope_a", 40.0)],
        comparisons=[
            {
                "status": "analyzed",
                "comparison_id": "ab-test_999",
                "arms": ["arm_01", "arm_02"],
                "varied": ["copy"],
                "held_fixed": ["audience"],
                "finding": "invented comparison",
            }
        ],
    )
    bad_comp = verify(bad_comp_plan, evidence=ev)
    assert not bad_comp.passed
    assert "ab-test_999" in errors_text(bad_comp)

    missing_comp_plan = make_plan(
        [("ad_2", "scope_a", 40.0)],
        comparisons=[
            {
                "status": "analyzed",
                "comparison_id": None,
                "arms": ["arm_01", "arm_02"],
                "varied": ["copy"],
                "held_fixed": ["audience"],
                "finding": "missing comparison_id",
            }
        ],
    )
    missing_comp = verify(missing_comp_plan, evidence=ev)
    assert not missing_comp.passed
    assert "comparison_id" in errors_text(missing_comp)


# ---------------------------------------------------------------------------
# Verifier: prose smell-tests (warnings)
# ---------------------------------------------------------------------------


def test_warns_test_price_without_cost_fields() -> None:
    req = make_request(question="A test costs $25 per arm. Can we test two openings?")
    plan = make_plan([("ad_2", "scope_a", 40.0)], comparisons=[{
        "status": "proposed", "arms": ["a", "b"], "varied": ["opening"], "held_fixed": ["copy"],
        "decision_rule": "switch if better"}])
    res = verify(plan, request=req)
    assert res.passed
    assert any("estimated_cost_usd" in w or "fits_budget" in w for w in res.warnings)


def test_no_price_warning_when_cost_fields_present() -> None:
    req = make_request(question="A test costs $25 per arm. Can we test two openings?")
    plan = make_plan([("ad_2", "scope_a", 40.0)], comparisons=[{
        "status": "proposed", "arms": ["a", "b"], "varied": ["opening"], "held_fixed": ["copy"],
        "decision_rule": "x", "estimated_cost_usd": 50.0, "available_for_test_usd": 60.0, "fits_budget": True}])
    res = verify(plan, request=req)
    assert not any("estimated_cost_usd" in w for w in res.warnings)


def test_warns_timestamp_without_reference() -> None:
    req = make_request(question="Which timestamp in the video should we cut?")
    plan = make_plan([("ad_2", "scope_a", 40.0)], creative_recommendations=[
        {"ad_variant_id": "ad_2", "element": "hook", "proposed_change": "cut intro"}])
    res = verify(plan, request=req)
    assert res.passed
    assert any("reference" in w for w in res.warnings)


def test_no_timestamp_warning_with_reference() -> None:
    req = make_request(question="Which timestamp in the video should we cut?")
    plan = make_plan([("ad_2", "scope_a", 40.0)], creative_recommendations=[
        {"ad_variant_id": "ad_2", "element": "hook", "proposed_change": "cut intro", "reference": "00:03-00:05"}])
    assert not any("reference" in w for w in verify(plan, request=req).warnings)


def test_warns_closed_market_funded() -> None:
    ev = make_evidence()
    ev["active_ad_limits"][("scope_c", "ad_3")] = {
        "limit_id": "ad-limit_closed", "max_spend_usd": 50.0, "effective_on": "2026-01-01",
        "reported_on": "2026-01-01", "reason": "This market is closed to new bookings."}
    res = verify(make_plan([("ad_3", "scope_c", 20.0)]), evidence=ev)
    assert any("closed" in w.lower() for w in res.warnings)


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------


def test_escalate_on_hard_error() -> None:
    v = VerificationResult(passed=False, hard_errors=["boom"])
    flag, reason = should_escalate(make_request(), make_evidence(), v, Config())
    assert flag is True and reason


def test_escalate_on_warning() -> None:
    v = VerificationResult(passed=True, warnings=["prose smell"])
    assert should_escalate(make_request(), make_evidence(), v, Config())[0] is False


def test_no_escalation_clean() -> None:
    v = VerificationResult(passed=True)
    flag, reason = should_escalate(make_request(), make_evidence(), v, Config())
    assert flag is False and isinstance(reason, str)


def test_no_escalation_without_verification_on_simple_case() -> None:
    assert should_escalate(make_request(), make_evidence(), None, Config())[0] is False


def test_preflight_escalation_on_complex_case() -> None:
    ev = make_evidence()
    ev["deliveries"].append({"delivery_id": "del_1b", "ad_id": "ad_1", "scope_id": "scope_a",
                             "delivery_date": "2026-01-06"})
    ev["ab_tests"] = [{"comparison_id": "ab-test_1", "arm_id": "arm_1"}]
    req = make_request(question="Each test arm costs $25 plus a $10 setup fee.")
    flag, reason = should_escalate(req, ev, None, Config())
    assert flag is True and "complex" in reason.lower()


def test_escalation_modes() -> None:
    v = VerificationResult(passed=False, hard_errors=["boom"])
    assert should_escalate(make_request(), make_evidence(), v, Config(escalation_mode="fast_only"))[0] is False
    assert should_escalate(make_request(), make_evidence(), None, Config(escalation_mode="always_strong"))[0] is True


# ---------------------------------------------------------------------------
# Toolset
# ---------------------------------------------------------------------------


class FakeInspector:
    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []

    def inspect_asset(self, ad_id: str, media_path: Any, ad_copy: Any = None,
                      video_segments: Any = None, case_id: Any = None) -> dict[str, Any]:
        self.calls.append((ad_id, media_path, ad_copy, video_segments, case_id))
        return {"ad_id": ad_id, "summary": "fake"}


def make_toolset(monkeypatch: pytest.MonkeyPatch | None = None) -> tuple[CaseToolset, FakeInspector]:
    ev = make_evidence()
    ev["deliveries"][0]["media_path"] = "media/ad_1.jpg"
    ev["deliveries"][0]["ad_copy"] = "Buy now"
    ev["peer_ads"] = [{"ad_id": "peer_1", "brand": "Rival", "ad_copy": "x", "cta": "go",
                       "media_path": "media/peer_1.jpg", "deliveries": []}]
    insp = FakeInspector()
    return CaseToolset(make_request(), ev, make_metrics(), insp), insp


def test_toolset_exposes_five_callables() -> None:
    ts, _ = make_toolset()
    tools = ts.as_callables()
    assert [t.__name__ for t in tools] == [
        "solve_allocation_tool", "calc_test_feasibility_tool", "math_scratchpad_tool",
        "inspect_creative_tool", "get_peer_ads_tool",
    ]
    assert all(callable(t) and t.__doc__ for t in tools)


def test_math_scratchpad_tool_and_logging() -> None:
    ts, _ = make_toolset()
    out = ts.math_scratchpad_tool("2*(3+4)")
    assert out["value"] == 14
    bad = ts.math_scratchpad_tool("__import__('os')")
    assert "error" in bad
    assert [c["name"] for c in ts.tool_calls] == ["math_scratchpad_tool", "math_scratchpad_tool"]


def test_calc_test_feasibility_tool() -> None:
    ts, _ = make_toolset()
    out = ts.calc_test_feasibility_tool(arm_media_usd=25, num_arms=2, setup_fee_usd=10, available_for_test_usd=60)
    assert out["estimated_cost_usd"] == 60.0
    assert out["fits_budget"] is True


def test_inspect_creative_tool_uses_inspector() -> None:
    ts, insp = make_toolset()
    out = ts.inspect_creative_tool("ad_1")
    assert out["summary"] == "fake"
    assert insp.calls[0][0] == "ad_1" and insp.calls[0][1] == "media/ad_1.jpg"
    assert "error" in ts.inspect_creative_tool("nope")
    assert "summary" in ts.inspect_creative_tool("peer_1")


def test_get_peer_ads_tool() -> None:
    ts, _ = make_toolset()
    out = ts.get_peer_ads_tool()
    assert out["peer_ads"][0]["ad_id"] == "peer_1"


def test_solve_allocation_tool_calls_accountant_lazily(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_solve(request, metrics, raw_evidence, exclude_scopes=None, exclude_ads=None,
                   extra_scope_caps=None, extra_ad_caps=None):
        captured.update(exclude_scopes=exclude_scopes, exclude_ads=exclude_ads,
                        extra_scope_caps=extra_scope_caps, extra_ad_caps=extra_ad_caps)
        return {"allocations": [], "unallocated_budget_usd": 100.0, "cap_notes": []}

    monkeypatch.setitem(sys.modules, "accountant", SimpleNamespace(solve_allocation=fake_solve))
    ts, _ = make_toolset()
    out = ts.solve_allocation_tool(exclude_scopes=["scope_a"], extra_ad_caps={"ad_1": 5.0})
    assert out["unallocated_budget_usd"] == 100.0
    assert captured["exclude_scopes"] == ["scope_a"]
    assert captured["extra_ad_caps"] == {"ad_1": 5.0}
    assert ts.tool_calls[-1]["name"] == "solve_allocation_tool"
    assert ts.last_allocation == out


def test_solve_allocation_tool_reports_error_not_raise(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*a: Any, **k: Any) -> dict[str, Any]:
        raise RuntimeError("kaboom")

    monkeypatch.setitem(sys.modules, "accountant", SimpleNamespace(solve_allocation=boom))
    ts, _ = make_toolset()
    assert "kaboom" in ts.solve_allocation_tool()["error"]


# ---------------------------------------------------------------------------
# Prose extractor hook
# ---------------------------------------------------------------------------


class FakeClient:
    def __init__(self, text: str) -> None:
        self.text = text
        self.kwargs: dict[str, Any] = {}

    def generate(self, contents: Any, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        return SimpleNamespace(text=self.text)


def test_extractor_disabled_returns_empty() -> None:
    client = FakeClient("{}")
    out = extract_prose_constraints(make_request(), make_evidence(), client, Config(enable_stage1_extractor=False))
    assert out == {} and client.kwargs == {}


def test_extractor_parses_json_and_sanitizes() -> None:
    payload = {"exclude_scopes": ["scope_a"], "exclude_ads": [], "extra_scope_caps": {"scope_c": 10},
               "extra_ad_caps": {}, "notes": ["x"], "junk": 1}
    client = FakeClient("```json\n" + json.dumps(payload) + "\n```")
    out = extract_prose_constraints(make_request(), make_evidence(), client, Config(enable_stage1_extractor=True))
    assert out["exclude_scopes"] == ["scope_a"]
    assert out["extra_scope_caps"] == {"scope_c": 10.0}
    assert "junk" not in out
    assert client.kwargs["stage"] == "extractor"


def test_extractor_bad_json_returns_empty() -> None:
    out = extract_prose_constraints(make_request(), make_evidence(), FakeClient("not json"),
                                    Config(enable_stage1_extractor=True))
    assert out == {}
