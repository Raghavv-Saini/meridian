"""Unit and 37-sample calibration tests for code/accountant.py and code/calibrate.py."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from accountant import compute_decision_metrics, evaluate_ab_tests, solve_allocation
from calibrate import diff_case, load_expected, run_accountant
from config import REPO_ROOT
from db_loader import EvidenceStore

DATASET_DIR = REPO_ROOT / "dataset"


def _store_and_samples():
    store = EvidenceStore(DATASET_DIR)
    samples = {r["case_id"]: r for r in store.load_requests(DATASET_DIR / "sample_marketing_requests.csv")}
    return store, samples


def test_37_sample_accountant_calibration_exact_match():
    assert run_accountant(case_filter=None, verbose=False) == 0
    store, samples = _store_and_samples()
    expected = load_expected()
    assert len(samples) == 37
    for cid, req in samples.items():
        raw = store.get_case_raw_evidence(req)
        metrics = compute_decision_metrics(req, raw)
        plan = solve_allocation(req, metrics, raw)
        diffs = diff_case(cid, plan, metrics, expected[cid])
        assert diffs == {"allocations": [], "unallocated": [], "metrics": []}, f"{cid}: {diffs}"


def test_case_01_cost_per_outcome_and_ab_test():
    store, samples = _store_and_samples()
    req = samples["case_01"]
    raw = store.get_case_raw_evidence(req)
    metrics = compute_decision_metrics(req, raw)
    plan = solve_allocation(req, metrics, raw)

    assert plan["unallocated_budget_usd"] == 15
    by_pair = {(a["ad_variant_id"], a["scope"]["scope_id"]): a["allocation_usd"] for a in plan["allocations"]}
    assert by_pair == {("ad_12", "scope_110"): 55, ("ad_13", "scope_29"): 110}

    ab = evaluate_ab_tests(req, raw)
    assert len(ab) == 1
    assert ab[0]["comparison_id"] == "ab-test_01"
    assert ab[0]["isolated"] is True
    assert ab[0]["best_arm_meeting_limit"] is not None


def test_exclude_scopes_override_recomputes_budget():
    store, samples = _store_and_samples()
    req = samples["case_01"]
    raw = store.get_case_raw_evidence(req)
    metrics = compute_decision_metrics(req, raw)
    plan = solve_allocation(req, metrics, raw, exclude_scopes=["scope_110"])
    assert len(plan["allocations"]) == 1
    assert plan["allocations"][0]["scope"]["scope_id"] == "scope_29"
    assert plan["allocations"][0]["allocation_usd"] == 110
    assert plan["unallocated_budget_usd"] == 70


def test_negative_net_value_never_funded():
    req = {
        "case_id": "synth_neg_nv",
        "campaign_id": "campaign_01",
        "as_of": "2026-06-10",
        "budget_usd": 100.0,
        "objective": "net_value",
        "success_event": "order",
        "outcome_value_usd": 10.0,
        "incentive_cost_usd": 2.0,
        "secondary_metric": "return_rate",
        "secondary_operator": "<=",
        "secondary_limit_pct": 10.0,
    }
    raw = {
        "brief_text": "",
        "scopes": [{"scope_id": "s1", "eligible": 1, "max_spend_usd": 100.0}],
        "deliveries": [
            {"delivery_id": "d1", "scope_id": "s1", "ad_id": "a1", "spend_usd": 90.0, "ad_source": "campaign", "delivery_date": "2026-06-01"}
        ],
        "outcomes_latest": {
            ("d1", "order"): {"report_id": "o1", "delivery_id": "d1", "event": "order", "stage": "outcome", "count": 5, "reported_on": "2026-06-05", "settles_on": None}
        },
        "secondary_latest": {
            ("d1", "return_rate"): {"report_id": "sec1", "delivery_id": "d1", "metric": "return_rate", "numerator": 0, "denominator": 5, "window_days": 7, "reported_on": "2026-06-05", "settles_on": None}
        },
        "active_ad_limits": {},
        "ab_tests": [],
    }
    # 5 * (10 - 2) - 90 = -50 <= 0 -> must NOT be funded
    metrics = compute_decision_metrics(req, raw)
    assert metrics[0]["primary"]["value"] == -50.0
    plan = solve_allocation(req, metrics, raw)
    assert plan["allocations"] == []
    assert plan["unallocated_budget_usd"] == 100


def test_multi_delivery_pooling_sum_over_sum_and_shared_scope_cap():
    req = {
        "case_id": "synth_pool",
        "campaign_id": "campaign_01",
        "as_of": "2026-06-10",
        "budget_usd": 100.0,
        "objective": "cost_per_outcome",
        "success_event": "order",
        "outcome_value_usd": None,
        "incentive_cost_usd": None,
        "secondary_metric": "seven_day_return_rate",
        "secondary_operator": "<=",
        "secondary_limit_pct": 10.0,
    }
    raw = {
        "brief_text": "",
        "scopes": [{"scope_id": "s1", "eligible": 1, "max_spend_usd": 70.0}],
        "deliveries": [
            {"delivery_id": "d1", "scope_id": "s1", "ad_id": "a1", "spend_usd": 10.0, "ad_source": "campaign", "delivery_date": "2026-06-01"},
            {"delivery_id": "d2", "scope_id": "s1", "ad_id": "a1", "spend_usd": 90.0, "ad_source": "campaign", "delivery_date": "2026-06-02"},
            {"delivery_id": "d3", "scope_id": "s1", "ad_id": "a2", "spend_usd": 50.0, "ad_source": "campaign", "delivery_date": "2026-06-02"},
        ],
        "outcomes_latest": {
            ("d1", "order"): {"report_id": "o1", "delivery_id": "d1", "event": "order", "stage": "outcome", "count": 1, "reported_on": "2026-06-05", "settles_on": None},
            ("d2", "order"): {"report_id": "o2", "delivery_id": "d2", "event": "order", "stage": "outcome", "count": 19, "reported_on": "2026-06-05", "settles_on": None},
            ("d3", "order"): {"report_id": "o3", "delivery_id": "d3", "event": "order", "stage": "outcome", "count": 5, "reported_on": "2026-06-05", "settles_on": None},
        },
        "secondary_latest": {
            ("d1", "seven_day_return_rate"): {"report_id": "s_r1", "delivery_id": "d1", "metric": "seven_day_return_rate", "numerator": 1, "denominator": 1, "window_days": 7, "reported_on": "2026-06-05", "settles_on": None},
            ("d2", "seven_day_return_rate"): {"report_id": "s_r2", "delivery_id": "d2", "metric": "seven_day_return_rate", "numerator": 1, "denominator": 19, "window_days": 7, "reported_on": "2026-06-05", "settles_on": None},
            ("d3", "seven_day_return_rate"): {"report_id": "s_r3", "delivery_id": "d3", "metric": "seven_day_return_rate", "numerator": 0, "denominator": 5, "window_days": 7, "reported_on": "2026-06-05", "settles_on": None},
        },
        "active_ad_limits": {
            ("s1", "a1"): {"limit_id": "lim1", "scope_id": "s1", "ad_id": "a1", "max_spend_usd": 50.0, "remaining_capacity": None, "effective_on": "2026-06-01", "reported_on": "2026-06-01", "reason": "cap"},
            ("s1", "a2"): {"limit_id": "lim2", "scope_id": "s1", "ad_id": "a2", "max_spend_usd": 50.0, "remaining_capacity": None, "effective_on": "2026-06-01", "reported_on": "2026-06-01", "reason": "cap"},
        },
        "ab_tests": [],
    }
    # Pooled a1: spend=100, outcomes=20 -> CPA=5.0; secondary=2/20=10% (<=10% PASS; average of rates would wrongly be 52.6%!)
    metrics = compute_decision_metrics(req, raw)
    m_a1 = next(m for m in metrics if m["ad_variant_id"] == "a1")
    assert m_a1["primary"]["value"] == 5.0
    assert m_a1["secondary"]["value"] == 10.0
    assert m_a1["secondary"]["meets_limit"] is True

    # Shared scope cap is 70: a1 gets 50 (ad cap), a2 gets remaining 20 (scope cap), unallocated = 30
    plan = solve_allocation(req, metrics, raw)
    alloc_map = {a["ad_variant_id"]: a["allocation_usd"] for a in plan["allocations"]}
    assert alloc_map == {"a1": 50, "a2": 20}
    assert plan["unallocated_budget_usd"] == 30


def test_partial_window_blocks_funding():
    req = {
        "case_id": "synth_partial",
        "campaign_id": "campaign_01",
        "as_of": "2026-06-10",
        "budget_usd": 100.0,
        "objective": "cost_per_outcome",
        "success_event": "order",
        "outcome_value_usd": None,
        "incentive_cost_usd": None,
        "secondary_metric": "seven_day_uninstall_rate",
        "secondary_operator": "<=",
        "secondary_limit_pct": 10.0,
    }
    raw = {
        "brief_text": "",
        "scopes": [{"scope_id": "s1", "eligible": 1, "max_spend_usd": 100.0}],
        "deliveries": [
            {"delivery_id": "d1", "scope_id": "s1", "ad_id": "a1", "spend_usd": 50.0, "ad_source": "campaign", "delivery_date": "2026-06-01"}
        ],
        "outcomes_latest": {
            ("d1", "order"): {"report_id": "o1", "delivery_id": "d1", "event": "order", "stage": "outcome", "count": 10, "reported_on": "2026-06-05", "settles_on": None}
        },
        "secondary_latest": {
            ("d1", "seven_day_uninstall_rate"): {"report_id": "sec1", "delivery_id": "d1", "metric": "seven_day_uninstall_rate", "numerator": 0, "denominator": 10, "window_days": 3, "reported_on": "2026-06-05", "settles_on": None}
        },
        "active_ad_limits": {},
        "ab_tests": [],
    }
    metrics = compute_decision_metrics(req, raw)
    assert metrics[0]["secondary"]["status"] == "partial_window"
    plan = solve_allocation(req, metrics, raw)
    assert plan["allocations"] == []
    assert plan["unallocated_budget_usd"] == 100
