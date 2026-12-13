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


def _store_and_scored():
    store = EvidenceStore(DATASET_DIR)
    scored = {r["case_id"]: r for r in store.load_requests(DATASET_DIR / "marketing_requests.csv")}
    return store, scored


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


def test_case_36_question_embedded_per_ad_contribution():
    store, scored = _store_and_scored()
    req = scored["case_36"]
    raw = store.get_case_raw_evidence(req)
    metrics = compute_decision_metrics(req, raw)
    by_ad = {m["ad_variant_id"]: m for m in metrics}

    assert by_ad["ad_09"]["primary"]["status"] == "confirmed"
    assert by_ad["ad_09"]["primary"]["value"] == 4819.36
    assert by_ad["ad_11"]["primary"]["status"] == "confirmed"
    assert by_ad["ad_11"]["primary"]["value"] == 4259.36

    plan = solve_allocation(req, metrics, raw)
    assert plan["allocations"] == [
        {"ad_variant_id": "ad_09", "scope": {"scope_id": "scope_1379"}, "allocation_usd": 125}
    ]
    assert plan["unallocated_budget_usd"] == 0


def test_case_59_full_budget_projected_net_value():
    store, scored = _store_and_scored()
    req = scored["case_59"]
    raw = store.get_case_raw_evidence(req)
    metrics = compute_decision_metrics(req, raw)
    by_ad = {m["ad_variant_id"]: m for m in metrics}

    assert by_ad["ad_101"]["primary"] == {
        "name": "net_value",
        "value": 46.65,
        "unit": "USD",
        "status": "projected",
    }
    assert by_ad["ad_101"]["projected_outcomes"] == 21
    assert by_ad["ad_102"]["primary"] == {
        "name": "net_value",
        "value": 26.0,
        "unit": "USD",
        "status": "projected",
    }
    assert by_ad["ad_102"]["projected_outcomes"] == 28

    plan = solve_allocation(req, metrics, raw)
    assert len(plan["allocations"]) == 1
    assert plan["allocations"] == [
        {"ad_variant_id": "ad_101", "scope": {"scope_id": "scope_340"}, "allocation_usd": 135}
    ]
    assert plan["unallocated_budget_usd"] == 0


def test_case_145_full_budget_projected_net_value():
    store, scored = _store_and_scored()
    req = scored["case_145"]
    raw = store.get_case_raw_evidence(req)
    metrics = compute_decision_metrics(req, raw)
    by_ad = {m["ad_variant_id"]: m for m in metrics}

    assert by_ad["ad_92"]["primary"]["status"] == "projected"
    assert by_ad["ad_92"]["primary"]["value"] == 343.0
    assert by_ad["ad_92"]["projected_outcomes"] == 18
    assert by_ad["ad_93"]["primary"]["status"] == "projected"
    assert by_ad["ad_93"]["primary"]["value"] == 259.0
    assert by_ad["ad_93"]["projected_outcomes"] == 24

    plan = solve_allocation(req, metrics, raw)
    assert plan["allocations"] == [
        {"ad_variant_id": "ad_92", "scope": {"scope_id": "scope_389"}, "allocation_usd": 125}
    ]
    assert plan["unallocated_budget_usd"] == 0


def test_case_518_full_budget_projected_net_value():
    store, scored = _store_and_scored()
    req = scored["case_518"]
    raw = store.get_case_raw_evidence(req)
    metrics = compute_decision_metrics(req, raw)
    by_ad = {m["ad_variant_id"]: m for m in metrics}

    assert by_ad["ad_127"]["primary"]["status"] == "projected"
    assert by_ad["ad_127"]["primary"]["value"] == 70.95
    assert by_ad["ad_127"]["projected_outcomes"] == 31
    assert by_ad["ad_128"]["primary"]["status"] == "projected"
    assert by_ad["ad_128"]["primary"]["value"] == 50.6
    assert by_ad["ad_128"]["projected_outcomes"] == 39

    plan = solve_allocation(req, metrics, raw)
    assert plan["allocations"] == [
        {"ad_variant_id": "ad_127", "scope": {"scope_id": "scope_594"}, "allocation_usd": 160}
    ]
    assert plan["unallocated_budget_usd"] == 0


def test_case_626_full_budget_projected_net_value():
    store, scored = _store_and_scored()
    req = scored["case_626"]
    raw = store.get_case_raw_evidence(req)
    metrics = compute_decision_metrics(req, raw)
    by_ad = {m["ad_variant_id"]: m for m in metrics}

    assert by_ad["ad_81"]["primary"]["status"] == "projected"
    assert by_ad["ad_81"]["primary"]["value"] == 109.1
    assert by_ad["ad_81"]["projected_outcomes"] == 26
    assert by_ad["ad_82"]["primary"]["status"] == "projected"
    assert by_ad["ad_82"]["primary"]["value"] == 27.0
    assert by_ad["ad_82"]["projected_outcomes"] == 34

    plan = solve_allocation(req, metrics, raw)
    assert plan["allocations"] == [
        {"ad_variant_id": "ad_81", "scope": {"scope_id": "scope_649"}, "allocation_usd": 160}
    ]
    assert plan["unallocated_budget_usd"] == 0


def test_case_470_full_budget_projected_all_negative_unallocated():
    store, scored = _store_and_scored()
    req = scored["case_470"]
    raw = store.get_case_raw_evidence(req)
    metrics = compute_decision_metrics(req, raw)
    by_ad = {m["ad_variant_id"]: m for m in metrics}

    assert by_ad["ad_101"]["primary"]["status"] == "projected"
    assert by_ad["ad_101"]["primary"]["value"] == -35.25
    assert by_ad["ad_102"]["primary"]["status"] == "projected"
    assert by_ad["ad_102"]["primary"]["value"] == -44.0

    plan = solve_allocation(req, metrics, raw)
    assert plan["allocations"] == []
    assert plan["unallocated_budget_usd"] == 135


def test_net_value_unavailable_when_no_contribution_and_future_effective_date_ignored():
    req = {
        "case_id": "synth_unavail_nv",
        "campaign_id": "campaign_01",
        "question": (
            "The signed contribution terms published and effective on 2026-06-15 "
            "are $22 per qualifying unit for ad_09 and $25 for ad_11."
        ),
        "as_of": "2026-06-10",
        "budget_usd": 100.0,
        "objective": "net_value",
        "success_event": "order",
        "outcome_value_usd": None,
        "incentive_cost_usd": 1.0,
        "secondary_metric": "return_rate",
        "secondary_operator": "<=",
        "secondary_limit_pct": 10.0,
    }
    raw = {
        "brief_text": "",
        "scopes": [{"scope_id": "s1", "eligible": 1, "max_spend_usd": 100.0}],
        "deliveries": [
            {"delivery_id": "d1", "scope_id": "s1", "ad_id": "ad_09", "spend_usd": 50.0, "ad_source": "campaign", "delivery_date": "2026-06-01"},
            {"delivery_id": "d2", "scope_id": "s1", "ad_id": "ad_11", "spend_usd": 50.0, "ad_source": "campaign", "delivery_date": "2026-06-01"},
        ],
        "outcomes_latest": {
            ("d1", "order"): {"report_id": "o1", "delivery_id": "d1", "event": "order", "stage": "outcome", "count": 10, "reported_on": "2026-06-05", "settles_on": None},
            ("d2", "order"): {"report_id": "o2", "delivery_id": "d2", "event": "order", "stage": "outcome", "count": 8, "reported_on": "2026-06-05", "settles_on": None},
        },
        "secondary_latest": {
            ("d1", "return_rate"): {"report_id": "sec1", "delivery_id": "d1", "metric": "return_rate", "numerator": 0, "denominator": 10, "window_days": 7, "reported_on": "2026-06-05", "settles_on": None},
            ("d2", "return_rate"): {"report_id": "sec2", "delivery_id": "d2", "metric": "return_rate", "numerator": 0, "denominator": 8, "window_days": 7, "reported_on": "2026-06-05", "settles_on": None},
        },
        "active_ad_limits": {},
        "ab_tests": [],
    }
    # Effective date 2026-06-15 > as_of 2026-06-10 -> contribution unavailable, NEVER false confirmed -spend
    metrics = compute_decision_metrics(req, raw)
    for m in metrics:
        assert m["primary"]["status"] == "unavailable"
        assert m["primary"]["value"] is None
    plan = solve_allocation(req, metrics, raw)
    assert plan["allocations"] == []
    assert plan["unallocated_budget_usd"] == 100

    # Passing explicit contribution_by_ad to compute_decision_metrics & solve_allocation enables funding
    override = {"ad_09": 22.0, "ad_11": 25.0}
    metrics_with_override = compute_decision_metrics(req, raw, contribution_by_ad=override)
    by_ad = {m["ad_variant_id"]: m for m in metrics_with_override}
    # ad_09: 10 * (22 - 1) - 50 = 160; ad_11: 8 * (25 - 1) - 50 = 142
    assert by_ad["ad_09"]["primary"]["status"] == "confirmed"
    assert by_ad["ad_09"]["primary"]["value"] == 160.0
    assert by_ad["ad_11"]["primary"]["value"] == 142.0

    plan_with_override = solve_allocation(req, metrics, raw, contribution_by_ad=override)
    assert plan_with_override["allocations"] == [
        {"ad_variant_id": "ad_09", "scope": {"scope_id": "s1"}, "allocation_usd": 100}
    ]
    assert plan_with_override["unallocated_budget_usd"] == 0


def test_full_budget_alternatives_allocate_at_most_one_even_with_extra_budget():
    req = {
        "case_id": "synth_mutually_exclusive",
        "campaign_id": "campaign_01",
        "question": (
            "The reservations are full-budget alternatives. Use at most one and leave the budget "
            "unallocated if neither offers positive net value. For each, project whole qualifying "
            "outcomes by multiplying its reservation price by historical outcomes per historical "
            "ad dollar and rounding down."
        ),
        "as_of": "2026-06-10",
        "budget_usd": 300.0,
        "objective": "net_value",
        "success_event": "order",
        "outcome_value_usd": None,
        "incentive_cost_usd": 1.0,
        "secondary_metric": "return_rate",
        "secondary_operator": "<=",
        "secondary_limit_pct": 10.0,
    }
    raw = {
        "brief_text": "",
        "scopes": [{"scope_id": "s1", "eligible": 1, "max_spend_usd": 300.0}],
        "deliveries": [
            {"delivery_id": "d1", "scope_id": "s1", "ad_id": "ad_01", "spend_usd": 100.0, "ad_source": "campaign", "delivery_date": "2026-06-01"},
            {"delivery_id": "d2", "scope_id": "s1", "ad_id": "ad_02", "spend_usd": 100.0, "ad_source": "campaign", "delivery_date": "2026-06-01"},
        ],
        "outcomes_latest": {
            ("d1", "order"): {"report_id": "o1", "delivery_id": "d1", "event": "order", "stage": "outcome", "count": 20, "reported_on": "2026-06-05", "settles_on": None},
            ("d2", "order"): {"report_id": "o2", "delivery_id": "d2", "event": "order", "stage": "outcome", "count": 25, "reported_on": "2026-06-05", "settles_on": None},
        },
        "secondary_latest": {
            ("d1", "return_rate"): {"report_id": "sec1", "delivery_id": "d1", "metric": "return_rate", "numerator": 1, "denominator": 20, "window_days": 7, "reported_on": "2026-06-05", "settles_on": None},
            ("d2", "return_rate"): {"report_id": "sec2", "delivery_id": "d2", "metric": "return_rate", "numerator": 1, "denominator": 25, "window_days": 7, "reported_on": "2026-06-05", "settles_on": None},
        },
        "active_ad_limits": {
            ("s1", "ad_01"): {
                "limit_id": "l1", "scope_id": "s1", "ad_id": "ad_01", "max_spend_usd": 125.0,
                "remaining_capacity": None, "effective_on": "2026-06-09", "reported_on": "2026-06-09",
                "reason": "Signed account finance terms for this full $125 booking. Contribution is $12.00 per qualifying order.",
            },
            ("s1", "ad_02"): {
                "limit_id": "l2", "scope_id": "s1", "ad_id": "ad_02", "max_spend_usd": 125.0,
                "remaining_capacity": None, "effective_on": "2026-06-09", "reported_on": "2026-06-09",
                "reason": "Signed account finance terms for this full $125 booking. Contribution is $8.00 per qualifying order.",
            },
        },
        "ab_tests": [],
    }
    metrics = compute_decision_metrics(req, raw)
    by_ad = {m["ad_variant_id"]: m for m in metrics}
    # ad_01: floor(125 * 20 / 100) = 25; 25 * (12 - 1) - 125 = 150
    # ad_02: floor(125 * 25 / 100) = 31; 31 * (8 - 1) - 125 = 92
    assert by_ad["ad_01"]["primary"]["value"] == 150.0
    assert by_ad["ad_02"]["primary"]["value"] == 92.0
    plan = solve_allocation(req, metrics, raw)
    assert len(plan["allocations"]) == 1
    assert plan["allocations"][0]["ad_variant_id"] == "ad_01"
    assert plan["allocations"][0]["allocation_usd"] == 125
    assert plan["unallocated_budget_usd"] == 175


def test_case_82_shared_multi_ad_cap_uses_latest_effective_date():
    store, scored = _store_and_scored()
    req = scored["case_82"]
    raw = store.get_case_raw_evidence(req)
    metrics = compute_decision_metrics(req, raw)
    plan = solve_allocation(req, metrics, raw)

    by_pair = {
        (a["ad_variant_id"], a["scope"]["scope_id"]): a["allocation_usd"]
        for a in plan["allocations"]
    }
    # Latest effective_on <= 2026-10-06 is 2026-10-05 ($110, NOT 2026-09-29 $133).
    # ad_135 (CPO 5.09) takes its $72 ad limit; ad_136 (CPO 8.15) takes remaining $38.
    assert by_pair == {("ad_135", "scope_1381"): 72, ("ad_136", "scope_1382"): 38}
    assert plan["unallocated_budget_usd"] == 15


def test_case_207_shared_multi_ad_cap_leaves_remainder_unallocated():
    store, scored = _store_and_scored()
    req = scored["case_207"]
    raw = store.get_case_raw_evidence(req)
    metrics = compute_decision_metrics(req, raw)
    plan = solve_allocation(req, metrics, raw)

    by_pair = {
        (a["ad_variant_id"], a["scope"]["scope_id"]): a["allocation_usd"]
        for a in plan["allocations"]
    }
    # Shared cap effective 2026-08-24 is $105 for ad_131 + ad_132: 70 + 35 = 105, leaving $15.
    assert by_pair == {("ad_131", "scope_1394"): 70, ("ad_132", "scope_1395"): 35}
    assert plan["unallocated_budget_usd"] == 15


def test_all_18_scored_shared_cap_cases_respect_latest_active_cap():
    expected_unallocated = {
        "case_82": 15,
        "case_143": 0,
        "case_165": 0,
        "case_207": 15,
        "case_221": 15,
        "case_264": 0,
        "case_332": 15,
        "case_333": 15,
        "case_375": 15,
        "case_383": 0,
        "case_386": 0,
        "case_392": 15,
        "case_401": 0,
        "case_416": 15,
        "case_495": 0,
        "case_500": 0,
        "case_515": 0,
        "case_523": 15,
    }
    store, scored = _store_and_scored()
    for cid, exp_unalloc in expected_unallocated.items():
        req = scored[cid]
        raw = store.get_case_raw_evidence(req)
        metrics = compute_decision_metrics(req, raw)
        plan = solve_allocation(req, metrics, raw)
        assert plan["unallocated_budget_usd"] == exp_unalloc, f"{cid}: {plan}"


def test_shared_caps_explicit_param_and_ad_limit_reason_filter_effective_date():
    req = {
        "case_id": "synth_shared",
        "campaign_id": "campaign_01",
        "question": "Allocate across a1 and a2.",
        "as_of": "2026-06-10",
        "budget_usd": 100.0,
        "objective": "cost_per_outcome",
        "success_event": "order",
        "outcome_value_usd": None,
        "incentive_cost_usd": None,
        "secondary_metric": "return_rate",
        "secondary_operator": "<=",
        "secondary_limit_pct": 10.0,
    }
    raw = {
        "brief_text": "",
        "scopes": [
            {"scope_id": "s1", "eligible": 1, "max_spend_usd": 100.0},
            {"scope_id": "s2", "eligible": 1, "max_spend_usd": 100.0},
        ],
        "deliveries": [
            {"delivery_id": "d1", "scope_id": "s1", "ad_id": "ad_1", "spend_usd": 50.0, "ad_source": "campaign", "delivery_date": "2026-06-01"},
            {"delivery_id": "d2", "scope_id": "s2", "ad_id": "ad_2", "spend_usd": 50.0, "ad_source": "campaign", "delivery_date": "2026-06-01"},
        ],
        "outcomes_latest": {
            ("d1", "order"): {"report_id": "o1", "delivery_id": "d1", "event": "order", "stage": "outcome", "count": 10, "reported_on": "2026-06-05", "settles_on": None},
            ("d2", "order"): {"report_id": "o2", "delivery_id": "d2", "event": "order", "stage": "outcome", "count": 5, "reported_on": "2026-06-05", "settles_on": None},
        },
        "secondary_latest": {
            ("d1", "return_rate"): {"report_id": "r1", "delivery_id": "d1", "metric": "return_rate", "numerator": 0, "denominator": 10, "window_days": 7, "reported_on": "2026-06-05", "settles_on": None},
            ("d2", "return_rate"): {"report_id": "r2", "delivery_id": "d2", "metric": "return_rate", "numerator": 0, "denominator": 5, "window_days": 7, "reported_on": "2026-06-05", "settles_on": None},
        },
        "active_ad_limits": {
            ("s1", "ad_1"): {"limit_id": "l1", "scope_id": "s1", "ad_id": "ad_1", "max_spend_usd": 45.0, "remaining_capacity": None, "effective_on": "2026-06-01", "reported_on": "2026-06-01", "reason": "Placement cap."},
            ("s2", "ad_2"): {"limit_id": "l2", "scope_id": "s2", "ad_id": "ad_2", "max_spend_usd": 45.0, "remaining_capacity": None, "effective_on": "2026-06-01", "reported_on": "2026-06-01", "reason": "Placement cap."},
        },
        "ab_tests": [],
    }
    metrics = compute_decision_metrics(req, raw)
    shared_caps = [
        {"ad_ids": ["ad_1", "ad_2"], "max_spend_usd": 85.0, "effective_on": "2026-06-01"},
        {"ad_ids": ["ad_1", "ad_2"], "max_spend_usd": 65.0, "effective_on": "2026-06-09"},
        {"ad_ids": ["ad_1", "ad_2"], "max_spend_usd": 20.0, "effective_on": "2026-06-15"},
    ]
    plan = solve_allocation(req, metrics, raw, shared_caps=shared_caps)
    by_ad = {a["ad_variant_id"]: a["allocation_usd"] for a in plan["allocations"]}
    assert by_ad == {"ad_1": 45, "ad_2": 20}
    assert plan["unallocated_budget_usd"] == 35

    # Active ad_limits reason with shared cap also enforced when shared_caps param is omitted
    raw_reason = {
        **raw,
        "active_ad_limits": {
            ("s1", "ad_1"): {
                "limit_id": "l1", "scope_id": "s1", "ad_id": "ad_1", "max_spend_usd": 45.0,
                "remaining_capacity": None, "effective_on": "2026-06-09", "reported_on": "2026-06-09",
                "reason": "The shared cap covers ad_1 and ad_2 together. The shared cap effective on 2026-06-09 is $60.",
            },
            ("s2", "ad_2"): {
                "limit_id": "l2", "scope_id": "s2", "ad_id": "ad_2", "max_spend_usd": 45.0,
                "remaining_capacity": None, "effective_on": "2026-06-09", "reported_on": "2026-06-09",
                "reason": "Current cap.",
            },
        },
    }
    plan2 = solve_allocation(req, metrics, raw_reason)
    by_ad2 = {a["ad_variant_id"]: a["allocation_usd"] for a in plan2["allocations"]}
    assert by_ad2 == {"ad_1": 45, "ad_2": 15}
    assert plan2["unallocated_budget_usd"] == 40


def test_case_642_bounded_pending_worst_case_authorizes_spanish_variant():
    store, scored = _store_and_scored()
    req = scored["case_642"]
    raw = store.get_case_raw_evidence(req)
    metrics = compute_decision_metrics(req, raw)
    by_ad = {m["ad_variant_id"]: m for m in metrics}

    es = by_ad["ad_191"]
    assert es["secondary"]["status"] == "pending"
    assert es["secondary"]["meets_limit"] is None
    assert es["bounded_pending_authorized"] is True
    assert es["bounded_pending_details"]["cohort_size"] == 100
    assert es["bounded_pending_details"]["adjudicated"] == 98
    assert es["bounded_pending_details"]["unresolved"] == 2
    assert es["bounded_pending_details"]["adjudicated_events"] == 0
    assert es["bounded_pending_details"]["best_case_pct"] == 0.0
    assert es["bounded_pending_details"]["worst_case_pct"] == 2.0
    assert es["bounded_pending_details"]["max_additional_tolerated"] == 2

    plan = solve_allocation(req, metrics, raw)
    assert plan["allocations"] == [
        {"ad_variant_id": "ad_191", "scope": {"scope_id": "scope_1462"}, "allocation_usd": 140}
    ]
    assert plan["unallocated_budget_usd"] == 0


def test_case_643_bounded_pending_worst_case_blocks_spanish_variant_and_funds_english():
    store, scored = _store_and_scored()
    req = scored["case_643"]
    raw = store.get_case_raw_evidence(req)
    metrics = compute_decision_metrics(req, raw)
    by_ad = {m["ad_variant_id"]: m for m in metrics}

    es = by_ad["ad_191"]
    assert es["secondary"]["status"] == "pending"
    assert es["secondary"]["meets_limit"] is None
    assert es["bounded_pending_authorized"] is False
    assert es["bounded_pending_details"]["best_case_pct"] == 1.0
    assert es["bounded_pending_details"]["worst_case_pct"] == 3.0
    assert es["bounded_pending_details"]["max_additional_tolerated"] == 1

    plan = solve_allocation(req, metrics, raw)
    assert plan["allocations"] == [
        {"ad_variant_id": "ad_107", "scope": {"scope_id": "scope_1464"}, "allocation_usd": 140}
    ]
    assert plan["unallocated_budget_usd"] == 0
