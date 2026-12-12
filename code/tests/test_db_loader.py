"""TDD tests for strict as_of SQLite EvidenceStore and campaign brief loader."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import REPO_ROOT
from db_loader import EvidenceStore

DATASET_DIR = REPO_ROOT / "dataset"


@pytest.fixture(scope="module")
def store() -> EvidenceStore:
    s = EvidenceStore(DATASET_DIR)
    yield s
    s.close()


def _request_by_id(store: EvidenceStore, csv_name: str, case_id: str) -> dict:
    requests = store.load_requests(DATASET_DIR / csv_name)
    for req in requests:
        if req["case_id"] == case_id:
            return req
    raise KeyError(f"{case_id} not found in {csv_name}")


def test_load_requests_parses_scored_and_sample_csvs(store: EvidenceStore):
    scored = store.load_requests(DATASET_DIR / "marketing_requests.csv")
    samples = store.load_requests(DATASET_DIR / "sample_marketing_requests.csv")

    assert len(scored) == 500
    assert len(samples) == 37

    case_01 = next(r for r in samples if r["case_id"] == "case_01")
    assert case_01["campaign_id"] == "campaign_03"
    assert case_01["as_of"] == "2026-06-05"
    assert case_01["budget_usd"] == 180.0
    assert isinstance(case_01["budget_usd"], float)
    assert case_01["secondary_limit_pct"] == 10.0
    assert isinstance(case_01["secondary_limit_pct"], float)
    assert case_01["outcome_value_usd"] is None
    assert case_01["incentive_cost_usd"] is None

    # Verify non-empty outcome_value_usd / incentive_cost_usd rows parse as floats
    with_val = [r for r in scored if r["outcome_value_usd"] is not None]
    with_inc = [r for r in scored if r["incentive_cost_usd"] is not None]
    assert len(with_val) == 36
    assert len(with_inc) == 10
    assert all(isinstance(r["outcome_value_usd"], float) for r in with_val)
    assert all(isinstance(r["incentive_cost_usd"], float) for r in with_inc)


def test_delivery_1000_snapshot_dedup_respects_as_of(store: EvidenceStore):
    """Review Focus #2: select latest reported_on <= as_of per (delivery_id, event); never SUM."""
    base_req = _request_by_id(store, "marketing_requests.csv", "case_247")
    event = "verified_first_sandbox_campaign_published"

    # At 2026-08-25: only the Aug 20 snapshot (count=140) is visible; Aug 28 (count=70) is hidden
    ev_early = store.get_case_raw_evidence({**base_req, "as_of": "2026-08-25"})
    snap_early = ev_early["outcomes_latest"][("delivery_1000", event)]
    assert snap_early["report_id"] == "outcome-report_2056"
    assert snap_early["count"] == 140
    assert snap_early["reported_on"] == "2026-08-20"

    # At 2026-08-28: revised snapshot (count=70) supersedes Aug 20 (NOT 140+70=210)
    ev_late = store.get_case_raw_evidence({**base_req, "as_of": "2026-08-28"})
    snap_late = ev_late["outcomes_latest"][("delivery_1000", event)]
    assert snap_late["report_id"] == "outcome-report_2059"
    assert snap_late["count"] == 70
    assert snap_late["reported_on"] == "2026-08-28"


def test_delivery_1010_pending_null_vs_confirmed_zero(store: EvidenceStore):
    """Review Focus #2: preserve count=None (pending) vs count=0 (confirmed zero) across snapshots."""
    base_req = _request_by_id(store, "marketing_requests.csv", "case_260")
    event = "unique_confirmed_ai_factory_guide_download"

    # At 2026-08-20: outcome is still pending (count is None, settles_on='2026-08-23')
    ev_pending = store.get_case_raw_evidence({**base_req, "as_of": "2026-08-20"})
    row_pending = ev_pending["outcomes_latest"][("delivery_1010", event)]
    assert row_pending["report_id"] == "outcome-report_2082"
    assert row_pending["count"] is None
    assert row_pending["settles_on"] == "2026-08-23"
    assert row_pending["reported_on"] == "2026-08-16"

    # At 2026-08-24: reconciled to confirmed zero (count == 0, not None)
    ev_settled = store.get_case_raw_evidence({**base_req, "as_of": "2026-08-24"})
    row_settled = ev_settled["outcomes_latest"][("delivery_1010", event)]
    assert row_settled["report_id"] == "outcome-report_2083"
    assert row_settled["count"] == 0
    assert row_settled["count"] is not None
    assert row_settled["settles_on"] is None
    assert row_settled["reported_on"] == "2026-08-24"


def test_scope_1017_ad_50_dual_date_effective_on_vs_reported_on(store: EvidenceStore):
    """Review Focus #1: filter ad_limits by BOTH reported_on <= as_of AND effective_on <= as_of."""
    base_req = _request_by_id(store, "marketing_requests.csv", "case_557")
    key = ("scope_1017", "ad_50")

    # At 2026-12-18: ad-limit_430 was reported on 2026-12-17 but is not effective until 2026-12-21!
    # Active limit MUST be ad-limit_429 (max_spend_usd=0.0, remaining_capacity=0, effective_on=2026-12-16).
    ev_cutoff = store.get_case_raw_evidence({**base_req, "as_of": "2026-12-18"})
    active = ev_cutoff["active_ad_limits"][key]
    assert active["limit_id"] == "ad-limit_429"
    assert active["max_spend_usd"] == 0.0
    assert active["remaining_capacity"] == 0
    assert active["effective_on"] == "2026-12-16"

    # Future-effective ad-limit_430 must NOT leak into visible_limit_notes either
    note_ids = {n["limit_id"] for n in ev_cutoff["visible_limit_notes"]}
    assert "ad-limit_430" not in note_ids
    assert "ad-limit_429" in note_ids

    # At 2026-12-21: restock ad-limit_430 becomes effective
    ev_restock = store.get_case_raw_evidence({**base_req, "as_of": "2026-12-21"})
    active_restock = ev_restock["active_ad_limits"][key]
    assert active_restock["limit_id"] == "ad-limit_430"
    assert active_restock["max_spend_usd"] == 125.0
    assert active_restock["remaining_capacity"] is None

    # At 2026-12-12: only provisional ad-limit_428 (effective 2026-12-11) is active
    ev_early = store.get_case_raw_evidence({**base_req, "as_of": "2026-12-12"})
    assert ev_early["active_ad_limits"][key]["limit_id"] == "ad-limit_428"

    # At 2026-12-10: no limit is effective or reported yet
    ev_before = store.get_case_raw_evidence({**base_req, "as_of": "2026-12-10"})
    assert key not in ev_before["active_ad_limits"]


def test_case_01_as_of_cutoff_scopes_deliveries_ab_tests_and_pending_secondary(store: EvidenceStore):
    """Verify full case_01 evidence assembly at as_of=2026-06-05 and boundary cutoffs."""
    req = _request_by_id(store, "sample_marketing_requests.csv", "case_01")
    ev = store.get_case_raw_evidence(req)

    # Scopes: Boston (scope_110) and Seattle (scope_29)
    scope_by_id = {s["scope_id"]: s for s in ev["scopes"]}
    assert set(scope_by_id.keys()) == {"scope_29", "scope_110"}
    assert scope_by_id["scope_110"]["region"] == "Boston"
    assert scope_by_id["scope_110"]["eligible"] == 1
    assert scope_by_id["scope_110"]["max_spend_usd"] == 70.0
    assert scope_by_id["scope_29"]["region"] == "Seattle"
    assert scope_by_id["scope_29"]["eligible"] == 1
    assert scope_by_id["scope_29"]["max_spend_usd"] == 110.0

    # Deliveries joined with ads metadata
    del_by_id = {d["delivery_id"]: d for d in ev["deliveries"]}
    assert set(del_by_id.keys()) == {"delivery_01", "delivery_02", "delivery_03", "delivery_04"}
    assert del_by_id["delivery_01"]["brand"] == "Starbucks"
    assert del_by_id["delivery_01"]["ad_source"] == "campaign"
    assert del_by_id["delivery_01"]["media_path"].endswith(".mp4")
    assert del_by_id["delivery_01"]["ad_copy"]

    # Active ad limit for Boston text ad_12
    assert ("scope_110", "ad_12") in ev["active_ad_limits"]
    assert ev["active_ad_limits"][("scope_110", "ad_12")]["limit_id"] == "ad-limit_01"
    assert ev["active_ad_limits"][("scope_110", "ad_12")]["max_spend_usd"] == 55.0

    # ab-test_01 grouped by comparison_id & arm_id
    assert len(ev["ab_tests"]) == 1
    comp = ev["ab_tests"][0]
    assert comp["comparison_id"] == "ab-test_01"
    arms_by_id = {a["arm_id"]: a for a in comp["arms"]}
    assert set(arms_by_id.keys()) == {"arm_01", "arm_02"}
    assert arms_by_id["arm_01"]["delivery_ids"] == ["delivery_01"]
    assert arms_by_id["arm_02"]["delivery_ids"] == ["delivery_02"]

    # delivery_04 secondary metric is PENDING at as_of=2026-06-05 (must NOT leak secondary-report_05 from 2026-06-08)
    sec_04 = ev["secondary_latest"][("delivery_04", "seven_day_uninstall_rate")]
    assert sec_04["report_id"] == "secondary-report_04"
    assert sec_04["numerator"] is None
    assert sec_04["denominator"] == 28
    assert sec_04["settles_on"] == "2026-06-08"

    # At as_of=2026-06-08: delivery_04 settles to confirmed zero (secondary-report_05)
    ev_settled = store.get_case_raw_evidence({**req, "as_of": "2026-06-08"})
    sec_04_settled = ev_settled["secondary_latest"][("delivery_04", "seven_day_uninstall_rate")]
    assert sec_04_settled["report_id"] == "secondary-report_05"
    assert sec_04_settled["numerator"] == 0
    assert sec_04_settled["settles_on"] is None

    # At as_of=2026-05-26: only Boston deliveries (delivery_01, delivery_02) exist; ab-test_01 (2026-06-03) hidden
    ev_day1 = store.get_case_raw_evidence({**req, "as_of": "2026-05-26"})
    assert {d["delivery_id"] for d in ev_day1["deliveries"]} == {"delivery_01", "delivery_02"}
    assert ev_day1["ab_tests"] == []
    assert ev_day1["outcomes_latest"] == {}
    assert ev_day1["secondary_latest"] == {}


def test_campaign_brief_loading_by_campaign_id(store: EvidenceStore):
    """Every campaign_id maps cleanly to its markdown brief under campaign_briefs/."""
    req_01 = _request_by_id(store, "sample_marketing_requests.csv", "case_01")
    ev = store.get_case_raw_evidence(req_01)
    assert ev["brief_path"] == "campaign_briefs/starbucks.md"
    assert "Starbucks" in ev["brief_text"]
    assert "campaign_03" in ev["brief_text"]

    # Verify all 30 campaigns resolve to distinct briefs containing their campaign_id
    seen_paths: set[str] = set()
    for i in range(1, 31):
        cid = f"campaign_{i:02d}"
        text, rel_path = store.get_campaign_brief(cid)
        assert cid in text
        assert rel_path.startswith("campaign_briefs/") and rel_path.endswith(".md")
        seen_paths.add(rel_path)
    assert len(seen_paths) == 30


def test_peer_ads_loading_and_as_of_filtering(store: EvidenceStore):
    """Peer ads (ad_source == 'peer') load with their deliveries & reports strictly filtered by as_of."""
    # campaign_03 (Starbucks) has peer Dunkin' (ad_17) with deliveries/reports visible by 2026-06-05
    req_01 = _request_by_id(store, "sample_marketing_requests.csv", "case_01")
    ev_01 = store.get_case_raw_evidence(req_01)
    assert len(ev_01["peer_ads"]) == 1
    peer_dunkin = ev_01["peer_ads"][0]
    assert peer_dunkin["ad_id"] == "ad_17"
    assert peer_dunkin["ad_source"] == "peer"
    assert len(peer_dunkin["deliveries"]) >= 2
    d724 = next(d for d in peer_dunkin["deliveries"] if d["delivery_id"] == "delivery_724")
    assert d724["scope"]["region"] == "Boston"
    assert d724["outcomes_latest"]["first_fulfilled_attributed_app_order"]["count"] == 156
    assert d724["secondary_latest"]["seven_day_uninstall_rate"]["numerator"] == 13

    # campaign_02 (Target) has peer Best Buy (ad_10): outcomes reported 2026-12-11, secondary reported 2026-12-12
    req_03 = _request_by_id(store, "sample_marketing_requests.csv", "case_03")
    assert req_03["as_of"] == "2026-12-11"
    ev_03 = store.get_case_raw_evidence(req_03)
    assert len(ev_03["peer_ads"]) == 1
    peer_bb = ev_03["peer_ads"][0]
    assert peer_bb["ad_id"] == "ad_10"
    d722 = next(d for d in peer_bb["deliveries"] if d["delivery_id"] == "delivery_722")
    assert "fulfilled_garmin_unit" in d722["outcomes_latest"]
    # 2026-12-12 secondary report MUST be excluded at as_of=2026-12-11
    assert d722["secondary_latest"] == {}

    # At as_of=2026-12-12: secondary report becomes visible
    ev_03_next = store.get_case_raw_evidence({**req_03, "as_of": "2026-12-12"})
    d722_next = next(
        d for d in ev_03_next["peer_ads"][0]["deliveries"] if d["delivery_id"] == "delivery_722"
    )
    assert d722_next["secondary_latest"]["late_fulfillment_rate"]["numerator"] == 48


def test_video_segment_metrics_loading_and_as_of_cutoff(store: EvidenceStore):
    """video_segment_metrics loads keyed by delivery_id ordered by segment_start_ms and respects as_of."""
    req_01 = _request_by_id(store, "sample_marketing_requests.csv", "case_01")
    ev = store.get_case_raw_evidence(req_01)

    assert "delivery_03" in ev["video_segments"]
    segs = ev["video_segments"]["delivery_03"]
    assert len(segs) == 4
    starts = [s["segment_start_ms"] for s in segs]
    assert starts == sorted(starts)
    assert starts == [0, 3000, 4000, 7800]

    seg_02 = next(s for s in segs if s["segment_report_id"] == "video-segment_02")
    assert seg_02["segment_start_ms"] == 3000
    assert seg_02["segment_end_ms"] == 4000
    assert seg_02["cta_clicks"] == 36

    # Before reported_on (2026-05-28): no video segments may leak
    ev_before = store.get_case_raw_evidence({**req_01, "as_of": "2026-05-27"})
    assert ev_before["video_segments"] == {}


def test_multi_delivery_ab_test_arm_grouping(store: EvidenceStore):
    """Multi-delivery A/B arms (e.g., ab-test_107 arm_02) preserve all deliveries in the arm."""
    req = _request_by_id(store, "marketing_requests.csv", "case_107")
    ev = store.get_case_raw_evidence(req)

    comp = next(c for c in ev["ab_tests"] if c["comparison_id"] == "ab-test_107")
    arms_by_id = {a["arm_id"]: a for a in comp["arms"]}
    assert arms_by_id["arm_01"]["delivery_ids"] == ["delivery_573"]
    assert arms_by_id["arm_02"]["delivery_ids"] == ["delivery_574", "delivery_575"]
    assert len(arms_by_id["arm_02"]["rows"]) == 2


def test_collect_visible_source_ids_excludes_future_records(store: EvidenceStore):
    """collect_visible_source_ids includes only cutoff-visible records."""
    req_01 = _request_by_id(store, "sample_marketing_requests.csv", "case_01")
    ev_01 = store.get_case_raw_evidence(req_01)
    vis_01 = store.collect_visible_source_ids(req_01, ev_01)
    assert "case_01" in vis_01
    assert "ab-test_01" in vis_01
    assert "secondary-report_04" in vis_01
    assert "secondary-report_05" not in vis_01
    assert "video-segment_02" in vis_01

    req_557 = _request_by_id(store, "marketing_requests.csv", "case_557")
    req_557_18 = {**req_557, "as_of": "2026-12-18"}
    ev_557 = store.get_case_raw_evidence(req_557_18)
    vis_557 = store.collect_visible_source_ids(req_557_18, ev_557)
    assert "ad-limit_429" in vis_557
    assert "ad-limit_430" not in vis_557


def test_all_537_requests_strict_as_of_invariant(store: EvidenceStore):
    """Review Focus #1: across all 500 scored + 37 sample cases, zero future records may ever leak."""
    all_reqs = store.load_requests(DATASET_DIR / "marketing_requests.csv") + store.load_requests(
        DATASET_DIR / "sample_marketing_requests.csv"
    )
    assert len(all_reqs) == 537

    for req in all_reqs:
        as_of = req["as_of"]
        ev = store.get_case_raw_evidence(req)
        assert ev["brief_text"]
        assert ev["brief_path"]

        for d in ev["deliveries"]:
            assert d["delivery_date"] <= as_of
        for row in ev["outcomes_latest"].values():
            assert row["reported_on"] <= as_of
        for row in ev["secondary_latest"].values():
            assert row["reported_on"] <= as_of
        for row in ev["active_ad_limits"].values():
            assert row["reported_on"] <= as_of
            assert row["effective_on"] <= as_of
        for note in ev["visible_limit_notes"]:
            assert note["reported_on"] <= as_of
            assert note["effective_on"] <= as_of
        for comp in ev["ab_tests"]:
            assert comp["reported_on"] <= as_of
            for arm in comp["arms"]:
                assert arm["reported_on"] <= as_of
                for r in arm["rows"]:
                    assert r["reported_on"] <= as_of
        for segs in ev["video_segments"].values():
            for seg in segs:
                assert seg["reported_on"] <= as_of
        for peer in ev["peer_ads"]:
            for pdel in peer["deliveries"]:
                assert pdel["delivery_date"] <= as_of
                for row in pdel["outcomes_latest"].values():
                    assert row["reported_on"] <= as_of
                for row in pdel["secondary_latest"].values():
                    assert row["reported_on"] <= as_of
                for seg in pdel["video_segments"]:
                    assert seg["reported_on"] <= as_of
