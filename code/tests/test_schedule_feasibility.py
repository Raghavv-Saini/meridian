"""Unit tests for deterministic test schedule & fits_deadline calculation."""

from __future__ import annotations

import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from calculator import extract_explicit_test_deadline, parse_test_schedule_feasibility


def test_extract_explicit_test_deadline_variants() -> None:
    assert extract_explicit_test_deadline("decide whether both arms can report by January 31.", "2026-01-27") == "2026-01-31"
    assert extract_explicit_test_deadline("The review is on December 13.", "2026-12-09") == "2026-12-13"
    assert extract_explicit_test_deadline("run a test by the February 25 readout", "2026-02-22") == "2026-02-25"
    assert extract_explicit_test_deadline("whether the budget and any stated review date support it", "2026-09-23") is None


def test_parse_single_slot_deadline_pass_and_fail() -> None:
    req = {
        "as_of": "2026-12-09",
        "question": "The review is on December 13. Can both arms settle by December 13?",
    }
    raw_pass = {
        "visible_limit_notes": [
            {
                "limit_id": "ad-limit_pass",
                "reported_on": "2026-12-08",
                "effective_on": "2026-12-08",
                "reason": (
                    "Talent clearance begins 2026-12-10. Media is $23 per arm with no setup charge. "
                    "The slot takes 19 unique eligible people per arm, with 24 available per arm "
                    "and room to assign 21 per arm each day. Allow two days after delivery for review."
                ),
            }
        ]
    }
    res_pass = parse_test_schedule_feasibility(req, raw_pass, available_for_test_usd=46.0)
    assert res_pass is not None
    assert res_pass["recommended_slot"]["completion_date"] == "2026-12-13"
    assert res_pass["recommended_slot"]["fits_deadline"] is True

    raw_fail = {
        "visible_limit_notes": [
            {
                "limit_id": "ad-limit_fail",
                "reported_on": "2026-12-08",
                "effective_on": "2026-12-08",
                "reason": (
                    "Talent clearance begins 2026-12-11. Media is $23 per arm with no setup charge. "
                    "The slot takes 19 unique eligible people per arm, with 24 available per arm "
                    "and room to assign 21 per arm each day. Allow two days after delivery for review."
                ),
            }
        ]
    }
    res_fail = parse_test_schedule_feasibility(req, raw_fail, available_for_test_usd=46.0)
    assert res_fail is not None
    assert res_fail["recommended_slot"]["completion_date"] == "2026-12-14"
    assert res_fail["recommended_slot"]["fits_deadline"] is False


def test_parse_multi_slot_deadline_and_capacity() -> None:
    req = {
        "as_of": "2026-02-22",
        "question": "Choose the largest feasible slot with a settled result by February 25.",
    }
    raw = {
        "visible_limit_notes": [
            {
                "limit_id": "ad-limit_multi",
                "reported_on": "2026-02-21",
                "effective_on": "2026-02-21",
                "reason": (
                    "Start February 22 and allow two more days after delivery for reports. "
                    "Standard costs $28 total, needs 24 assigned users per arm, has 30 available per arm in total, "
                    "and delivers 12 per arm per day. Accelerated costs $22 total, needs 16 per arm, "
                    "can deliver 16 per arm per day, and has 17 approved unique users per arm in total."
                ),
            }
        ]
    }
    res = parse_test_schedule_feasibility(req, raw, available_for_test_usd=30.0)
    assert res is not None
    assert len(res["slots"]) == 2
    assert res["recommended_slot"]["slot_name"] == "Accelerated"
    assert res["recommended_slot"]["fits_deadline"] is True
    assert res["recommended_slot"]["fits_capacity"] is True
