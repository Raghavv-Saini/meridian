"""Tests for deterministic test-feasibility, safe math scratchpad, and secondary tolerance calculators."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from calculator import (
    calc_test_feasibility,
    compute_secondary_tolerance,
    math_scratchpad,
)


class TestCalcTestFeasibility:
    def test_case_636_budget_fits_with_room(self):
        result = calc_test_feasibility(
            arm_media_usd=25.0,
            num_arms=2,
            setup_fee_usd=0.0,
            available_for_test_usd=60.0,
        )
        assert result["media_cost_usd"] == 50.0
        assert result["setup_fee_usd"] == 0.0
        assert result["estimated_cost_usd"] == 50.0
        assert result["available_for_test_usd"] == 60.0
        assert result["fits_budget"] is True
        assert result["budget_room_usd"] == 10.0
        assert result["budget_shortfall_usd"] == 0.0
        assert result["affordable_media_per_arm_usd"] == 30.0
        assert result["fits_capacity"] is None
        assert result["fits_deadline"] is None
        assert result["feasible"] is True

    def test_case_637_budget_shortfall_and_affordable_per_arm(self):
        result = calc_test_feasibility(
            arm_media_usd=25.0,
            num_arms=2,
            setup_fee_usd=0.0,
            available_for_test_usd=30.0,
        )
        assert result["estimated_cost_usd"] == 50.0
        assert result["fits_budget"] is False
        assert result["budget_room_usd"] == 0.0
        assert result["budget_shortfall_usd"] == 20.0
        assert result["affordable_media_per_arm_usd"] == 15.0
        assert result["feasible"] is False

    def test_setup_fee_included_in_cost_and_affordable_media(self):
        result = calc_test_feasibility(
            arm_media_usd=25.0,
            num_arms=2,
            setup_fee_usd=15.0,
            available_for_test_usd=60.0,
        )
        assert result["media_cost_usd"] == 50.0
        assert result["setup_fee_usd"] == 15.0
        assert result["estimated_cost_usd"] == 65.0
        assert result["fits_budget"] is False
        assert result["budget_shortfall_usd"] == 5.0
        assert result["affordable_media_per_arm_usd"] == 22.5
        assert result["feasible"] is False

    def test_day_0_calendar_rule_and_deadline_fits(self):
        # Start Jan 28 (day 0), 15 needed/arm, 18/day -> ceil(15/18)=1 delivery day + 2 review days = Jan 31
        result = calc_test_feasibility(
            arm_media_usd=20.0,
            num_arms=2,
            available_for_test_usd=50.0,
            required_per_arm=15,
            available_per_arm=20,
            daily_per_arm=18,
            start_date="2026-01-28",
            review_days=2,
            target_deadline="2026-01-31",
        )
        assert result["delivery_days"] == 1
        assert result["total_days"] == 3
        assert result["delivery_end_date"] == "2026-01-29"
        assert result["completion_date"] == "2026-01-31"
        assert result["fits_deadline"] is True
        assert result["days_margin"] == 0
        assert result["days_late"] == 0
        assert result["fits_capacity"] is True
        assert result["capacity_room_per_arm"] == 5
        assert result["capacity_shortfall_per_arm"] == 0
        assert result["feasible"] is True

    def test_calendar_ceil_delivery_days_and_deadline_missed(self):
        # 19 needed/arm at 18/day -> ceil(19/18) = 2 delivery days + 2 review days = 4 days -> Feb 1
        result = calc_test_feasibility(
            arm_media_usd=20.0,
            num_arms=2,
            available_for_test_usd=50.0,
            required_per_arm=19,
            available_per_arm=25,
            daily_per_arm=18,
            start_date="2026-01-28",
            review_days=2,
            target_deadline="2026-01-31",
        )
        assert result["delivery_days"] == 2
        assert result["total_days"] == 4
        assert result["delivery_end_date"] == "2026-01-30"
        assert result["completion_date"] == "2026-02-01"
        assert result["fits_deadline"] is False
        assert result["days_margin"] == -1
        assert result["days_late"] == 1
        assert result["feasible"] is False

    def test_capacity_shortfall_marks_infeasible(self):
        result = calc_test_feasibility(
            arm_media_usd=10.0,
            num_arms=2,
            available_for_test_usd=100.0,
            required_per_arm=30,
            available_per_arm=22,
        )
        assert result["fits_budget"] is True
        assert result["fits_capacity"] is False
        assert result["capacity_shortfall_per_arm"] == 8
        assert result["capacity_room_per_arm"] == 0
        assert result["feasible"] is False

    def test_invalid_inputs_raise_value_error(self):
        with pytest.raises(ValueError):
            calc_test_feasibility(arm_media_usd=25.0, num_arms=0)
        with pytest.raises(ValueError):
            calc_test_feasibility(arm_media_usd=-5.0, num_arms=2)
        with pytest.raises(ValueError):
            calc_test_feasibility(arm_media_usd=10.0, daily_per_arm=0, required_per_arm=10)


class TestMathScratchpad:
    def test_basic_arithmetic_and_whitelisted_functions(self):
        assert math_scratchpad("25 * 2 + 10")["value"] == 60
        assert math_scratchpad("ceil(15 / 18) + 2")["value"] == 3
        assert math_scratchpad("floor(23 * 0.06)")["value"] == 1
        assert math_scratchpad("round(4 / 23 * 100, 2)")["value"] == 17.39
        assert math_scratchpad("abs(-12.5) + min(3, 7) + max(2, 9)")["value"] == 24.5
        assert math_scratchpad("2 ** 5 // 3 % 4")["value"] == 2
        assert math_scratchpad("-(-5) + +3")["value"] == 8

    @pytest.mark.parametrize(
        "unsafe_expr",
        [
            "__import__('os').system('echo pwned')",
            "open('/etc/passwd').read()",
            "eval('1 + 1')",
            "(lambda x: x + 1)(2)",
            "[x for x in range(10)]",
            "().__class__.__bases__",
            "x + 1",
            "abs.__name__",
            "2 ** 1000000",
        ],
    )
    def test_rejects_unsafe_expressions(self, unsafe_expr):
        with pytest.raises(ValueError):
            math_scratchpad(unsafe_expr)

    def test_division_by_zero_raises(self):
        with pytest.raises(ZeroDivisionError):
            math_scratchpad("10 / 0")


class TestComputeSecondaryTolerance:
    def test_case_03_le_limit_exceeded(self):
        # ad_08 in Chicago: 4 late orders out of 23, limit <= 6% -> max tolerable = floor(23 * 0.06) = 1
        result = compute_secondary_tolerance(
            numerator=4,
            denominator=23,
            operator="<=",
            limit_pct=6.0,
        )
        assert result["current_pct"] == 17.39
        assert result["meets_limit"] is False
        assert result["max_tolerable_numerator"] == 1
        assert result["min_required_numerator"] is None
        assert result["margin"] == -3
        assert result["excess"] == 3
        assert result["shortfall"] == 0

    def test_le_limit_exact_boundary_precision(self):
        # 50 * 6% = 3.0 exactly; 3/50 passes <= 6%, 4/50 fails
        result = compute_secondary_tolerance(
            numerator=3,
            denominator=50,
            operator="<=",
            limit_pct=6.0,
        )
        assert result["meets_limit"] is True
        assert result["max_tolerable_numerator"] == 3
        assert result["margin"] == 0
        assert result["excess"] == 0

        # Float trap check: 29 / 100 with 29% -> 100 * 0.29 == 29.0 exactly
        trap = compute_secondary_tolerance(
            numerator=29,
            denominator=100,
            operator="<=",
            limit_pct=29.0,
        )
        assert trap["max_tolerable_numerator"] == 29
        assert trap["meets_limit"] is True

    def test_ge_limit_shortfall_and_passing(self):
        # >= 80% on denominator 23 -> ceil(23 * 0.80) = ceil(18.4) = 19
        failing = compute_secondary_tolerance(
            numerator=17,
            denominator=23,
            operator=">=",
            limit_pct=80.0,
        )
        assert failing["meets_limit"] is False
        assert failing["min_required_numerator"] == 19
        assert failing["max_tolerable_numerator"] is None
        assert failing["shortfall"] == 2
        assert failing["margin"] == -2
        assert failing["excess"] == 0

        passing = compute_secondary_tolerance(
            numerator=20,
            denominator=23,
            operator=">=",
            limit_pct=80.0,
        )
        assert passing["meets_limit"] is True
        assert passing["min_required_numerator"] == 19
        assert passing["shortfall"] == 0
        assert passing["margin"] == 1

    def test_invalid_inputs_raise_value_error(self):
        with pytest.raises(ValueError):
            compute_secondary_tolerance(1, 0, "<=", 6.0)
        with pytest.raises(ValueError):
            compute_secondary_tolerance(-1, 10, "<=", 6.0)
        with pytest.raises(ValueError):
            compute_secondary_tolerance(1, 10, "==", 6.0)
