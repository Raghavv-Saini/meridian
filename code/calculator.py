"""Deterministic calculators for test feasibility, safe arithmetic, and secondary metric tolerances."""

from __future__ import annotations

import ast
import math
import operator as op_lib
from datetime import date, timedelta
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from typing import Any

_BINARY_OPS: dict[type[ast.operator], Any] = {
    ast.Add: op_lib.add,
    ast.Sub: op_lib.sub,
    ast.Mult: op_lib.mul,
    ast.Div: op_lib.truediv,
    ast.FloorDiv: op_lib.floordiv,
    ast.Mod: op_lib.mod,
    ast.Pow: op_lib.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: op_lib.pos,
    ast.USub: op_lib.neg,
}

_ALLOWED_FUNCS: dict[str, Any] = {
    "abs": abs,
    "round": round,
    "ceil": math.ceil,
    "floor": math.floor,
    "min": min,
    "max": max,
}

_MAX_EXPONENT = 1000


def calc_test_feasibility(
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
    """Compute test cost, budget room/shortfall, capacity, and day-0 calendar feasibility."""
    if num_arms <= 0:
        raise ValueError("num_arms must be positive")
    if arm_media_usd < 0:
        raise ValueError("arm_media_usd must be non-negative")
    if setup_fee_usd < 0:
        raise ValueError("setup_fee_usd must be non-negative")
    if available_for_test_usd < 0:
        raise ValueError("available_for_test_usd must be non-negative")
    if required_per_arm is not None and required_per_arm < 0:
        raise ValueError("required_per_arm must be non-negative")
    if available_per_arm is not None and available_per_arm < 0:
        raise ValueError("available_per_arm must be non-negative")
    if daily_per_arm is not None and daily_per_arm <= 0:
        raise ValueError("daily_per_arm must be positive")
    if review_days is not None and review_days < 0:
        raise ValueError("review_days must be non-negative")

    media_cost_usd = round(float(arm_media_usd) * num_arms, 2)
    setup_fee_rounded = round(float(setup_fee_usd), 2)
    estimated_cost_usd = round(media_cost_usd + setup_fee_rounded, 2)
    available_rounded = round(float(available_for_test_usd), 2)

    fits_budget = available_rounded + 1e-9 >= estimated_cost_usd
    budget_room_usd = round(max(0.0, available_rounded - estimated_cost_usd), 2)
    budget_shortfall_usd = round(max(0.0, estimated_cost_usd - available_rounded), 2)
    affordable_media_per_arm_usd = round(
        max(0.0, available_rounded - setup_fee_rounded) / num_arms, 2
    )

    fits_capacity: bool | None = None
    capacity_room_per_arm: int | None = None
    capacity_shortfall_per_arm: int | None = None
    if required_per_arm is not None and available_per_arm is not None:
        fits_capacity = available_per_arm >= required_per_arm
        capacity_room_per_arm = max(0, available_per_arm - required_per_arm)
        capacity_shortfall_per_arm = max(0, required_per_arm - available_per_arm)

    delivery_days: int | None = None
    if required_per_arm is not None and daily_per_arm is not None:
        delivery_days = math.ceil(required_per_arm / daily_per_arm)

    total_days: int | None = None
    if delivery_days is not None:
        total_days = delivery_days + (review_days or 0)
    elif review_days is not None:
        total_days = review_days

    delivery_end_date: str | None = None
    completion_date: str | None = None
    if start_date is not None:
        start_dt = date.fromisoformat(start_date)
        if delivery_days is not None:
            delivery_end_date = (start_dt + timedelta(days=delivery_days)).isoformat()
        if total_days is not None:
            completion_date = (start_dt + timedelta(days=total_days)).isoformat()

    fits_deadline: bool | None = None
    days_margin: int | None = None
    days_late: int | None = None
    if target_deadline is not None and completion_date is not None:
        deadline_dt = date.fromisoformat(target_deadline)
        completion_dt = date.fromisoformat(completion_date)
        fits_deadline = completion_dt <= deadline_dt
        days_margin = (deadline_dt - completion_dt).days
        days_late = max(0, (completion_dt - deadline_dt).days)

    checks = [fits_budget]
    if fits_capacity is not None:
        checks.append(fits_capacity)
    if fits_deadline is not None:
        checks.append(fits_deadline)

    return {
        "arm_media_usd": round(float(arm_media_usd), 2),
        "num_arms": num_arms,
        "media_cost_usd": media_cost_usd,
        "setup_fee_usd": setup_fee_rounded,
        "estimated_cost_usd": estimated_cost_usd,
        "available_for_test_usd": available_rounded,
        "fits_budget": fits_budget,
        "budget_room_usd": budget_room_usd,
        "budget_shortfall_usd": budget_shortfall_usd,
        "affordable_media_per_arm_usd": affordable_media_per_arm_usd,
        "required_per_arm": required_per_arm,
        "available_per_arm": available_per_arm,
        "fits_capacity": fits_capacity,
        "capacity_room_per_arm": capacity_room_per_arm,
        "capacity_shortfall_per_arm": capacity_shortfall_per_arm,
        "daily_per_arm": daily_per_arm,
        "delivery_days": delivery_days,
        "review_days": review_days,
        "total_days": total_days,
        "start_date": start_date,
        "delivery_end_date": delivery_end_date,
        "completion_date": completion_date,
        "target_deadline": target_deadline,
        "fits_deadline": fits_deadline,
        "days_margin": days_margin,
        "days_late": days_late,
        "feasible": all(checks),
    }


def _eval_ast_node(node: ast.AST) -> int | float:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f"Unsupported constant type: {type(node.value).__name__}")
        return node.value

    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
        return op_fn(_eval_ast_node(node.operand))

    if isinstance(node, ast.BinOp):
        op_fn = _BINARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise ValueError(f"Exponent {right} exceeds maximum allowed ({_MAX_EXPONENT})")
        return op_fn(left, right)

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_FUNCS:
            raise ValueError("Only whitelisted math functions are allowed")
        if node.keywords:
            raise ValueError("Keyword arguments are not allowed in math_scratchpad")
        args = [_eval_ast_node(arg) for arg in node.args]
        return _ALLOWED_FUNCS[node.func.id](*args)

    raise ValueError(f"Unsupported AST node: {type(node).__name__}")


def math_scratchpad(expression: str) -> dict[str, Any]:
    """Safely evaluate an arithmetic expression using an AST whitelist."""
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("Expression must be a non-empty string")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid arithmetic expression: {exc}") from exc

    value = _eval_ast_node(tree)
    return {
        "expression": expression,
        "value": value,
        "rounded_2": round(value, 2),
    }


def compute_secondary_tolerance(
    numerator: int,
    denominator: int,
    operator: str,
    limit_pct: float,
) -> dict[str, Any]:
    """Compute exact max tolerable numerator (for <=) or min required numerator (for >=)."""
    op = operator
    if denominator <= 0:
        raise ValueError("denominator must be positive")
    if numerator < 0:
        raise ValueError("numerator must be non-negative")
    if op not in ("<=", ">="):
        raise ValueError(f"Unsupported operator {op!r}; expected '<=' or '>='")

    dec_num = Decimal(numerator)
    dec_den = Decimal(denominator)
    dec_limit = Decimal(str(limit_pct))
    exact_threshold = (dec_den * dec_limit) / Decimal(100)
    current_pct = round((numerator / denominator) * 100.0, 2)

    if op == "<=":
        max_tolerable = int(exact_threshold.to_integral_value(rounding=ROUND_FLOOR))
        meets_limit = dec_num * Decimal(100) <= dec_den * dec_limit
        margin = max_tolerable - numerator
        excess = max(0, numerator - max_tolerable)
        max_tolerable_pct = round((max_tolerable / denominator) * 100.0, 2)
        return {
            "numerator": numerator,
            "denominator": denominator,
            "operator": op,
            "limit_pct": float(limit_pct),
            "current_pct": current_pct,
            "meets_limit": meets_limit,
            "exact_threshold_numerator": float(exact_threshold),
            "max_tolerable_numerator": max_tolerable,
            "min_required_numerator": None,
            "max_tolerable_pct": max_tolerable_pct,
            "margin": margin,
            "excess": excess,
            "shortfall": 0,
        }

    min_required = int(exact_threshold.to_integral_value(rounding=ROUND_CEILING))
    meets_limit = dec_num * Decimal(100) >= dec_den * dec_limit
    margin = numerator - min_required
    shortfall = max(0, min_required - numerator)
    min_required_pct = round((min_required / denominator) * 100.0, 2)
    return {
        "numerator": numerator,
        "denominator": denominator,
        "operator": op,
        "limit_pct": float(limit_pct),
        "current_pct": current_pct,
        "meets_limit": meets_limit,
        "exact_threshold_numerator": float(exact_threshold),
        "max_tolerable_numerator": None,
        "min_required_numerator": min_required,
        "min_required_pct": min_required_pct,
        "margin": margin,
        "excess": 0,
        "shortfall": shortfall,
    }
