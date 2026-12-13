"""Deterministic calculators for test feasibility, safe arithmetic, and secondary metric tolerances."""

from __future__ import annotations

import ast
import math
import operator as op_lib
from datetime import date, timedelta
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
import re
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


_MONTH_MAP: dict[str, int] = {
    "january": 1, "jan": 1,
    "february": 2, "feb": 2,
    "march": 3, "mar": 3,
    "april": 4, "apr": 4,
    "may": 5,
    "june": 6, "jun": 6,
    "july": 7, "jul": 7,
    "august": 8, "aug": 8,
    "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10,
    "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}

_WORD_INT_MAP: dict[str, int] = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "fourteen": 14,
}

_DATE_TOKEN_PAT = (
    r"(?P<iso>\d{4}-\d{2}-\d{2})|"
    r"(?P<month>january|jan|february|feb|march|mar|april|apr|may|june|jun|"
    r"july|jul|august|aug|september|sept|sep|october|oct|november|nov|december|dec)"
    r"\s+(?P<day>\d{1,2})(?:st|nd|rd|th)?(?:,\s*(?P<year>\d{4}))?"
)
_DATE_RE = re.compile(_DATE_TOKEN_PAT, re.I)

_START_DATE_RE = re.compile(
    r"(?:start(?:s|ing)?|begins?|slot\s+is|launches?\s+on)\s+(?:on\s+)?"
    r"(?:" + _DATE_TOKEN_PAT + r")",
    re.I,
)

_REVIEW_DAYS_RE = re.compile(
    r"(?:allow|plus|\+|requires?)\s+(?P<num>\d+|one|two|three|four|five|six|seven|eight|nine|ten|fourteen)"
    r"(?:\s+more|\s+additional|\s+calendar|\s+full)?\s+days?\s+(?:after\s+delivery|for\s+(?:review|settlement|fulfillment|claims|reports|readout))",
    re.I,
)

_SLOT_SEGMENT_RE = re.compile(
    r"(?P<name>[A-Z][a-zA-Z0-9_-]{1,24})\s+costs?\s+\$\s?(?P<total>\d+(?:\.\d+)?)\s+total\b(?P<body>[^.]+)",
    re.I,
)


def _match_to_iso_date(match: re.Match[str], as_of_iso: str) -> str | None:
    try:
        as_of_dt = date.fromisoformat(as_of_iso)
    except (TypeError, ValueError):
        return None
    iso = match.group("iso")
    if iso:
        try:
            return date.fromisoformat(iso).isoformat()
        except ValueError:
            return None
    month_tok = (match.group("month") or "").lower()
    day_tok = match.group("day")
    year_tok = match.group("year")
    if not month_tok or not day_tok or month_tok not in _MONTH_MAP:
        return None
    month = _MONTH_MAP[month_tok]
    day = int(day_tok)
    year = int(year_tok) if year_tok else as_of_dt.year
    if not year_tok and as_of_dt.month == 12 and month == 1:
        year += 1
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


def _parse_int_token(tok: str) -> int | None:
    low = tok.strip().lower()
    if low.isdigit():
        return int(low)
    return _WORD_INT_MAP.get(low)


def extract_explicit_test_deadline(question: str, as_of: str) -> str | None:
    """Return ISO date if the request question states an explicit test deadline/readout date."""
    if not question or not as_of:
        return None
    date_anon = (
        r"(?:\d{4}-\d{2}-\d{2}|"
        r"(?:january|jan|february|feb|march|mar|april|apr|may|june|jun|"
        r"july|jul|august|aug|september|sept|sep|october|oct|november|nov|december|dec)"
        r"\s+\d{1,2}(?:st|nd|rd|th)?(?:,\s*\d{4})?)"
    )
    deadline_ctx_re = re.compile(
        r"(?:by|before|on|for|meet\s+the)\s+(?:the\s+)?" + date_anon
        + r"(?:\s+(?:result\s+deadline|readout|review|deadline|cutoff))?"
        + r"|(?:result\s+deadline|review\s+is\s+on|readout\s+is\s+on|settle\s+by|report\s+by)\s+(?:the\s+)?"
        + date_anon
        + r"|" + date_anon + r"\s+(?:result\s+deadline|readout|review\s+deadline|deadline)",
        re.I,
    )
    m = deadline_ctx_re.search(question)
    if m:
        sub = _DATE_RE.search(m.group(0))
        if sub:
            return _match_to_iso_date(sub, as_of)
    return None


def _extract_slot_counts(text: str) -> tuple[int | None, int | None, int | None]:
    """Extract (required_per_arm, available_per_arm, daily_per_arm) from a slot description."""
    req_m = re.search(
        r"(?:must\s+book|takes?|needs?|requires?)\s+(\d+)\s+"
        r"(?:[a-z]+\s+){0,4}?(?:per\s+arm|recipients?|people|users?)",
        text,
        re.I,
    )
    avail_m = re.search(
        r"(\d+)\s+(?:approved\s+)?(?:unique\s+)?(?:eligible\s+)?(?:users?\s+)?available\s+per\s+arm"
        r"|has\s+(\d+)\s+(?:approved\s+)?(?:unique\s+)?(?:eligible\s+)?(?:users?\s+)?(?:available\s+)?per\s+arm",
        text,
        re.I,
    )
    daily_m = re.search(
        r"(\d+)\s+(?:assigned\s+)?per\s+arm\s+(?:per|each)\s+day"
        r"|(?:delivers?|assign)\s+(\d+)\s+per\s+arm\s+(?:per|each)\s+day",
        text,
        re.I,
    )
    req_val = int(req_m.group(1)) if req_m else None
    avail_val = int(avail_m.group(1) or avail_m.group(2)) if avail_m else None
    daily_val = int(daily_m.group(1) or daily_m.group(2)) if daily_m else None
    return req_val, avail_val, daily_val


def parse_test_schedule_feasibility(
    request: dict[str, Any],
    raw_evidence: dict[str, Any],
    available_for_test_usd: float = 0.0,
) -> dict[str, Any] | None:
    """Deterministically evaluate test deadline & slot feasibility when a request states a test deadline.

    Returns None if the request question does not state an explicit test deadline.
    """
    as_of = str(request.get("as_of") or "")
    question = str(request.get("question") or "")
    target_deadline = extract_explicit_test_deadline(question, as_of)
    if target_deadline is None:
        return None

    # Collect visible limit note reasons (newest reported_on first)
    notes = list(raw_evidence.get("visible_limit_notes") or [])
    if not notes:
        notes = list(raw_evidence.get("active_ad_limits") or [])
    notes.sort(
        key=lambda n: (str(n.get("reported_on") or ""), str(n.get("effective_on") or "")),
        reverse=True,
    )

    for note in notes:
        reason = str(note.get("reason") or "")
        if not reason:
            continue
        start_m = _START_DATE_RE.search(reason)
        review_m = _REVIEW_DAYS_RE.search(reason)
        if not start_m and not review_m:
            continue

        start_date = _match_to_iso_date(start_m, as_of) if start_m else as_of
        review_days = _parse_int_token(review_m.group("num")) if review_m else 0
        if start_date is None or review_days is None:
            continue

        slots: list[dict[str, Any]] = []
        multi = list(_SLOT_SEGMENT_RE.finditer(reason))
        if multi:
            for sm in multi:
                name = sm.group("name")
                total_cost = float(sm.group("total"))
                body = sm.group("body")
                req_pa, avail_pa, daily_pa = _extract_slot_counts(body)
                if req_pa is None or daily_pa is None:
                    continue
                res = calc_test_feasibility(
                    arm_media_usd=round(total_cost / 2.0, 2),
                    num_arms=2,
                    setup_fee_usd=0.0,
                    available_for_test_usd=available_for_test_usd,
                    required_per_arm=req_pa,
                    available_per_arm=avail_pa,
                    daily_per_arm=daily_pa,
                    start_date=start_date,
                    review_days=review_days,
                    target_deadline=target_deadline,
                )
                res["slot_name"] = name
                slots.append(res)
        else:
            req_pa, avail_pa, daily_pa = _extract_slot_counts(reason)
            if req_pa is not None and daily_pa is not None:
                # Extract arm cost and setup fee if present
                arm_m = re.search(
                    r"\$\s?(\d+(?:\.\d+)?)\s+(?:for\s+each\s+arm|per\s+arm|each\s+arm)",
                    reason,
                    re.I,
                )
                setup_m = re.search(
                    r"(?:setup(?:\s+fee|\s+charge)?\s+(?:is\s+|of\s+)?\$\s?(\d+(?:\.\d+)?)|"
                    r"\$\s?(\d+(?:\.\d+)?)\s+(?:one-time\s+)?setup)",
                    reason,
                    re.I,
                )
                arm_usd = float(arm_m.group(1)) if arm_m else 0.0
                setup_usd = float(setup_m.group(1) or setup_m.group(2)) if setup_m else 0.0
                res = calc_test_feasibility(
                    arm_media_usd=arm_usd,
                    num_arms=2,
                    setup_fee_usd=setup_usd,
                    available_for_test_usd=available_for_test_usd,
                    required_per_arm=req_pa,
                    available_per_arm=avail_pa,
                    daily_per_arm=daily_pa,
                    start_date=start_date,
                    review_days=review_days,
                    target_deadline=target_deadline,
                )
                res["slot_name"] = "default"
                slots.append(res)

        if slots:
            # Prefer the largest feasible slot (by required_per_arm), else first slot
            feasible_slots = [s for s in slots if s.get("feasible")]
            if feasible_slots:
                recommended = max(feasible_slots, key=lambda s: s.get("required_per_arm") or 0)
            else:
                recommended = slots[0]
            return {
                "target_deadline": target_deadline,
                "start_date": start_date,
                "review_days": review_days,
                "source_id": note.get("limit_id"),
                "slots": slots,
                "recommended_slot": recommended,
            }

    return {
        "target_deadline": target_deadline,
        "start_date": None,
        "review_days": None,
        "source_id": None,
        "slots": [],
        "recommended_slot": None,
    }
