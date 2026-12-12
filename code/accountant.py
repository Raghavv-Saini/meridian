"""Deterministic Accountant Engine.

Pools cutoff-visible evidence per (ad_id, scope_id), evaluates the client's
primary objective and secondary guardrail, and solves a capped greedy budget
allocation. Every number here is computed from raw counts (sum/sum pooling);
rates are never averaged.
"""

from __future__ import annotations

import math
import re
from typing import Any

PRIMARY_UNITS: dict[str, str] = {
    "cost_per_outcome": "USD",
    "net_value": "USD",
    "max_confirmed_outcomes": "count",
}

_NUMBER_WORDS: dict[str, int] = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fourteen": 14,
    "thirty": 30,
}

_EPS = 1e-9

_EFFECTIVE_DATE_RE = re.compile(
    r"\b(?:published\s+and\s+)?effective\s+(?:on|from)\s+(\d{4}-\d{2}-\d{2})\b",
    re.I,
)
_QUESTION_CONTRIB_PAIR_RE = re.compile(
    r"\$([0-9]+(?:\.[0-9]+)?)\s*(?:per\s+qualifying\s+(?:unit|order|outcome|conversion)\s+)?for\s+(ad_\d+)\b",
    re.I,
)
_QUESTION_CONTRIB_REV_RE = re.compile(
    r"\b(ad_\d+)\b[^$.\n]{0,40}?\$([0-9]+(?:\.[0-9]+)?)",
    re.I,
)
_LIMIT_CONTRIB_RE = re.compile(
    r"\bcontribution\s+(?:is\s+)?\$([0-9]+(?:\.[0-9]+)?)\b",
    re.I,
)
_FULL_BUDGET_ALT_RE = re.compile(r"\bfull[\s-]budget\s+alternatives\b", re.I)
_PROJECT_OUTCOMES_RE = re.compile(r"\bproject\s+whole\s+qualifying\s+outcomes\b", re.I)
_RESERVATION_PRICE_RE = re.compile(r"\breservation\s+price\b", re.I)


# --------------------------------------------------------------------------- helpers


def _is_full_budget_projected_request(request: dict[str, Any]) -> bool:
    """Return True when a net_value request asks for mutually exclusive full-budget projections."""
    if request.get("objective") != "net_value":
        return False
    question = request.get("question") or ""
    return bool(
        _FULL_BUDGET_ALT_RE.search(question)
        or (_PROJECT_OUTCOMES_RE.search(question) and _RESERVATION_PRICE_RE.search(question))
    )


def parse_question_contributions(question: str, as_of: str | None = None) -> dict[str, float]:
    """Extract per-ad contribution amounts from question prose, enforcing effective_on <= as_of."""
    if not question:
        return {}
    out: dict[str, float] = {}
    for sentence in re.split(r"(?<=[.!?])\s+|\n", question):
        if "contribution" not in sentence.lower():
            continue
        eff_match = _EFFECTIVE_DATE_RE.search(sentence)
        if eff_match and as_of and eff_match.group(1) > as_of:
            continue
        pairs = _QUESTION_CONTRIB_PAIR_RE.findall(sentence)
        if pairs:
            for amount_str, ad_id in pairs:
                out[ad_id] = float(amount_str)
            continue
        for ad_id, amount_str in _QUESTION_CONTRIB_REV_RE.findall(sentence):
            out[ad_id] = float(amount_str)
    return out


def parse_ad_limit_contributions(
    raw_evidence: dict[str, Any], as_of: str | None = None
) -> dict[tuple[str, str], float]:
    """Extract per-(scope_id, ad_id) contribution amounts from active_ad_limits.reason."""
    out: dict[tuple[str, str], float] = {}
    for key, row in (raw_evidence.get("active_ad_limits") or {}).items():
        if as_of:
            eff = row.get("effective_on") or ""
            rep = row.get("reported_on") or ""
            if (eff and eff > as_of) or (rep and rep > as_of):
                continue
        match = _LIMIT_CONTRIB_RE.search(str(row.get("reason") or ""))
        if not match:
            continue
        if isinstance(key, tuple) and len(key) == 2:
            scope_id, ad_id = str(key[0]), str(key[1])
        else:
            scope_id, ad_id = str(row.get("scope_id") or ""), str(row.get("ad_id") or "")
        out[(scope_id, ad_id)] = float(match.group(1))
    return out


def _resolve_contribution(
    request: dict[str, Any],
    ad_id: str,
    scope_id: str,
    contribution_by_ad: dict[str, float] | None,
    question_contribs: dict[str, float],
    limit_contribs: dict[tuple[str, str], float],
) -> float | None:
    """Resolve per-outcome contribution USD for (ad_id, scope_id), or None when unavailable."""
    if contribution_by_ad:
        for key in (f"{ad_id}|{scope_id}", ad_id):
            if key in contribution_by_ad and contribution_by_ad[key] is not None:
                return float(contribution_by_ad[key])
    csv_val = request.get("outcome_value_usd")
    if csv_val not in (None, ""):
        return float(csv_val)
    if (scope_id, ad_id) in limit_contribs:
        return limit_contribs[(scope_id, ad_id)]
    if ad_id in question_contribs:
        return question_contribs[ad_id]
    return None


def _resolve_reservation_price(
    request: dict[str, Any], limit_row: dict[str, Any] | None
) -> float:
    """Return the reservation price for a full-budget alternative placement."""
    if limit_row is not None and limit_row.get("max_spend_usd") is not None:
        max_spend = float(limit_row["max_spend_usd"])
        if max_spend > 0:
            return max_spend
    return float(request.get("budget_usd") or 0.0)


def _round2(value: float | None) -> float | None:
    if value is None:
        return None
    rounded = round(value + 0.0, 2)
    return 0.0 if rounded == 0 else rounded


def _num(value: float) -> float | int:
    """Render a money amount compactly: whole dollars as int, else 2dp float."""
    rounded = round(value + 0.0, 2)
    if abs(rounded - round(rounded)) < _EPS:
        return int(round(rounded))
    return rounded


def _meets(value: float, operator: str, limit: float) -> bool:
    if operator == "<=":
        return value <= limit + _EPS
    if operator == ">=":
        return value >= limit - _EPS
    if operator == "<":
        return value < limit - _EPS
    if operator == ">":
        return value > limit + _EPS
    raise ValueError(f"Unsupported secondary operator: {operator!r}")


def _window_from_text(text: str) -> int | None:
    """Parse a day count such as 'seven_day', 'seven-day' or '7-day' from text."""
    if not text:
        return None
    match = re.search(r"(?:^|[^a-z0-9])(\d+|[a-z]+)[\s_-]day(?:$|[^a-z0-9])", text.lower())
    if not match:
        return None
    token = match.group(1)
    if token.isdigit():
        return int(token)
    return _NUMBER_WORDS.get(token)


def required_window_days(request: dict[str, Any], raw_evidence: dict[str, Any]) -> int | None:
    """Return the review window (days) the brief/request requires for the secondary metric.

    Sources, in priority order: an explicit ``required_window_days`` on the request,
    the secondary metric name (e.g. ``seven_day_uninstall_rate``), and a brief
    sentence that names the secondary metric together with an N-day window.
    Returns ``None`` when no window requirement is stated (no partial_window check).
    """
    explicit = request.get("required_window_days")
    if explicit not in (None, ""):
        return int(explicit)
    metric = request.get("secondary_metric", "") or ""
    from_name = _window_from_text(metric)
    if from_name:
        return from_name
    brief = raw_evidence.get("brief_text", "") or ""
    metric_words = [w for w in metric.lower().split("_") if w not in {"rate", "share", "of", "the"}]
    if metric_words:
        for sentence in re.split(r"(?<=[.!?])\s+|\n", brief):
            low = sentence.lower()
            if all(w in low for w in metric_words[-2:]):
                days = _window_from_text(low)
                if days:
                    return days
    return None


def _eligible_scope_map(raw_evidence: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {s["scope_id"]: s for s in raw_evidence.get("scopes", []) if s.get("eligible") == 1}


def _group_deliveries(
    deliveries: list[dict[str, Any]], scope_ids: set[str] | None
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for d in deliveries:
        if d.get("ad_source") not in (None, "campaign"):
            continue
        if scope_ids is not None and d["scope_id"] not in scope_ids:
            continue
        groups.setdefault((d["ad_id"], d["scope_id"]), []).append(d)
    return groups


def pool_deliveries(
    request: dict[str, Any],
    raw_evidence: dict[str, Any],
    deliveries: list[dict[str, Any]],
    required_window: int | None = None,
    *,
    contribution_usd: float | None = None,
    reservation_price_usd: float | None = None,
) -> dict[str, Any]:
    """Pool raw counts across deliveries and evaluate primary + secondary metrics."""
    outcomes_latest = raw_evidence.get("outcomes_latest", {})
    secondary_latest = raw_evidence.get("secondary_latest", {})
    success_event = request["success_event"]
    sec_metric = request["secondary_metric"]
    operator = request["secondary_operator"]
    limit = float(request["secondary_limit_pct"])
    objective = request["objective"]

    delivery_ids = [d["delivery_id"] for d in deliveries]
    evidence_ids: list[str] = list(delivery_ids)

    # ---- primary: pool spend & qualifying outcomes over settled cohorts only
    settled_spend = 0.0
    settled_outcomes = 0
    n_settled = n_pending = n_missing = 0
    pending_settles: list[str] = []
    for d in deliveries:
        row = outcomes_latest.get((d["delivery_id"], success_event))
        if row is None:
            n_missing += 1
            continue
        evidence_ids.append(row["report_id"])
        if row["count"] is None:
            n_pending += 1
            if row.get("settles_on"):
                pending_settles.append(row["settles_on"])
            continue
        n_settled += 1
        settled_spend += float(d["spend_usd"])
        settled_outcomes += int(row["count"])

    total_spend = sum(float(d["spend_usd"]) for d in deliveries)
    effective_contrib: float | None = None
    if objective == "net_value":
        if contribution_usd is not None:
            effective_contrib = float(contribution_usd)
        elif request.get("outcome_value_usd") not in (None, ""):
            effective_contrib = float(request["outcome_value_usd"])

    projected_outcomes: int | None = None
    if objective == "net_value" and effective_contrib is None:
        primary_status = "unavailable"
        primary_value = None
    elif n_settled == 0:
        primary_status = "pending" if n_pending else "unavailable"
        primary_value = None
    else:
        primary_status = "confirmed"
        if objective == "cost_per_outcome":
            primary_value = settled_spend / settled_outcomes if settled_outcomes > 0 else None
            if primary_value is None:
                primary_status = "unavailable"
        elif objective == "net_value":
            incentive = float(request.get("incentive_cost_usd") or 0.0)
            unit_value = effective_contrib - incentive  # type: ignore[operator]
            if reservation_price_usd is not None:
                if settled_spend <= 0 or reservation_price_usd <= 0:
                    primary_status = "unavailable"
                    primary_value = None
                else:
                    projected_outcomes = math.floor(
                        reservation_price_usd * settled_outcomes / settled_spend + 1e-12
                    )
                    primary_value = projected_outcomes * unit_value - reservation_price_usd
                    primary_status = "projected"
            else:
                primary_value = settled_outcomes * unit_value - settled_spend
        elif objective == "max_confirmed_outcomes":
            primary_value = float(settled_outcomes)
        else:
            raise ValueError(f"Unsupported objective: {objective!r}")

    # ---- secondary: pool numerators / denominators over settled reviews only
    num_total = 0
    den_total = 0
    s_settled = s_pending = s_missing = 0
    windows: list[int] = []
    for d in deliveries:
        row = secondary_latest.get((d["delivery_id"], sec_metric))
        if row is None:
            s_missing += 1
            continue
        evidence_ids.append(row["report_id"])
        if row["numerator"] is None:
            s_pending += 1
            if row.get("settles_on"):
                pending_settles.append(row["settles_on"])
            continue
        s_settled += 1
        num_total += int(row["numerator"])
        den_total += int(row["denominator"] or 0)
        windows.append(int(row["window_days"]))

    partial = bool(required_window) and any(w < required_window for w in windows)
    if s_pending:
        sec_status, sec_value, meets = "pending", None, None
    elif s_settled == 0:
        sec_status, sec_value, meets = "unavailable", None, None
    elif den_total == 0:
        sec_status, sec_value, meets = "unavailable", None, None
    else:
        raw_pct = num_total / den_total * 100.0
        sec_value = raw_pct
        if partial:
            sec_status, meets = "partial_window", None
        else:
            sec_status = "confirmed"
            meets = _meets(raw_pct, operator, limit)

    if objective == "max_confirmed_outcomes":
        primary_out = int(primary_value) if primary_value is not None else None
    else:
        primary_out = _round2(primary_value)

    secondary = {
        "name": sec_metric,
        "value": _round2(sec_value),
        "unit": "percent",
        "status": sec_status,
        "operator": operator,
        "limit": _num(limit),
        "meets_limit": meets,
    }
    if s_settled and not s_pending:
        secondary["numerator"] = num_total
        secondary["denominator"] = den_total

    out = {
        "delivery_ids": delivery_ids,
        "spend_usd": _round2(settled_spend if n_settled else total_spend),
        "total_spend_usd": _round2(total_spend),
        "qualifying_outcomes": settled_outcomes if n_settled else None,
        "primary": {
            "name": objective,
            "value": primary_out,
            "unit": PRIMARY_UNITS.get(objective, "USD"),
            "status": primary_status,
        },
        "secondary": secondary,
        "primary_raw": primary_value,
        "secondary_raw": sec_value,
        "secondary_windows": sorted(set(windows)),
        "pending_settles_on": sorted(set(pending_settles)),
        "evidence_ids": evidence_ids,
    }
    if projected_outcomes is not None:
        out["projected_outcomes"] = projected_outcomes
    if reservation_price_usd is not None:
        out["reservation_price_usd"] = _round2(reservation_price_usd)
    if effective_contrib is not None:
        out["contribution_per_outcome_usd"] = effective_contrib
    return out


# --------------------------------------------------------------------------- public API


def compute_decision_metrics(
    request: dict[str, Any],
    raw_evidence: dict[str, Any],
    contribution_by_ad: dict[str, float] | None = None,
) -> list[dict]:
    """Pool every campaign (ad_id, scope_id) pair in eligible scopes into decision metrics."""
    eligible = _eligible_scope_map(raw_evidence)
    groups = _group_deliveries(raw_evidence.get("deliveries", []), set(eligible))
    req_window = required_window_days(request, raw_evidence)
    limits = raw_evidence.get("active_ad_limits", {})
    as_of = request.get("as_of")
    is_net_value = request.get("objective") == "net_value"
    question_contribs = (
        parse_question_contributions(request.get("question") or "", as_of) if is_net_value else {}
    )
    limit_contribs = parse_ad_limit_contributions(raw_evidence, as_of) if is_net_value else {}
    is_projected_alt = _is_full_budget_projected_request(request)

    metrics: list[dict] = []
    for (ad_id, scope_id), dels in sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        limit_row = limits.get((scope_id, ad_id))
        contrib = (
            _resolve_contribution(
                request, ad_id, scope_id, contribution_by_ad, question_contribs, limit_contribs
            )
            if is_net_value
            else None
        )
        res_price = _resolve_reservation_price(request, limit_row) if is_projected_alt else None
        pooled = pool_deliveries(
            request,
            raw_evidence,
            dels,
            req_window,
            contribution_usd=contrib,
            reservation_price_usd=res_price,
        )
        status = pooled["primary"]["status"]
        meets = pooled["secondary"]["meets_limit"]
        if limit_row is not None:
            pooled["evidence_ids"].append(limit_row["limit_id"])
        item: dict[str, Any] = {
            "ad_variant_id": ad_id,
            "scope": {"scope_id": scope_id},
            "primary": pooled["primary"],
            "secondary": pooled["secondary"],
            "spend_usd": pooled["spend_usd"],
            "total_spend_usd": pooled["total_spend_usd"],
            "qualifying_outcomes": pooled["qualifying_outcomes"],
            "status": status,
            "meets_limit": meets,
            "delivery_ids": pooled["delivery_ids"],
            "evidence_ids": [scope_id, *pooled["evidence_ids"]],
            "primary_raw": pooled["primary_raw"],
            "secondary_raw": pooled["secondary_raw"],
            "secondary_windows": pooled["secondary_windows"],
            "pending_settles_on": pooled["pending_settles_on"],
        }
        if is_net_value and pooled["primary"]["value"] is not None:
            item["net_value"] = pooled["primary"]["value"]
        if is_projected_alt:
            item["full_budget_alternative"] = True
            item["reservation_price_usd"] = pooled.get("reservation_price_usd")
            if "projected_outcomes" in pooled:
                item["projected_outcomes"] = pooled["projected_outcomes"]
        if "contribution_per_outcome_usd" in pooled:
            item["contribution_per_outcome_usd"] = pooled["contribution_per_outcome_usd"]
        metrics.append(item)
    return metrics


def public_metric(metric: dict[str, Any]) -> dict[str, Any]:
    """Strip internal fields so a metric matches the decision_metrics_json contract."""
    return {
        "ad_variant_id": metric["ad_variant_id"],
        "scope": {"scope_id": metric["scope"]["scope_id"]},
        "primary": dict(metric["primary"]),
        "secondary": dict(metric["secondary"]),
    }


def is_fundable(request: dict[str, Any], metric: dict[str, Any]) -> tuple[bool, str]:
    """Return (fundable, reason) for one pooled metric."""
    primary = metric["primary"]
    secondary = metric["secondary"]
    objective = request["objective"]
    allow_projected = objective == "net_value" and (
        bool(metric.get("full_budget_alternative")) or _is_full_budget_projected_request(request)
    )
    valid_statuses = ("confirmed", "projected") if allow_projected else ("confirmed",)
    if primary["status"] not in valid_statuses or primary["value"] is None:
        return False, f"primary {primary['status']}"
    if primary["status"] == "projected" and not metric.get("qualifying_outcomes"):
        return False, "historical outcomes unconfirmed"
    if secondary["status"] != "confirmed" or secondary["meets_limit"] is None:
        return False, f"secondary {secondary['status']}"
    if secondary["meets_limit"] is False:
        return False, "secondary fails limit"
    raw = metric.get("primary_raw", primary["value"])
    if objective == "net_value" and (raw is None or raw <= 0):
        return False, "net_value <= 0"
    if objective == "max_confirmed_outcomes" and (raw is None or raw <= 0):
        return False, "zero confirmed outcomes"
    return True, "ok"


def _rank_key(request: dict[str, Any], metric: dict[str, Any]) -> tuple:
    objective = request["objective"]
    raw = metric.get("primary_raw")
    spend = metric.get("spend_usd") or 0.0
    outcomes = metric.get("qualifying_outcomes") or 0
    ad, scope = metric["ad_variant_id"], metric["scope"]["scope_id"]
    if objective == "cost_per_outcome":
        return (raw, ad, scope)
    if objective == "net_value":
        if metric.get("full_budget_alternative") or _is_full_budget_projected_request(request):
            return (-raw, ad, scope)
        # Each new dollar earns the observed net contribution per dollar (case_12).
        per_dollar = raw / spend if spend else float("inf")
        return (-per_dollar, -raw, ad, scope)
    # max_confirmed_outcomes: confirmed outcomes per dollar, then raw volume
    per_dollar = outcomes / spend if spend else float("inf")
    return (-per_dollar, -outcomes, ad, scope)


def _apply_contribution_override_to_metrics(
    request: dict[str, Any],
    metrics: list[dict],
    contribution_by_ad: dict[str, float],
) -> list[dict]:
    """Recompute net_value primary metrics in-memory when deliveries are not present."""
    if request.get("objective") != "net_value":
        return metrics
    incentive = float(request.get("incentive_cost_usd") or 0.0)
    is_projected_alt = _is_full_budget_projected_request(request)
    updated: list[dict] = []
    for metric in metrics:
        ad_id = metric["ad_variant_id"]
        scope_id = metric["scope"]["scope_id"]
        contrib = None
        for key in (f"{ad_id}|{scope_id}", ad_id):
            if key in contribution_by_ad and contribution_by_ad[key] is not None:
                contrib = float(contribution_by_ad[key])
                break
        if contrib is None:
            updated.append(metric)
            continue
        copy = {**metric, "primary": dict(metric["primary"])}
        spend = metric.get("spend_usd")
        outcomes = metric.get("qualifying_outcomes")
        if outcomes is None or spend is None:
            updated.append(copy)
            continue
        unit_value = contrib - incentive
        if metric.get("full_budget_alternative") or is_projected_alt:
            res_price = float(metric.get("reservation_price_usd") or request.get("budget_usd") or 0.0)
            if float(spend) > 0 and res_price > 0:
                proj_out = math.floor(res_price * int(outcomes) / float(spend) + 1e-12)
                raw_val = proj_out * unit_value - res_price
                copy["projected_outcomes"] = proj_out
                copy["reservation_price_usd"] = _round2(res_price)
                copy["primary"]["status"] = "projected"
                copy["primary"]["value"] = _round2(raw_val)
                copy["primary_raw"] = raw_val
                copy["status"] = "projected"
                copy["net_value"] = _round2(raw_val)
                copy["full_budget_alternative"] = True
        else:
            raw_val = int(outcomes) * unit_value - float(spend)
            copy["primary"]["status"] = "confirmed"
            copy["primary"]["value"] = _round2(raw_val)
            copy["primary_raw"] = raw_val
            copy["status"] = "confirmed"
            copy["net_value"] = _round2(raw_val)
        copy["contribution_per_outcome_usd"] = contrib
        updated.append(copy)
    return updated


def solve_allocation(
    request: dict[str, Any],
    metrics: list[dict],
    raw_evidence: dict[str, Any],
    exclude_scopes: list[str] | None = None,
    exclude_ads: list[str] | None = None,
    extra_scope_caps: dict[str, float] | None = None,
    extra_ad_caps: dict[str, float] | None = None,
    contribution_by_ad: dict[str, float] | None = None,
) -> dict:
    """Greedy capped allocation of ``budget_usd`` across fundable (ad, scope) pairs.

    Caps per pair: ad_limits.max_spend_usd, ad_limits.remaining_capacity priced at
    the pooled cost per outcome, and ``extra_ad_caps`` (keyed by ad_id or
    "ad_id|scope_id"). Caps per scope (shared by every ad in it):
    case_scopes.max_spend_usd and ``extra_scope_caps``. Total is capped by budget.
    For mutually exclusive full-budget projected alternative requests, allocates at
    most one winning full-budget placement.
    """
    if contribution_by_ad is not None:
        if raw_evidence.get("deliveries"):
            metrics = compute_decision_metrics(
                request, raw_evidence, contribution_by_ad=contribution_by_ad
            )
        else:
            metrics = _apply_contribution_override_to_metrics(request, metrics, contribution_by_ad)

    exclude_scopes_set = set(exclude_scopes or [])
    exclude_ads_set = set(exclude_ads or [])
    extra_scope_caps = extra_scope_caps or {}
    extra_ad_caps = extra_ad_caps or {}
    budget = float(request.get("budget_usd") or 0.0)
    eligible = _eligible_scope_map(raw_evidence)
    limits = raw_evidence.get("active_ad_limits", {})
    cap_notes: list[dict[str, Any]] = []
    is_full_budget_alt = _is_full_budget_projected_request(request) or any(
        bool(m.get("full_budget_alternative")) for m in metrics
    )

    scope_remaining: dict[str, float] = {}
    for scope_id, scope in eligible.items():
        cap = scope.get("max_spend_usd")
        cap = float("inf") if cap is None else float(cap)
        if scope_id in extra_scope_caps:
            cap = min(cap, float(extra_scope_caps[scope_id]))
        scope_remaining[scope_id] = cap

    candidates: list[tuple[dict, float, str]] = []
    for metric in metrics:
        ad_id = metric["ad_variant_id"]
        scope_id = metric["scope"]["scope_id"]
        if scope_id not in eligible:
            continue
        if scope_id in exclude_scopes_set:
            cap_notes.append({"ad_variant_id": ad_id, "scope_id": scope_id, "note": "scope excluded"})
            continue
        if ad_id in exclude_ads_set or f"{ad_id}|{scope_id}" in exclude_ads_set:
            cap_notes.append({"ad_variant_id": ad_id, "scope_id": scope_id, "note": "ad excluded"})
            continue
        ok, reason = is_fundable(request, metric)
        if not ok:
            continue

        pair_cap = float("inf")
        binding = "scope"
        limit_row = limits.get((scope_id, ad_id))
        if limit_row is not None:
            if limit_row.get("max_spend_usd") is not None and float(limit_row["max_spend_usd"]) < pair_cap:
                pair_cap = float(limit_row["max_spend_usd"])
                binding = f"ad_limit {limit_row['limit_id']} max_spend_usd"
            capacity = limit_row.get("remaining_capacity")
            if capacity is not None:
                cost_per_unit = _cost_per_unit(metric)
                if cost_per_unit is not None:
                    cap_usd = math.floor(int(capacity) * cost_per_unit * 100 + _EPS) / 100.0
                    if cap_usd < pair_cap:
                        pair_cap = cap_usd
                        binding = f"ad_limit {limit_row['limit_id']} remaining_capacity={capacity}"
        for key in (ad_id, f"{ad_id}|{scope_id}"):
            if key in extra_ad_caps and float(extra_ad_caps[key]) < pair_cap:
                pair_cap = float(extra_ad_caps[key])
                binding = "extra_ad_cap"
        candidates.append((metric, pair_cap, binding))

    candidates.sort(key=lambda c: _rank_key(request, c[0]))

    remaining_budget = budget
    allocations: list[dict[str, Any]] = []
    for metric, pair_cap, binding in candidates:
        ad_id = metric["ad_variant_id"]
        scope_id = metric["scope"]["scope_id"]
        room_scope = scope_remaining.get(scope_id, 0.0)
        if is_full_budget_alt:
            res_price = metric.get("reservation_price_usd")
            if res_price is None:
                res_price = _resolve_reservation_price(request, limits.get((scope_id, ad_id)))
            res_price = float(res_price)
            available = min(pair_cap, room_scope, remaining_budget)
            if res_price <= _EPS or available + _EPS < res_price:
                cap_notes.append(
                    {
                        "ad_variant_id": ad_id,
                        "scope_id": scope_id,
                        "note": "insufficient room for full-budget reservation",
                    }
                )
                continue
            amount = math.floor(res_price * 100 + _EPS) / 100.0
            allocations.append(
                {"ad_variant_id": ad_id, "scope": {"scope_id": scope_id}, "allocation_usd": _num(amount)}
            )
            cap_notes.append(
                {
                    "ad_variant_id": ad_id,
                    "scope_id": scope_id,
                    "allocation_usd": _num(amount),
                    "binding": "full-budget alternative",
                }
            )
            scope_remaining[scope_id] = room_scope - amount
            remaining_budget -= amount
            break

        amount = min(pair_cap, room_scope, remaining_budget)
        if amount == pair_cap:
            why = binding
        elif amount == room_scope:
            why = "scope max_spend_usd"
        else:
            why = "budget"
        amount = math.floor(amount * 100 + _EPS) / 100.0
        if amount <= _EPS:
            cap_notes.append(
                {"ad_variant_id": ad_id, "scope_id": scope_id, "note": f"no room ({why})"}
            )
            continue
        allocations.append(
            {"ad_variant_id": ad_id, "scope": {"scope_id": scope_id}, "allocation_usd": _num(amount)}
        )
        cap_notes.append(
            {"ad_variant_id": ad_id, "scope_id": scope_id, "allocation_usd": _num(amount), "binding": why}
        )
        scope_remaining[scope_id] = room_scope - amount
        remaining_budget -= amount

    total = sum(float(a["allocation_usd"]) for a in allocations)
    return {
        "allocations": allocations,
        "unallocated_budget_usd": _num(budget - total),
        "cap_notes": cap_notes,
    }


def _cost_per_unit(metric: dict[str, Any]) -> float | None:
    spend = metric.get("spend_usd")
    outcomes = metric.get("qualifying_outcomes")
    if spend is None or not outcomes:
        return None
    return float(spend) / float(outcomes)


def evaluate_ab_tests(
    request: dict[str, Any],
    raw_evidence: dict[str, Any],
    contribution_by_ad: dict[str, float] | None = None,
) -> list[dict]:
    """Pool each completed comparison arm and check whether the change was isolated."""
    req_window = required_window_days(request, raw_evidence)
    deliveries = {d["delivery_id"]: d for d in raw_evidence.get("deliveries", [])}
    as_of = request.get("as_of")
    is_net_value = request.get("objective") == "net_value"
    question_contribs = (
        parse_question_contributions(request.get("question") or "", as_of) if is_net_value else {}
    )
    limit_contribs = parse_ad_limit_contributions(raw_evidence, as_of) if is_net_value else {}
    results: list[dict] = []
    for comp in raw_evidence.get("ab_tests", []):
        arms_out: list[dict[str, Any]] = []
        for arm in comp["arms"]:
            dels = [deliveries[did] for did in arm["delivery_ids"] if did in deliveries]
            ad_ids = sorted({d["ad_id"] for d in dels})
            scope_ids = sorted({d["scope_id"] for d in dels})
            contrib = None
            if is_net_value and len(ad_ids) == 1 and len(scope_ids) == 1:
                contrib = _resolve_contribution(
                    request,
                    ad_ids[0],
                    scope_ids[0],
                    contribution_by_ad,
                    question_contribs,
                    limit_contribs,
                )
            pooled = pool_deliveries(
                request, raw_evidence, dels, req_window, contribution_usd=contrib
            )
            arms_out.append(
                {
                    "arm_id": arm["arm_id"],
                    "delivery_ids": arm["delivery_ids"],
                    "ad_ids": ad_ids,
                    "scope_ids": scope_ids,
                    "spend_usd": pooled["spend_usd"],
                    "qualifying_outcomes": pooled["qualifying_outcomes"],
                    "primary": pooled["primary"],
                    "secondary": pooled["secondary"],
                    "primary_raw": pooled["primary_raw"],
                    "meets_limit": pooled["secondary"]["meets_limit"],
                    "assignment_method": arm.get("assignment_method"),
                    "changed_element": arm.get("changed_element"),
                    "held_fixed": arm.get("held_fixed"),
                    "evidence_ids": [comp["comparison_id"], *pooled["evidence_ids"]],
                }
            )

        issues: list[str] = []
        scope_sets = {tuple(a["scope_ids"]) for a in arms_out}
        if len(scope_sets) > 1:
            issues.append("arms ran in different scopes (audience/placement not held fixed)")
        dates = {
            tuple(sorted({deliveries[d]["delivery_date"] for d in a["delivery_ids"] if d in deliveries}))
            for a in arms_out
        }
        if len(dates) > 1:
            issues.append("arms ran on different delivery dates")
        spends = {a["spend_usd"] for a in arms_out}
        if len(spends) > 1:
            issues.append("arm spend differs")
        methods = " ".join((a.get("assignment_method") or "").lower() for a in arms_out)
        if "random" not in methods:
            issues.append("assignment not described as randomized")
        held = " ".join((a.get("held_fixed") or "").lower() for a in arms_out)
        for element in ("audience", "placement", "offer"):
            if element not in held:
                issues.append(f"held_fixed does not mention {element}")

        objective = request["objective"]
        passing = [a for a in arms_out if a["meets_limit"] is True and a["primary_raw"] is not None]
        pending = [
            a["arm_id"]
            for a in arms_out
            if a["primary"]["status"] == "pending" or a["secondary"]["status"] == "pending"
        ]
        best = None
        if passing:
            if objective == "cost_per_outcome":
                best = min(passing, key=lambda a: a["primary_raw"])
            else:
                best = max(passing, key=lambda a: a["primary_raw"])
        results.append(
            {
                "comparison_id": comp["comparison_id"],
                "reported_on": comp.get("reported_on"),
                "arms": arms_out,
                "isolated": not issues,
                "isolation_issues": issues,
                "arms_meeting_limit": [a["arm_id"] for a in passing],
                "pending_arms": pending,
                "best_arm_meeting_limit": best["arm_id"] if best else None,
            }
        )
    return results
