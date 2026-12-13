"""Deterministic verifier: hard invariants plus prose smell-tests for a generated CasePlan."""

from __future__ import annotations

import re
from typing import Any, Iterator

from accountant import parse_shared_caps
from db_loader import EvidenceStore
from schemas import CasePlan, VerificationResult

BUDGET_TOLERANCE = 0.01
METRIC_TOLERANCE = 0.011  # values are published rounded to 2 decimals

_ID_KEYS = ("report_id", "limit_id", "comparison_id", "segment_report_id", "delivery_id")
_DATE_KEYS = ("reported_on", "effective_on", "delivery_date")

_PRICE_RE = re.compile(r"\$\s?\d")
_TEST_PRICE_CONTEXT_RE = re.compile(
    r"\b(per[\s-]arm|each\s+arm|both\s+arms|two[\s-]arm|a/b|split\s+test|"
    r"setup\s+fee|readout\s+setup|media\s+floor|experiment|"
    r"test\s+(?:budget|costs?|pric\w*|fees?|slot|minimum|arm)|"
    r"priced?\s+at\s+\$|costs?\s+\$\s?\d+\s+(?:per|for\s+each|to\s+run))\b",
    re.I,
)
_TIMESTAMP_RE = re.compile(
    r"timestamp|\b\d{1,2}:\d{2}\b|\bat\s+\d+\s*s\b|\b\d+\s*seconds?\b|\bopening[\s-]shot\b",
    re.I,
)


# ----------------------------------------------------------------------------- helpers
def _num_eq(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is None and b is None
    try:
        return abs(float(a) - float(b)) <= METRIC_TOLERANCE
    except (TypeError, ValueError):
        return False


def _pair_of(entry: dict[str, Any]) -> tuple[str, str]:
    ad = entry.get("ad_variant_id") or entry.get("ad_id") or ""
    scope = entry.get("scope_id")
    if scope is None:
        sc = entry.get("scope")
        scope = sc.get("scope_id") if isinstance(sc, dict) else ""
    return str(ad), str(scope or "")


def _walk_rows(node: Any) -> Iterator[dict[str, Any]]:
    """Yield every dict nested anywhere in the evidence (tuple dict keys are ignored)."""
    if isinstance(node, dict):
        yield node
        for v in node.values():
            yield from _walk_rows(v)
    elif isinstance(node, (list, tuple)):
        for v in node:
            yield from _walk_rows(v)


def _future_ids(raw_evidence: dict[str, Any], as_of: str) -> set[str]:
    """IDs of any evidence row dated after the as_of cutoff."""
    future: set[str] = set()
    for row in _walk_rows(raw_evidence):
        if any(isinstance(row.get(k), str) and row[k] > as_of for k in _DATE_KEYS):
            for k in _ID_KEYS:
                if isinstance(row.get(k), str):
                    # delivery rows are only future by delivery_date; other rows by their own dates
                    future.add(row[k])
    return future


def _visible_ids(request: dict[str, Any], raw_evidence: dict[str, Any]) -> set[str]:
    try:
        ids = set(EvidenceStore.collect_visible_source_ids(request, raw_evidence))
    except (KeyError, TypeError):
        ids = {request.get("case_id", "")}
        for row in _walk_rows(raw_evidence):
            for k in (*_ID_KEYS, "scope_id", "ad_id"):
                if isinstance(row.get(k), str):
                    ids.add(row[k])
    if request.get("campaign_id"):
        ids.add(request["campaign_id"])
    return ids


def _active_limits(raw_evidence: dict[str, Any], as_of: str) -> dict[tuple[str, str], dict[str, Any]]:
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for key, row in (raw_evidence.get("active_ad_limits") or {}).items():
        if row.get("effective_on", "") > as_of or row.get("reported_on", "") > as_of:
            continue
        scope_id, ad_id = key if isinstance(key, tuple) else (row.get("scope_id"), row.get("ad_id"))
        out[(str(scope_id), str(ad_id))] = row
    return out


def _fundable_problem(request: dict[str, Any], m: dict[str, Any]) -> str | None:
    """Reason an ad/scope pair must never be funded, or None when it is fundable."""
    primary = m.get("primary") or {}
    secondary = m.get("secondary") or {}
    allow_projected = request.get("objective") == "net_value" and bool(m.get("full_budget_alternative"))
    valid_primary_statuses = ("confirmed", "projected") if allow_projected else ("confirmed",)
    if primary.get("status") not in valid_primary_statuses:
        return f"primary status is {primary.get('status')!r}"
    sec_status = secondary.get("status")
    if sec_status == "pending" and m.get("bounded_pending_authorized") is True:
        pass
    elif sec_status != "confirmed":
        return f"secondary status is {sec_status!r}"
    elif secondary.get("meets_limit") is not True:
        return f"secondary meets_limit is {secondary.get('meets_limit')!r} (failing or unproven)"
    outcomes = m.get("qualifying_outcomes")
    if not outcomes:
        return "zero qualifying outcomes"
    if primary.get("value") is None:
        return "primary value is unavailable"
    if request.get("objective") == "net_value":
        net = m.get("net_value")
        if net is None:
            value = request.get("outcome_value_usd")
            incentive = request.get("incentive_cost_usd") or 0.0
            spend = m.get("spend_usd")
            if value is not None and spend is not None:
                net = outcomes * (float(value) - float(incentive)) - float(spend)
        if net is not None and net <= 0:
            return f"net_value {net:.2f} is not positive"
    return None


# ----------------------------------------------------------------------------- verifier
def verify_case_plan(
    plan: CasePlan,
    request: dict[str, Any],
    raw_evidence: dict[str, Any],
    computed_metrics: list[dict[str, Any]],
    tool_calls: list[dict[str, Any]],
) -> VerificationResult:
    """Check every hard invariant and prose smell-test; never mutates its inputs."""
    errors: list[str] = []
    warnings: list[str] = []
    as_of = request["as_of"]
    budget = float(request.get("budget_usd") or 0.0)

    metrics = {_pair_of(m): m for m in computed_metrics}

    # 1. Strict as_of provenance for every cited source_id --------------------------------
    cited: list[tuple[str, str]] = [("evidence_refs", r.source_id) for r in plan.evidence_refs]
    cited += [("creative_recommendations", c.source_id) for c in plan.creative_recommendations if c.source_id]
    cited += [("comparisons", c.comparison_id) for c in plan.comparisons if c.comparison_id]
    future = _future_ids(raw_evidence, as_of)
    visible = _visible_ids(request, raw_evidence)
    for where, sid in cited:
        if sid in future:
            errors.append(f"{where}: source_id {sid} is dated after as_of {as_of} (future evidence leak)")
        elif sid not in visible:
            errors.append(f"{where}: source_id {sid} is not visible evidence for this case at as_of {as_of}")

    # 2. Allocation invariants -------------------------------------------------------------
    scopes = {s["scope_id"]: s for s in raw_evidence.get("scopes", [])}
    limits = _active_limits(raw_evidence, as_of)
    per_scope: dict[str, float] = {}
    per_pair: dict[tuple[str, str], float] = {}
    total = 0.0
    for alloc in plan.allocations:
        ad, scope = alloc.ad_variant_id, alloc.scope.scope_id
        amount = float(alloc.allocation_usd)
        if amount < 0:
            errors.append(f"allocation {ad}/{scope} is negative ({amount})")
        total += amount
        per_scope[scope] = per_scope.get(scope, 0.0) + amount
        per_pair[(ad, scope)] = per_pair.get((ad, scope), 0.0) + amount

    for scope, amount in per_scope.items():
        row = scopes.get(scope)
        if row is None or not row.get("eligible"):
            errors.append(f"scope {scope} is not an eligible scope for this case but receives ${amount:.2f}")
            continue
        cap = row.get("max_spend_usd")
        if cap is not None and amount > float(cap) + BUDGET_TOLERANCE:
            errors.append(f"scope cap breach: {scope} allocated ${amount:.2f} > scope cap ${float(cap):.2f}")

    for (ad, scope), amount in per_pair.items():
        limit = limits.get((scope, ad))
        if limit and limit.get("max_spend_usd") is not None and amount > float(limit["max_spend_usd"]) + BUDGET_TOLERANCE:
            errors.append(
                f"ad limit breach: {ad}/{scope} allocated ${amount:.2f} > ad limit ${float(limit['max_spend_usd']):.2f}"
            )
        m = metrics.get((ad, scope))
        if m is None:
            errors.append(f"{ad}/{scope} is funded but has no computed metrics")
            continue
        cap_usd = m.get("capacity_cap_usd")
        if cap_usd is not None and amount > float(cap_usd) + BUDGET_TOLERANCE:
            errors.append(f"ad limit breach: {ad}/{scope} allocated ${amount:.2f} > capacity cap ${float(cap_usd):.2f}")
        problem = _fundable_problem(request, m)
        if problem and amount > 0:
            errors.append(f"funds ineligible ad {ad}/{scope}: {problem}")

    for cap in parse_shared_caps(request, raw_evidence):
        covered = set(cap["ad_ids"])
        cap_usd = float(cap["max_spend_usd"])
        allocated_sum = sum(
            float(alloc.allocation_usd)
            for alloc in plan.allocations
            if alloc.ad_variant_id in covered
        )
        if allocated_sum > cap_usd + BUDGET_TOLERANCE:
            errors.append(
                f"shared ad limit breach: {', '.join(sorted(covered))} allocated ${allocated_sum:.2f} "
                f"> shared cap ${cap_usd:.2f}"
            )

    if plan.unallocated_budget_usd < -BUDGET_TOLERANCE:
        errors.append(f"unallocated_budget_usd is negative ({plan.unallocated_budget_usd})")
    if abs(total + float(plan.unallocated_budget_usd) - budget) > BUDGET_TOLERANCE:
        errors.append(
            f"budget mismatch: allocations ${total:.2f} + unallocated ${float(plan.unallocated_budget_usd):.2f} "
            f"!= budget_usd ${budget:.2f}"
        )

    # 3. Exact primary/secondary metric values ----------------------------------------------
    reported: set[tuple[str, str]] = set()
    for dm in plan.decision_metrics:
        pair = (dm.ad_variant_id, dm.scope.scope_id)
        reported.add(pair)
        m = metrics.get(pair)
        if m is None:
            errors.append(f"decision_metrics {pair[0]}/{pair[1]} has no matching computed metrics")
            continue
        cp, cs = m.get("primary") or {}, m.get("secondary") or {}
        if not _num_eq(dm.primary.value, cp.get("value")) or dm.primary.status != cp.get("status"):
            errors.append(
                f"primary mismatch for {pair[0]}/{pair[1]}: plan {dm.primary.value}/{dm.primary.status} "
                f"vs computed {cp.get('value')}/{cp.get('status')}"
            )
        if (
            not _num_eq(dm.secondary.value, cs.get("value"))
            or dm.secondary.status != cs.get("status")
            or dm.secondary.meets_limit != cs.get("meets_limit")
        ):
            errors.append(
                f"secondary mismatch for {pair[0]}/{pair[1]}: plan {dm.secondary.value}/{dm.secondary.status}/"
                f"{dm.secondary.meets_limit} vs computed {cs.get('value')}/{cs.get('status')}/{cs.get('meets_limit')}"
            )
    for pair, amount in per_pair.items():
        if amount > 0 and pair not in reported:
            errors.append(f"funded {pair[0]}/{pair[1]} is missing from decision_metrics")

    # 3b. Analyzed A/B comparison_id and arm_id provenance --------------------------------
    ab_arms_by_comp: dict[str, set[str]] = {}
    for row in raw_evidence.get("ab_tests") or []:
        cid = row.get("comparison_id")
        if not isinstance(cid, str) or not cid:
            continue
        if isinstance(row.get("reported_on"), str) and row["reported_on"] > as_of:
            continue
        arms_set = ab_arms_by_comp.setdefault(cid, set())
        for arm in row.get("arms") or []:
            if isinstance(arm, dict) and arm.get("arm_id"):
                arms_set.add(str(arm["arm_id"]))
            elif isinstance(arm, str) and arm:
                arms_set.add(arm)
        if row.get("arm_id"):
            arms_set.add(str(row["arm_id"]))

    for idx, comp in enumerate(plan.comparisons):
        if comp.status != "analyzed":
            continue
        if not comp.comparison_id:
            errors.append(f"comparisons[{idx}]: analyzed comparison is missing comparison_id")
            continue
        if comp.comparison_id not in ab_arms_by_comp:
            errors.append(
                f"comparisons[{idx}]: analyzed comparison_id {comp.comparison_id} is not in visible ab_tests"
            )
            continue
        recorded_arms = ab_arms_by_comp[comp.comparison_id]
        if not comp.arms:
            errors.append(f"comparisons[{idx}]: analyzed comparison {comp.comparison_id} has no arms")
            continue
        invented = [arm for arm in comp.arms if arm not in recorded_arms]
        if invented:
            errors.append(
                f"comparisons[{idx}]: analyzed comparison {comp.comparison_id} has invented arm_id(s) "
                f"{invented}; recorded arms are {sorted(recorded_arms)}"
            )

    # 4. Prose smell-tests (warnings) -----------------------------------------------------------
    question = request.get("question") or ""
    limit_reasons = " ".join(str(r.get("reason") or "") for r in limits.values())
    if (_PRICE_RE.search(question) and _TEST_PRICE_CONTEXT_RE.search(question)) or (
        _PRICE_RE.search(limit_reasons) and _TEST_PRICE_CONTEXT_RE.search(limit_reasons)
        and any(c.status == "proposed" for c in plan.comparisons)
    ):
        has_cost = any(
            c.estimated_cost_usd is not None and c.fits_budget is not None for c in plan.comparisons
        )
        if not has_cost:
            warnings.append(
                "request mentions test pricing but comparisons_json lacks estimated_cost_usd / fits_budget"
            )
    if _TIMESTAMP_RE.search(question):
        if not plan.creative_recommendations or any(not c.reference for c in plan.creative_recommendations):
            warnings.append(
                "request mentions timestamps/video moments but creative_recommendations_json lacks a reference"
            )
    for (ad, scope) in per_pair:
        reason = str((limits.get((scope, ad)) or {}).get("reason") or "")
        if re.search(r"\bclosed\b|not open|no longer (open|available)", reason, re.I) and per_pair[(ad, scope)] > 0:
            warnings.append(f"funds {ad}/{scope} whose active limit says the market is closed: {reason!r}")

    return VerificationResult(passed=not errors, hard_errors=errors, warnings=warnings)
