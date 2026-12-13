"""Adaptive hybrid Strategist agent with tool calling, deterministic verification, and Strong-model repair."""

from __future__ import annotations

import inspect
import json
import logging
import re
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from accountant import compute_decision_metrics, evaluate_ab_tests, solve_allocation
from calculator import parse_test_schedule_feasibility
from config import Config
from db_loader import EvidenceStore
from media_inspector import MediaInspector
from prose_extractor import extract_prose_constraints
from router import is_visually_gated_case, should_escalate
from schemas import (
    AgentTrace,
    AllocationItem,
    CasePlan,
    ComparisonItem,
    CreativeRecommendation,
    DecisionMetricItem,
    EvidenceRef,
    MetricValue,
    ScopeRef,
    SecondaryMetricValue,
    UsageRecord,
    VerificationResult,
)
from tools import CaseToolset, inspect_case_creatives
from verifier import verify_case_plan

logger = logging.getLogger(__name__)

DEFAULT_SYSTEM_PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "strategist_system.md"
DEFAULT_CREATIVE_APPROVAL_PROMPT_PATH = (
    Path(__file__).resolve().parent / "prompts" / "creative_approval.md"
)


# ---------------------------------------------------------------------------
# JSON extraction & normalization helpers
# ---------------------------------------------------------------------------


def _extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract a JSON object from model output, tolerating markdown code fences."""
    cleaned = (text or "").strip()
    if not cleaned:
        return None
    fence = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        candidate = fence.group(1).strip()
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except (json.JSONDecodeError, ValueError):
            pass
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except (json.JSONDecodeError, ValueError):
        pass
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except (json.JSONDecodeError, ValueError):
            return None
    return None


def _get_field(data: dict[str, Any], canonical: str, alias: str) -> tuple[bool, Any]:
    if canonical in data and data[canonical] is not None:
        return True, data[canonical]
    if alias in data and data[alias] is not None:
        return True, data[alias]
    return False, None


def _decode_list_field(raw: Any) -> list[Any] | None:
    if isinstance(raw, list):
        return raw
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return []
        try:
            decoded = json.loads(stripped)
            if isinstance(decoded, list):
                return decoded
        except (json.JSONDecodeError, ValueError):
            return None
    return None


def _normalize_scope(item: dict[str, Any]) -> dict[str, Any]:
    out = dict(item)
    scope = out.get("scope")
    if isinstance(scope, str):
        out["scope"] = {"scope_id": scope}
    elif not isinstance(scope, dict):
        if "scope_id" in out and out["scope_id"] is not None:
            out["scope"] = {"scope_id": str(out["scope_id"])}
    if "ad_variant_id" not in out and "ad_id" in out:
        out["ad_variant_id"] = out["ad_id"]
    return out


def _as_str_list(val: Any) -> list[str]:
    if val is None:
        return []
    if isinstance(val, list):
        out: list[str] = []
        for v in val:
            if v is None:
                continue
            if isinstance(v, dict):
                label = (
                    v.get("arm_id")
                    or v.get("name")
                    or v.get("label")
                    or v.get("ad_variant_id")
                    or v.get("ad_id")
                )
                out.append(str(label) if label is not None else json.dumps(v, separators=(",", ":")))
            else:
                out.append(str(v))
        return out
    if isinstance(val, str):
        return [val] if val.strip() else []
    return [str(val)]


def _extract_ab_arms_by_comp(ab_tests: list[dict[str, Any]] | None) -> dict[str, list[str]]:
    """Map comparison_id -> ordered exact recorded arm_ids from ab_tests."""
    mapping: dict[str, list[str]] = {}
    for comp in ab_tests or []:
        if not isinstance(comp, dict):
            continue
        cid = comp.get("comparison_id")
        if not isinstance(cid, str) or not cid.strip():
            continue
        cid = cid.strip()
        arm_ids = mapping.setdefault(cid, [])
        for arm in comp.get("arms") or []:
            aid: str | None = None
            if isinstance(arm, dict) and arm.get("arm_id"):
                aid = str(arm["arm_id"]).strip()
            elif isinstance(arm, str) and arm.strip():
                aid = arm.strip()
            if aid and aid not in arm_ids:
                arm_ids.append(aid)
        if comp.get("arm_id"):
            top_aid = str(comp["arm_id"]).strip()
            if top_aid and top_aid not in arm_ids:
                arm_ids.append(top_aid)
    return mapping


def _visible_ab_tests(
    request: dict[str, Any],
    raw_evidence: dict[str, Any] | None,
    fallback_comparisons: list[ComparisonItem] | None = None,
) -> list[dict[str, Any]]:
    """Collect cutoff-visible ab_tests entries, falling back to deterministic analyzed comparisons."""
    as_of = str((request or {}).get("as_of") or "")
    raw_ab = (raw_evidence or {}).get("ab_tests") or []
    visible: list[dict[str, Any]] = []
    for row in raw_ab:
        if not isinstance(row, dict):
            continue
        rep = row.get("reported_on")
        if as_of and isinstance(rep, str) and rep > as_of:
            continue
        visible.append(row)
    if visible:
        return visible
    out: list[dict[str, Any]] = []
    for c in fallback_comparisons or []:
        if c.status == "analyzed" and c.comparison_id:
            out.append(
                {
                    "comparison_id": c.comparison_id,
                    "arms": [{"arm_id": a} for a in c.arms],
                }
            )
    return out


def _future_ab_comparison_ids(request: dict[str, Any], raw_evidence: dict[str, Any] | None) -> set[str]:
    as_of = str((request or {}).get("as_of") or "")
    if not as_of or not raw_evidence:
        return set()
    future: set[str] = set()
    for row in raw_evidence.get("ab_tests") or []:
        if not isinstance(row, dict):
            continue
        rep = row.get("reported_on")
        cid = row.get("comparison_id")
        if isinstance(rep, str) and rep > as_of and isinstance(cid, str) and cid:
            future.add(cid)
    return future


def _normalize_comparison(
    item: dict[str, Any],
    ab_tests: list[dict[str, Any]] | None = None,
    future_comp_ids: set[str] | None = None,
) -> dict[str, Any]:
    out = dict(item)
    out["arms"] = _as_str_list(out.get("arms"))
    out["varied"] = _as_str_list(out.get("varied"))
    out["held_fixed"] = _as_str_list(out.get("held_fixed"))

    status = str(out.get("status") or "").strip().lower()
    if status == "analyzed" and ab_tests:
        ab_map = _extract_ab_arms_by_comp(ab_tests)
        if ab_map:
            norm_map = {k.replace("_", "-").lower(): k for k in ab_map}
            raw_cid = out.get("comparison_id")
            cid = str(raw_cid).strip() if isinstance(raw_cid, str) and raw_cid.strip() else None
            if cid and cid in ab_map:
                if ab_map[cid]:
                    out["arms"] = list(ab_map[cid])
            elif cid and future_comp_ids and cid in future_comp_ids:
                pass
            elif cid and cid.replace("_", "-").lower() in norm_map:
                matched_cid = norm_map[cid.replace("_", "-").lower()]
                out["comparison_id"] = matched_cid
                if ab_map[matched_cid]:
                    out["arms"] = list(ab_map[matched_cid])
            elif len(ab_map) == 1:
                only_cid, only_arms = next(iter(ab_map.items()))
                out["comparison_id"] = only_cid
                if only_arms:
                    out["arms"] = list(only_arms)
    return out


# ---------------------------------------------------------------------------
# Deterministic dossier & fallback plan builders
# ---------------------------------------------------------------------------


def _build_deterministic_decision_metrics(metrics: list[dict[str, Any]]) -> list[DecisionMetricItem]:
    items: list[DecisionMetricItem] = []
    for m in metrics:
        sec_raw = dict(m["secondary"])
        sec_payload = {
            "name": sec_raw["name"],
            "value": sec_raw.get("value"),
            "unit": sec_raw["unit"],
            "status": sec_raw["status"],
            "operator": sec_raw["operator"],
            "limit": sec_raw["limit"],
            "meets_limit": sec_raw.get("meets_limit"),
        }
        if sec_raw.get("numerator") is not None:
            sec_payload["numerator"] = sec_raw["numerator"]
        if sec_raw.get("denominator") is not None:
            sec_payload["denominator"] = sec_raw["denominator"]
        items.append(
            DecisionMetricItem(
                ad_variant_id=m["ad_variant_id"],
                scope=ScopeRef(scope_id=m["scope"]["scope_id"]),
                spend_usd=m.get("spend_usd"),
                qualifying_outcomes=m.get("qualifying_outcomes"),
                primary=MetricValue(**m["primary"]),
                secondary=SecondaryMetricValue(**sec_payload),
            )
        )
    return items


def _build_deterministic_comparisons(ab_tests: list[dict[str, Any]]) -> list[ComparisonItem]:
    items: list[ComparisonItem] = []
    for comp in ab_tests:
        arms = comp.get("arms", [])
        arm_ids = [str(a["arm_id"]) for a in arms]
        varied = sorted({str(a["changed_element"]) for a in arms if a.get("changed_element")}) or ["ad variant"]
        held_fixed_tokens: list[str] = []
        for a in arms:
            hf = a.get("held_fixed")
            if isinstance(hf, str) and hf.strip():
                for part in re.split(r"[,;]+", hf):
                    tok = part.strip()
                    if tok and tok not in held_fixed_tokens:
                        held_fixed_tokens.append(tok)
        if not held_fixed_tokens:
            held_fixed_tokens = ["audience", "placement"]

        arm_summaries: list[str] = []
        for a in arms:
            p = a["primary"]
            s = a["secondary"]
            arm_summaries.append(
                f"{a['arm_id']} (spend=${a['spend_usd']}, outcomes={a['qualifying_outcomes']}, "
                f"{p['name']}={p['value']} [{p['status']}], {s['name']}={s['value']}% "
                f"[{s['status']}, meets_limit={s['meets_limit']}])"
            )
        finding = "; ".join(arm_summaries) + "."
        if comp.get("best_arm_meeting_limit"):
            finding += f" Best arm meeting secondary limit: {comp['best_arm_meeting_limit']}."
        items.append(
            ComparisonItem(
                status="analyzed",
                comparison_id=comp["comparison_id"],
                arms=arm_ids,
                varied=varied,
                held_fixed=held_fixed_tokens,
                finding=finding,
            )
        )
    return items


def _build_deterministic_evidence_refs(
    request: dict[str, Any],
    raw_evidence: dict[str, Any],
    metrics: list[dict[str, Any]],
    ab_tests: list[dict[str, Any]],
    visible_source_ids: set[str],
) -> list[EvidenceRef]:
    refs: list[EvidenceRef] = []
    seen: set[str] = set()

    def _add(source_id: str, detail: str) -> None:
        if source_id in visible_source_ids and source_id not in seen:
            seen.add(source_id)
            refs.append(EvidenceRef(source_id=source_id, detail=detail))

    _add(
        request["case_id"],
        f"Objective {request['objective']}, budget ${request['budget_usd']:g}, "
        f"secondary {request['secondary_metric']} {request['secondary_operator']} {request['secondary_limit_pct']}%, "
        f"as_of {request['as_of']}.",
    )

    for scope in raw_evidence.get("scopes", []):
        if scope.get("eligible") == 1:
            cap = scope.get("max_spend_usd")
            cap_str = f"spend cap ${cap:g}" if cap is not None else "no scope cap"
            _add(scope["scope_id"], f"Eligible placement ({scope.get('region') or scope.get('country') or scope['scope_id']}), {cap_str}.")

    for comp in ab_tests:
        _add(comp["comparison_id"], f"Completed A/B comparison visible by {request['as_of']}.")

    for limit in (raw_evidence.get("active_ad_limits") or {}).values():
        _add(limit["limit_id"], str(limit.get("reason") or f"Active limit for {limit['ad_id']} in {limit['scope_id']}."))

    for m in metrics:
        ad_id = m["ad_variant_id"]
        scope_id = m["scope"]["scope_id"]
        for eid in m.get("evidence_ids", []):
            _add(eid, f"Cutoff-visible record supporting {ad_id} in {scope_id}.")

    return refs


def _build_fallback_plan(
    request: dict[str, Any],
    raw_evidence: dict[str, Any],
    metrics: list[dict[str, Any]],
    ab_tests: list[dict[str, Any]],
    allocation_result: dict[str, Any],
    visible_source_ids: set[str],
) -> CasePlan:
    allocations = [
        AllocationItem(
            ad_variant_id=a["ad_variant_id"],
            scope=ScopeRef(scope_id=a["scope"]["scope_id"]),
            allocation_usd=float(a["allocation_usd"]),
        )
        for a in allocation_result.get("allocations", [])
    ]
    unallocated = float(allocation_result.get("unallocated_budget_usd", request["budget_usd"]))
    decision_metrics = _build_deterministic_decision_metrics(metrics)
    comparisons = _build_deterministic_comparisons(ab_tests)
    evidence_refs = _build_deterministic_evidence_refs(
        request, raw_evidence, metrics, ab_tests, visible_source_ids
    )

    if allocations:
        funded_desc = ", ".join(
            f"{a.ad_variant_id} in {a.scope.scope_id} (${a.allocation_usd:g})" for a in allocations
        )
        alloc_sentence = f"Funded {funded_desc}, leaving ${unallocated:g} unallocated."
    else:
        alloc_sentence = (
            f"Left the full ${unallocated:g} budget unallocated because no eligible placement "
            f"had confirmed results meeting all limits by {request['as_of']}."
        )

    pending_pairs = [
        f"{m['ad_variant_id']}@{m['scope']['scope_id']}"
        for m in metrics
        if m["primary"]["status"] == "pending" or m["secondary"]["status"] == "pending"
    ]
    failing_pairs = [
        f"{m['ad_variant_id']}@{m['scope']['scope_id']}"
        for m in metrics
        if m["secondary"]["meets_limit"] is False
    ]
    notes: list[str] = [
        f"Evaluated {request['case_id']} for {request['objective']} with "
        f"{request['secondary_metric']} {request['secondary_operator']} {request['secondary_limit_pct']}% as of {request['as_of']}.",
        alloc_sentence,
    ]
    if failing_pairs:
        notes.append(f"Excluded placements failing the secondary limit: {', '.join(failing_pairs[:6])}.")
    if pending_pairs:
        notes.append(f"Held pending placements out of funding until settled: {', '.join(pending_pairs[:6])}.")

    return CasePlan(
        case_id=request["case_id"],
        allocations=allocations,
        unallocated_budget_usd=unallocated,
        decision_metrics=decision_metrics,
        creative_recommendations=[],
        comparisons=comparisons,
        evidence_refs=evidence_refs,
        rationale=" ".join(notes),
    )


_PER_ARM_MEDIA_RE = re.compile(
    r"\$\s*([0-9]+(?:\.[0-9]+)?)\s*(?:(?:of\s+)?media\s+)?(?:(?:for\s+each|each)\s+(?:test\s+)?arm|per[\s-]+(?:test[\s-]+)?arm)\b",
    re.I,
)
_NO_SETUP_RE = re.compile(r"\bno\s+setup\s+(?:fee|charge|cost)\b", re.I)
_SETUP_BEFORE_RE = re.compile(
    r"(?:one[\s-]+time\s+)?\$\s*([0-9]+(?:\.[0-9]+)?)\s*(?:one[\s-]+time\s+)?(?:setup|readout(?:\s+setup)?)\s*(?:fee|charge|cost)?\b",
    re.I,
)
_SETUP_AFTER_RE = re.compile(
    r"\b(?:experiment\s+)?(?:readout\s+setup|setup(?:\s+(?:fee|charge|cost))?)\s*(?:is|of|:|=)\s*\$\s*([0-9]+(?:\.[0-9]+)?)",
    re.I,
)
_NUM_ARMS_RE = re.compile(r"\b(\d+|two|three|four)[\s-]+arm\b", re.I)
_ARM_WORD_MAP: dict[str, int] = {"two": 2, "three": 3, "four": 4}


def _iter_active_limit_reasons(
    request: dict[str, Any], raw_evidence: dict[str, Any] | None
) -> list[str]:
    if not raw_evidence:
        return []
    as_of = str((request or {}).get("as_of") or "")
    reasons: list[str] = []
    seen_ids: set[str] = set()
    for row in (raw_evidence.get("active_ad_limits") or {}).values():
        if not isinstance(row, dict):
            continue
        if as_of:
            eff = str(row.get("effective_on") or "")
            rep = str(row.get("reported_on") or "")
            if (eff and eff > as_of) or (rep and rep > as_of):
                continue
        lid = str(row.get("limit_id") or "")
        if lid:
            seen_ids.add(lid)
        reason = str(row.get("reason") or "").strip()
        if reason:
            reasons.append(reason)
    for row in raw_evidence.get("visible_limit_notes") or []:
        if not isinstance(row, dict):
            continue
        lid = str(row.get("limit_id") or "")
        if lid and lid in seen_ids:
            continue
        reason = str(row.get("reason") or "").strip()
        if reason:
            reasons.append(reason)
    return reasons


def parse_explicit_test_pricing(
    request: dict[str, Any],
    raw_evidence: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Parse explicit per-arm media cost + one-time setup/readout fee from question or active limits.

    Returns ``{"arm_media_usd", "setup_fee_usd", "num_arms", "estimated_cost_usd"}`` or ``None``.
    """
    candidates = [str((request or {}).get("question") or "")]
    candidates.extend(_iter_active_limit_reasons(request, raw_evidence))

    for text in candidates:
        if not text:
            continue
        media_match = _PER_ARM_MEDIA_RE.search(text)
        if not media_match:
            continue
        arm_media_usd = float(media_match.group(1))

        setup_fee_usd = 0.0
        if not _NO_SETUP_RE.search(text):
            setup_match = _SETUP_BEFORE_RE.search(text) or _SETUP_AFTER_RE.search(text)
            if setup_match:
                setup_fee_usd = float(setup_match.group(1))

        num_arms = 2
        arms_match = _NUM_ARMS_RE.search(text)
        if arms_match:
            tok = arms_match.group(1).lower()
            parsed_arms = int(tok) if tok.isdigit() else _ARM_WORD_MAP.get(tok, 2)
            if parsed_arms >= 2:
                num_arms = parsed_arms

        estimated_cost_usd = round(arm_media_usd * num_arms + setup_fee_usd, 2)
        return {
            "arm_media_usd": round(arm_media_usd, 2),
            "setup_fee_usd": round(setup_fee_usd, 2),
            "num_arms": num_arms,
            "estimated_cost_usd": estimated_cost_usd,
        }
    return None


def _has_explicit_test_pricing(request: dict[str, Any], raw_evidence: dict[str, Any]) -> bool:
    price_re = re.compile(r"\$\s?\d")
    ctx_re = re.compile(
        r"\b(per[\s-]arm|each\s+arm|both\s+arms|two[\s-]arm|a/b|split\s+test|"
        r"setup\s+(?:fee|charge)|readout\s+setup|media\s+floor|experiment|"
        r"test\s+(?:budget|costs?|pric\w*|fees?|slot|minimum|arm)|"
        r"priced?\s+at\s+\$|costs?\s+\$\s?\d+\s+(?:per|for\s+each|to\s+run))\b",
        re.I,
    )
    q = str(request.get("question") or "")
    if price_re.search(q) and ctx_re.search(q):
        return True
    reasons = " ".join(_iter_active_limit_reasons(request, raw_evidence))
    return bool(price_re.search(reasons) and ctx_re.search(reasons))


def _reconcile_comparisons_feasibility(
    comparisons: list[ComparisonItem],
    request: dict[str, Any],
    raw_evidence: dict[str, Any],
    unallocated: float,
) -> list[ComparisonItem]:
    has_pricing = _has_explicit_test_pricing(request, raw_evidence)
    explicit_pricing = parse_explicit_test_pricing(request, raw_evidence)
    schedule = parse_test_schedule_feasibility(
        request,
        raw_evidence,
        available_for_test_usd=round(float(unallocated), 2),
    )
    out: list[ComparisonItem] = []
    for c in comparisons:
        data = c.model_dump(mode="python")
        if data.get("status") == "analyzed":
            data["estimated_cost_usd"] = None
            data["available_for_test_usd"] = None
            data["fits_budget"] = None
            data["fits_deadline"] = None
        else:
            est = data.get("estimated_cost_usd")
            matched_slot: dict[str, Any] | None = None
            if schedule is not None and schedule.get("slots"):
                slots = schedule["slots"]
                if est is not None and float(est) > 0:
                    for s in slots:
                        if abs(float(s["estimated_cost_usd"]) - float(est)) <= 0.01:
                            matched_slot = s
                            break
                if matched_slot is None:
                    matched_slot = schedule.get("recommended_slot")

            if explicit_pricing is not None:
                expected_cost = float(explicit_pricing["estimated_cost_usd"])
                if est is None or float(est) <= 0 or abs(float(est) - expected_cost) > 0.01:
                    est = expected_cost
                avail = round(float(unallocated), 2)
                data["estimated_cost_usd"] = round(float(est), 2)
                data["available_for_test_usd"] = avail
                data["fits_budget"] = (avail + 0.01) >= float(est)
            elif matched_slot is not None and float(matched_slot.get("estimated_cost_usd") or 0) > 0:
                slot_cost = round(float(matched_slot["estimated_cost_usd"]), 2)
                avail = round(float(unallocated), 2)
                data["estimated_cost_usd"] = slot_cost
                data["available_for_test_usd"] = avail
                data["fits_budget"] = (avail + 0.01) >= slot_cost
            elif not has_pricing or est is None or float(est) <= 0:
                data["estimated_cost_usd"] = None
                data["available_for_test_usd"] = None
                data["fits_budget"] = None
            else:
                avail = round(float(unallocated), 2)
                data["estimated_cost_usd"] = round(float(est), 2)
                data["available_for_test_usd"] = avail
                data["fits_budget"] = (avail + 0.01) >= float(est)

            # Deterministic fits_deadline: only set when the request states an explicit test
            # deadline AND a deterministic schedule can be computed from evidence.
            if matched_slot is not None and matched_slot.get("fits_deadline") is not None:
                data["fits_deadline"] = bool(matched_slot["fits_deadline"])
            else:
                data["fits_deadline"] = None
        out.append(ComparisonItem(**data))
    return out


def _parse_plan_from_text(
    text: str,
    request: dict[str, Any],
    fallback_plan: CasePlan,
    raw_evidence: dict[str, Any] | None = None,
) -> tuple[CasePlan | None, str | None]:
    """Parse strict JSON into CasePlan, filling omitted fields from deterministic fallback."""
    data = _extract_json_object(text)
    if data is None:
        return None, "Model output did not contain a valid JSON object."

    budget = float(request.get("budget_usd") or 0.0)

    # Allocations
    has_alloc, raw_alloc = _get_field(data, "allocations", "allocations_json")
    if has_alloc:
        alloc_list = _decode_list_field(raw_alloc)
        if alloc_list is None:
            return None, "Field 'allocations' could not be decoded as a JSON array."
        try:
            allocations = [AllocationItem(**_normalize_scope(item)) for item in alloc_list]
        except (ValidationError, TypeError, AttributeError) as exc:
            return None, f"Invalid allocations entry: {exc}"
    else:
        allocations = list(fallback_plan.allocations)

    # Unallocated budget
    if "unallocated_budget_usd" in data and data["unallocated_budget_usd"] is not None:
        try:
            unallocated = float(data["unallocated_budget_usd"])
        except (TypeError, ValueError) as exc:
            return None, f"Invalid unallocated_budget_usd: {exc}"
    else:
        unallocated = round(budget - sum(float(a.allocation_usd) for a in allocations), 2)

    # Decision metrics: deterministic Accountant metrics are authoritative; if the model omits
    # decision_metrics (preferred), use all fallback metrics. If the model returns a partial list,
    # preserve exact Accountant metrics for any missing eligible pairs while keeping model values
    # on pairs it explicitly returned (so verifier catches intentional mismatches).
    has_dm, raw_dm = _get_field(data, "decision_metrics", "decision_metrics_json")
    if has_dm:
        dm_list = _decode_list_field(raw_dm)
        if dm_list is None:
            return None, "Field 'decision_metrics' could not be decoded as a JSON array."
        try:
            parsed_dms = [DecisionMetricItem(**_normalize_scope(item)) for item in dm_list]
        except (ValidationError, TypeError, AttributeError) as exc:
            return None, f"Invalid decision_metrics entry: {exc}"
        if not parsed_dms:
            decision_metrics = list(fallback_plan.decision_metrics)
        else:
            seen_pairs = {(d.ad_variant_id, d.scope.scope_id) for d in parsed_dms}
            decision_metrics = list(parsed_dms)
            for fb_dm in fallback_plan.decision_metrics:
                if (fb_dm.ad_variant_id, fb_dm.scope.scope_id) not in seen_pairs:
                    decision_metrics.append(fb_dm)
    else:
        decision_metrics = list(fallback_plan.decision_metrics)

    # Creative recommendations
    has_cr, raw_cr = _get_field(data, "creative_recommendations", "creative_recommendations_json")
    if has_cr:
        cr_list = _decode_list_field(raw_cr)
        if cr_list is None:
            return None, "Field 'creative_recommendations' could not be decoded as a JSON array."
        try:
            creative_recs = [CreativeRecommendation(**item) for item in cr_list]
        except (ValidationError, TypeError, AttributeError) as exc:
            return None, f"Invalid creative_recommendations entry: {exc}"
    else:
        creative_recs = []

    # Comparisons
    visible_ab = _visible_ab_tests(request, raw_evidence, fallback_plan.comparisons)
    future_comp_ids = _future_ab_comparison_ids(request, raw_evidence)
    fallback_analyzed_by_id = {
        c.comparison_id: c
        for c in fallback_plan.comparisons
        if c.status == "analyzed" and c.comparison_id
    }
    ab_arms_map = _extract_ab_arms_by_comp(visible_ab)

    has_cmp, raw_cmp = _get_field(data, "comparisons", "comparisons_json")
    if has_cmp:
        cmp_list = _decode_list_field(raw_cmp)
        if cmp_list is None:
            return None, "Field 'comparisons' could not be decoded as a JSON array."
        try:
            normalized_items = [
                ComparisonItem(
                    **_normalize_comparison(
                        item, ab_tests=visible_ab, future_comp_ids=future_comp_ids
                    )
                )
                for item in cmp_list
            ]
        except (ValidationError, TypeError, AttributeError) as exc:
            return None, f"Invalid comparisons entry: {exc}"

        # Deduplicate analyzed comparisons by comparison_id and backfill missing descriptive fields
        comparisons = []
        seen_analyzed_ids: set[str] = set()
        for comp in normalized_items:
            if comp.status == "analyzed" and comp.comparison_id:
                if comp.comparison_id in seen_analyzed_ids:
                    continue
                seen_analyzed_ids.add(comp.comparison_id)
                fb_c = fallback_analyzed_by_id.get(comp.comparison_id)
                if fb_c is not None:
                    updates: dict[str, Any] = {}
                    if not comp.varied:
                        updates["varied"] = fb_c.varied
                    if not comp.held_fixed:
                        updates["held_fixed"] = fb_c.held_fixed
                    if not (comp.finding or "").strip():
                        updates["finding"] = fb_c.finding
                    if updates:
                        comp = comp.model_copy(update=updates)
            comparisons.append(comp)

        # Preserve every cutoff-visible ab_tests entry
        existing_comp_ids = {c.comparison_id for c in comparisons if c.comparison_id}
        missing_analyzed: list[ComparisonItem] = []
        for fb_c in fallback_plan.comparisons:
            if (
                fb_c.status == "analyzed"
                and fb_c.comparison_id
                and fb_c.comparison_id not in existing_comp_ids
            ):
                missing_analyzed.append(fb_c)
                existing_comp_ids.add(fb_c.comparison_id)
        for cid, arm_ids in ab_arms_map.items():
            if cid not in existing_comp_ids:
                missing_analyzed.append(
                    ComparisonItem(
                        status="analyzed",
                        comparison_id=cid,
                        arms=list(arm_ids),
                        varied=["ad variant"],
                        held_fixed=["audience", "placement"],
                        finding=f"Recorded completed A/B comparison {cid} with arms {', '.join(arm_ids)}.",
                    )
                )
                existing_comp_ids.add(cid)
        if missing_analyzed:
            comparisons = missing_analyzed + comparisons
    else:
        comparisons = list(fallback_plan.comparisons)

    # Evidence refs
    has_ev, raw_ev = _get_field(data, "evidence_refs", "evidence_refs_json")
    if has_ev:
        ev_list = _decode_list_field(raw_ev)
        if ev_list is None:
            return None, "Field 'evidence_refs' could not be decoded as a JSON array."
        try:
            evidence_refs = [EvidenceRef(**item) for item in ev_list]
        except (ValidationError, TypeError, AttributeError) as exc:
            return None, f"Invalid evidence_refs entry: {exc}"
    else:
        evidence_refs = list(fallback_plan.evidence_refs)

    # Rationale
    raw_rationale = data.get("rationale")
    if isinstance(raw_rationale, str) and raw_rationale.strip():
        rationale = raw_rationale.strip()
    else:
        rationale = fallback_plan.rationale

    comparisons = _reconcile_comparisons_feasibility(
        comparisons, request, raw_evidence or {}, unallocated
    )

    try:
        plan = CasePlan(
            case_id=request["case_id"],
            allocations=allocations,
            unallocated_budget_usd=unallocated,
            decision_metrics=decision_metrics,
            creative_recommendations=creative_recs,
            comparisons=comparisons,
            evidence_refs=evidence_refs,
            rationale=rationale,
        )
    except ValidationError as exc:
        return None, f"CasePlan validation failed: {exc}"
    return plan, None


def _build_dossier_prompt(
    request: dict[str, Any],
    raw_evidence: dict[str, Any],
    metrics: list[dict[str, Any]],
    baseline_allocation: dict[str, Any],
    ab_tests: list[dict[str, Any]],
    retrieved_source_ids: list[str],
    prose_constraints: dict[str, Any] | None = None,
    inspected_creatives: dict[str, Any] | None = None,
    creative_approval_verdicts: dict[str, Any] | None = None,
) -> str:
    """Serialize the cutoff-verified Evidence Dossier and baseline into a Strategist user prompt."""
    deliveries_compact = [
        {
            "delivery_id": d["delivery_id"],
            "scope_id": d["scope_id"],
            "ad_id": d["ad_id"],
            "delivery_date": d["delivery_date"],
            "spend_usd": d.get("spend_usd"),
            "impressions": d.get("impressions"),
            "clicks": d.get("clicks"),
            "ad_copy": d.get("ad_copy"),
            "cta": d.get("cta"),
            "media_path": d.get("media_path"),
            "brand": d.get("brand"),
        }
        for d in raw_evidence.get("deliveries", [])
    ]
    metrics_compact = [
        {
            "ad_variant_id": m["ad_variant_id"],
            "scope": m["scope"],
            "spend_usd": m.get("spend_usd"),
            "qualifying_outcomes": m.get("qualifying_outcomes"),
            "primary": m["primary"],
            "secondary": m["secondary"],
            "delivery_ids": m.get("delivery_ids", []),
            "evidence_ids": m.get("evidence_ids", []),
            "secondary_windows": m.get("secondary_windows", []),
            "pending_settles_on": m.get("pending_settles_on", []),
            **(
                {
                    "bounded_pending_authorized": m["bounded_pending_authorized"],
                    "bounded_pending_details": m.get("bounded_pending_details"),
                }
                if m.get("bounded_pending_authorized") is not None
                else {}
            ),
        }
        for m in metrics
    ]
    peer_summary = [
        {
            "ad_id": p["ad_id"],
            "brand": p.get("brand"),
            "ad_copy": p.get("ad_copy"),
            "cta": p.get("cta"),
            "media_path": p.get("media_path"),
            "deliveries_count": len(p.get("deliveries", [])),
        }
        for p in raw_evidence.get("peer_ads", [])
    ]
    dossier: dict[str, Any] = {
        "request": request,
        "campaign_brief": {
            "brief_path": raw_evidence.get("brief_path", ""),
            "brief_text": raw_evidence.get("brief_text", ""),
        },
        "scopes": raw_evidence.get("scopes", []),
        "deliveries": deliveries_compact,
        "active_ad_limits": raw_evidence.get("visible_limit_notes", []),
        "computed_decision_metrics": metrics_compact,
        "baseline_allocation": baseline_allocation,
        "ab_tests_evaluated": ab_tests,
        "video_segments": raw_evidence.get("video_segments", {}),
        "peer_ads_summary": peer_summary,
        "allowed_source_ids": retrieved_source_ids,
    }
    if prose_constraints:
        dossier["extracted_prose_constraints"] = prose_constraints
    if inspected_creatives:
        dossier["inspected_creatives"] = inspected_creatives
    if creative_approval_verdicts:
        dossier["creative_approval_verdicts"] = creative_approval_verdicts

    gate_note = ""
    if creative_approval_verdicts:
        gate_note = (
            "- CREATIVE APPROVAL GATE ALREADY APPLIED: `creative_approval_verdicts` lists the "
            "per-ad compliance verdicts grounded in `inspected_creatives`, and `baseline_allocation` "
            "has ALREADY been recomputed deterministically via `solve_allocation_tool(exclude_ads=...)` "
            "to exclude every `approved: false` ad. Keep those exact allocations, explain every "
            "approved/excluded ad with its cited visual/copy/timestamp evidence in `rationale`, and "
            "do NOT fund any ad marked `approved: false`.\n"
        )

    return (
        "Analyze the verified as_of Evidence Dossier below and produce the final campaign plan.\n"
        "EFFICIENCY & COMPLETENESS RULES:\n"
        + gate_note
        + "- `baseline_allocation` was ALREADY computed deterministically from numeric spend caps, "
        "shared multi-ad caps, bounded-pending worst-case checks, capacity limits, and primary/secondary "
        "guardrails; if a metric has `bounded_pending_authorized: true`, it ALREADY cleared the worst-case "
        "bound — do NOT exclude it! However, `baseline_allocation` does NOT check qualitative creative, "
        "visual, framing, copy, CTA, or playback-window approval rules.\n"
        "- VISUAL / CREATIVE PLACEMENT APPROVAL CHECK: Whenever `active_ad_limits.reason` or "
        "`request.question` states a visual, framing, SKU/finish, copy, language, CTA, or "
        "playback-window approval requirement, compare EVERY candidate ad against "
        "`inspected_creatives` (empty `media_path` = text-only ad) + `deliveries[].ad_copy` + "
        "`deliveries[].cta` + `video_segments` (played window), and call "
        "`solve_allocation_tool(exclude_ads=[...])` for ANY disqualified ad!\n"
        "- When `inspected_creatives` is already provided in the dossier, use it directly before "
        "making extra `inspect_creative_tool` calls; DO NOT call `inspect_creative_tool` unless "
        "an ad or peer creative is missing from `inspected_creatives` and the request asks about "
        "a creative, video, timestamp, opening shot, image, copy, language, or creative edit/brief.\n"
        "- OMIT `decision_metrics` from your JSON response (our deterministic Accountant automatically "
        "populates all exact verified `decision_metrics`) UNLESS you must include a `projected` forecast.\n"
        "- Only call `calc_test_feasibility_tool`, `math_scratchpad_tool`, or `get_peer_ads_tool` when "
        "the request explicitly calls for test feasibility, word-problem arithmetic, or peer benchmarks.\n"
        "- MANDATORY CREATIVE & A/B POPULATING: Whenever the request asks for a creative edit, opening-shot "
        "cut, copy/headline/CTA rewrite, peer angle adaptation, new creative brief, visual approval guidance, "
        "OR a controlled/future/two-arm test of a creative element, populate BOTH `creative_recommendations` "
        "(with `ad_variant_id` or null for new creative, `element`, `proposed_change`, `reference` citing "
        "exact timestamp/copy/visual detail, `reason`, `source_id`) AND a `status: \"proposed\"` entry in "
        "`comparisons` (with `comparison_id: null`, `arms` as 2 short strings, `varied`, `held_fixed`, "
        "`decision_rule`, plus `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, and "
        "`fits_deadline` whenever the request or active ad limits mention test prices or test deadlines). "
        "If `ab_tests_evaluated` is non-empty, ALSO include a `status: \"analyzed\"` entry locking "
        "`comparison_id` and `arms` to the exact recorded `arm_id` strings (e.g. [\"arm_01\",\"arm_02\"]) "
        "from `ab_tests_evaluated`, with `varied`, `held_fixed`, and `finding`.\n\n"
        "Return ONLY a single valid JSON object (no markdown commentary outside the JSON) with keys:\n"
        '  "allocations": [{"ad_variant_id": "...", "scope": {"scope_id": "..."}, "allocation_usd": 0}],\n'
        '  "unallocated_budget_usd": 0,\n'
        '  "creative_recommendations": [{"ad_variant_id": "ad_X or null", "element": "...", '
        '"proposed_change": "...", "reference": "timestamp/copy/visual", "reason": "...", "source_id": "..."}],\n'
        '  "comparisons": [{"status": "analyzed|proposed", "comparison_id": "ab-test_X or null", '
        '"arms": ["arm A", "arm B"], "varied": ["..."], "held_fixed": ["..."], "finding": "...", '
        '"decision_rule": "..."}],\n'
        '  (ONLY add "estimated_cost_usd", "available_for_test_usd" [= unallocated_budget_usd], '
        '"fits_budget", and "fits_deadline" on a "proposed" test when the request/limits explicitly '
        'give test prices or a test deadline; OMIT them otherwise.)\n'
        '  "evidence_refs": [{"source_id": "...", "detail": "..."}],\n'
        '  "rationale": "..."\n\n'
        "EVIDENCE DOSSIER (JSON):\n"
        + json.dumps(dossier, ensure_ascii=False, indent=2)
    )


_CHECKLIST_CREATIVE_REC_RE = re.compile(
    r"creative[\s-]+edit"
    r"|next\s+edit"
    r"|opening[\s-]+shot"
    r"|opening\s+edit"
    r"|\btimestamps?\b"
    r"|propose\s+(?:a|an|one)\s+(?:[a-z0-9-]+\s+){0,3}(?:a/b\s+test|test|edit|follow-up)"
    r"|design\s+(?:a|an)\s+(?:test|comparison)"
    r"|recommend\s+(?:a|an|one)\s+(?:[a-z0-9-]+\s+){0,3}(?:test|edit|recommendation)"
    r"|draft\s+(?:a|an)\s+controlled\s+test"
    r"|sketch\s+(?:the\s+)?two-arm"
    r"|what\s+a/b\s+test"
    r"|clean\s+next\s+test"
    r"|controlled\s+follow-up"
    r"|specify\s+(?:a|the)\s+follow-up"
    r"|write\s+a\s+testable\s+sentence"
    r"|suggest\s+one\s+wording\s+change"
    r"|a/b\s+design"
    r"|opening-copy\s+test"
    r"|model-check\s+opening\s+test"
    r"|earlier\s+prompt"
    r"|what\s+(?:exactly\s+)?should\s+(?:we\s+)?(?:keep\s+visible|stay)"
    r"|what\s+should\s+remain\s+in\s+the\s+artwork"
    r"|what\s+exact\s+cue\s+belongs"
    r"|what\s+must\s+be\s+displayed"
    r"|say\s+what\s+the\s+.*\s+need\s+to\s+retain"
    r"|tell\s+the\s+designer\s+what\s+to\s+preserve"
    r"|what\s+visual\s+element\s+should\s+carry\s+over"
    r"|cite\s+the\s+specific\s+timestamp,\s+image\s+detail,\s+or\s+line\s+of\s+copy",
    re.I,
)
_CHECKLIST_PROPOSED_CMP_RE = re.compile(
    r"(?:propose|design|recommend|draft|sketch|specify)\s+(?:a|an|one|the)\s+(?:[a-z0-9-]+\s+){0,4}(?:a/b\s+test|split\s+test|test\b|comparison\b|follow-up\b)"
    r"|what\s+a/b\s+test"
    r"|clean\s+next\s+test"
    r"|controlled\s+follow-up"
    r"|separate\s+test\s+slot"
    r"|price\s+the\s+(?:london|new\s+york|[a-z]+\s+)?(?:video\s+)?(?:experiment|test)"
    r"|a/b\s+design"
    r"|opening-copy\s+test"
    r"|model-check\s+opening\s+test"
    r"|justify\s+switching"
    r"|future\s+test"
    r"|2-arm\s+test"
    r"|two-arm\s+[\w-]*test"
    r"|give\s+a\s+clean\s+comparison\s+if\s+needed",
    re.I,
)
_CHECKLIST_TIMESTAMP_RE = re.compile(
    r"\btimestamps?\b|\bopening[\s-]+shot\b|\bopening\s+edit\b",
    re.I,
)
_CHECKLIST_TEST_PRICE_RE = re.compile(
    r"per[\s-]arm|for\s+each\s+arm|media\s+per\s+arm|setup\s+fee|readout\s+setup"
    r"|shortfall\s+against|room\s+remains\s+above\s+the\s+experiment"
    r"|price\s+the\s+(?:london|new\s+york|[a-z]+\s+)?(?:video\s+)?(?:experiment|test)"
    r"|signed\s+(?:new\s+york\s+placement\s+quote|test\s+inventory)"
    r"|approved\s+slot\s+quotes",
    re.I,
)
_CHECKLIST_VISUAL_APPROVAL_RE = re.compile(
    r"trafficking\s+handoff"
    r"|placement\s+approval\s+requires"
    r"|placement\s+review"
    r"|check\s+the\s+media\s+as\s+served"
    r"|outside\s+(?:the\s+placement|this\s+booking|this\s+slot|its\s+clearance)"
    r"|not\s+approved\s+for\s+(?:this\s+reservation|this\s+flight|this\s+placement|this\s+slot)"
    r"|does\s+not\s+satisfy\s+this\s+placement"
    r"|(?:artwork|still|card|creative|asset)\s+must\s+(?:visibly\s+|explicitly\s+)?(?:show|use)"
    r"|matching\s+image"
    r"|portion\s+(?:that\s+actually\s+ran|viewers\s+saw)"
    r"|footage\s+that\s+actually\s+played"
    r"|compare\s+the\s+video\s+viewers"
    r"|(?:video\s+|served\s+)?playback\s+window"
    r"|match\s+the\s+current\s+handoff"
    r"|check\s+the\s+(?:signed\s+render|current\s+sign-off|address\s+visible)"
    r"|compare\s+the\s+copy\s+and\s+artwork"
    r"|framing\s+of\s+the\s+actual"
    r"|caption-only\s+placement"
    r"|signed\s+(?:storefront\s+artwork\s+clearance|creative\s+and\s+destination\s+conditions|placement\s+note)"
    r"|excluded\s+from\s+this\s+placement"
    r"|cannot\s+fill\s+this\s+(?:reservation|slot)",
    re.I,
)
_VISUAL_APPROVAL_RATIONALE_RE = re.compile(
    r"\b(visual|artwork|image|still|clip|video|playback\s+window|served\s+window|cta|"
    r"caption|copy|crop|excluded|disqualif|approved|cleared|handoff|sign-off|render|text-only)\b",
    re.I,
)


def build_case_checklist(
    request: dict[str, Any],
    raw_evidence: dict[str, Any] | None = None,
) -> dict[str, bool]:
    """Derive a per-case completeness checklist from request['question'] (and active limits if given)."""
    question = str((request or {}).get("question") or "")
    reasons = " ".join(_iter_active_limit_reasons(request, raw_evidence))
    combined = f"{question}\n{reasons}".strip()

    explicit_pricing = parse_explicit_test_pricing(request, raw_evidence)
    needs_test_pricing = bool(
        explicit_pricing is not None
        or _CHECKLIST_TEST_PRICE_RE.search(question)
        or (reasons and _CHECKLIST_TEST_PRICE_RE.search(reasons))
    )
    needs_visual_approval = bool(combined and _CHECKLIST_VISUAL_APPROVAL_RE.search(combined))
    needs_creative_rec = bool(_CHECKLIST_CREATIVE_REC_RE.search(question))
    needs_proposed_comparison = bool(_CHECKLIST_PROPOSED_CMP_RE.search(question))

    return {
        "needs_creative_rec": needs_creative_rec,
        "needs_proposed_comparison": needs_proposed_comparison,
        "needs_test_pricing": needs_test_pricing,
        "needs_visual_approval": needs_visual_approval,
    }


def _has_ad_or_scope_exclusion_call(tool_calls: list[dict[str, Any]]) -> bool:
    for call in tool_calls:
        if call.get("name") != "solve_allocation_tool":
            continue
        args = call.get("args") or {}
        if args.get("exclude_ads") or args.get("exclude_scopes"):
            return True
    return False


def find_missing_checklist_items(
    plan: CasePlan,
    checklist: dict[str, bool],
    request: dict[str, Any],
    tool_calls: list[dict[str, Any]],
) -> list[tuple[str, str]]:
    """Return (checklist_key, repair_instruction) for each missed concrete checklist item."""
    question = str((request or {}).get("question") or "")
    missing: list[tuple[str, str]] = []

    if checklist.get("needs_creative_rec"):
        needs_ref = bool(_CHECKLIST_TIMESTAMP_RE.search(question))
        if not plan.creative_recommendations:
            missing.append(
                (
                    "needs_creative_rec",
                    "Populate `creative_recommendations` with at least one concrete item "
                    "(`ad_variant_id`, `element`, `proposed_change`, `reference` citing the exact "
                    "timestamp/visual/copy detail, `reason`, `source_id`).",
                )
            )
        elif needs_ref and all(not (c.reference or "").strip() for c in plan.creative_recommendations):
            missing.append(
                (
                    "needs_creative_rec",
                    "Populate `reference` on `creative_recommendations` with the exact timestamp "
                    "or shot detail from the dossier/media inspection.",
                )
            )

    proposed_comps = [c for c in plan.comparisons if c.status == "proposed"]
    if checklist.get("needs_proposed_comparison") and not proposed_comps:
        missing.append(
            (
                "needs_proposed_comparison",
                "Add a `status: \"proposed\"` comparison entry in `comparisons` with "
                "`comparison_id: null`, 2 short `arms`, single `varied` element, `held_fixed`, "
                "and `decision_rule`.",
            )
        )

    if checklist.get("needs_test_pricing"):
        has_priced_proposed = any(
            c.estimated_cost_usd is not None and c.fits_budget is not None for c in proposed_comps
        )
        if not has_priced_proposed:
            missing.append(
                (
                    "needs_test_pricing",
                    "Populate `estimated_cost_usd`, `available_for_test_usd`, and `fits_budget` "
                    "(calling `calc_test_feasibility_tool` if needed) on the `status: \"proposed\"` comparison.",
                )
            )

    if checklist.get("needs_visual_approval"):
        has_excl = _has_ad_or_scope_exclusion_call(tool_calls)
        has_blocked_alloc = not plan.allocations
        has_visual_rationale = bool(_VISUAL_APPROVAL_RATIONALE_RE.search(plan.rationale or ""))
        if not (has_excl or has_blocked_alloc or (plan.creative_recommendations and has_visual_rationale)):
            missing.append(
                (
                    "needs_visual_approval",
                    "Compare EVERY candidate ad against `inspected_creatives` + `ad_copy` + `cta` + "
                    "`video_segments` against the placement approval rules, call "
                    "`solve_allocation_tool(exclude_ads=[...])` for any disqualified ad, and document "
                    "the placement approval finding in `creative_recommendations` and `rationale`.",
                )
            )

    return missing


def _build_checklist_repair_prompt(
    base_prompt: str,
    previous_output: str,
    missing_items: list[tuple[str, str]],
) -> str:
    lines = [f"- [{key}] {desc}" for key, desc in missing_items]
    snippet = (previous_output or "").strip()
    if len(snippet) > 4000:
        snippet = snippet[:4000] + "\n...[truncated]..."
    return (
        f"{base_prompt}\n\n"
        "=== TARGETED CHECKLIST REPAIR (missing required item(s)) ===\n"
        "Your previous JSON passed schema/metric checks, but missed ONLY the following item(s):\n"
        + "\n".join(lines)
        + "\n\nPrevious JSON output:\n"
        + (snippet or "(empty output)")
        + "\n\nFix ONLY the missing item(s) listed above while keeping all valid fields intact. "
        "Call tools if needed, and return ONLY the corrected valid JSON object."
    )


def _build_repair_prompt(
    base_prompt: str,
    previous_output: str,
    verification: VerificationResult,
) -> str:
    feedback_lines: list[str] = []
    if verification.hard_errors:
        feedback_lines.append("HARD ERRORS (must fix all):")
        for err in verification.hard_errors:
            feedback_lines.append(f"- {err}")
    if verification.warnings:
        feedback_lines.append("WARNINGS / PROSE SMELL-TESTS (must address all):")
        for warn in verification.warnings:
            feedback_lines.append(f"- {warn}")

    snippet = (previous_output or "").strip()
    if len(snippet) > 4000:
        snippet = snippet[:4000] + "\n...[truncated]..."

    return (
        f"{base_prompt}\n\n"
        "=== VERIFICATION FEEDBACK FROM PREVIOUS ATTEMPT ===\n"
        + "\n".join(feedback_lines)
        + "\n\nPrevious output that failed verification:\n"
        + (snippet or "(empty output)")
        + "\n\nFix every hard error and warning listed above. Call tools if needed, and return ONLY "
        "the corrected valid JSON object."
    )


def _verification_rank(v: VerificationResult, missing_count: int = 0) -> tuple[int, int, int, int]:
    return (0 if v.passed else 1, len(v.hard_errors), missing_count, len(v.warnings))


_ALLOCATION_OVERRIDE_KEYS: tuple[str, ...] = (
    "exclude_scopes",
    "exclude_ads",
    "extra_scope_caps",
    "extra_ad_caps",
)


def _has_allocation_override_tool_call(tool_calls: list[dict[str, Any]]) -> bool:
    """Return True if any solve_allocation_tool call passed a non-empty override."""
    for call in tool_calls:
        if call.get("name") != "solve_allocation_tool":
            continue
        args = call.get("args") or {}
        if any(bool(args.get(key)) for key in _ALLOCATION_OVERRIDE_KEYS):
            return True
    return False


def _allocations_signature(
    allocs: list[AllocationItem] | list[dict[str, Any]],
) -> list[tuple[str, str, float]]:
    sig: list[tuple[str, str, float]] = []
    for a in allocs:
        if isinstance(a, AllocationItem):
            sig.append((a.ad_variant_id, a.scope.scope_id, round(float(a.allocation_usd), 2)))
        else:
            scope = a.get("scope") or {}
            scope_id = scope.get("scope_id") if isinstance(scope, dict) else str(scope)
            sig.append((str(a["ad_variant_id"]), str(scope_id), round(float(a["allocation_usd"]), 2)))
    return sorted(sig)


def _restore_baseline_allocations(
    plan: CasePlan,
    baseline_allocation: dict[str, Any],
    budget_usd: float,
) -> CasePlan:
    baseline_items = [
        AllocationItem(
            ad_variant_id=a["ad_variant_id"],
            scope=ScopeRef(scope_id=a["scope"]["scope_id"]),
            allocation_usd=float(a["allocation_usd"]),
        )
        for a in baseline_allocation.get("allocations", [])
    ]
    baseline_unallocated = float(baseline_allocation.get("unallocated_budget_usd", budget_usd))
    return plan.model_copy(
        update={
            "allocations": baseline_items,
            "unallocated_budget_usd": baseline_unallocated,
        }
    )


def _build_creative_approval_payload(
    request: dict[str, Any],
    raw_evidence: dict[str, Any],
    metrics: list[dict[str, Any]],
    inspected_creatives: dict[str, Any],
) -> dict[str, Any] | None:
    """Build compact grounded payload for per-ad creative/visual/copy/language compliance review."""
    if not inspected_creatives:
        return None

    scope_lang_by_id: dict[str, str | None] = {
        str(s.get("scope_id")): s.get("language")
        for s in raw_evidence.get("scopes", [])
        if s.get("scope_id")
    }
    copy_by_ad: dict[str, dict[str, Any]] = {}
    langs_by_ad: dict[str, set[str]] = {}
    for d in raw_evidence.get("deliveries", []):
        ad_id = str(d.get("ad_id") or "")
        if not ad_id:
            continue
        if ad_id not in copy_by_ad:
            copy_by_ad[ad_id] = {
                "ad_copy": d.get("ad_copy"),
                "cta": d.get("cta"),
                "media_path": d.get("media_path"),
            }
        lang = scope_lang_by_id.get(str(d.get("scope_id") or ""))
        if lang:
            langs_by_ad.setdefault(ad_id, set()).add(str(lang))

    for m in metrics:
        ad_id = str(m.get("ad_variant_id") or "")
        lang = scope_lang_by_id.get(str((m.get("scope") or {}).get("scope_id") or ""))
        if ad_id and lang:
            langs_by_ad.setdefault(ad_id, set()).add(str(lang))

    candidates: list[dict[str, Any]] = []
    for ad_id, info in sorted(inspected_creatives.items()):
        if not isinstance(info, dict):
            continue
        meta = copy_by_ad.get(ad_id, {})
        candidates.append(
            {
                "ad_variant_id": ad_id,
                "ad_copy": info.get("ad_copy") if info.get("ad_copy") is not None else meta.get("ad_copy"),
                "cta": info.get("cta") if info.get("cta") is not None else meta.get("cta"),
                "media_path": info.get("media_path") if info.get("media_path") is not None else meta.get("media_path"),
                "scope_languages": sorted(langs_by_ad.get(ad_id, set())),
                "played_window_sec": info.get("played_window_sec"),
                "inspected_creative": info.get("inspection") or info.get("inspected_creative") or info,
            }
        )
    if not candidates:
        return None

    limit_notes = [
        {
            "limit_id": n.get("limit_id"),
            "ad_id": n.get("ad_id"),
            "reported_on": n.get("reported_on"),
            "effective_on": n.get("effective_on"),
            "reason": n.get("reason"),
        }
        for n in raw_evidence.get("visible_limit_notes", [])
    ]
    return {
        "case_id": request.get("case_id"),
        "as_of": request.get("as_of"),
        "question": request.get("question"),
        "brief_text": raw_evidence.get("brief_text", ""),
        "active_limit_notes": limit_notes,
        "candidates": candidates,
    }


def run_creative_approval_gate(
    client: Any,
    config: Config,
    request: dict[str, Any],
    raw_evidence: dict[str, Any],
    metrics: list[dict[str, Any]],
    inspected_creatives: dict[str, Any],
) -> tuple[dict[str, Any] | None, UsageRecord | None]:
    """Run one structured per-ad creative compliance check on STRONG_MODEL.

    Returns (verdicts_dict, usage_record) or (None, None) if not applicable or unparseable.
    """
    if client is None or not hasattr(client, "generate"):
        return None, None
    payload = _build_creative_approval_payload(request, raw_evidence, metrics, inspected_creatives)
    if payload is None:
        return None, None

    candidate_ids = {c["ad_variant_id"] for c in payload["candidates"]}
    prompt_text = (
        DEFAULT_CREATIVE_APPROVAL_PROMPT_PATH.read_text(encoding="utf-8").strip()
        if DEFAULT_CREATIVE_APPROVAL_PROMPT_PATH.exists()
        else (
            "Evaluate each candidate ad against the creative/placement requirements and return JSON: "
            '{"requirement_summary":"...","approvals":[{"ad_variant_id":"...","approved":true,"reason":"...","cited_evidence":[]}]}'
        )
    )
    user_content = (
        "Review every candidate ad below against the active creative, placement, visual, copy, "
        "played-window, CTA, and language requirements and return ONLY the JSON verdicts.\n\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
    )
    model_name = config.creative_gate_model or config.strong_model or config.fast_model
    try:
        resp = client.generate(
            user_content,
            stage="creative_gate",
            model=model_name,
            system_instruction=prompt_text,
            response_mime_type="application/json",
            temperature=0.0,
            case_id=request.get("case_id"),
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("%s: creative approval gate failed: %s", request.get("case_id"), exc)
        return None, None

    parsed = _extract_json_object(getattr(resp, "text", "") or "")
    usage_rec = getattr(resp, "usage", None)
    if not isinstance(parsed, dict) or not isinstance(parsed.get("approvals"), list):
        return None, usage_rec

    approvals: list[dict[str, Any]] = []
    seen_ads: set[str] = set()
    for item in parsed["approvals"]:
        if not isinstance(item, dict):
            continue
        ad_id = str(item.get("ad_variant_id") or item.get("ad_id") or "").strip()
        approved = item.get("approved")
        if ad_id not in candidate_ids or ad_id in seen_ads or not isinstance(approved, bool):
            continue
        seen_ads.add(ad_id)
        cited = item.get("cited_evidence")
        approvals.append(
            {
                "ad_variant_id": ad_id,
                "approved": approved,
                "reason": str(item.get("reason") or "").strip(),
                "cited_evidence": [str(x) for x in cited] if isinstance(cited, list) else [],
            }
        )

    if not approvals:
        return None, usage_rec

    excluded_ads = sorted(a["ad_variant_id"] for a in approvals if not a["approved"])
    approved_ads = sorted(a["ad_variant_id"] for a in approvals if a["approved"])
    return (
        {
            "requirement_summary": str(parsed.get("requirement_summary") or "").strip(),
            "model_used": model_name,
            "approvals": approvals,
            "approved_ads": approved_ads,
            "excluded_ads": excluded_ads,
        },
        usage_rec,
    )


# ---------------------------------------------------------------------------
# CampaignAgent
# ---------------------------------------------------------------------------


class CampaignAgent:
    """Single-loop adaptive Strategist agent with deterministic Accountant, Verifier, and Strong repair."""

    def __init__(
        self,
        config: Config,
        store: EvidenceStore,
        client: Any | None = None,
        media_inspector: Any | None = None,
        system_prompt_path: Path | None = None,
    ) -> None:
        self.config = config
        self.store = store
        self.client = client
        self.media_inspector = (
            media_inspector
            if media_inspector is not None
            else (MediaInspector(client=client) if client is not None else None)
        )
        self.system_prompt_path = system_prompt_path or DEFAULT_SYSTEM_PROMPT_PATH
        self._system_prompt = self._load_system_prompt()

    def _load_system_prompt(self) -> str:
        if self.system_prompt_path.exists():
            return self.system_prompt_path.read_text(encoding="utf-8").strip()
        return (
            "You are the Meridian Strategist. Use the verified as_of dossier and tools to return "
            "a strict JSON campaign plan."
        )

    def _snapshot_usage_ids(self) -> set[int]:
        if hasattr(self.client, "get_usage_records"):
            return {id(u) for u in self.client.get_usage_records()}
        return set()

    def _collect_case_usage(
        self,
        case_id: str,
        before_ids: set[int],
        direct_records: list[UsageRecord],
    ) -> list[UsageRecord]:
        merged: list[UsageRecord] = []
        seen: set[int] = set()
        if hasattr(self.client, "get_usage_records"):
            for rec in self.client.get_usage_records():
                rid = id(rec)
                if rid not in before_ids and rec.case_id == case_id and rid not in seen:
                    seen.add(rid)
                    merged.append(rec)
        for rec in direct_records:
            rid = id(rec)
            if rid not in seen:
                seen.add(rid)
                merged.append(rec)
        return merged

    def solve_case(self, request: dict[str, Any]) -> tuple[CasePlan, AgentTrace]:
        """Solve one marketing request end-to-end and return (CasePlan, AgentTrace)."""
        case_id = request["case_id"]
        before_usage_ids = self._snapshot_usage_ids()
        direct_usage: list[UsageRecord] = []

        # 1. Strict as_of evidence retrieval & deterministic Accountant baseline
        raw_evidence = self.store.get_case_raw_evidence(request)
        visible_source_ids = EvidenceStore.collect_visible_source_ids(request, raw_evidence)
        retrieved_source_ids = sorted(visible_source_ids)

        metrics = compute_decision_metrics(request, raw_evidence)
        ab_tests = evaluate_ab_tests(request, raw_evidence)

        # Deterministic offline mode (LLM_DISABLED=1 / --offline): 0 LLM calls, no API key needed
        if self.config.llm_disabled:
            baseline_allocation = solve_allocation(request, metrics, raw_evidence)
            final_plan = _build_fallback_plan(
                request=request,
                raw_evidence=raw_evidence,
                metrics=metrics,
                ab_tests=ab_tests,
                allocation_result=baseline_allocation,
                visible_source_ids=visible_source_ids,
            )
            final_verification = verify_case_plan(
                final_plan, request, raw_evidence, metrics, []
            )
            trace = AgentTrace(
                case_id=case_id,
                campaign_id=request["campaign_id"],
                as_of=request["as_of"],
                model_used="deterministic-offline",
                escalated=False,
                escalation_reason=None,
                attempts=0,
                retrieved_source_ids=retrieved_source_ids,
                tool_calls=[],
                baseline_allocation=baseline_allocation,
                verification=final_verification,
                usage_records=[],
                final_plan=final_plan,
            )
            return final_plan, trace

        # 2. Optional V1 Stage-1 prose constraint extractor
        prose_constraints: dict[str, Any] = {}
        if self.config.enable_stage1_extractor:
            prose_constraints = extract_prose_constraints(
                request, raw_evidence, self.client, self.config
            )

        baseline_allocation = solve_allocation(
            request,
            metrics,
            raw_evidence,
            exclude_scopes=prose_constraints.get("exclude_scopes") or None,
            exclude_ads=prose_constraints.get("exclude_ads") or None,
            extra_scope_caps=prose_constraints.get("extra_scope_caps") or None,
            extra_ad_caps=prose_constraints.get("extra_ad_caps") or None,
        )

        # 3. Initial model routing (FAST_MODEL default, STRONG_MODEL on complex/always_strong)
        pre_escalate, pre_reason = should_escalate(request, raw_evidence, None, self.config)
        if pre_escalate:
            stage = "strong"
            model_used = self.config.strong_model
            escalated = True
            escalation_reason: str | None = pre_reason
        else:
            stage = "fast"
            model_used = self.config.fast_model
            escalated = False
            escalation_reason = None

        # 4. Auto-inspect served creatives for visually-gated cases and prepare tools/prompt
        inspected_creatives: dict[str, Any] = {}
        if (
            not self.config.llm_disabled
            and self.media_inspector is not None
            and is_visually_gated_case(request, raw_evidence)
        ):
            inspect_case_fn = getattr(self.media_inspector, "inspect_case_media", None)
            try:
                if callable(inspect_case_fn):
                    kwargs: dict[str, Any] = {}
                    try:
                        sig = inspect.signature(inspect_case_fn)
                        if "case_id" in sig.parameters:
                            kwargs["case_id"] = case_id
                    except (TypeError, ValueError):
                        pass
                    raw_inspected = inspect_case_fn(raw_evidence, **kwargs)
                    if isinstance(raw_inspected, dict):
                        inspected_creatives = raw_inspected
                else:
                    inspected_creatives = inspect_case_creatives(
                        raw_evidence, self.media_inspector, case_id=case_id
                    )
            except Exception as exc:  # noqa: BLE001
                logger.warning("%s: auto media inspection failed: %s", case_id, exc)

        toolset = CaseToolset(
            request,
            raw_evidence,
            metrics,
            self.media_inspector,
            inspected_creatives=inspected_creatives or None,
        )

        checklist = build_case_checklist(request, raw_evidence)

        # 4b. Deterministic per-ad creative compliance gate -> solve_allocation_tool(exclude_ads=...)
        creative_approval_verdicts: dict[str, Any] | None = None
        if inspected_creatives and checklist.get("needs_visual_approval"):
            creative_approval_verdicts, gate_usage = run_creative_approval_gate(
                self.client,
                self.config,
                request,
                raw_evidence,
                metrics,
                inspected_creatives,
            )
            if gate_usage is not None:
                direct_usage.append(gate_usage)
            if creative_approval_verdicts is not None and creative_approval_verdicts["excluded_ads"]:
                merged_excl = sorted(
                    set(prose_constraints.get("exclude_ads") or [])
                    | set(creative_approval_verdicts["excluded_ads"])
                )
                baseline_allocation = toolset.solve_allocation_tool(
                    exclude_scopes=prose_constraints.get("exclude_scopes") or None,
                    exclude_ads=merged_excl,
                    extra_scope_caps=prose_constraints.get("extra_scope_caps") or None,
                    extra_ad_caps=prose_constraints.get("extra_ad_caps") or None,
                )

        tools = toolset.as_callables()
        tool_handlers = {fn.__name__: fn for fn in tools}

        base_prompt = _build_dossier_prompt(
            request=request,
            raw_evidence=raw_evidence,
            metrics=metrics,
            baseline_allocation=baseline_allocation,
            ab_tests=ab_tests,
            retrieved_source_ids=retrieved_source_ids,
            prose_constraints=prose_constraints or None,
            inspected_creatives=inspected_creatives or None,
            creative_approval_verdicts=creative_approval_verdicts,
        )

        # 5. Strategist generation + deterministic verifier & targeted checklist repair loop
        max_repairs = max(0, int(self.config.max_repair_retries))
        attempts = 0
        repairs_done = 0
        checklist_repair_done = False
        prompt = base_prompt

        best_plan: CasePlan | None = None
        best_verification: VerificationResult | None = None
        best_rank: tuple[int, int, int, int] | None = None

        while True:
            attempts += 1
            resp, _loop_calls, call_usage = self.client.generate_with_tools(
                prompt,
                tool_handlers=tool_handlers,
                tools=tools,
                stage=stage,
                model=model_used,
                system_instruction=self._system_prompt,
                case_id=case_id,
            )
            direct_usage.extend(call_usage)

            # Build fresh fallback referencing latest toolset allocation if the tool ran
            current_fallback = _build_fallback_plan(
                request=request,
                raw_evidence=raw_evidence,
                metrics=metrics,
                ab_tests=ab_tests,
                allocation_result=toolset.last_allocation or baseline_allocation,
                visible_source_ids=visible_source_ids,
            )

            parsed_plan, parse_error = _parse_plan_from_text(
                resp.text, request=request, fallback_plan=current_fallback, raw_evidence=raw_evidence
            )

            missing_items: list[tuple[str, str]] = []
            if parsed_plan is not None:
                # Guard against silent baseline drift when no solve_allocation_tool override was used.
                # When creative_approval_verdicts ran, baseline_allocation ALREADY includes the
                # deterministic exclude_ads solve, so enforce it unconditionally against LLM drift.
                gate_excluded = set(
                    (creative_approval_verdicts or {}).get("excluded_ads") or []
                )
                funds_gate_excluded = any(
                    a.ad_variant_id in gate_excluded for a in parsed_plan.allocations
                )
                alloc_drifted = _allocations_signature(parsed_plan.allocations) != _allocations_signature(
                    baseline_allocation.get("allocations", [])
                )
                if funds_gate_excluded or (
                    alloc_drifted
                    and (
                        creative_approval_verdicts is not None
                        or (
                            not checklist.get("needs_visual_approval")
                            and not _has_allocation_override_tool_call(toolset.tool_calls)
                        )
                    )
                ):
                    logger.info(
                        "%s: restoring deterministic baseline allocations (creative_gate=%s, funds_excluded=%s)",
                        case_id,
                        creative_approval_verdicts is not None,
                        funds_gate_excluded,
                    )
                    parsed_plan = _restore_baseline_allocations(
                        parsed_plan, baseline_allocation, float(request.get("budget_usd") or 0.0)
                    )
                    reconciled_cmps = _reconcile_comparisons_feasibility(
                        parsed_plan.comparisons,
                        request,
                        raw_evidence,
                        parsed_plan.unallocated_budget_usd,
                    )
                    parsed_plan = parsed_plan.model_copy(update={"comparisons": reconciled_cmps})

                verification = verify_case_plan(
                    parsed_plan, request, raw_evidence, metrics, toolset.tool_calls
                )
                missing_items = find_missing_checklist_items(
                    parsed_plan, checklist, request, toolset.tool_calls
                )
                rank = _verification_rank(verification, len(missing_items))
                if best_plan is None or best_rank is None or rank < best_rank:
                    best_plan = parsed_plan
                    best_verification = verification
                    best_rank = rank
            else:
                verification = VerificationResult(
                    passed=False,
                    hard_errors=[parse_error or "Model output could not be parsed as CasePlan JSON."],
                    warnings=[],
                )

            if not verification.hard_errors:
                if (
                    missing_items
                    and not checklist_repair_done
                    and repairs_done < max_repairs
                    and self.config.escalation_mode != "fast_only"
                ):
                    checklist_repair_done = True
                    repairs_done += 1
                    stage = "repair"
                    model_used = self.config.strong_model
                    escalated = True
                    escalation_reason = "checklist missing: " + ", ".join(k for k, _ in missing_items)
                    prompt = _build_checklist_repair_prompt(base_prompt, resp.text, missing_items)
                    continue
                break

            if repairs_done >= max_repairs:
                break

            need_repair, repair_reason = should_escalate(
                request, raw_evidence, verification, self.config
            )
            if not need_repair:
                break

            repairs_done += 1
            stage = "repair"
            model_used = self.config.strong_model
            escalated = True
            escalation_reason = repair_reason
            prompt = _build_repair_prompt(base_prompt, resp.text, verification)

        # 6. Final fallback guarantee: always emit a valid CasePlan even if all LLM parses failed
        if best_plan is None:
            final_plan = _build_fallback_plan(
                request=request,
                raw_evidence=raw_evidence,
                metrics=metrics,
                ab_tests=ab_tests,
                allocation_result=toolset.last_allocation or baseline_allocation,
                visible_source_ids=visible_source_ids,
            )
            final_verification = verify_case_plan(
                final_plan, request, raw_evidence, metrics, toolset.tool_calls
            )
        else:
            final_plan = best_plan
            final_verification = best_verification or verify_case_plan(
                final_plan, request, raw_evidence, metrics, toolset.tool_calls
            )

        usage_records = self._collect_case_usage(case_id, before_usage_ids, direct_usage)

        trace = AgentTrace(
            case_id=case_id,
            campaign_id=request["campaign_id"],
            as_of=request["as_of"],
            model_used=model_used,
            escalated=escalated,
            escalation_reason=escalation_reason,
            attempts=attempts,
            retrieved_source_ids=retrieved_source_ids,
            tool_calls=list(toolset.tool_calls),
            baseline_allocation=baseline_allocation,
            verification=final_verification,
            usage_records=usage_records,
            final_plan=final_plan,
        )
        return final_plan, trace
