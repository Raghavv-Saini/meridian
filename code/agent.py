"""Adaptive hybrid Strategist agent with tool calling, deterministic verification, and Strong-model repair."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from accountant import compute_decision_metrics, evaluate_ab_tests, solve_allocation
from config import Config
from db_loader import EvidenceStore
from media_inspector import MediaInspector
from prose_extractor import extract_prose_constraints
from router import should_escalate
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
from tools import CaseToolset
from verifier import verify_case_plan

logger = logging.getLogger(__name__)

DEFAULT_SYSTEM_PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "strategist_system.md"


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


def _normalize_comparison(item: dict[str, Any]) -> dict[str, Any]:
    out = dict(item)
    out["arms"] = _as_str_list(out.get("arms"))
    out["varied"] = _as_str_list(out.get("varied"))
    out["held_fixed"] = _as_str_list(out.get("held_fixed"))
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


def _has_explicit_test_pricing(request: dict[str, Any], raw_evidence: dict[str, Any]) -> bool:
    price_re = re.compile(r"\$\s?\d")
    ctx_re = re.compile(
        r"\b(per[\s-]arm|each\s+arm|both\s+arms|two[\s-]arm|a/b|split\s+test|"
        r"setup\s+fee|readout\s+setup|media\s+floor|experiment|"
        r"test\s+(?:budget|costs?|pric\w*|fees?|slot|minimum|arm)|"
        r"priced?\s+at\s+\$|costs?\s+\$\s?\d+\s+(?:per|for\s+each|to\s+run))\b",
        re.I,
    )
    q = str(request.get("question") or "")
    if price_re.search(q) and ctx_re.search(q):
        return True
    limits = (raw_evidence or {}).get("active_ad_limits") or {}
    reasons = " ".join(str(r.get("reason") or "") for r in limits.values())
    return bool(price_re.search(reasons) and ctx_re.search(reasons))


def _reconcile_comparisons_feasibility(
    comparisons: list[ComparisonItem],
    request: dict[str, Any],
    raw_evidence: dict[str, Any],
    unallocated: float,
) -> list[ComparisonItem]:
    has_pricing = _has_explicit_test_pricing(request, raw_evidence)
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
            if not has_pricing or est is None or float(est) <= 0:
                data["estimated_cost_usd"] = None
                data["available_for_test_usd"] = None
                data["fits_budget"] = None
            else:
                avail = round(float(unallocated), 2)
                data["estimated_cost_usd"] = round(float(est), 2)
                data["available_for_test_usd"] = avail
                data["fits_budget"] = (avail + 0.01) >= float(est)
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
    has_cmp, raw_cmp = _get_field(data, "comparisons", "comparisons_json")
    if has_cmp:
        cmp_list = _decode_list_field(raw_cmp)
        if cmp_list is None:
            return None, "Field 'comparisons' could not be decoded as a JSON array."
        try:
            comparisons = [ComparisonItem(**_normalize_comparison(item)) for item in cmp_list]
        except (ValidationError, TypeError, AttributeError) as exc:
            return None, f"Invalid comparisons entry: {exc}"
        # Always preserve completed cutoff-visible analyzed A/B comparisons from the dossier
        existing_comp_ids = {c.comparison_id for c in comparisons if c.comparison_id}
        missing_analyzed = [
            fb_c
            for fb_c in fallback_plan.comparisons
            if fb_c.status == "analyzed" and fb_c.comparison_id and fb_c.comparison_id not in existing_comp_ids
        ]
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

    return (
        "Analyze the verified as_of Evidence Dossier below and produce the final campaign plan.\n"
        "EFFICIENCY & COMPLETENESS RULES:\n"
        "- `baseline_allocation` was ALREADY computed deterministically from all eligible scopes, "
        "spend caps, ad limits, and guardrails. DO NOT call `solve_allocation_tool` unless the "
        "request prose adds a NEW exclusion or extra cap not already reflected in `baseline_allocation`.\n"
        "- DO NOT call `inspect_creative_tool` unless the request explicitly asks about a creative, "
        "video, timestamp, opening shot, image, copy, language, or creative edit/brief.\n"
        "- OMIT `decision_metrics` from your JSON response (our deterministic Accountant automatically "
        "populates all exact verified `decision_metrics`) UNLESS you must include a `projected` forecast.\n"
        "- Only call `calc_test_feasibility_tool`, `math_scratchpad_tool`, or `get_peer_ads_tool` when "
        "the request explicitly calls for test feasibility, word-problem arithmetic, or peer benchmarks.\n"
        "- MANDATORY CREATIVE & A/B POPULATING: Whenever the request asks for a creative edit, opening-shot "
        "cut, copy/headline/CTA rewrite, peer angle adaptation, new creative brief, OR a controlled/future/"
        "two-arm test of a creative element, populate BOTH `creative_recommendations` (with `ad_variant_id` "
        "or null for new creative, `element`, `proposed_change`, `reference` citing exact timestamp/copy/"
        "visual detail, `reason`, `source_id`) AND a `status: \"proposed\"` entry in `comparisons` (with "
        "`comparison_id: null`, `arms` as 2 short strings, `varied`, `held_fixed`, `decision_rule`, plus "
        "`estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, and `fits_deadline` whenever the "
        "request or active ad limits mention test prices or test deadlines). If `ab_tests_evaluated` is "
        "non-empty, ALSO include a `status: \"analyzed\"` entry with `comparison_id`, `arms` as arm ID "
        "strings like [\"arm_01\",\"arm_02\"], `varied`, `held_fixed`, and `finding`.\n\n"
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


def _verification_rank(v: VerificationResult) -> tuple[int, int, int]:
    return (0 if v.passed else 1, len(v.hard_errors), len(v.warnings))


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

        # 4. Prepare tools and prompt
        toolset = CaseToolset(request, raw_evidence, metrics, self.media_inspector)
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
        )

        # 5. Strategist generation + deterministic verifier repair loop
        max_repairs = max(0, int(self.config.max_repair_retries))
        attempts = 0
        repairs_done = 0
        prompt = base_prompt

        best_plan: CasePlan | None = None
        best_verification: VerificationResult | None = None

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

            if parsed_plan is not None:
                # Guard against silent baseline drift when no solve_allocation_tool override was used
                if (
                    _allocations_signature(parsed_plan.allocations)
                    != _allocations_signature(baseline_allocation.get("allocations", []))
                    and not _has_allocation_override_tool_call(toolset.tool_calls)
                ):
                    logger.info(
                        "%s: restoring baseline allocations (model drifted without solve_allocation_tool override)",
                        case_id,
                    )
                    parsed_plan = _restore_baseline_allocations(
                        parsed_plan, baseline_allocation, float(request.get("budget_usd") or 0.0)
                    )

                verification = verify_case_plan(
                    parsed_plan, request, raw_evidence, metrics, toolset.tool_calls
                )
                if best_plan is None or best_verification is None or (
                    _verification_rank(verification) < _verification_rank(best_verification)
                ):
                    best_plan = parsed_plan
                    best_verification = verification
            else:
                verification = VerificationResult(
                    passed=False,
                    hard_errors=[parse_error or "Model output could not be parsed as CasePlan JSON."],
                    warnings=[],
                )

            if not verification.hard_errors:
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
