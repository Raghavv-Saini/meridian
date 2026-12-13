"""Independent 500-case replay evaluator and token/cost usage report generator (Task 8 / V6)."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import re
import sqlite3
import sys
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from accountant import compute_decision_metrics, evaluate_ab_tests, solve_allocation  # noqa: E402
from calculator import parse_test_schedule_feasibility  # noqa: E402
from config import Config, EvalLlmMode, estimate_cost_usd  # noqa: E402
from db_loader import EvidenceStore  # noqa: E402
from llm_client import GeminiClient  # noqa: E402
from schemas import (  # noqa: E402
    OUTPUT_CSV_COLUMNS,
    AgentTrace,
    CasePlan,
    UsageRecord,
    VerificationResult,
)
from verifier import BUDGET_TOLERANCE, verify_case_plan  # noqa: E402

logger = logging.getLogger(__name__)

_VERDICT_RANK: dict[str, int] = {"PASS": 0, "WARN": 1, "FAIL": 2}
SQL_METRIC_TOLERANCE: float = 0.011
_SQL_EPS: float = 1e-9
_SELECTIVE_CUE_RE = re.compile(
    r"\b(a/b|ab\s*test|test|tests|timestamp|video|image|creative|opening|scene|headline|copy|peer)\b",
    re.I,
)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S | re.I)

# Tables to probe when an unverified source_id is cited so we can prove future-date leakage.
_SOURCE_DATE_PROBES: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    ("outcome_reports", "outcome_reports", "report_id", ("reported_on",)),
    ("secondary_reports", "secondary_reports", "report_id", ("reported_on",)),
    ("ad_limits", "ad_limits", "limit_id", ("reported_on", "effective_on")),
    ("ab_tests", "ab_tests", "comparison_id", ("reported_on",)),
    ("video_segment_metrics", "video_segment_metrics", "segment_report_id", ("reported_on",)),
    ("delivery_report", "delivery_report", "delivery_id", ("delivery_date",)),
)


@dataclass
class CaseAuditResult:
    """Complete independent audit verdict for a single scored case_id."""

    case_id: str
    campaign_id: str
    as_of: str
    verdict: str  # PASS | WARN | FAIL
    evidence: str  # PASS | WARN | FAIL
    reasoning: str  # PASS | WARN | FAIL
    decision: str  # PASS | WARN | FAIL
    reason: str
    key_trace_steps: str
    hard_errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    llm_judged: bool = False
    llm_verdict: str | None = None
    llm_reason: str | None = None
    sql_checked_pairs: int = 0
    sql_status: str = "PASS"  # PASS | WARN | FAIL
    sql_findings: list[str] = field(default_factory=list)


@dataclass
class SqlCrossCheckResult:
    """Result of the independent direct-SQLite cross-check for funded pairs."""

    checked_pairs: int = 0
    status: str = "PASS"  # PASS | WARN | FAIL
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    pair_details: list[dict[str, Any]] = field(default_factory=list)


# --------------------------------------------------------------------------- helpers


def _worst_verdict(*grades: str) -> str:
    best = "PASS"
    best_rank = 0
    for g in grades:
        norm = str(g or "PASS").strip().upper()
        rank = _VERDICT_RANK.get(norm, 0)
        if rank > best_rank:
            best = norm
            best_rank = rank
    return best


def _escape_md_cell(text: str, max_len: int = 400) -> str:
    cleaned = " ".join(str(text or "").split())
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 3].rstrip() + "..."
    return cleaned.replace("|", "\\|")


def _extract_json_object(text: str) -> dict[str, Any] | None:
    raw = (text or "").strip()
    if not raw:
        return None
    match = _JSON_FENCE_RE.search(raw)
    candidate = match.group(1) if match else raw
    try:
        parsed = json.loads(candidate)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(candidate[start : end + 1])
                return parsed if isinstance(parsed, dict) else None
            except json.JSONDecodeError:
                return None
        return None


def _enrich_metrics_with_capacity_caps(
    computed_metrics: list[dict[str, Any]],
    raw_evidence: dict[str, Any],
) -> list[dict[str, Any]]:
    """Attach capacity_cap_usd to metric copies so verify_case_plan enforces remaining_capacity."""
    limits = raw_evidence.get("active_ad_limits") or {}
    enriched: list[dict[str, Any]] = []
    for m in computed_metrics:
        copy_m = dict(m)
        ad_id = copy_m.get("ad_variant_id")
        scope_id = (copy_m.get("scope") or {}).get("scope_id")
        limit_row = limits.get((scope_id, ad_id))
        if limit_row is not None and limit_row.get("remaining_capacity") is not None:
            spend = copy_m.get("spend_usd")
            outcomes = copy_m.get("qualifying_outcomes")
            if spend is not None and outcomes:
                cost_per_unit = float(spend) / float(outcomes)
                cap_usd = math.floor(int(limit_row["remaining_capacity"]) * cost_per_unit * 100 + 1e-9) / 100.0
                copy_m["capacity_cap_usd"] = cap_usd
        enriched.append(copy_m)
    return enriched


def _probe_future_source_in_db(
    store: EvidenceStore,
    source_id: str,
    as_of: str,
) -> tuple[bool, str | None]:
    """Check whether an unverified source_id exists in SQLite with a date strictly after as_of."""
    for db_key, table, id_col, date_cols in _SOURCE_DATE_PROBES:
        cols_sql = ", ".join(date_cols)
        try:
            rows = store._query(
                db_key,
                f"SELECT {cols_sql} FROM {table} WHERE {id_col} = ?",
                (source_id,),
            )
        except Exception:
            continue
        for row in rows:
            for dc in date_cols:
                val = row.get(dc)
                if isinstance(val, str) and val > as_of:
                    return True, f"{table}.{dc}={val}"
    return False, None


# --------------------------------------------------------------------------- independent direct SQL cross-check


def _sql_opt_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    stripped = str(value).strip()
    if not stripped:
        return None
    return float(stripped)


def _sql_meets_limit(value: float, operator: str, limit: float) -> bool:
    op = str(operator or "").strip()
    if op == "<=":
        return value <= limit + _SQL_EPS
    if op == ">=":
        return value >= limit - _SQL_EPS
    if op == "<":
        return value < limit - _SQL_EPS
    if op == ">":
        return value > limit + _SQL_EPS
    raise ValueError(f"Unsupported secondary operator: {operator!r}")


@contextmanager
def _open_direct_sql_conns(dataset_dir: Path) -> Iterator[dict[str, sqlite3.Connection]]:
    """Open read-only sqlite3 connections directly to delivery, outcome, and secondary DBs."""
    db_files = {
        "delivery": dataset_dir / "delivery_report.sqlite",
        "outcome": dataset_dir / "outcome_reports.sqlite",
        "secondary": dataset_dir / "secondary_reports.sqlite",
    }
    conns: dict[str, sqlite3.Connection] = {}
    try:
        for key, db_path in db_files.items():
            if not db_path.exists():
                raise FileNotFoundError(f"SQLite database not found for direct SQL check: {db_path}")
            conn = sqlite3.connect(f"file:{db_path.resolve().as_posix()}?mode=ro", uri=True)
            conn.row_factory = sqlite3.Row
            conns[key] = conn
        yield conns
    finally:
        for conn in conns.values():
            try:
                conn.close()
            except sqlite3.Error:
                pass


def independent_sql_crosscheck(
    plan: CasePlan,
    request: dict[str, Any],
    dataset_dir: Path,
    tolerance: float = SQL_METRIC_TOLERANCE,
    sql_conns: dict[str, sqlite3.Connection] | None = None,
) -> SqlCrossCheckResult:
    """Independently cross-check every funded (ad_variant_id, scope_id) pair directly via sqlite3.

    Queries dataset/delivery_report.sqlite, outcome_reports.sqlite, and secondary_reports.sqlite
    directly with strict delivery_date <= as_of and latest reported_on <= as_of snapshots,
    without calling code/accountant.py.
    """
    # Collect unique funded (ad_variant_id, scope_id) pairs preserving order.
    funded_pairs: list[tuple[str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for alloc in plan.allocations:
        if float(alloc.allocation_usd) <= 0.0:
            continue
        key = (alloc.ad_variant_id, alloc.scope.scope_id)
        if key not in seen_pairs:
            seen_pairs.add(key)
            funded_pairs.append(key)

    if not funded_pairs:
        return SqlCrossCheckResult(checked_pairs=0, status="PASS")

    if sql_conns is None:
        with _open_direct_sql_conns(Path(dataset_dir)) as conns:
            return independent_sql_crosscheck(
                plan=plan,
                request=request,
                dataset_dir=dataset_dir,
                tolerance=tolerance,
                sql_conns=conns,
            )

    as_of = str(request["as_of"]).strip()
    objective = str(request["objective"]).strip()
    success_event = str(request["success_event"]).strip()
    sec_metric = str(request["secondary_metric"]).strip()
    sec_operator = str(request["secondary_operator"]).strip()
    sec_limit = float(request["secondary_limit_pct"])
    outcome_val_usd = _sql_opt_float(request.get("outcome_value_usd"))
    incentive_cost_usd = _sql_opt_float(request.get("incentive_cost_usd")) or 0.0

    dm_by_pair = {
        (dm.ad_variant_id, dm.scope.scope_id): dm for dm in plan.decision_metrics
    }

    del_conn = sql_conns["delivery"]
    out_conn = sql_conns["outcome"]
    sec_conn = sql_conns["secondary"]

    errors: list[str] = []
    warnings: list[str] = []
    pair_details: list[dict[str, Any]] = []

    for ad_id, scope_id in funded_pairs:
        pair_label = f"({ad_id}, {scope_id})"
        deliveries = del_conn.execute(
            """
            SELECT delivery_id, spend_usd, delivery_date
            FROM delivery_report
            WHERE ad_id = ? AND scope_id = ? AND delivery_date <= ?
            ORDER BY delivery_date ASC, delivery_id ASC
            """,
            (ad_id, scope_id, as_of),
        ).fetchall()

        if not deliveries:
            warnings.append(
                f"independent_sql_check: funded pair {pair_label} has no delivery rows in "
                f"delivery_report.sqlite with delivery_date <= {as_of}"
            )
            pair_details.append(
                {
                    "ad_variant_id": ad_id,
                    "scope_id": scope_id,
                    "deliveries": 0,
                    "status": "WARN",
                }
            )
            continue

        delivery_ids = [str(row["delivery_id"]) for row in deliveries]
        placeholders = ",".join("?" for _ in delivery_ids)

        # Latest outcome snapshot per delivery_id with reported_on <= as_of
        outcome_rows = out_conn.execute(
            f"""
            WITH ranked AS (
                SELECT delivery_id, report_id, count, reported_on, settles_on,
                       ROW_NUMBER() OVER (
                           PARTITION BY delivery_id
                           ORDER BY reported_on DESC, report_id DESC
                       ) AS rn
                FROM outcome_reports
                WHERE delivery_id IN ({placeholders})
                  AND event = ?
                  AND reported_on <= ?
            )
            SELECT delivery_id, report_id, count, reported_on, settles_on
            FROM ranked
            WHERE rn = 1
            """,
            [*delivery_ids, success_event, as_of],
        ).fetchall()
        latest_outcomes = {str(r["delivery_id"]): r for r in outcome_rows}

        # Latest secondary snapshot per delivery_id with reported_on <= as_of
        sec_rows = sec_conn.execute(
            f"""
            WITH ranked AS (
                SELECT delivery_id, report_id, numerator, denominator, window_days, reported_on, settles_on,
                       ROW_NUMBER() OVER (
                           PARTITION BY delivery_id
                           ORDER BY reported_on DESC, report_id DESC
                       ) AS rn
                FROM secondary_reports
                WHERE delivery_id IN ({placeholders})
                  AND metric = ?
                  AND reported_on <= ?
            )
            SELECT delivery_id, report_id, numerator, denominator, window_days, reported_on, settles_on
            FROM ranked
            WHERE rn = 1
            """,
            [*delivery_ids, sec_metric, as_of],
        ).fetchall()
        latest_sec = {str(r["delivery_id"]): r for r in sec_rows}

        # Recompute pooled spend_usd, qualifying_outcomes, and primary metric
        settled_spend = 0.0
        settled_outcomes = 0
        o_settled = 0
        o_pending = 0
        o_missing = 0
        total_spend = 0.0
        for d in deliveries:
            d_spend = float(d["spend_usd"])
            total_spend += d_spend
            o_row = latest_outcomes.get(str(d["delivery_id"]))
            if o_row is None:
                o_missing += 1
            elif o_row["count"] is None:
                o_pending += 1
            else:
                o_settled += 1
                settled_spend += d_spend
                settled_outcomes += int(o_row["count"])

        sql_spend = settled_spend if o_settled > 0 else total_spend
        sql_outcomes: int | None = settled_outcomes if o_settled > 0 else None
        sql_primary: float | None = None

        if o_settled == 0:
            state = "pending" if o_pending > 0 else "missing"
            warnings.append(
                f"independent_sql_check: funded pair {pair_label} has {state} primary "
                f"outcome evidence ({success_event}) in outcome_reports.sqlite at as_of={as_of}"
            )
        elif objective == "cost_per_outcome":
            if settled_outcomes > 0:
                sql_primary = settled_spend / float(settled_outcomes)
            else:
                warnings.append(
                    f"independent_sql_check: funded pair {pair_label} has 0 settled qualifying_outcomes "
                    f"for cost_per_outcome in outcome_reports.sqlite at as_of={as_of}"
                )
        elif objective == "max_confirmed_outcomes":
            sql_primary = float(settled_outcomes)
        elif objective == "net_value":
            if outcome_val_usd is not None:
                unit_value = outcome_val_usd - incentive_cost_usd
                sql_primary = float(settled_outcomes) * unit_value - settled_spend
            # If outcome_value_usd is absent in CSV (e.g., per-ad prose contribution),
            # skip primary value comparison and still check spend, outcomes, and secondary.

        # Recompute pooled secondary rate = sum(numerator) / sum(denominator) * 100
        num_total = 0
        den_total = 0
        s_settled = 0
        s_pending = 0
        s_missing = 0
        for d in deliveries:
            s_row = latest_sec.get(str(d["delivery_id"]))
            if s_row is None:
                s_missing += 1
            elif s_row["numerator"] is None:
                s_pending += 1
            else:
                s_settled += 1
                num_total += int(s_row["numerator"])
                den_total += int(s_row["denominator"] or 0)

        sql_sec_rate: float | None = None
        sql_sec_meets: bool | None = None
        if s_pending > 0:
            # Allow bounded pending worst-case authorization when fixed-cohort worst-case clears the limit
            from accountant import parse_bounded_pending_audit

            audit = parse_bounded_pending_audit(request)
            bounded_ok = (
                audit is not None
                and request.get("secondary_operator") == "<="
                and request.get("secondary_limit_pct") is not None
                and audit["worst_case_pct"] <= float(request["secondary_limit_pct"]) + 1e-9
            )
            if not bounded_ok:
                errors.append(
                    f"independent_sql_check: funded pair {pair_label} has pending secondary evidence "
                    f"({sec_metric}) in secondary_reports.sqlite at as_of={as_of}"
                )
        elif s_settled == 0 or den_total == 0:
            warnings.append(
                f"independent_sql_check: funded pair {pair_label} has missing/unavailable secondary "
                f"evidence ({sec_metric}) in secondary_reports.sqlite at as_of={as_of}"
            )
        else:
            sql_sec_rate = (float(num_total) / float(den_total)) * 100.0
            sql_sec_meets = _sql_meets_limit(sql_sec_rate, sec_operator, sec_limit)
            if not sql_sec_meets:
                errors.append(
                    f"independent_sql_check: funded pair {pair_label} fails secondary limit in direct SQL "
                    f"({sec_metric}={sql_sec_rate:.2f}% does not satisfy {sec_operator} {sec_limit}%)"
                )

        # Compare direct SQL recomputation against output row's decision_metrics_json
        dm = dm_by_pair.get((ad_id, scope_id))
        if dm is None:
            warnings.append(
                f"independent_sql_check: funded pair {pair_label} missing from decision_metrics_json"
            )
        else:
            if dm.spend_usd is not None and abs(float(dm.spend_usd) - sql_spend) > tolerance:
                warnings.append(
                    f"independent_sql_check: {pair_label} spend_usd mismatch "
                    f"(row={dm.spend_usd}, sql={sql_spend:.2f}, tol={tolerance})"
                )
            if (
                sql_outcomes is not None
                and dm.qualifying_outcomes is not None
                and abs(float(dm.qualifying_outcomes) - float(sql_outcomes)) > tolerance
            ):
                warnings.append(
                    f"independent_sql_check: {pair_label} qualifying_outcomes mismatch "
                    f"(row={dm.qualifying_outcomes}, sql={sql_outcomes}, tol={tolerance})"
                )
            if sql_primary is not None:
                if dm.primary.value is None or abs(float(dm.primary.value) - sql_primary) > tolerance:
                    warnings.append(
                        f"independent_sql_check: {pair_label} primary {objective} mismatch "
                        f"(row={dm.primary.value}, sql={sql_primary:.2f}, tol={tolerance})"
                    )
            if sql_sec_rate is not None:
                if dm.secondary.value is None or abs(float(dm.secondary.value) - sql_sec_rate) > tolerance:
                    warnings.append(
                        f"independent_sql_check: {pair_label} secondary {sec_metric} mismatch "
                        f"(row={dm.secondary.value}, sql={sql_sec_rate:.2f}, tol={tolerance})"
                    )
                if dm.secondary.meets_limit is not None and sql_sec_meets is True and not dm.secondary.meets_limit:
                    warnings.append(
                        f"independent_sql_check: {pair_label} secondary meets_limit mismatch "
                        f"(row={dm.secondary.meets_limit}, sql={sql_sec_meets})"
                    )

        pair_details.append(
            {
                "ad_variant_id": ad_id,
                "scope_id": scope_id,
                "deliveries": len(deliveries),
                "sql_spend_usd": round(sql_spend, 2),
                "sql_qualifying_outcomes": sql_outcomes,
                "sql_primary": round(sql_primary, 4) if sql_primary is not None else None,
                "sql_secondary_pct": round(sql_sec_rate, 4) if sql_sec_rate is not None else None,
                "sql_secondary_meets_limit": sql_sec_meets,
            }
        )

    status = "FAIL" if errors else ("WARN" if warnings else "PASS")
    return SqlCrossCheckResult(
        checked_pairs=len(funded_pairs),
        status=status,
        errors=errors,
        warnings=warnings,
        pair_details=pair_details,
    )


# --------------------------------------------------------------------------- CSV & trace loading


def parse_output_csv(output_csv_path: Path) -> tuple[dict[str, dict[str, str]], list[str]]:
    """Read output.csv into a case_id->row mapping and collect CSV-level contract errors."""
    csv_errors: list[str] = []
    rows_by_id: dict[str, dict[str, str]] = {}

    if not output_csv_path.exists():
        csv_errors.append(f"output.csv not found at {output_csv_path}")
        return rows_by_id, csv_errors

    with output_csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        header = tuple(reader.fieldnames or ())
        if header != OUTPUT_CSV_COLUMNS:
            csv_errors.append(
                f"CSV header mismatch: expected {list(OUTPUT_CSV_COLUMNS)}, got {list(header)}"
            )
        for idx, row in enumerate(reader, start=2):
            cid = (row.get("case_id") or "").strip()
            if not cid:
                csv_errors.append(f"Row {idx}: missing case_id")
                continue
            if cid in rows_by_id:
                csv_errors.append(f"Duplicate case_id in output.csv: {cid}")
                continue
            rows_by_id[cid] = row

    return rows_by_id, csv_errors


def row_to_case_plan(row: dict[str, str]) -> tuple[CasePlan | None, list[str]]:
    """Parse one output.csv row into a validated CasePlan, returning parse errors if invalid."""
    errors: list[str] = []
    case_id = (row.get("case_id") or "").strip()

    json_cols = (
        ("allocations_json", "allocations"),
        ("decision_metrics_json", "decision_metrics"),
        ("creative_recommendations_json", "creative_recommendations"),
        ("comparisons_json", "comparisons"),
        ("evidence_refs_json", "evidence_refs"),
    )
    parsed: dict[str, Any] = {"case_id": case_id}

    for col, field_name in json_cols:
        raw = row.get(col)
        if raw is None or not raw.strip():
            errors.append(f"{col}: empty cell (expected JSON array)")
            continue
        if "\n" in raw or "\r" in raw:
            errors.append(f"{col}: contains newline (must be single-line JSON)")
        try:
            val = json.loads(raw)
        except json.JSONDecodeError as exc:
            errors.append(f"{col}: invalid JSON ({exc})")
            continue
        if not isinstance(val, list):
            errors.append(f"{col}: expected JSON array, got {type(val).__name__}")
            continue
        parsed[field_name] = val

    raw_unalloc = row.get("unallocated_budget_usd")
    try:
        unalloc = float(str(raw_unalloc).strip())
        if math.isnan(unalloc) or math.isinf(unalloc):
            errors.append("unallocated_budget_usd: NaN/Infinity is not allowed")
        else:
            parsed["unallocated_budget_usd"] = unalloc
    except (TypeError, ValueError):
        errors.append(f"unallocated_budget_usd: invalid number {raw_unalloc!r}")

    parsed["rationale"] = str(row.get("rationale") or "").strip()

    if errors:
        return None, errors

    try:
        plan = CasePlan.model_validate(parsed)
        return plan, []
    except Exception as exc:
        return None, [f"CasePlan schema validation failed: {exc}"]


def load_trace(trace_dir: Path, case_id: str) -> AgentTrace | None:
    """Load saved AgentTrace JSON for a case_id if available."""
    trace_path = trace_dir / f"{case_id}.json"
    if not trace_path.exists():
        return None
    try:
        data = json.loads(trace_path.read_text(encoding="utf-8"))
        return AgentTrace.model_validate(data)
    except Exception as exc:
        logger.warning("Failed to parse trace %s: %s", trace_path, exc)
        return None


# --------------------------------------------------------------------------- axis classification & judge


def _classify_error_axis(msg: str) -> str:
    low = msg.lower()
    if any(
        tok in low
        for tok in (
            "source_id",
            "future evidence",
            "after as_of",
            "not visible evidence",
            "has no matching computed metrics",
            "missing output.csv row",
            "invalid json",
            "schema validation",
        )
    ):
        return "evidence"
    if any(
        tok in low
        for tok in (
            "allocation",
            "not an eligible scope",
            "scope cap breach",
            "ad limit breach",
            "capacity cap",
            "funds ineligible ad",
            "is funded but has no computed metrics",
            "unallocated_budget_usd is negative",
            "budget mismatch",
        )
    ):
        return "decision"
    return "reasoning"


def _classify_warning_axis(msg: str) -> str:
    low = msg.lower()
    if "closed" in low or "funds " in low:
        return "decision"
    if "trace" in low or "evidence_refs" in low:
        return "evidence"
    return "reasoning"


def _has_non_budget_test_pricing(request: dict[str, Any], raw_evidence: dict[str, Any]) -> bool:
    """Return True if question or active ad_limits.reason mentions test pricing distinct from budget_usd."""
    budget = float(request.get("budget_usd") or 0.0)
    question = request.get("question") or ""
    # Check for any dollar amount in question that is not the campaign budget itself
    for m in re.finditer(r"\$\s?(\d+(?:,\d{3})*(?:\.\d+)?)", question):
        val = float(m.group(1).replace(",", ""))
        if abs(val - budget) > BUDGET_TOLERANCE:
            return True
    # Also check active ad_limits.reason for test/setup/arm dollar pricing
    for note in raw_evidence.get("visible_limit_notes", []):
        reason = str(note.get("reason") or "")
        if re.search(r"\$\s?\d", reason) and re.search(r"\b(test|setup|arm|fee|per\s+arm)\b", reason, re.I):
            return True
    return False


def _extra_plan_checks(
    plan: CasePlan,
    request: dict[str, Any],
    raw_evidence: dict[str, Any],
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Additional independent checks across Evidence, Reasoning, and Decision axes."""
    extra_errors: list[tuple[str, str]] = []
    extra_warnings: list[tuple[str, str]] = []

    if not plan.rationale.strip():
        extra_errors.append(("reasoning", "rationale is empty"))

    if not plan.evidence_refs:
        extra_warnings.append(("evidence", "evidence_refs_json is empty"))

    for idx, comp in enumerate(plan.comparisons):
        if comp.status == "analyzed":
            if not comp.arms:
                extra_errors.append(("reasoning", f"comparisons[{idx}]: analyzed comparison has no arms"))
        elif comp.status == "proposed":
            if not comp.arms:
                extra_errors.append(("reasoning", f"comparisons[{idx}]: proposed comparison has no arms"))
            if not comp.varied or not comp.held_fixed:
                extra_warnings.append(
                    ("reasoning", f"comparisons[{idx}]: proposed comparison missing varied or held_fixed")
                )
            if (
                comp.estimated_cost_usd is not None
                and comp.available_for_test_usd is not None
                and comp.fits_budget is not None
            ):
                expected_fit = comp.estimated_cost_usd <= comp.available_for_test_usd + BUDGET_TOLERANCE
                if comp.fits_budget != expected_fit:
                    extra_errors.append(
                        (
                            "reasoning",
                            f"comparisons[{idx}]: fits_budget={comp.fits_budget} contradicts "
                            f"estimated_cost_usd={comp.estimated_cost_usd} vs "
                            f"available_for_test_usd={comp.available_for_test_usd}",
                        )
                    )
            if comp.available_for_test_usd is not None:
                if abs(comp.available_for_test_usd - plan.unallocated_budget_usd) > BUDGET_TOLERANCE:
                    extra_errors.append(
                        (
                            "reasoning",
                            f"comparisons[{idx}]: available_for_test_usd={comp.available_for_test_usd} "
                            f"does not match unallocated_budget_usd={plan.unallocated_budget_usd}",
                        )
                    )

    if raw_evidence.get("ab_tests") and not plan.comparisons:
        extra_warnings.append(
            ("reasoning", "completed ab_tests exist at cutoff but comparisons_json is empty")
        )

    return extra_errors, extra_warnings


def should_run_llm_judge(
    request: dict[str, Any],
    raw_evidence: dict[str, Any],
    plan: CasePlan | None,
    det_verdict: str,
    eval_llm_mode: EvalLlmMode | str,
) -> bool:
    """Decide whether to invoke the LLM rubric judge for this case."""
    mode = str(eval_llm_mode or "off").strip().lower()
    if mode == "off" or plan is None:
        return False
    if mode == "all":
        return True
    # selective mode: run on creative, A/B, or deterministically flagged (WARN/FAIL) cases
    if det_verdict in ("WARN", "FAIL"):
        return True
    if plan.creative_recommendations or plan.comparisons:
        return True
    if raw_evidence.get("ab_tests") or raw_evidence.get("video_segments"):
        return True
    if _SELECTIVE_CUE_RE.search(request.get("question") or ""):
        return True
    return False


def _load_judge_prompt() -> str:
    prompt_path = CODE_DIR / "prompts" / "eval_judge.md"
    if prompt_path.exists():
        return prompt_path.read_text(encoding="utf-8")
    return (
        "Grade the Meridian allocation case on Evidence, Reasoning, and Decision. "
        'Return JSON: {"verdict":"PASS|WARN|FAIL","evidence":"PASS|WARN|FAIL",'
        '"reasoning":"PASS|WARN|FAIL","decision":"PASS|WARN|FAIL","reason":"..."}'
    )


def _build_judge_payload(
    request: dict[str, Any],
    raw_evidence: dict[str, Any],
    computed_metrics: list[dict[str, Any]],
    baseline_alloc: dict[str, Any],
    ab_results: list[dict[str, Any]],
    plan: CasePlan,
    verification: VerificationResult,
) -> str:
    compact_evidence = {
        "brief_path": raw_evidence.get("brief_path"),
        "scopes": [
            {
                "scope_id": s["scope_id"],
                "eligible": s.get("eligible"),
                "max_spend_usd": s.get("max_spend_usd"),
                "country": s.get("country"),
                "region": s.get("region"),
                "language": s.get("language"),
            }
            for s in raw_evidence.get("scopes", [])
        ],
        "active_ad_limits": list(raw_evidence.get("visible_limit_notes", [])),
        "ab_tests_summary": ab_results,
        "video_segments_count": sum(len(v) for v in (raw_evidence.get("video_segments") or {}).values()),
        "computed_metrics": [
            {
                "ad_variant_id": m["ad_variant_id"],
                "scope_id": m["scope"]["scope_id"],
                "spend_usd": m.get("spend_usd"),
                "qualifying_outcomes": m.get("qualifying_outcomes"),
                "primary": m["primary"],
                "secondary": m["secondary"],
            }
            for m in computed_metrics
        ],
        "baseline_allocation": baseline_alloc,
    }
    payload = {
        "request": request,
        "as_of_dossier_summary": compact_evidence,
        "agent_output_row": plan.to_csv_row(),
        "deterministic_verifier": verification.model_dump(mode="json"),
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _format_trace_steps(
    trace: AgentTrace | None,
    raw_evidence: dict[str, Any],
    plan: CasePlan | None,
    llm_judged: bool,
    sql_check: SqlCrossCheckResult | None = None,
) -> str:
    parts: list[str] = []
    if trace is not None:
        tool_names = [str(tc.get("name", "?")) for tc in trace.tool_calls]
        tools_str = f"{len(tool_names)}({','.join(tool_names[:4])})" if tool_names else "0"
        esc_str = f"escalated({trace.escalation_reason or 'yes'})" if trace.escalated else "fast"
        parts.append(f"model={trace.model_used}")
        parts.append(f"attempts={trace.attempts}/{esc_str}")
        parts.append(f"tools={tools_str}")
        parts.append(f"retrieved={len(trace.retrieved_source_ids)}")
    else:
        parts.append("trace=missing(replay-only)")

    n_scopes = len(raw_evidence.get("scopes", []))
    n_dels = len(raw_evidence.get("deliveries", []))
    parts.append(f"replay={n_scopes}scopes/{n_dels}dels")
    if plan is not None:
        parts.append(f"funded={len(plan.allocations)}/unalloc=${plan.unallocated_budget_usd:.2f}")
    if sql_check is not None and sql_check.checked_pairs > 0:
        parts.append(f"sql_check={sql_check.status}({sql_check.checked_pairs}pairs)")
    if llm_judged:
        parts.append("judge=LLM")
    return "; ".join(parts)


# --------------------------------------------------------------------------- per-case evaluator


def evaluate_case(
    request: dict[str, Any],
    output_row: dict[str, str] | None,
    store: EvidenceStore,
    trace: AgentTrace | None = None,
    eval_llm_mode: EvalLlmMode | str = "off",
    client: Any | None = None,
    config: Config | None = None,
    judge_prompt: str | None = None,
    sql_conns: dict[str, sqlite3.Connection] | None = None,
) -> CaseAuditResult:
    """Independently audit one scored request against raw SQLite evidence, output.csv, and trace."""
    case_id = request["case_id"]
    campaign_id = request["campaign_id"]
    as_of = request["as_of"]

    raw_evidence = store.get_case_raw_evidence(request)
    computed_metrics = compute_decision_metrics(request, raw_evidence)
    enriched_metrics = _enrich_metrics_with_capacity_caps(computed_metrics, raw_evidence)
    baseline_alloc = solve_allocation(request, computed_metrics, raw_evidence)
    ab_results = evaluate_ab_tests(request, raw_evidence)

    if output_row is None:
        err = f"Missing output.csv row for {case_id}"
        return CaseAuditResult(
            case_id=case_id,
            campaign_id=campaign_id,
            as_of=as_of,
            verdict="FAIL",
            evidence="FAIL",
            reasoning="FAIL",
            decision="FAIL",
            reason=err,
            key_trace_steps=_format_trace_steps(trace, raw_evidence, None, False),
            hard_errors=[err],
        )

    plan, parse_errors = row_to_case_plan(output_row)
    if plan is None:
        return CaseAuditResult(
            case_id=case_id,
            campaign_id=campaign_id,
            as_of=as_of,
            verdict="FAIL",
            evidence="FAIL",
            reasoning="FAIL",
            decision="FAIL",
            reason="; ".join(parse_errors),
            key_trace_steps=_format_trace_steps(trace, raw_evidence, None, False),
            hard_errors=parse_errors,
        )

    tool_calls = trace.tool_calls if trace is not None else []
    verification = verify_case_plan(plan, request, raw_evidence, enriched_metrics, tool_calls)

    # Upgrade any unverified source_id errors if the ID actually exists in SQLite after as_of
    hard_errors: list[str] = []
    for err in verification.hard_errors:
        m = re.match(
            r"^([^:]+):\s+source_id\s+(\S+)\s+is not visible evidence for this case at as_of\s+(\S+)$",
            err,
        )
        if m:
            where, sid, cutoff = m.group(1), m.group(2), m.group(3)
            is_future, detail = _probe_future_source_in_db(store, sid, cutoff)
            if is_future:
                hard_errors.append(
                    f"{where}: source_id {sid} is dated after as_of {cutoff} (future evidence leak: {detail})"
                )
                continue
        hard_errors.append(err)

    warnings: list[str] = list(verification.warnings)
    extra_errors, extra_warnings = _extra_plan_checks(plan, request, raw_evidence)

    # Honesty check (a): deterministic test schedule / fits_deadline check
    schedule = parse_test_schedule_feasibility(
        request,
        raw_evidence,
        available_for_test_usd=float(plan.unallocated_budget_usd),
    )
    for idx, comp in enumerate(plan.comparisons):
        if comp.status != "proposed":
            continue
        if schedule is None or not schedule.get("slots"):
            if comp.fits_deadline is not None:
                extra_warnings.append(
                    (
                        "reasoning",
                        f"comparisons[{idx}]: sets fits_deadline={comp.fits_deadline} without an explicit test schedule/deadline in request",
                    )
                )
        else:
            slots = schedule["slots"]
            matched_slot = None
            if comp.estimated_cost_usd is not None:
                for s in slots:
                    if abs(float(s["estimated_cost_usd"]) - float(comp.estimated_cost_usd)) <= 0.01:
                        matched_slot = s
                        break
            if matched_slot is None:
                matched_slot = schedule.get("recommended_slot")
            if matched_slot is not None and matched_slot.get("fits_deadline") is not None:
                expected_fd = bool(matched_slot["fits_deadline"])
                if comp.fits_deadline is not None and bool(comp.fits_deadline) != expected_fd:
                    extra_warnings.append(
                        (
                            "decision",
                            f"comparisons[{idx}]: fits_deadline={comp.fits_deadline} disagrees with deterministic calendar "
                            f"({matched_slot.get('completion_date')} vs {schedule.get('target_deadline')})",
                        )
                    )

    # Honesty check (b) & (c): compare final allocations against deterministic baseline
    has_override_tool = any(
        tc.get("name") == "solve_allocation_tool"
        and (
            bool((tc.get("args") or {}).get("exclude_ads"))
            or bool((tc.get("args") or {}).get("custom_caps"))
        )
        for tc in tool_calls
    )
    plan_sig = sorted(
        (a.ad_variant_id, a.scope.scope_id, round(float(a.allocation_usd), 2))
        for a in plan.allocations
    )
    base_sig = sorted(
        (
            str(a["ad_variant_id"]),
            str(a["scope"]["scope_id"]),
            round(float(a["allocation_usd"]), 2),
        )
        for a in baseline_alloc.get("allocations", [])
    )
    base_unalloc = round(float(baseline_alloc.get("unallocated_budget_usd") or 0.0), 2)
    if plan_sig != base_sig and not has_override_tool:
        extra_warnings.append(
            (
                "decision",
                "allocation differs from deterministic baseline without an explicit solve_allocation_tool exclusion/override call",
            )
        )
    if float(plan.unallocated_budget_usd) > base_unalloc + 1.0 and not has_override_tool:
        extra_warnings.append(
            (
                "decision",
                f"leaves ${float(plan.unallocated_budget_usd):.2f} unallocated while deterministic baseline funds "
                f"${float(plan.unallocated_budget_usd) - base_unalloc:.2f} more",
            )
        )

    axis_grades: dict[str, str] = {"evidence": "PASS", "reasoning": "PASS", "decision": "PASS"}

    for err in hard_errors:
        axis = _classify_error_axis(err)
        axis_grades[axis] = _worst_verdict(axis_grades[axis], "FAIL")

    for axis, err in extra_errors:
        hard_errors.append(err)
        axis_grades[axis] = _worst_verdict(axis_grades[axis], "FAIL")

    for warn in warnings:
        axis = _classify_warning_axis(warn)
        axis_grades[axis] = _worst_verdict(axis_grades[axis], "WARN")

    for axis, warn in extra_warnings:
        warnings.append(warn)
        axis_grades[axis] = _worst_verdict(axis_grades[axis], "WARN")

    # Independent direct SQL cross-check for every funded pair (bypasses code/accountant.py)
    sql_check = independent_sql_crosscheck(
        plan=plan,
        request=request,
        dataset_dir=store.dataset_dir,
        tolerance=SQL_METRIC_TOLERANCE,
        sql_conns=sql_conns,
    )
    for err in sql_check.errors:
        hard_errors.append(err)
        axis_grades["decision"] = _worst_verdict(axis_grades["decision"], "FAIL")
        if "pending" in err.lower():
            axis_grades["evidence"] = _worst_verdict(axis_grades["evidence"], "FAIL")
    for warn in sql_check.warnings:
        warnings.append(warn)
        axis_grades["evidence"] = _worst_verdict(axis_grades["evidence"], "WARN")

    det_verdict = _worst_verdict(
        axis_grades["evidence"], axis_grades["reasoning"], axis_grades["decision"]
    )

    llm_judged = False
    llm_verdict: str | None = None
    llm_reason: str | None = None

    if should_run_llm_judge(request, raw_evidence, plan, det_verdict, eval_llm_mode):
        if client is not None:
            try:
                prompt = judge_prompt or _load_judge_prompt()
                user_payload = _build_judge_payload(
                    request, raw_evidence, computed_metrics, baseline_alloc, ab_results, plan, verification
                )
                model_name = config.eval_model if config is not None else "gemini-3.5-flash-lite"
                resp = client.generate(
                    user_payload,
                    stage="eval",
                    model=model_name,
                    system_instruction=prompt,
                    response_mime_type="application/json",
                    case_id=case_id,
                )
                parsed_judge = _extract_json_object(resp.text)
                if parsed_judge:
                    llm_judged = True
                    j_ev = str(parsed_judge.get("evidence", "PASS")).upper()
                    j_re = str(parsed_judge.get("reasoning", "PASS")).upper()
                    j_de = str(parsed_judge.get("decision", "PASS")).upper()
                    j_ov = _worst_verdict(str(parsed_judge.get("verdict", "PASS")).upper(), j_ev, j_re, j_de)
                    llm_verdict = j_ov
                    llm_reason = str(parsed_judge.get("reason") or "").strip() or None
                    # Conservative merge: LLM can downgrade PASS->WARN/FAIL, never override deterministic FAIL
                    axis_grades["evidence"] = _worst_verdict(axis_grades["evidence"], j_ev)
                    axis_grades["reasoning"] = _worst_verdict(axis_grades["reasoning"], j_re)
                    axis_grades["decision"] = _worst_verdict(axis_grades["decision"], j_de)
                else:
                    warnings.append("LLM judge returned unparseable JSON; kept deterministic verdict")
            except Exception as exc:
                logger.warning("LLM judge failed for %s: %s", case_id, exc)
                warnings.append(f"LLM judge error ({type(exc).__name__}); kept deterministic verdict")
        else:
            warnings.append("LLM judge requested but no Gemini client configured; kept deterministic verdict")

    final_verdict = _worst_verdict(
        axis_grades["evidence"], axis_grades["reasoning"], axis_grades["decision"]
    )

    reason_parts: list[str] = []
    if hard_errors:
        reason_parts.append("Errors: " + "; ".join(hard_errors[:3]))
    if warnings:
        reason_parts.append("Warnings: " + "; ".join(warnings[:2]))
    if llm_reason:
        reason_parts.append(f"Judge: {llm_reason}")
    if not reason_parts:
        reason_parts.append(
            f"All deterministic checks passed (as_of={as_of}, {len(plan.allocations)} funded, "
            f"${plan.unallocated_budget_usd:.2f} unallocated)."
        )

    return CaseAuditResult(
        case_id=case_id,
        campaign_id=campaign_id,
        as_of=as_of,
        verdict=final_verdict,
        evidence=axis_grades["evidence"],
        reasoning=axis_grades["reasoning"],
        decision=axis_grades["decision"],
        reason=" | ".join(reason_parts),
        key_trace_steps=_format_trace_steps(trace, raw_evidence, plan, llm_judged, sql_check=sql_check),
        hard_errors=hard_errors,
        warnings=warnings,
        llm_judged=llm_judged,
        llm_verdict=llm_verdict,
        llm_reason=llm_reason,
        sql_checked_pairs=sql_check.checked_pairs,
        sql_status=sql_check.status,
        sql_findings=[*sql_check.errors, *sql_check.warnings],
    )


# --------------------------------------------------------------------------- usage aggregation


def load_usage_records(
    trace_dir: Path,
    case_ids: list[str] | None = None,
) -> tuple[list[UsageRecord], str]:
    """Load usage records from trace_dir/usage.jsonl, falling back to per-case trace JSON files."""
    usage_jsonl = trace_dir / "usage.jsonl"
    records: list[UsageRecord] = []

    if usage_jsonl.exists():
        with usage_jsonl.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    records.append(UsageRecord.model_validate_json(stripped))
                except Exception as exc:
                    logger.warning("Skipping malformed usage.jsonl line: %s", exc)
        if records:
            return records, "usage.jsonl"

    # Fallback: scan per-case trace JSON files
    if trace_dir.exists():
        if case_ids is not None:
            trace_paths = [trace_dir / f"{cid}.json" for cid in case_ids if (trace_dir / f"{cid}.json").exists()]
        else:
            trace_paths = sorted(p for p in trace_dir.glob("*.json") if p.is_file())
        for tp in trace_paths:
            try:
                trace = AgentTrace.model_validate_json(tp.read_text(encoding="utf-8"))
                records.extend(trace.usage_records)
            except Exception as exc:
                logger.warning("Skipping unreadable trace %s during usage fallback: %s", tp, exc)
        if records:
            return records, "trace_fallback"

    return [], "none"


def aggregate_usage(records: list[UsageRecord], num_requests: int) -> dict[str, Any]:
    """Aggregate token usage and estimated cost per (provider, model), per stage, and overall."""
    denom = max(1, int(num_requests))
    by_model_acc: dict[tuple[str, str], dict[str, Any]] = {}
    by_stage_acc: dict[str, dict[str, Any]] = {}

    total_calls = 0
    total_in = 0
    total_out = 0
    total_tok = 0
    total_cost = 0.0

    for rec in records:
        provider = rec.provider or "google-ai-studio"
        model = rec.model
        stage = rec.stage or "unknown"
        in_tok = int(rec.input_tokens or 0)
        out_tok = int(rec.output_tokens or 0)
        tok = int(rec.total_tokens) if rec.total_tokens else (in_tok + out_tok)
        cost = (
            float(rec.estimated_cost_usd)
            if rec.estimated_cost_usd and rec.estimated_cost_usd > 0
            else estimate_cost_usd(model, in_tok, out_tok)
        )

        key = (provider, model)
        if key not in by_model_acc:
            by_model_acc[key] = {
                "provider": provider,
                "model": model,
                "calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "estimated_cost_usd": 0.0,
            }
        m = by_model_acc[key]
        m["calls"] += 1
        m["input_tokens"] += in_tok
        m["output_tokens"] += out_tok
        m["total_tokens"] += tok
        m["estimated_cost_usd"] += cost

        if stage not in by_stage_acc:
            by_stage_acc[stage] = {
                "stage": stage,
                "calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "estimated_cost_usd": 0.0,
            }
        s = by_stage_acc[stage]
        s["calls"] += 1
        s["input_tokens"] += in_tok
        s["output_tokens"] += out_tok
        s["total_tokens"] += tok
        s["estimated_cost_usd"] += cost

        total_calls += 1
        total_in += in_tok
        total_out += out_tok
        total_tok += tok
        total_cost += cost

    by_model: list[dict[str, Any]] = []
    for key in sorted(by_model_acc.keys()):
        row = by_model_acc[key]
        row["avg_tokens_per_request"] = row["total_tokens"] / denom
        row["estimated_cost_usd"] = round(row["estimated_cost_usd"], 6)
        row["cost_per_request_usd"] = row["estimated_cost_usd"] / denom
        by_model.append(row)

    by_stage: list[dict[str, Any]] = []
    for stage in sorted(by_stage_acc.keys()):
        row = by_stage_acc[stage]
        row["avg_tokens_per_request"] = row["total_tokens"] / denom
        row["estimated_cost_usd"] = round(row["estimated_cost_usd"], 6)
        row["cost_per_request_usd"] = row["estimated_cost_usd"] / denom
        by_stage.append(row)

    overall_cost = round(total_cost, 6)
    overall = {
        "num_requests": int(num_requests),
        "calls": total_calls,
        "input_tokens": total_in,
        "output_tokens": total_out,
        "total_tokens": total_tok,
        "avg_tokens_per_request": total_tok / denom,
        "estimated_cost_usd": overall_cost,
        "cost_per_request_usd": overall_cost / denom,
    }
    return {"by_model": by_model, "by_stage": by_stage, "overall": overall}


# --------------------------------------------------------------------------- markdown renderers


def render_evaluation_md(
    results: list[CaseAuditResult],
    csv_errors: list[str],
    metadata: dict[str, Any],
) -> str:
    """Render code/evaluation/evaluation.md with summary table + one verdict per scored case_id."""
    total = len(results)
    counts = defaultdict(int)
    axis_counts: dict[str, dict[str, int]] = {
        "evidence": defaultdict(int),
        "reasoning": defaultdict(int),
        "decision": defaultdict(int),
    }
    llm_count = 0
    sql_total_pairs = 0
    sql_cases_with_funded = 0
    sql_status_counts: dict[str, int] = defaultdict(int)
    sql_flagged_cases: list[CaseAuditResult] = []
    for r in results:
        counts[r.verdict] += 1
        axis_counts["evidence"][r.evidence] += 1
        axis_counts["reasoning"][r.reasoning] += 1
        axis_counts["decision"][r.decision] += 1
        if r.llm_judged:
            llm_count += 1
        sql_total_pairs += r.sql_checked_pairs
        if r.sql_checked_pairs > 0:
            sql_cases_with_funded += 1
            sql_status_counts[r.sql_status] += 1
        if r.sql_findings:
            sql_flagged_cases.append(r)

    def _pct(n: int) -> str:
        return f"{(100.0 * n / total):.1f}%" if total else "0.0%"

    lines: list[str] = [
        "# Independent Evaluation Report",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Scored Requests Evaluated | {total} |",
        f"| PASS | {counts['PASS']} ({_pct(counts['PASS'])}) |",
        f"| WARN | {counts['WARN']} ({_pct(counts['WARN'])}) |",
        f"| FAIL | {counts['FAIL']} ({_pct(counts['FAIL'])}) |",
        f"| LLM Judge Mode | `{metadata.get('eval_llm_mode', 'off')}` ({llm_count} cases judged) |",
        f"| Independent SQL Cross-Check | {sql_total_pairs} funded pairs across {sql_cases_with_funded} cases ({sql_status_counts['PASS']} PASS, {sql_status_counts['WARN']} WARN, {sql_status_counts['FAIL']} FAIL) |",
        f"| Input Requests | `{metadata.get('input_csv', '')}` |",
        f"| Audited Output | `{metadata.get('output_csv', '')}` |",
        f"| CSV Contract Errors | {len(csv_errors)} |",
        "",
        "### Axis Breakdown",
        "",
        "| Axis | PASS | WARN | FAIL |",
        "| --- | ---: | ---: | ---: |",
        f"| Evidence | {axis_counts['evidence']['PASS']} | {axis_counts['evidence']['WARN']} | {axis_counts['evidence']['FAIL']} |",
        f"| Reasoning | {axis_counts['reasoning']['PASS']} | {axis_counts['reasoning']['WARN']} | {axis_counts['reasoning']['FAIL']} |",
        f"| Decision | {axis_counts['decision']['PASS']} | {axis_counts['decision']['WARN']} | {axis_counts['decision']['FAIL']} |",
        "",
        "### Independent Direct SQL Cross-Check Summary",
        "",
        "| Check Metric | Count |",
        "| --- | ---: |",
        f"| Funded Pairs Cross-Checked | {sql_total_pairs} |",
        f"| Cases with Funded Pairs | {sql_cases_with_funded} |",
        f"| SQL Cross-Check PASS | {sql_status_counts['PASS']} |",
        f"| SQL Cross-Check WARN | {sql_status_counts['WARN']} |",
        f"| SQL Cross-Check FAIL | {sql_status_counts['FAIL']} |",
        f"| Cases with SQL Findings | {len(sql_flagged_cases)} |",
        "",
    ]

    if sql_flagged_cases:
        lines.append("#### Independent SQL Cross-Check Findings")
        lines.append("")
        for r in sql_flagged_cases[:25]:
            summary_msg = "; ".join(r.sql_findings[:3])
            lines.append(f"- `{r.case_id}` (**{r.sql_status}**): {_escape_md_cell(summary_msg, max_len=300)}")
        if len(sql_flagged_cases) > 25:
            lines.append(f"- ... and {len(sql_flagged_cases) - 25} more cases with independent SQL findings.")
        lines.append("")

    if csv_errors:
        lines.append("### CSV Contract Issues")
        lines.append("")
        for err in csv_errors:
            lines.append(f"- {err}")
        lines.append("")

    lines.extend(
        [
            "## Per-Case Verdicts",
            "",
            "| Case ID | Verdict | Evidence | Reasoning | Decision | Reason | Key Trace Steps |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for r in results:
        lines.append(
            f"| `{r.case_id}` | **{r.verdict}** | {r.evidence} | {r.reasoning} | {r.decision} "
            f"| {_escape_md_cell(r.reason)} | {_escape_md_cell(r.key_trace_steps, max_len=240)} |"
        )
    lines.append("")
    return "\n".join(lines)


def render_usage_report_md(agg: dict[str, Any], source_label: str) -> str:
    """Render code/evaluation/usage_report.md with per-model breakdowns and overall totals."""
    overall = agg["overall"]
    by_model = agg["by_model"]
    by_stage = agg["by_stage"]
    providers = sorted({m["provider"] for m in by_model})
    models = [m["model"] for m in by_model]

    lines: list[str] = [
        "# Token Usage and Cost Report",
        "",
        "## Overall Run Summary",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Requests in Run | {overall['num_requests']:,} |",
        f"| Usage Data Source | `{source_label}` |",
        f"| Model Providers | {', '.join(f'`{p}`' for p in providers) if providers else 'None'} |",
        f"| Models Used | {', '.join(f'`{m}`' for m in models) if models else 'None'} |",
        f"| Total Model Calls | {overall['calls']:,} |",
        f"| Total Input Tokens | {overall['input_tokens']:,} |",
        f"| Total Output Tokens | {overall['output_tokens']:,} |",
        f"| Total Tokens | {overall['total_tokens']:,} |",
        f"| Average Tokens / Request | {overall['avg_tokens_per_request']:,.1f} |",
        f"| Estimated Total Cost (USD) | ${overall['estimated_cost_usd']:.6f} |",
        f"| Estimated Cost / Request (USD) | ${overall['cost_per_request_usd']:.6f} |",
        "",
        "## Per-Model Breakdown",
        "",
        "| Provider | Model | Calls | Input Tokens | Output Tokens | Total Tokens | Avg Tokens / Request | Est. Total Cost (USD) | Est. Cost / Request (USD) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for m in by_model:
        lines.append(
            f"| `{m['provider']}` | `{m['model']}` | {m['calls']:,} | {m['input_tokens']:,} "
            f"| {m['output_tokens']:,} | {m['total_tokens']:,} | {m['avg_tokens_per_request']:,.1f} "
            f"| ${m['estimated_cost_usd']:.6f} | ${m['cost_per_request_usd']:.6f} |"
        )

    lines.append(
        f"| **Overall Total** | **All Models** | **{overall['calls']:,}** | **{overall['input_tokens']:,}** "
        f"| **{overall['output_tokens']:,}** | **{overall['total_tokens']:,}** "
        f"| **{overall['avg_tokens_per_request']:,.1f}** | **${overall['estimated_cost_usd']:.6f}** "
        f"| **${overall['cost_per_request_usd']:.6f}** |"
    )
    lines.append("")

    if len(models) > 1:
        lines.extend(
            [
                "## Run & Model Disclosure",
                "",
                "- This run combines traces across multiple Google AI Studio Free Tier models "
                f"({', '.join(f'`{m}`' for m in models)}) due to checkpoint-resumed execution and targeted case reruns.",
                "- All calls were executed on Google AI Studio Free Tier (`$0` out-of-pocket); "
                "estimated USD costs above reflect published per-token reference rates in `code/config.py`.",
                "",
            ]
        )

    if by_stage:
        lines.extend(
            [
                "## Per-Stage Breakdown",
                "",
                "| Stage | Calls | Input Tokens | Output Tokens | Total Tokens | Avg Tokens / Request | Est. Total Cost (USD) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for s in by_stage:
            lines.append(
                f"| `{s['stage']}` | {s['calls']:,} | {s['input_tokens']:,} | {s['output_tokens']:,} "
                f"| {s['total_tokens']:,} | {s['avg_tokens_per_request']:,.1f} | ${s['estimated_cost_usd']:.6f} |"
            )
        lines.append("")

    return "\n".join(lines)


# --------------------------------------------------------------------------- runner & CLI


def run_evaluation(
    input_csv: Path,
    output_csv: Path,
    trace_dir: Path,
    eval_md: Path,
    usage_md: Path,
    eval_llm_mode: EvalLlmMode | str = "selective",
    dataset_dir: Path | None = None,
    client: Any | None = None,
    config: Config | None = None,
) -> dict[str, Any]:
    """Run the full independent audit and write evaluation.md and usage_report.md."""
    cfg = config or Config.from_env()
    ds_dir = Path(dataset_dir) if dataset_dir is not None else cfg.dataset_dir
    input_path = Path(input_csv)
    output_path = Path(output_csv)
    traces_path = Path(trace_dir)
    eval_md_path = Path(eval_md)
    usage_md_path = Path(usage_md)

    requests = EvidenceStore.load_requests(input_path)
    output_rows, csv_errors = parse_output_csv(output_path)

    # Lazily create GeminiClient only when LLM judge is enabled and no client was injected
    active_client = client
    if active_client is None and str(eval_llm_mode).strip().lower() != "off" and cfg.gemini_api_key:
        active_client = GeminiClient(cfg)

    judge_prompt = _load_judge_prompt() if str(eval_llm_mode).strip().lower() != "off" else None

    results: list[CaseAuditResult] = []
    with EvidenceStore(dataset_dir=ds_dir) as store, _open_direct_sql_conns(ds_dir) as sql_conns:
        for req in requests:
            cid = req["case_id"]
            trace = load_trace(traces_path, cid)
            res = evaluate_case(
                request=req,
                output_row=output_rows.get(cid),
                store=store,
                trace=trace,
                eval_llm_mode=eval_llm_mode,
                client=active_client,
                config=cfg,
                judge_prompt=judge_prompt,
                sql_conns=sql_conns,
            )
            results.append(res)

    eval_md_path.parent.mkdir(parents=True, exist_ok=True)
    eval_content = render_evaluation_md(
        results=results,
        csv_errors=csv_errors,
        metadata={
            "eval_llm_mode": eval_llm_mode,
            "input_csv": input_path.as_posix(),
            "output_csv": output_path.as_posix(),
        },
    )
    eval_md_path.write_text(eval_content, encoding="utf-8", newline="\n")

    usage_records, source_label = load_usage_records(
        traces_path, case_ids=[r["case_id"] for r in requests]
    )
    usage_agg = aggregate_usage(usage_records, num_requests=len(requests))
    usage_md_path.parent.mkdir(parents=True, exist_ok=True)
    usage_md_path.write_text(
        render_usage_report_md(usage_agg, source_label=source_label),
        encoding="utf-8",
        newline="\n",
    )

    n_pass = sum(1 for r in results if r.verdict == "PASS")
    n_warn = sum(1 for r in results if r.verdict == "WARN")
    n_fail = sum(1 for r in results if r.verdict == "FAIL")

    return {
        "total": len(results),
        "pass": n_pass,
        "warn": n_warn,
        "fail": n_fail,
        "csv_errors": csv_errors,
        "results": results,
        "usage": usage_agg,
        "usage_source": source_label,
        "sql_crosscheck": {
            "checked_pairs": sum(r.sql_checked_pairs for r in results),
            "pass": sum(1 for r in results if r.sql_checked_pairs > 0 and r.sql_status == "PASS"),
            "warn": sum(1 for r in results if r.sql_status == "WARN"),
            "fail": sum(1 for r in results if r.sql_status == "FAIL"),
        },
    }


def _build_arg_parser(cfg: Config) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Independent Meridian campaign evaluator and token/cost usage report generator."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=cfg.dataset_dir / "marketing_requests.csv",
        help="Path to marketing_requests.csv (default: dataset/marketing_requests.csv)",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=cfg.output_csv_path,
        help="Path to generated output.csv (default: output.csv at repo root)",
    )
    parser.add_argument(
        "--trace-dir",
        type=Path,
        default=cfg.trace_dir,
        help="Directory containing per-case trace JSONs and usage.jsonl (default: code/traces)",
    )
    parser.add_argument(
        "--eval-md",
        type=Path,
        default=cfg.evaluation_dir / "evaluation.md",
        help="Output path for evaluation.md (default: code/evaluation/evaluation.md)",
    )
    parser.add_argument(
        "--usage-md",
        type=Path,
        default=cfg.evaluation_dir / "usage_report.md",
        help="Output path for usage_report.md (default: code/evaluation/usage_report.md)",
    )
    parser.add_argument(
        "--eval-llm-mode",
        choices=("selective", "all", "off"),
        default=cfg.eval_llm_mode,
        help="LLM judge invocation mode: selective, all, or off (default from EVAL_LLM_MODE)",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=cfg.dataset_dir,
        help="Path to dataset/ directory containing SQLite DBs and campaign_briefs/",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    cfg = Config.from_env()
    parser = _build_arg_parser(cfg)
    args = parser.parse_args(argv)

    summary = run_evaluation(
        input_csv=args.input,
        output_csv=args.output_csv,
        trace_dir=args.trace_dir,
        eval_md=args.eval_md,
        usage_md=args.usage_md,
        eval_llm_mode=args.eval_llm_mode,
        dataset_dir=args.dataset_dir,
        config=cfg,
    )
    print(
        f"Evaluated {summary['total']} cases: "
        f"{summary['pass']} PASS, {summary['warn']} WARN, {summary['fail']} FAIL. "
        f"Wrote {args.eval_md} and {args.usage_md}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
