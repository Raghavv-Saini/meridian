"""Tests for the independent 500-case evaluator and usage report generator (Task 8)."""

from __future__ import annotations

import csv
import json
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

CODE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import Config, estimate_cost_usd  # noqa: E402
from db_loader import EvidenceStore  # noqa: E402
from evaluation import main as eval_main  # noqa: E402
from schemas import OUTPUT_CSV_COLUMNS, AgentTrace, UsageRecord, VerificationResult  # noqa: E402


# --------------------------------------------------------------------------- helpers


def _load_sample_subset(case_ids: list[str]) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Load matching request rows and worked output rows from dataset/sample_*.csv."""
    req_rows: list[dict[str, str]] = []
    with (DATASET_DIR / "sample_marketing_requests.csv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["case_id"] in case_ids:
                req_rows.append(row)

    out_rows: list[dict[str, str]] = []
    with (DATASET_DIR / "sample_output.csv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["case_id"] in case_ids:
                out_rows.append(row)

    order = {cid: i for i, cid in enumerate(case_ids)}
    req_rows.sort(key=lambda r: order[r["case_id"]])
    out_rows.sort(key=lambda r: order[r["case_id"]])
    return req_rows, out_rows


def _write_csv(path: Path, fieldnames: list[str] | tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_trace(trace_dir: Path, case_id: str, campaign_id: str, as_of: str, **extra: Any) -> None:
    trace_dir.mkdir(parents=True, exist_ok=True)
    trace = AgentTrace(
        case_id=case_id,
        campaign_id=campaign_id,
        as_of=as_of,
        model_used=extra.get("model_used", "gemini-2.5-flash"),
        escalated=extra.get("escalated", False),
        escalation_reason=extra.get("escalation_reason"),
        attempts=extra.get("attempts", 1),
        retrieved_source_ids=extra.get("retrieved_source_ids", [case_id]),
        tool_calls=extra.get("tool_calls", [{"name": "solve_allocation_tool", "args": {}, "result": {}}]),
        verification=VerificationResult(passed=True),
        usage_records=extra.get("usage_records", []),
    )
    (trace_dir / f"{case_id}.json").write_text(trace.model_dump_json(indent=2), encoding="utf-8")


def _find_future_report_id(as_of: str) -> str:
    """Find a real outcome report_id in dataset/outcome_reports.sqlite dated strictly after as_of."""
    conn = sqlite3.connect(f"file:{(DATASET_DIR / 'outcome_reports.sqlite').as_posix()}?mode=ro", uri=True)
    try:
        row = conn.execute(
            "SELECT report_id FROM outcome_reports WHERE reported_on > ? ORDER BY reported_on ASC LIMIT 1",
            (as_of,),
        ).fetchone()
        assert row is not None, f"No outcome report found after {as_of}"
        return str(row[0])
    finally:
        conn.close()


class _FakeJudgeClient:
    """Minimal mock GeminiClient recording eval judge invocations."""

    def __init__(self, payload: dict[str, Any] | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.payload = payload or {
            "verdict": "PASS",
            "evidence": "PASS",
            "reasoning": "PASS",
            "decision": "PASS",
            "reason": "All checks verified.",
        }

    def generate(self, contents: Any, **kwargs: Any) -> Any:
        self.calls.append({"contents": contents, **kwargs})
        return SimpleNamespace(
            text=json.dumps(self.payload),
            model=kwargs.get("model") or "gemini-2.5-flash",
            usage=UsageRecord(
                case_id=kwargs.get("case_id"),
                model=kwargs.get("model") or "gemini-2.5-flash",
                stage=kwargs.get("stage", "eval"),
                input_tokens=100,
                output_tokens=40,
                total_tokens=140,
                estimated_cost_usd=0.00013,
            ),
        )


# --------------------------------------------------------------------------- tests


def test_clean_sample_case_passes_independent_audit(tmp_path: Path) -> None:
    req_rows, out_rows = _load_sample_subset(["case_01", "case_02"])
    input_csv = tmp_path / "requests.csv"
    output_csv = tmp_path / "output.csv"
    trace_dir = tmp_path / "traces"
    eval_md = tmp_path / "evaluation.md"
    usage_md = tmp_path / "usage_report.md"

    _write_csv(input_csv, list(req_rows[0].keys()), req_rows)
    _write_csv(output_csv, OUTPUT_CSV_COLUMNS, out_rows)
    for r in req_rows:
        _write_trace(trace_dir, r["case_id"], r["campaign_id"], r["as_of"])

    summary = eval_main.run_evaluation(
        input_csv=input_csv,
        output_csv=output_csv,
        trace_dir=trace_dir,
        eval_md=eval_md,
        usage_md=usage_md,
        eval_llm_mode="off",
        dataset_dir=DATASET_DIR,
    )

    assert summary["total"] == 2
    assert summary["fail"] == 0
    assert summary["pass"] == 2
    text = eval_md.read_text(encoding="utf-8")
    assert "case_01" in text
    assert "case_02" in text
    assert "PASS" in text


def test_detects_tampered_allocation(tmp_path: Path) -> None:
    """Tampering with allocation_usd (budget mismatch or cap breach) must FAIL on Decision axis."""
    req_rows, out_rows = _load_sample_subset(["case_01"])
    tampered = dict(out_rows[0])
    allocs = json.loads(tampered["allocations_json"])
    # Inflate Boston text ad allocation beyond its $55 ad_limit AND break budget sum
    allocs[0]["allocation_usd"] = 120
    tampered["allocations_json"] = json.dumps(allocs, separators=(",", ":"))

    input_csv = tmp_path / "requests.csv"
    output_csv = tmp_path / "output.csv"
    trace_dir = tmp_path / "traces"
    eval_md = tmp_path / "evaluation.md"
    usage_md = tmp_path / "usage_report.md"

    _write_csv(input_csv, list(req_rows[0].keys()), req_rows)
    _write_csv(output_csv, OUTPUT_CSV_COLUMNS, [tampered])
    _write_trace(trace_dir, "case_01", req_rows[0]["campaign_id"], req_rows[0]["as_of"])

    summary = eval_main.run_evaluation(
        input_csv=input_csv,
        output_csv=output_csv,
        trace_dir=trace_dir,
        eval_md=eval_md,
        usage_md=usage_md,
        eval_llm_mode="off",
        dataset_dir=DATASET_DIR,
    )

    assert summary["fail"] == 1
    result = summary["results"][0]
    assert result.case_id == "case_01"
    assert result.verdict == "FAIL"
    assert result.decision == "FAIL"
    assert any("budget mismatch" in e.lower() or "ad limit" in e.lower() for e in result.hard_errors)


def test_detects_future_source_id_leak(tmp_path: Path) -> None:
    """Citing a real DB record dated after as_of must FAIL on Evidence axis."""
    req_rows, out_rows = _load_sample_subset(["case_01"])
    as_of = req_rows[0]["as_of"]
    future_rid = _find_future_report_id(as_of)

    tampered = dict(out_rows[0])
    refs = json.loads(tampered["evidence_refs_json"])
    refs.append({"source_id": future_rid, "detail": "Leaked post-cutoff report"})
    tampered["evidence_refs_json"] = json.dumps(refs, separators=(",", ":"))

    input_csv = tmp_path / "requests.csv"
    output_csv = tmp_path / "output.csv"
    trace_dir = tmp_path / "traces"
    eval_md = tmp_path / "evaluation.md"
    usage_md = tmp_path / "usage_report.md"

    _write_csv(input_csv, list(req_rows[0].keys()), req_rows)
    _write_csv(output_csv, OUTPUT_CSV_COLUMNS, [tampered])
    _write_trace(trace_dir, "case_01", req_rows[0]["campaign_id"], as_of)

    summary = eval_main.run_evaluation(
        input_csv=input_csv,
        output_csv=output_csv,
        trace_dir=trace_dir,
        eval_md=eval_md,
        usage_md=usage_md,
        eval_llm_mode="off",
        dataset_dir=DATASET_DIR,
    )

    assert summary["fail"] == 1
    result = summary["results"][0]
    assert result.verdict == "FAIL"
    assert result.evidence == "FAIL"
    assert future_rid in result.reason or any(future_rid in e for e in result.hard_errors)
    assert any("after as_of" in e.lower() or "future" in e.lower() for e in result.hard_errors)


def test_one_verdict_per_case_coverage_including_missing_row(tmp_path: Path) -> None:
    """Every input case_id must get exactly one explicit verdict in evaluation.md, even if missing from output.csv."""
    req_rows, out_rows = _load_sample_subset(["case_01", "case_02", "case_03"])
    # Omit case_02 from output.csv to verify missing-row detection & 100% coverage
    partial_out = [r for r in out_rows if r["case_id"] != "case_02"]

    input_csv = tmp_path / "requests.csv"
    output_csv = tmp_path / "output.csv"
    trace_dir = tmp_path / "traces"
    eval_md = tmp_path / "evaluation.md"
    usage_md = tmp_path / "usage_report.md"

    _write_csv(input_csv, list(req_rows[0].keys()), req_rows)
    _write_csv(output_csv, OUTPUT_CSV_COLUMNS, partial_out)
    for r in req_rows:
        _write_trace(trace_dir, r["case_id"], r["campaign_id"], r["as_of"])

    summary = eval_main.run_evaluation(
        input_csv=input_csv,
        output_csv=output_csv,
        trace_dir=trace_dir,
        eval_md=eval_md,
        usage_md=usage_md,
        eval_llm_mode="off",
        dataset_dir=DATASET_DIR,
    )

    assert summary["total"] == 3
    by_id = {r.case_id: r for r in summary["results"]}
    assert list(by_id.keys()) == ["case_01", "case_02", "case_03"]
    assert by_id["case_01"].verdict == "PASS"
    assert by_id["case_02"].verdict == "FAIL"
    assert by_id["case_03"].verdict == "PASS"

    md = eval_md.read_text(encoding="utf-8")
    # Every case_id appears as a verdict row in evaluation.md with explicit verdict & trace steps
    for cid in ("case_01", "case_02", "case_03"):
        assert f"| `{cid}` |" in md or f"| {cid} |" in md
    assert "solve_allocation_tool" in md


def test_usage_report_exact_aggregation_math_from_jsonl(tmp_path: Path) -> None:
    """usage_report.md must compute exact per-model and overall calls, tokens, per-request averages, and costs."""
    req_rows, out_rows = _load_sample_subset(["case_01", "case_02", "case_03", "case_04"])
    input_csv = tmp_path / "requests.csv"
    output_csv = tmp_path / "output.csv"
    trace_dir = tmp_path / "traces"
    eval_md = tmp_path / "evaluation.md"
    usage_md = tmp_path / "usage_report.md"

    _write_csv(input_csv, list(req_rows[0].keys()), req_rows)
    _write_csv(output_csv, OUTPUT_CSV_COLUMNS, out_rows)
    trace_dir.mkdir(parents=True, exist_ok=True)

    # 4 requests, 3 calls across 2 models
    records = [
        UsageRecord(
            case_id="case_01",
            provider="google-ai-studio",
            model="gemini-2.5-flash",
            stage="fast",
            input_tokens=1000,
            output_tokens=500,
            total_tokens=1500,
            estimated_cost_usd=estimate_cost_usd("gemini-2.5-flash", 1000, 500),
            latency_ms=420,
        ),
        UsageRecord(
            case_id="case_02",
            provider="google-ai-studio",
            model="gemini-2.5-flash",
            stage="fast",
            input_tokens=2000,
            output_tokens=1000,
            total_tokens=3000,
            estimated_cost_usd=estimate_cost_usd("gemini-2.5-flash", 2000, 1000),
            latency_ms=510,
        ),
        UsageRecord(
            case_id="case_03",
            provider="google-ai-studio",
            model="gemini-2.5-pro",
            stage="strong",
            input_tokens=4000,
            output_tokens=2000,
            total_tokens=6000,
            estimated_cost_usd=estimate_cost_usd("gemini-2.5-pro", 4000, 2000),
            latency_ms=1200,
        ),
    ]
    with (trace_dir / "usage.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(rec.model_dump_json() + "\n")

    eval_main.run_evaluation(
        input_csv=input_csv,
        output_csv=output_csv,
        trace_dir=trace_dir,
        eval_md=eval_md,
        usage_md=usage_md,
        eval_llm_mode="off",
        dataset_dir=DATASET_DIR,
    )

    loaded, src = eval_main.load_usage_records(trace_dir)
    assert src == "usage.jsonl"
    assert len(loaded) == 3

    agg = eval_main.aggregate_usage(loaded, num_requests=4)
    # Flash: 2 calls, 3000 in, 1500 out, 4500 total, avg 1125.0/req
    # Cost flash: (3000/1e6)*0.30 + (1500/1e6)*2.50 = 0.0009 + 0.00375 = 0.00465
    # Pro: 1 call, 4000 in, 2000 out, 6000 total, avg 1500.0/req
    # Cost pro: (4000/1e6)*1.25 + (2000/1e6)*10.00 = 0.005 + 0.02 = 0.025
    # Overall: 3 calls, 7000 in, 3500 out, 10500 total, avg 2625.0/req, cost 0.02965, cost/req 0.0074125
    overall = agg["overall"]
    assert overall["calls"] == 3
    assert overall["input_tokens"] == 7000
    assert overall["output_tokens"] == 3500
    assert overall["total_tokens"] == 10500
    assert overall["avg_tokens_per_request"] == pytest.approx(2625.0)
    assert overall["estimated_cost_usd"] == pytest.approx(0.02965, abs=1e-6)
    assert overall["cost_per_request_usd"] == pytest.approx(0.02965 / 4.0, abs=1e-7)

    by_model = {m["model"]: m for m in agg["by_model"]}
    assert by_model["gemini-2.5-flash"]["calls"] == 2
    assert by_model["gemini-2.5-flash"]["total_tokens"] == 4500
    assert by_model["gemini-2.5-pro"]["calls"] == 1
    assert by_model["gemini-2.5-pro"]["total_tokens"] == 6000

    report = usage_md.read_text(encoding="utf-8")
    assert "google-ai-studio" in report
    assert "gemini-2.5-flash" in report
    assert "gemini-2.5-pro" in report
    assert "10,500" in report
    assert "2,625.0" in report
    assert "$0.029650" in report or "$0.02965" in report


def test_usage_report_trace_fallback_when_usage_jsonl_missing(tmp_path: Path) -> None:
    """When usage.jsonl is absent, usage_report.md falls back to usage_records inside trace JSON files."""
    trace_dir = tmp_path / "traces"
    rec = UsageRecord(
        case_id="case_01",
        provider="google-ai-studio",
        model="gemini-2.5-flash",
        stage="fast",
        input_tokens=500,
        output_tokens=200,
        total_tokens=700,
        estimated_cost_usd=estimate_cost_usd("gemini-2.5-flash", 500, 200),
    )
    _write_trace(trace_dir, "case_01", "campaign_03", "2026-06-05", usage_records=[rec])

    loaded, src = eval_main.load_usage_records(trace_dir, case_ids=["case_01"])
    assert src == "trace_fallback"
    assert len(loaded) == 1
    agg = eval_main.aggregate_usage(loaded, num_requests=1)
    assert agg["overall"]["calls"] == 1
    assert agg["overall"]["total_tokens"] == 700
    assert agg["overall"]["estimated_cost_usd"] == pytest.approx(0.00065, abs=1e-6)


def test_selective_llm_judge_mode_and_conservative_verdict_merge(tmp_path: Path) -> None:
    """selective runs LLM judge on creative/A/B cases (case_01), skips plain passing cases (case_02),
    and never lets LLM PASS override a deterministic FAIL."""
    req_rows, out_rows = _load_sample_subset(["case_01", "case_02"])
    input_csv = tmp_path / "requests.csv"
    output_csv = tmp_path / "output.csv"
    trace_dir = tmp_path / "traces"
    eval_md = tmp_path / "evaluation.md"
    usage_md = tmp_path / "usage_report.md"

    _write_csv(input_csv, list(req_rows[0].keys()), req_rows)
    _write_csv(output_csv, OUTPUT_CSV_COLUMNS, out_rows)
    for r in req_rows:
        _write_trace(trace_dir, r["case_id"], r["campaign_id"], r["as_of"])

    # case_01 has creative_recommendations + ab_tests -> selective should invoke judge on case_01, skip case_02
    fake_client = _FakeJudgeClient(
        payload={
            "verdict": "WARN",
            "evidence": "PASS",
            "reasoning": "WARN",
            "decision": "PASS",
            "reason": "Opening-shot rationale could be more specific.",
        }
    )
    cfg = Config(eval_model="gemini-2.5-flash", eval_llm_mode="selective", dataset_dir=DATASET_DIR)

    summary = eval_main.run_evaluation(
        input_csv=input_csv,
        output_csv=output_csv,
        trace_dir=trace_dir,
        eval_md=eval_md,
        usage_md=usage_md,
        eval_llm_mode="selective",
        dataset_dir=DATASET_DIR,
        client=fake_client,
        config=cfg,
    )

    called_cases = [c["case_id"] for c in fake_client.calls]
    assert called_cases == ["case_01"]
    by_id = {r.case_id: r for r in summary["results"]}
    assert by_id["case_01"].verdict == "WARN"
    assert by_id["case_01"].reasoning == "WARN"
    assert by_id["case_02"].verdict == "PASS"


def test_cli_entrypoint_end_to_end(tmp_path: Path) -> None:
    """Verify CLI flags --input, --output-csv, --trace-dir, --eval-md, --usage-md, --eval-llm-mode."""
    req_rows, out_rows = _load_sample_subset(["case_01", "case_03"])
    input_csv = tmp_path / "requests.csv"
    output_csv = tmp_path / "output.csv"
    trace_dir = tmp_path / "traces"
    eval_md = tmp_path / "eval" / "evaluation.md"
    usage_md = tmp_path / "eval" / "usage_report.md"

    _write_csv(input_csv, list(req_rows[0].keys()), req_rows)
    _write_csv(output_csv, OUTPUT_CSV_COLUMNS, out_rows)
    for r in req_rows:
        _write_trace(trace_dir, r["case_id"], r["campaign_id"], r["as_of"])

    exit_code = eval_main.main(
        [
            "--input",
            str(input_csv),
            "--output-csv",
            str(output_csv),
            "--trace-dir",
            str(trace_dir),
            "--eval-md",
            str(eval_md),
            "--usage-md",
            str(usage_md),
            "--eval-llm-mode",
            "off",
        ]
    )
    assert exit_code == 0
    assert eval_md.exists()
    assert usage_md.exists()
    assert "case_01" in eval_md.read_text(encoding="utf-8")
    assert "case_03" in eval_md.read_text(encoding="utf-8")


def test_llm_pass_cannot_override_deterministic_fail(tmp_path: Path) -> None:
    """Even when the LLM judge returns PASS, a deterministic FAIL must remain FAIL."""
    req_rows, out_rows = _load_sample_subset(["case_01"])
    tampered = dict(out_rows[0])
    allocs = json.loads(tampered["allocations_json"])
    allocs[0]["allocation_usd"] = 120
    tampered["allocations_json"] = json.dumps(allocs, separators=(",", ":"))

    input_csv = tmp_path / "requests.csv"
    output_csv = tmp_path / "output.csv"
    trace_dir = tmp_path / "traces"
    eval_md = tmp_path / "evaluation.md"
    usage_md = tmp_path / "usage_report.md"

    _write_csv(input_csv, list(req_rows[0].keys()), req_rows)
    _write_csv(output_csv, OUTPUT_CSV_COLUMNS, [tampered])
    _write_trace(trace_dir, "case_01", req_rows[0]["campaign_id"], req_rows[0]["as_of"])

    fake_client = _FakeJudgeClient(
        payload={
            "verdict": "PASS",
            "evidence": "PASS",
            "reasoning": "PASS",
            "decision": "PASS",
            "reason": "Looks good to me.",
        }
    )
    cfg = Config(eval_model="gemini-2.5-flash", eval_llm_mode="selective", dataset_dir=DATASET_DIR)

    summary = eval_main.run_evaluation(
        input_csv=input_csv,
        output_csv=output_csv,
        trace_dir=trace_dir,
        eval_md=eval_md,
        usage_md=usage_md,
        eval_llm_mode="selective",
        dataset_dir=DATASET_DIR,
        client=fake_client,
        config=cfg,
    )

    assert len(fake_client.calls) == 1
    assert summary["fail"] == 1
    assert summary["results"][0].verdict == "FAIL"
    assert summary["results"][0].decision == "FAIL"


def test_eval_llm_mode_all_judges_every_valid_case(tmp_path: Path) -> None:
    """eval_llm_mode='all' invokes eval_model on every valid case, including plain passing cases."""
    req_rows, out_rows = _load_sample_subset(["case_01", "case_02"])
    input_csv = tmp_path / "requests.csv"
    output_csv = tmp_path / "output.csv"
    trace_dir = tmp_path / "traces"
    eval_md = tmp_path / "evaluation.md"
    usage_md = tmp_path / "usage_report.md"

    _write_csv(input_csv, list(req_rows[0].keys()), req_rows)
    _write_csv(output_csv, OUTPUT_CSV_COLUMNS, out_rows)
    for r in req_rows:
        _write_trace(trace_dir, r["case_id"], r["campaign_id"], r["as_of"])

    fake_client = _FakeJudgeClient()
    cfg = Config(eval_model="gemini-2.5-pro", eval_llm_mode="all", dataset_dir=DATASET_DIR)

    eval_main.run_evaluation(
        input_csv=input_csv,
        output_csv=output_csv,
        trace_dir=trace_dir,
        eval_md=eval_md,
        usage_md=usage_md,
        eval_llm_mode="all",
        dataset_dir=DATASET_DIR,
        client=fake_client,
        config=cfg,
    )

    assert [c["case_id"] for c in fake_client.calls] == ["case_01", "case_02"]
    assert all(c["model"] == "gemini-2.5-pro" for c in fake_client.calls)


def test_detects_inconsistent_test_feasibility_math(tmp_path: Path) -> None:
    """Proposed test with fits_budget contradicting estimated_cost_usd vs available_for_test_usd must FAIL Reasoning."""
    req_rows, out_rows = _load_sample_subset(["case_01"])
    tampered = dict(out_rows[0])
    comps = json.loads(tampered["comparisons_json"])
    comps[1]["estimated_cost_usd"] = 50
    comps[1]["available_for_test_usd"] = 15
    comps[1]["fits_budget"] = True  # Contradicts 50 > 15!
    tampered["comparisons_json"] = json.dumps(comps, separators=(",", ":"))

    input_csv = tmp_path / "requests.csv"
    output_csv = tmp_path / "output.csv"
    trace_dir = tmp_path / "traces"
    eval_md = tmp_path / "evaluation.md"
    usage_md = tmp_path / "usage_report.md"

    _write_csv(input_csv, list(req_rows[0].keys()), req_rows)
    _write_csv(output_csv, OUTPUT_CSV_COLUMNS, [tampered])
    _write_trace(trace_dir, "case_01", req_rows[0]["campaign_id"], req_rows[0]["as_of"])

    summary = eval_main.run_evaluation(
        input_csv=input_csv,
        output_csv=output_csv,
        trace_dir=trace_dir,
        eval_md=eval_md,
        usage_md=usage_md,
        eval_llm_mode="off",
        dataset_dir=DATASET_DIR,
    )

    assert summary["fail"] == 1
    res = summary["results"][0]
    assert res.verdict == "FAIL"
    assert res.reasoning == "FAIL"
    assert any("fits_budget" in e for e in res.hard_errors)


def _create_synthetic_sql_dbs(
    ds_dir: Path,
    *,
    deliveries: list[tuple[str, str, str, float, str]],
    outcomes: list[tuple[str, str, str, int | None, str, str | None]],
    secondaries: list[tuple[str, str, str, int | None, int | None, int, str, str | None]],
) -> None:
    """Create minimal delivery_report, outcome_reports, and secondary_reports SQLite DBs."""
    ds_dir.mkdir(parents=True, exist_ok=True)

    c_del = sqlite3.connect(ds_dir / "delivery_report.sqlite")
    c_del.execute(
        """
        CREATE TABLE delivery_report (
            delivery_id TEXT PRIMARY KEY NOT NULL,
            scope_id TEXT NOT NULL,
            delivery_date TEXT NOT NULL,
            spend_usd REAL NOT NULL,
            ad_id TEXT NOT NULL
        )
        """
    )
    c_del.executemany(
        "INSERT INTO delivery_report (delivery_id, scope_id, delivery_date, spend_usd, ad_id) VALUES (?, ?, ?, ?, ?)",
        deliveries,
    )
    c_del.commit()
    c_del.close()

    c_out = sqlite3.connect(ds_dir / "outcome_reports.sqlite")
    c_out.execute(
        """
        CREATE TABLE outcome_reports (
            report_id TEXT PRIMARY KEY NOT NULL,
            delivery_id TEXT NOT NULL,
            event TEXT NOT NULL,
            count INTEGER,
            reported_on TEXT NOT NULL,
            settles_on TEXT
        )
        """
    )
    c_out.executemany(
        "INSERT INTO outcome_reports (report_id, delivery_id, event, count, reported_on, settles_on) VALUES (?, ?, ?, ?, ?, ?)",
        outcomes,
    )
    c_out.commit()
    c_out.close()

    c_sec = sqlite3.connect(ds_dir / "secondary_reports.sqlite")
    c_sec.execute(
        """
        CREATE TABLE secondary_reports (
            report_id TEXT PRIMARY KEY NOT NULL,
            delivery_id TEXT NOT NULL,
            metric TEXT NOT NULL,
            numerator INTEGER,
            denominator INTEGER,
            window_days INTEGER NOT NULL,
            reported_on TEXT NOT NULL,
            settles_on TEXT
        )
        """
    )
    c_sec.executemany(
        "INSERT INTO secondary_reports (report_id, delivery_id, metric, numerator, denominator, window_days, reported_on, settles_on) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        secondaries,
    )
    c_sec.commit()
    c_sec.close()


def test_independent_sql_crosscheck_catches_metric_mismatch_even_when_accountant_is_buggy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Even if accountant.py is mocked/buggy and agrees with tampered row metrics,
    the independent direct SQL cross-check must catch the mismatch and downgrade to WARN."""
    req_rows, out_rows = _load_sample_subset(["case_02"])
    tampered = dict(out_rows[0])
    allocs = json.loads(tampered["allocations_json"])
    funded_ad = allocs[0]["ad_variant_id"]
    funded_scope = allocs[0]["scope"]["scope_id"]

    dms = json.loads(tampered["decision_metrics_json"])
    bogus_primary: float | None = None
    bogus_secondary: float | None = None
    for dm in dms:
        if dm["ad_variant_id"] == funded_ad and dm["scope"]["scope_id"] == funded_scope:
            bogus_primary = round(float(dm["primary"]["value"]) + 5.25, 2)
            bogus_secondary = round(float(dm["secondary"]["value"]) + 1.5, 2)
            dm["primary"]["value"] = bogus_primary
            dm["secondary"]["value"] = bogus_secondary
    assert bogus_primary is not None and bogus_secondary is not None
    tampered["decision_metrics_json"] = json.dumps(dms, separators=(",", ":"))

    # Simulate a buggy accountant.py that returns the exact same wrong numbers as the output row,
    # so verify_case_plan alone would mistakenly grade the row PASS.
    orig_compute = eval_main.compute_decision_metrics

    def _buggy_compute(request: dict[str, Any], raw_evidence: dict[str, Any]) -> list[dict[str, Any]]:
        metrics = orig_compute(request, raw_evidence)
        for m in metrics:
            if m["ad_variant_id"] == funded_ad and m["scope"]["scope_id"] == funded_scope:
                m["primary"]["value"] = bogus_primary
                m["secondary"]["value"] = bogus_secondary
        return metrics

    monkeypatch.setattr(eval_main, "compute_decision_metrics", _buggy_compute)

    input_csv = tmp_path / "requests.csv"
    output_csv = tmp_path / "output.csv"
    trace_dir = tmp_path / "traces"
    eval_md = tmp_path / "evaluation.md"
    usage_md = tmp_path / "usage_report.md"

    _write_csv(input_csv, list(req_rows[0].keys()), req_rows)
    _write_csv(output_csv, OUTPUT_CSV_COLUMNS, [tampered])
    _write_trace(trace_dir, "case_02", req_rows[0]["campaign_id"], req_rows[0]["as_of"])

    summary = eval_main.run_evaluation(
        input_csv=input_csv,
        output_csv=output_csv,
        trace_dir=trace_dir,
        eval_md=eval_md,
        usage_md=usage_md,
        eval_llm_mode="off",
        dataset_dir=DATASET_DIR,
    )

    assert summary["pass"] == 0
    assert summary["warn"] == 1
    assert summary["fail"] == 0
    res = summary["results"][0]
    assert res.verdict == "WARN"
    assert res.sql_status == "WARN"
    assert res.sql_checked_pairs >= 1
    assert any("independent_sql_check" in w and "primary" in w for w in res.warnings)
    assert any("independent_sql_check" in w and "secondary" in w for w in res.warnings)

    md_text = eval_md.read_text(encoding="utf-8")
    assert "Independent Direct SQL Cross-Check Summary" in md_text
    assert "independent_sql_check" in md_text


def test_independent_sql_crosscheck_fails_on_secondary_breach_and_pending_with_strict_cutoff(
    tmp_path: Path,
) -> None:
    """Direct SQL cross-check must FAIL when secondary fails limit or is pending at as_of,
    and must ignore delivery_date > as_of and reported_on > as_of rows."""
    ds_dir = tmp_path / "synthetic_ds"
    as_of = "2026-06-10"
    _create_synthetic_sql_dbs(
        ds_dir,
        deliveries=[
            # Funded pair 1: secondary fails limit (15/100 = 15% > 10% limit); post-cutoff delivery must be ignored
            ("del_1", "scope_1", "2026-06-05", 100.0, "ad_fail_sec"),
            ("del_1_future", "scope_1", "2026-06-15", 999.0, "ad_fail_sec"),
            # Funded pair 2: secondary is pending at as_of (settled only on 2026-06-12 > as_of)
            ("del_2", "scope_2", "2026-06-06", 80.0, "ad_pending_sec"),
        ],
        outcomes=[
            ("or_1", "del_1", "signup", 10, "2026-06-08", None),
            ("or_1_future", "del_1", "signup", 50, "2026-06-12", None),
            ("or_2", "del_2", "signup", 8, "2026-06-09", None),
        ],
        secondaries=[
            ("sr_1_old", "del_1", "refund_rate", 2, 100, 7, "2026-06-06", None),
            ("sr_1_latest", "del_1", "refund_rate", 15, 100, 7, "2026-06-09", None),
            ("sr_1_future", "del_1", "refund_rate", 1, 100, 7, "2026-06-14", None),
            ("sr_2_pending", "del_2", "refund_rate", None, None, 7, "2026-06-09", "2026-06-12"),
            ("sr_2_future_settled", "del_2", "refund_rate", 1, 100, 7, "2026-06-12", None),
        ],
    )

    request = {
        "case_id": "case_syn",
        "campaign_id": "campaign_syn",
        "as_of": as_of,
        "objective": "cost_per_outcome",
        "success_event": "signup",
        "outcome_value_usd": None,
        "incentive_cost_usd": None,
        "secondary_metric": "refund_rate",
        "secondary_operator": "<=",
        "secondary_limit_pct": 10.0,
    }

    # Test A: secondary fails limit in SQL despite row claiming 4.0% / meets_limit=True
    row_fail_sec = {
        "case_id": "case_syn",
        "allocations_json": json.dumps(
            [{"ad_variant_id": "ad_fail_sec", "scope": {"scope_id": "scope_1"}, "allocation_usd": 50}]
        ),
        "unallocated_budget_usd": "0",
        "decision_metrics_json": json.dumps(
            [
                {
                    "ad_variant_id": "ad_fail_sec",
                    "scope": {"scope_id": "scope_1"},
                    "spend_usd": 100.0,
                    "qualifying_outcomes": 10,
                    "primary": {"name": "cost_per_outcome", "value": 10.0, "unit": "USD", "status": "confirmed"},
                    "secondary": {
                        "name": "refund_rate",
                        "value": 4.0,
                        "unit": "percent",
                        "status": "confirmed",
                        "operator": "<=",
                        "limit": 10,
                        "meets_limit": True,
                    },
                }
            ]
        ),
        "creative_recommendations_json": "[]",
        "comparisons_json": "[]",
        "evidence_refs_json": "[]",
        "rationale": "Test rationale.",
    }
    plan_a, errs_a = eval_main.row_to_case_plan(row_fail_sec)
    assert plan_a is not None and not errs_a
    res_a = eval_main.independent_sql_crosscheck(plan_a, request, ds_dir)
    assert res_a.status == "FAIL"
    assert any("fails secondary limit" in e for e in res_a.errors)
    assert any("secondary refund_rate mismatch" in w for w in res_a.warnings)
    # Confirm post-cutoff delivery and post-cutoff outcome/secondary rows were NOT included
    assert res_a.pair_details[0]["sql_spend_usd"] == pytest.approx(100.0)
    assert res_a.pair_details[0]["sql_qualifying_outcomes"] == 10
    assert res_a.pair_details[0]["sql_secondary_pct"] == pytest.approx(15.0)

    # Test B: secondary is pending at as_of (post-cutoff settled row must be ignored)
    row_pending_sec = {
        "case_id": "case_syn",
        "allocations_json": json.dumps(
            [{"ad_variant_id": "ad_pending_sec", "scope": {"scope_id": "scope_2"}, "allocation_usd": 50}]
        ),
        "unallocated_budget_usd": "0",
        "decision_metrics_json": json.dumps(
            [
                {
                    "ad_variant_id": "ad_pending_sec",
                    "scope": {"scope_id": "scope_2"},
                    "spend_usd": 80.0,
                    "qualifying_outcomes": 8,
                    "primary": {"name": "cost_per_outcome", "value": 10.0, "unit": "USD", "status": "confirmed"},
                    "secondary": {
                        "name": "refund_rate",
                        "value": 1.0,
                        "unit": "percent",
                        "status": "confirmed",
                        "operator": "<=",
                        "limit": 10,
                        "meets_limit": True,
                    },
                }
            ]
        ),
        "creative_recommendations_json": "[]",
        "comparisons_json": "[]",
        "evidence_refs_json": "[]",
        "rationale": "Test rationale.",
    }
    plan_b, errs_b = eval_main.row_to_case_plan(row_pending_sec)
    assert plan_b is not None and not errs_b
    res_b = eval_main.independent_sql_crosscheck(plan_b, request, ds_dir)
    assert res_b.status == "FAIL"
    assert any("pending secondary evidence" in e for e in res_b.errors)


def test_independent_sql_crosscheck_objectives_and_tolerance() -> None:
    """Verify cost_per_outcome, max_confirmed_outcomes, and CSV-valued net_value with 0.011 tolerance."""
    req_rows, out_rows = _load_sample_subset(["case_01", "case_03", "case_12"])
    reqs = {r["case_id"]: r for r in req_rows}
    outs = {r["case_id"]: r for r in out_rows}

    # All three objectives pass cleanly against dataset/ SQLite DBs
    for cid in ("case_01", "case_03", "case_12"):
        plan, errs = eval_main.row_to_case_plan(outs[cid])
        assert plan is not None and not errs
        res = eval_main.independent_sql_crosscheck(plan, reqs[cid], DATASET_DIR)
        assert res.status == "PASS", f"{cid}: errors={res.errors}, warnings={res.warnings}"
        assert res.checked_pairs >= 1

    # CSV-valued net_value (case_12): within 0.011 tolerance -> PASS; outside 0.011 -> WARN
    plan_12, _ = eval_main.row_to_case_plan(outs["case_12"])
    assert plan_12 is not None
    funded_key = (plan_12.allocations[0].ad_variant_id, plan_12.allocations[0].scope.scope_id)
    target_dm = next(
        dm for dm in plan_12.decision_metrics if (dm.ad_variant_id, dm.scope.scope_id) == funded_key
    )
    orig_val = float(target_dm.primary.value)

    target_dm.primary.value = round(orig_val + 0.01, 4)
    res_within = eval_main.independent_sql_crosscheck(plan_12, reqs["case_12"], DATASET_DIR)
    assert res_within.status == "PASS"

    target_dm.primary.value = round(orig_val + 0.05, 4)
    res_outside = eval_main.independent_sql_crosscheck(plan_12, reqs["case_12"], DATASET_DIR)
    assert res_outside.status == "WARN"
    assert any("primary net_value mismatch" in w for w in res_outside.warnings)

    # max_confirmed_outcomes (case_03): tampering qualifying_outcomes or primary triggers WARN
    plan_03, _ = eval_main.row_to_case_plan(outs["case_03"])
    assert plan_03 is not None
    funded_key_03 = (plan_03.allocations[0].ad_variant_id, plan_03.allocations[0].scope.scope_id)
    target_dm_03 = next(
        dm for dm in plan_03.decision_metrics if (dm.ad_variant_id, dm.scope.scope_id) == funded_key_03
    )
    target_dm_03.primary.value = int(target_dm_03.primary.value) + 3
    res_03 = eval_main.independent_sql_crosscheck(plan_03, reqs["case_03"], DATASET_DIR)
    assert res_03.status == "WARN"
    assert any("primary max_confirmed_outcomes mismatch" in w for w in res_03.warnings)


