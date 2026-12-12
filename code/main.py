"""CLI entrypoint for the Meridian Adaptive Hybrid Campaign Agent.

Default usage:
    python3 code/main.py

Reads ``dataset/marketing_requests.csv``, executes the Strategist agent with
per-case atomic checkpointing in ``code/.checkpoints/``, saves scored traces in
``code/traces/<case_id>.json`` and cumulative token usage in
``code/traces/usage.jsonl``, and writes repo-root ``output.csv`` in exact
input ``case_id`` order with UTF-8 LF line endings.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from accountant import compute_decision_metrics, evaluate_ab_tests, solve_allocation  # noqa: E402
from agent import CampaignAgent, _build_fallback_plan  # noqa: E402
from config import Config  # noqa: E402
from db_loader import EvidenceStore  # noqa: E402
from llm_client import GeminiClient  # noqa: E402
from media_inspector import MediaInspector  # noqa: E402
from schemas import (  # noqa: E402
    OUTPUT_CSV_COLUMNS,
    AgentTrace,
    CasePlan,
    UsageRecord,
    VerificationResult,
)
from verifier import verify_case_plan  # noqa: E402

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Atomic I/O & checkpoint helpers
# ---------------------------------------------------------------------------


def _atomic_write_text(path: Path, content: str) -> None:
    """Write UTF-8 LF text atomically via temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    with open(tmp_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(content)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)


def _checkpoint_path(checkpoint_dir: Path, case_id: str) -> Path:
    return checkpoint_dir / f"{case_id}.json"


def _trace_path(trace_dir: Path, case_id: str) -> Path:
    return trace_dir / f"{case_id}.json"


def _load_checkpoint_with_source(checkpoint_dir: Path, case_id: str) -> tuple[CasePlan, str] | None:
    cp_path = _checkpoint_path(checkpoint_dir, case_id)
    if not cp_path.exists():
        return None
    try:
        raw = json.loads(cp_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and "plan" in raw:
            plan_payload = raw["plan"]
            source = str(raw.get("source") or "llm")
        else:
            plan_payload = raw
            source = "llm"
        plan = CasePlan.model_validate(plan_payload)
        if plan.case_id != case_id:
            return None
        return plan, source
    except Exception as exc:  # noqa: BLE001
        logger.warning("Ignoring corrupt checkpoint %s: %s", cp_path, exc)
        return None


def _load_checkpoint(checkpoint_dir: Path, case_id: str) -> CasePlan | None:
    loaded = _load_checkpoint_with_source(checkpoint_dir, case_id)
    return loaded[0] if loaded is not None else None


def _save_checkpoint(checkpoint_dir: Path, plan: CasePlan, source: str = "llm") -> None:
    payload = {
        "case_id": plan.case_id,
        "source": source,
        "plan": plan.model_dump(mode="json", exclude_none=False),
    }
    _atomic_write_text(
        _checkpoint_path(checkpoint_dir, plan.case_id),
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
    )


def _build_deterministic_fallback(
    req: dict[str, Any],
    store: EvidenceStore,
    *,
    model_used: str = "deterministic-fallback",
    hard_error: str | None = None,
) -> tuple[CasePlan, AgentTrace]:
    """Construct a deterministic fallback CasePlan + AgentTrace without calling any LLM."""
    case_id = req["case_id"]
    raw_evidence = store.get_case_raw_evidence(req)
    visible_source_ids = EvidenceStore.collect_visible_source_ids(req, raw_evidence)
    retrieved_source_ids = sorted(visible_source_ids)
    metrics = compute_decision_metrics(req, raw_evidence)
    ab_tests = evaluate_ab_tests(req, raw_evidence)
    baseline_allocation = solve_allocation(req, metrics, raw_evidence)
    plan = _build_fallback_plan(
        request=req,
        raw_evidence=raw_evidence,
        metrics=metrics,
        ab_tests=ab_tests,
        allocation_result=baseline_allocation,
        visible_source_ids=visible_source_ids,
    )
    verification = verify_case_plan(plan, req, raw_evidence, metrics, [])
    if hard_error:
        verification = VerificationResult(
            passed=False,
            hard_errors=list(verification.hard_errors) + [hard_error],
            warnings=list(verification.warnings),
        )
    trace = AgentTrace(
        case_id=case_id,
        campaign_id=req["campaign_id"],
        as_of=req["as_of"],
        model_used=model_used,
        escalated=False,
        escalation_reason=hard_error,
        attempts=0,
        retrieved_source_ids=retrieved_source_ids,
        tool_calls=[],
        baseline_allocation=baseline_allocation,
        verification=verification,
        usage_records=[],
        final_plan=plan,
    )
    return plan, trace


def _save_trace(trace_dir: Path, trace: AgentTrace) -> None:
    _atomic_write_text(
        _trace_path(trace_dir, trace.case_id),
        trace.model_dump_json(indent=2) + "\n",
    )


def _append_usage_records(
    usage_path: Path,
    records: list[UsageRecord],
    lock: threading.Lock,
) -> None:
    if not records:
        return
    lines = "".join(rec.model_dump_json() + "\n" for rec in records)
    with lock:
        usage_path.parent.mkdir(parents=True, exist_ok=True)
        with open(usage_path, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(lines)
            fh.flush()
            os.fsync(fh.fileno())


def _write_output_csv(output_path: Path, ordered_case_ids: list[str], plans: dict[str, CasePlan]) -> None:
    """Write output.csv atomically with exact UTF-8 LF 8-column header and exact case_id order."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.parent / f".{output_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    with open(tmp_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=list(OUTPUT_CSV_COLUMNS),
            lineterminator="\n",
            extrasaction="ignore",
        )
        writer.writeheader()
        for cid in ordered_case_ids:
            writer.writerow(plans[cid].to_csv_row())
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, output_path)


def _parse_case_ids_arg(raw_values: list[str] | None) -> list[str] | None:
    if not raw_values:
        return None
    out: list[str] = []
    seen: set[str] = set()
    for token in raw_values:
        for part in token.split(","):
            cid = part.strip()
            if cid and cid not in seen:
                seen.add(cid)
                out.append(cid)
    return out or None


# ---------------------------------------------------------------------------
# Pipeline runner
# ---------------------------------------------------------------------------


def run_pipeline(
    *,
    config: Config | None = None,
    input_path: Path | str | None = None,
    output_path: Path | str | None = None,
    limit: int | None = None,
    case_ids: list[str] | None = None,
    fresh: bool = False,
    prewarm_media: bool = False,
    offline: bool = False,
    from_checkpoints: bool = False,
    client: Any | None = None,
    store: EvidenceStore | None = None,
    media_inspector: Any | None = None,
    agent: CampaignAgent | None = None,
) -> dict[str, Any]:
    """Execute the full campaign planning pipeline with checkpoint resume and trace/usage logging."""
    cfg = config or Config.from_env()
    if offline and not cfg.llm_disabled:
        cfg = replace(cfg, llm_disabled=True)
    is_offline = bool(cfg.llm_disabled)

    in_path = Path(input_path) if input_path is not None else (cfg.dataset_dir / "marketing_requests.csv")
    out_path = Path(output_path) if output_path is not None else cfg.output_csv_path

    cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    cfg.trace_dir.mkdir(parents=True, exist_ok=True)
    usage_path = cfg.trace_dir / "usage.jsonl"
    usage_lock = threading.Lock()

    owned_store = store is None
    active_store = store if store is not None else EvidenceStore(cfg.dataset_dir)

    try:
        requests = active_store.load_requests(in_path)
        if case_ids:
            wanted = set(case_ids)
            requests = [r for r in requests if r["case_id"] in wanted]
        if limit is not None:
            requests = requests[: max(0, int(limit))]

        ordered_case_ids = [r["case_id"] for r in requests]
        target_set = set(ordered_case_ids)

        if from_checkpoints:
            plans: dict[str, CasePlan] = {}
            resumed = 0
            fallback_filled = 0
            for req in requests:
                cid = req["case_id"]
                loaded = _load_checkpoint_with_source(cfg.checkpoint_dir, cid)
                if loaded is not None:
                    plans[cid] = loaded[0]
                    resumed += 1
                else:
                    plan, _trace = _build_deterministic_fallback(
                        req, active_store, model_used="deterministic-fallback"
                    )
                    plans[cid] = plan
                    fallback_filled += 1
            _write_output_csv(out_path, ordered_case_ids, plans)
            return {
                "total": len(target_set),
                "processed": fallback_filled,
                "resumed": resumed,
                "fallback_filled": fallback_filled,
                "escalated": 0,
                "failed_verification": 0,
                "output_path": str(out_path),
                "prewarm": None,
            }

        active_client = client if client is not None else (None if is_offline else GeminiClient(cfg))
        active_inspector = (
            media_inspector
            if media_inspector is not None
            else (
                None
                if is_offline
                else MediaInspector(client=active_client, cache_path=cfg.cache_dir / "media_atlas.json")
            )
        )
        active_agent = (
            agent
            if agent is not None
            else CampaignAgent(cfg, active_store, active_client, active_inspector)
        )

        if fresh:
            for cid in ordered_case_ids:
                cp = _checkpoint_path(cfg.checkpoint_dir, cid)
                if cp.exists():
                    cp.unlink()
            # On an unfiltered fresh run, reset cumulative usage ledger cleanly
            if not case_ids and limit is None and usage_path.exists():
                usage_path.unlink()

        prewarm_stats: dict[str, Any] | None = None
        if prewarm_media and not is_offline and active_inspector is not None:
            before_prewarm = (
                {id(u) for u in active_client.get_usage_records()}
                if hasattr(active_client, "get_usage_records")
                else set()
            )
            prewarm_stats = active_inspector.prewarm_all(
                cfg.dataset_dir / "ads.sqlite",
                cfg.dataset_dir,
            )
            if hasattr(active_client, "get_usage_records"):
                prewarm_usage = [
                    u for u in active_client.get_usage_records() if id(u) not in before_prewarm
                ]
                _append_usage_records(usage_path, prewarm_usage, usage_lock)

        plans = {}
        pending_requests: list[dict[str, Any]] = []
        resumed = 0

        for req in requests:
            cid = req["case_id"]
            if not fresh:
                loaded = _load_checkpoint_with_source(cfg.checkpoint_dir, cid)
                if loaded is not None:
                    cached_plan, cp_source = loaded
                    if (is_offline and cp_source in ("llm", "offline")) or (
                        not is_offline and cp_source == "llm"
                    ):
                        plans[cid] = cached_plan
                        resumed += 1
                        continue
            pending_requests.append(req)

        processed = 0
        escalated = 0
        failed_verification = 0
        progress_lock = threading.Lock()
        total_cases = len(requests)

        def _process_one(req: dict[str, Any]) -> tuple[CasePlan, AgentTrace]:
            source = "offline" if is_offline else "llm"
            try:
                plan, trace = active_agent.solve_case(req)
            except Exception as exc:  # noqa: BLE001
                err_str = f"{type(exc).__name__}: {exc}"
                logger.error(
                    "Unhandled exception solving %s; using deterministic fallback: %s",
                    req["case_id"],
                    err_str,
                )
                plan, trace = _build_deterministic_fallback(
                    req,
                    active_store,
                    model_used="deterministic-fallback",
                    hard_error=err_str,
                )
                source = "fallback"
            _save_checkpoint(cfg.checkpoint_dir, plan, source=source)
            _save_trace(cfg.trace_dir, trace)
            _append_usage_records(usage_path, trace.usage_records, usage_lock)
            return plan, trace

        workers = max(1, int(cfg.max_concurrency))
        if workers == 1 or len(pending_requests) <= 1:
            for req in pending_requests:
                plan, trace = _process_one(req)
                plans[plan.case_id] = plan
                processed += 1
                if trace.escalated:
                    escalated += 1
                if not trace.verification.passed:
                    failed_verification += 1
                logger.info(
                    "[%d/%d] %s model=%s attempts=%d escalated=%s verified=%s",
                    resumed + processed,
                    total_cases,
                    plan.case_id,
                    trace.model_used,
                    trace.attempts,
                    trace.escalated,
                    trace.verification.passed,
                )
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                future_map = {pool.submit(_process_one, req): req["case_id"] for req in pending_requests}
                for fut in as_completed(future_map):
                    plan, trace = fut.result()
                    with progress_lock:
                        plans[plan.case_id] = plan
                        processed += 1
                        if trace.escalated:
                            escalated += 1
                        if not trace.verification.passed:
                            failed_verification += 1
                        done_count = resumed + processed
                    logger.info(
                        "[%d/%d] %s model=%s attempts=%d escalated=%s verified=%s",
                        done_count,
                        total_cases,
                        plan.case_id,
                        trace.model_used,
                        trace.attempts,
                        trace.escalated,
                        trace.verification.passed,
                    )

        # Ensure every ordered case_id is present before writing output.csv
        missing_ids = [cid for cid in ordered_case_ids if cid not in plans]
        if missing_ids:
            raise RuntimeError(f"Missing completed plans for case_ids: {missing_ids[:10]}")

        _write_output_csv(out_path, ordered_case_ids, plans)

        return {
            "total": len(target_set),
            "processed": processed,
            "resumed": resumed,
            "escalated": escalated,
            "failed_verification": failed_verification,
            "output_path": str(out_path),
            "prewarm": prewarm_stats,
        }
    finally:
        if owned_store:
            active_store.close()


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the Meridian Adaptive Hybrid Campaign Agent and generate output.csv.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Path to marketing requests CSV (default: dataset/marketing_requests.csv).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Path to output CSV (default: repo-root output.csv).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Run only the first N requests.",
    )
    parser.add_argument(
        "--case-ids",
        nargs="+",
        default=None,
        help="Filter to specific case_ids (space- or comma-separated).",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore/clear checkpoints for selected cases and re-run cleanly.",
    )
    parser.add_argument(
        "--prewarm-media",
        action="store_true",
        help="Prewarm the multimodal media cache for all assets before solving cases.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Run deterministically with 0 LLM calls (no GEMINI_API_KEY needed) and tag checkpoints source='offline'.",
    )
    parser.add_argument(
        "--from-checkpoints",
        action="store_true",
        help="Assemble output.csv from available checkpoints, filling missing cases with deterministic fallback without calling the LLM.",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable INFO-level progress logging.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    cfg = Config.from_env()
    case_ids = _parse_case_ids_arg(args.case_ids)
    summary = run_pipeline(
        config=cfg,
        input_path=args.input,
        output_path=args.output,
        limit=args.limit,
        case_ids=case_ids,
        fresh=args.fresh,
        prewarm_media=args.prewarm_media,
        offline=args.offline,
        from_checkpoints=args.from_checkpoints,
    )
    print(
        f"Completed {summary['total']} cases "
        f"(processed={summary['processed']}, resumed={summary['resumed']}) "
        f"-> {summary['output_path']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
