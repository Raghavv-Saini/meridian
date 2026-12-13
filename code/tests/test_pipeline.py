"""End-to-end mocked tests for CampaignAgent, code/main.py checkpointing/CLI, and calibrate --mode full."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from accountant import compute_decision_metrics, solve_allocation  # noqa: E402
from agent import (  # noqa: E402
    CampaignAgent,
    _normalize_comparison,
    build_case_checklist,
    parse_explicit_test_pricing,
)
from calibrate import run_full  # noqa: E402
from config import MODEL_PRICING_USD_PER_1M, REPO_ROOT, Config, estimate_cost_usd  # noqa: E402
from db_loader import EvidenceStore  # noqa: E402
from llm_client import GeminiClient  # noqa: E402
from main import main as cli_main  # noqa: E402
from main import run_pipeline  # noqa: E402
from router import is_visually_gated_case  # noqa: E402
from schemas import OUTPUT_CSV_COLUMNS, AgentTrace, CasePlan  # noqa: E402

DATASET_DIR = REPO_ROOT / "dataset"
SAMPLE_CSV = DATASET_DIR / "sample_marketing_requests.csv"
MARKETING_CSV = DATASET_DIR / "marketing_requests.csv"


# ---------------------------------------------------------------------------
# Helpers & Mocked Gemini SDK
# ---------------------------------------------------------------------------


def _make_fake_response(
    text: str = "",
    prompt_tokens: int = 120,
    output_tokens: int = 60,
    function_calls: list[dict[str, Any]] | None = None,
) -> SimpleNamespace:
    fc_objs = None
    parts = []
    if function_calls:
        fc_objs = [SimpleNamespace(name=fc["name"], args=fc.get("args", {})) for fc in function_calls]
        parts = [SimpleNamespace(function_call=fc, text=None) for fc in fc_objs]
    elif text:
        parts = [SimpleNamespace(text=text, function_call=None)]

    candidate = SimpleNamespace(content=SimpleNamespace(role="model", parts=parts))
    usage = SimpleNamespace(
        prompt_token_count=prompt_tokens,
        candidates_token_count=output_tokens,
        total_token_count=prompt_tokens + output_tokens,
    )
    return SimpleNamespace(
        text=text,
        function_calls=fc_objs,
        candidates=[candidate],
        usage_metadata=usage,
    )


class FakeModelsAPI:
    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, *, model: str, contents: Any, config: Any = None) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if not self._responses:
            raise AssertionError(f"No more fake responses configured (call #{len(self.calls)})")
        nxt = self._responses.pop(0)
        if callable(nxt):
            return nxt(model=model, contents=contents, config=config)
        return nxt


class FakeGenAIClient:
    def __init__(self, responses: list[Any]) -> None:
        self.models = FakeModelsAPI(responses)


class StubMediaInspector:
    def __init__(self) -> None:
        self.prewarm_calls: list[tuple[Path, Path]] = []
        self.inspect_calls: list[str] = []

    def inspect_asset(
        self,
        ad_id: str,
        media_path: Any,
        ad_copy: Any = None,
        video_segments: Any = None,
        case_id: Any = None,
    ) -> dict[str, Any]:
        self.inspect_calls.append(ad_id)
        return {
            "ad_id": ad_id,
            "media_type": "video",
            "summary": "Phone shot at 00:03-00:04.",
            "shots": [
                {
                    "start_sec": 3.0,
                    "end_sec": 4.0,
                    "timestamp_label": "00:03-00:04",
                    "visual": "Phone showing order ahead screen",
                    "on_screen_text": "Order ahead in the app",
                    "audio_or_narration": "",
                    "cta_moment": True,
                }
            ],
            "segment_alignments": [],
        }

    def prewarm_all(self, ads_db_path: Path, media_root: Path) -> dict[str, Any]:
        self.prewarm_calls.append((Path(ads_db_path), Path(media_root)))
        return {"total_assets": 2, "inspected": 2, "cached": 0, "failed": 0, "errors": {}}


def _test_config(tmp_path: Path, **overrides: Any) -> Config:
    defaults: dict[str, Any] = {
        "gemini_api_key": "mock-key",
        "fast_model": "gemini-2.5-flash",
        "strong_model": "gemini-2.5-pro",
        "media_model": "gemini-2.5-flash",
        "eval_model": "gemini-2.5-flash",
        "extractor_model": "gemini-2.0-flash",
        "enable_stage1_extractor": False,
        "escalation_mode": "auto",
        "max_repair_retries": 2,
        "max_concurrency": 1,
        "rpm_limit": 0,
        "dataset_dir": DATASET_DIR,
        "output_csv_path": tmp_path / "output.csv",
        "cache_dir": tmp_path / ".cache",
        "checkpoint_dir": tmp_path / ".checkpoints",
        "trace_dir": tmp_path / "traces",
        "evaluation_dir": tmp_path / "evaluation",
    }
    defaults.update(overrides)
    return Config(**defaults)


def _load_sample_request(case_id: str) -> dict[str, Any]:
    reqs = EvidenceStore.load_requests(SAMPLE_CSV)
    for r in reqs:
        if r["case_id"] == case_id:
            return r
    raise KeyError(case_id)


def _valid_plan_dict_for_request(
    store: EvidenceStore,
    request: dict[str, Any],
    *,
    exclude_scopes: list[str] | None = None,
    creative_recommendations: list[dict[str, Any]] | None = None,
    comparisons: list[dict[str, Any]] | None = None,
    rationale: str = "Funded the best eligible placements meeting the secondary metric limit.",
) -> dict[str, Any]:
    raw = store.get_case_raw_evidence(request)
    metrics = compute_decision_metrics(request, raw)
    alloc = solve_allocation(request, metrics, raw, exclude_scopes=exclude_scopes)
    decision_metrics = [
        {
            "ad_variant_id": m["ad_variant_id"],
            "scope": {"scope_id": m["scope"]["scope_id"]},
            "spend_usd": m["spend_usd"],
            "qualifying_outcomes": m["qualifying_outcomes"],
            "primary": dict(m["primary"]),
            "secondary": {
                k: m["secondary"][k]
                for k in ("name", "value", "unit", "status", "operator", "limit", "meets_limit")
            },
        }
        for m in metrics
    ]
    if creative_recommendations is None and request["case_id"] == "case_01":
        creative_recommendations = [
            {
                "ad_variant_id": "ad_13",
                "element": "video opening",
                "proposed_change": "Open with the phone shot and order-ahead CTA.",
                "reference": "00:03-00:04",
                "source_id": "video-segment_02",
            }
        ]
    if comparisons is None and request["case_id"] == "case_01":
        comparisons = [
            {
                "status": "analyzed",
                "comparison_id": "ab-test_01",
                "arms": ["arm_01", "arm_02"],
                "varied": ["video vs text"],
                "held_fixed": ["audience", "placement", "offer"],
                "finding": "Text passed uninstall limit at $9/order; video failed at 12%.",
            },
            {
                "status": "proposed",
                "comparison_id": None,
                "arms": ["current opening", "phone shot first"],
                "varied": ["opening scene"],
                "held_fixed": ["Seattle audience", "copy", "offer"],
                "decision_rule": "Switch if CPA improves with uninstalls <= 10%.",
                "estimated_cost_usd": 15.0,
                "available_for_test_usd": float(alloc["unallocated_budget_usd"]),
                "fits_budget": True,
            },
        ]
    return {
        "allocations": alloc["allocations"],
        "unallocated_budget_usd": alloc["unallocated_budget_usd"],
        "decision_metrics": decision_metrics,
        "creative_recommendations": creative_recommendations or [],
        "comparisons": comparisons or [],
        "evidence_refs": [
            {"source_id": request["case_id"], "detail": "Request parameters and cutoff."}
        ],
        "rationale": rationale,
    }


def _prompt_text(contents: Any) -> str:
    """Flatten google-genai Content/Part lists or strings into searchable text."""
    if isinstance(contents, str):
        return contents
    chunks: list[str] = []
    if isinstance(contents, list):
        for item in contents:
            chunks.append(_prompt_text(item))
    else:
        parts = getattr(contents, "parts", None)
        if parts:
            for p in parts:
                txt = getattr(p, "text", None)
                if txt:
                    chunks.append(txt)
        else:
            chunks.append(str(contents))
    return "\n".join(chunks)


# ---------------------------------------------------------------------------
# CampaignAgent unit tests
# ---------------------------------------------------------------------------


def test_happy_path_single_fast_call(tmp_path: Path) -> None:
    cfg = _test_config(tmp_path)
    store = EvidenceStore(DATASET_DIR)
    req = _load_sample_request("case_02")
    expected_payload = _valid_plan_dict_for_request(store, req)

    fake_sdk = FakeGenAIClient([_make_fake_response(json.dumps(expected_payload))])
    client = GeminiClient(cfg, client=fake_sdk, sleep_fn=lambda _: None)
    agent = CampaignAgent(cfg, store, client, StubMediaInspector())

    plan, trace = agent.solve_case(req)

    assert isinstance(plan, CasePlan)
    assert isinstance(trace, AgentTrace)
    assert plan.case_id == "case_02"
    assert trace.case_id == "case_02"
    assert trace.campaign_id == req["campaign_id"]
    assert trace.as_of == req["as_of"]
    assert trace.model_used == cfg.fast_model
    assert trace.escalated is False
    assert trace.attempts == 1
    assert trace.verification.passed is True
    assert trace.verification.hard_errors == []
    assert len(fake_sdk.models.calls) == 1
    assert fake_sdk.models.calls[0]["model"] == cfg.fast_model
    assert len(trace.usage_records) == 1
    assert trace.usage_records[0].case_id == "case_02"
    assert "case_02" in trace.retrieved_source_ids
    assert trace.baseline_allocation["unallocated_budget_usd"] == 17
    assert plan.unallocated_budget_usd == 17
    assert trace.final_plan is not None
    store.close()


def test_tool_call_overrides_baseline_for_prose_exclusion(tmp_path: Path) -> None:
    cfg = _test_config(tmp_path)
    store = EvidenceStore(DATASET_DIR)
    req = _load_sample_request("case_01")
    # Exclude Boston (scope_110), keeping only Seattle (scope_29, $110) -> $70 unallocated
    overridden_payload = _valid_plan_dict_for_request(
        store,
        req,
        exclude_scopes=["scope_110"],
        creative_recommendations=[
            {
                "ad_variant_id": "ad_13",
                "element": "video opening",
                "proposed_change": "Open with phone shot.",
                "reference": "00:03-00:04",
                "source_id": "video-segment_02",
            }
        ],
    )

    fake_sdk = FakeGenAIClient([
        _make_fake_response(
            text="",
            prompt_tokens=200,
            output_tokens=25,
            function_calls=[
                {
                    "name": "solve_allocation_tool",
                    "args": {"exclude_scopes": ["scope_110"]},
                }
            ],
        ),
        _make_fake_response(json.dumps(overridden_payload), prompt_tokens=320, output_tokens=90),
    ])
    client = GeminiClient(cfg, client=fake_sdk, sleep_fn=lambda _: None)
    agent = CampaignAgent(cfg, store, client, StubMediaInspector())

    plan, trace = agent.solve_case(req)

    assert len(trace.tool_calls) == 1
    assert trace.tool_calls[0]["name"] == "solve_allocation_tool"
    assert trace.tool_calls[0]["args"]["exclude_scopes"] == ["scope_110"]
    assert trace.tool_calls[0]["result"]["unallocated_budget_usd"] == 70
    assert len(plan.allocations) == 1
    assert plan.allocations[0].scope.scope_id == "scope_29"
    assert plan.allocations[0].allocation_usd == 110
    assert plan.unallocated_budget_usd == 70
    assert trace.verification.passed is True
    assert trace.attempts == 1
    assert len(trace.usage_records) == 2
    store.close()


def test_verifier_hard_error_escalates_to_strong_model_with_feedback(tmp_path: Path) -> None:
    cfg = _test_config(tmp_path)
    store = EvidenceStore(DATASET_DIR)
    req = _load_sample_request("case_02")

    bad_payload = _valid_plan_dict_for_request(store, req)
    bad_payload["unallocated_budget_usd"] = 999.0  # triggers budget mismatch hard error

    good_payload = _valid_plan_dict_for_request(store, req)

    fake_sdk = FakeGenAIClient([
        _make_fake_response(json.dumps(bad_payload), prompt_tokens=150, output_tokens=70),
        _make_fake_response(json.dumps(good_payload), prompt_tokens=300, output_tokens=80),
    ])
    client = GeminiClient(cfg, client=fake_sdk, sleep_fn=lambda _: None)
    agent = CampaignAgent(cfg, store, client, StubMediaInspector())

    plan, trace = agent.solve_case(req)

    assert len(fake_sdk.models.calls) == 2
    assert fake_sdk.models.calls[0]["model"] == cfg.fast_model
    assert fake_sdk.models.calls[1]["model"] == cfg.strong_model
    repair_prompt = _prompt_text(fake_sdk.models.calls[1]["contents"]).lower()
    assert "budget mismatch" in repair_prompt
    assert trace.escalated is True
    assert trace.escalation_reason is not None
    assert trace.model_used == cfg.strong_model
    assert trace.attempts == 2
    assert trace.verification.passed is True
    assert plan.unallocated_budget_usd == 17
    assert len(trace.usage_records) == 2
    assert trace.usage_records[0].model == cfg.fast_model
    assert trace.usage_records[1].model == cfg.strong_model
    store.close()


def test_verifier_warning_escalates_to_strong_model(tmp_path: Path) -> None:
    cfg = _test_config(tmp_path)
    store = EvidenceStore(DATASET_DIR)
    req = dict(_load_sample_request("case_02"))
    req["question"] = "Each test arm costs $25. Can we run a 2-arm test?"

    # Attempt 1 passes hard invariants but omits estimated_cost_usd/fits_budget -> warning only.
    # Warnings must stay in trace.verification.warnings and MUST NOT trigger repair escalation.
    warn_payload = _valid_plan_dict_for_request(
        store,
        req,
        comparisons=[
            {
                "status": "proposed",
                "comparison_id": None,
                "arms": ["control", "variant"],
                "varied": ["headline"],
                "held_fixed": ["audience", "offer"],
                "decision_rule": "Switch if CPA improves.",
            }
        ],
    )

    fake_sdk = FakeGenAIClient([
        _make_fake_response(json.dumps(warn_payload)),
    ])
    client = GeminiClient(cfg, client=fake_sdk, sleep_fn=lambda _: None)
    agent = CampaignAgent(cfg, store, client, StubMediaInspector())

    plan, trace = agent.solve_case(req)

    assert len(fake_sdk.models.calls) == 1
    assert fake_sdk.models.calls[0]["model"] == cfg.fast_model
    assert trace.escalated is False
    assert trace.attempts == 1
    assert trace.verification.passed is True
    assert len(trace.verification.warnings) > 0
    assert plan.comparisons[0].status == "proposed"
    store.close()


def test_escalation_modes_and_max_repair_retries(tmp_path: Path) -> None:
    store = EvidenceStore(DATASET_DIR)
    req = _load_sample_request("case_02")
    good_payload = _valid_plan_dict_for_request(store, req)
    bad_payload = _valid_plan_dict_for_request(store, req)
    bad_payload["unallocated_budget_usd"] = 999.0

    # 1) always_strong runs STRONG_MODEL immediately and stops at 1 attempt when clean
    cfg_strong = _test_config(tmp_path, escalation_mode="always_strong")
    fake_strong = FakeGenAIClient([_make_fake_response(json.dumps(good_payload))])
    agent_strong = CampaignAgent(
        cfg_strong, store, GeminiClient(cfg_strong, client=fake_strong, sleep_fn=lambda _: None), StubMediaInspector()
    )
    _, trace_strong = agent_strong.solve_case(req)
    assert len(fake_strong.models.calls) == 1
    assert fake_strong.models.calls[0]["model"] == cfg_strong.strong_model
    assert trace_strong.attempts == 1
    assert trace_strong.escalated is True

    # 2) fast_only never escalates even when verifier finds hard_errors
    cfg_fast = _test_config(tmp_path, escalation_mode="fast_only")
    fake_fast = FakeGenAIClient([_make_fake_response(json.dumps(bad_payload))])
    agent_fast = CampaignAgent(
        cfg_fast, store, GeminiClient(cfg_fast, client=fake_fast, sleep_fn=lambda _: None), StubMediaInspector()
    )
    _, trace_fast = agent_fast.solve_case(req)
    assert len(fake_fast.models.calls) == 1
    assert fake_fast.models.calls[0]["model"] == cfg_fast.fast_model
    assert trace_fast.attempts == 1
    assert trace_fast.escalated is False
    assert trace_fast.verification.passed is False

    # 3) auto caps repair attempts at config.max_repair_retries
    cfg_cap = _test_config(tmp_path, escalation_mode="auto", max_repair_retries=2)
    fake_cap = FakeGenAIClient([
        _make_fake_response(json.dumps(bad_payload)),
        _make_fake_response(json.dumps(bad_payload)),
        _make_fake_response(json.dumps(bad_payload)),
    ])
    agent_cap = CampaignAgent(
        cfg_cap, store, GeminiClient(cfg_cap, client=fake_cap, sleep_fn=lambda _: None), StubMediaInspector()
    )
    _, trace_cap = agent_cap.solve_case(req)
    assert len(fake_cap.models.calls) == 3  # 1 initial + 2 repairs
    assert trace_cap.attempts == 3
    assert trace_cap.verification.passed is False
    store.close()


def test_malformed_json_falls_back_to_valid_deterministic_baseline(tmp_path: Path) -> None:
    cfg = _test_config(tmp_path, max_repair_retries=1)
    store = EvidenceStore(DATASET_DIR)
    req = _load_sample_request("case_01")

    fake_sdk = FakeGenAIClient([
        _make_fake_response("Sorry, I could not format JSON."),
        _make_fake_response("{broken: json,,,}"),
    ])
    client = GeminiClient(cfg, client=fake_sdk, sleep_fn=lambda _: None)
    agent = CampaignAgent(cfg, store, client, StubMediaInspector())

    plan, trace = agent.solve_case(req)

    assert isinstance(plan, CasePlan)
    assert plan.case_id == "case_01"
    assert plan.unallocated_budget_usd == 15
    assert {(a.ad_variant_id, a.scope.scope_id): a.allocation_usd for a in plan.allocations} == {
        ("ad_12", "scope_110"): 55,
        ("ad_13", "scope_29"): 110,
    }
    assert len(plan.decision_metrics) == 4
    assert len(plan.evidence_refs) > 0
    assert plan.rationale.strip() != ""
    assert trace.verification.passed is True
    assert trace.escalated is True
    assert trace.attempts == 2
    store.close()


def test_partial_json_with_csv_alias_keys_fills_missing_from_baseline(tmp_path: Path) -> None:
    cfg = _test_config(tmp_path, escalation_mode="fast_only")
    store = EvidenceStore(DATASET_DIR)
    req = _load_sample_request("case_02")

    # LLM returns *_json keys as stringified JSON and omits decision_metrics_json & unallocated_budget_usd
    partial_response = {
        "allocations_json": json.dumps([
            {"ad_variant_id": "ad_05", "scope_id": "scope_54", "allocation_usd": 77},
            {"ad_variant_id": "ad_04", "scope": {"scope_id": "scope_40"}, "allocation_usd": 77},
        ]),
        "rationale": "Funded top confirmed ads in both eligible markets.",
    }
    fake_sdk = FakeGenAIClient([_make_fake_response(f"```json\n{json.dumps(partial_response)}\n```")])
    client = GeminiClient(cfg, client=fake_sdk, sleep_fn=lambda _: None)
    agent = CampaignAgent(cfg, store, client, StubMediaInspector())

    plan, trace = agent.solve_case(req)

    assert plan.unallocated_budget_usd == 17
    assert len(plan.decision_metrics) == 10
    assert len(plan.evidence_refs) > 0
    assert trace.verification.passed is True
    store.close()


def test_v1_stage1_prose_extractor_hook(tmp_path: Path) -> None:
    cfg = _test_config(tmp_path, enable_stage1_extractor=True)
    store = EvidenceStore(DATASET_DIR)
    req = _load_sample_request("case_01")

    extractor_json = json.dumps({
        "exclude_scopes": ["scope_110"],
        "exclude_ads": [],
        "extra_scope_caps": {},
        "extra_ad_caps": {},
        "notes": ["Boston excluded in prose."],
    })
    strat_payload = _valid_plan_dict_for_request(store, req, exclude_scopes=["scope_110"])

    fake_sdk = FakeGenAIClient([
        _make_fake_response(extractor_json, prompt_tokens=80, output_tokens=30),
        _make_fake_response(json.dumps(strat_payload), prompt_tokens=200, output_tokens=70),
    ])
    client = GeminiClient(cfg, client=fake_sdk, sleep_fn=lambda _: None)
    agent = CampaignAgent(cfg, store, client, StubMediaInspector())

    plan, trace = agent.solve_case(req)

    assert len(fake_sdk.models.calls) == 2
    assert fake_sdk.models.calls[0]["model"] == cfg.extractor_model
    assert fake_sdk.models.calls[1]["model"] == cfg.fast_model
    assert trace.baseline_allocation["unallocated_budget_usd"] == 70
    assert plan.unallocated_budget_usd == 70
    assert len(trace.usage_records) == 2
    assert {u.stage for u in trace.usage_records} == {"extractor", "fast"}
    store.close()


# ---------------------------------------------------------------------------
# main.py checkpointing, resume, traces, usage.jsonl, CSV contract, CLI flags
# ---------------------------------------------------------------------------


def test_main_checkpoint_resume_no_duplicates_and_csv_contract(tmp_path: Path) -> None:
    cfg = _test_config(tmp_path)
    store = EvidenceStore(DATASET_DIR)
    reqs = EvidenceStore.load_requests(SAMPLE_CSV)[:3]
    out_csv = tmp_path / "output.csv"

    def _dynamic_reply(*, model: str, contents: Any, config: Any = None) -> SimpleNamespace:
        text = _prompt_text(contents)
        for r in reqs:
            if f'"case_id": "{r["case_id"]}"' in text or r["case_id"] in text:
                return _make_fake_response(json.dumps(_valid_plan_dict_for_request(store, r)))
        raise AssertionError("Could not identify case_id in prompt")

    # Pass 1: run first 2 cases
    fake1 = FakeGenAIClient([_dynamic_reply, _dynamic_reply])
    client1 = GeminiClient(cfg, client=fake1, sleep_fn=lambda _: None)
    inspector = StubMediaInspector()
    summary1 = run_pipeline(
        config=cfg,
        input_path=SAMPLE_CSV,
        output_path=out_csv,
        limit=2,
        client=client1,
        store=store,
        media_inspector=inspector,
    )
    assert summary1["processed"] == 2
    assert summary1["resumed"] == 0
    assert len(fake1.models.calls) == 2
    assert (cfg.checkpoint_dir / "case_01.json").exists()
    assert (cfg.checkpoint_dir / "case_02.json").exists()
    assert (cfg.trace_dir / "case_01.json").exists()
    assert (cfg.trace_dir / "case_02.json").exists()
    usage_lines_1 = (cfg.trace_dir / "usage.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(usage_lines_1) == 2

    # Pass 2: resume with limit=3 -> must skip case_01 & case_02 and call LLM ONLY once for case_03
    fake2 = FakeGenAIClient([_dynamic_reply])
    client2 = GeminiClient(cfg, client=fake2, sleep_fn=lambda _: None)
    summary2 = run_pipeline(
        config=cfg,
        input_path=SAMPLE_CSV,
        output_path=out_csv,
        limit=3,
        client=client2,
        store=store,
        media_inspector=inspector,
    )
    assert summary2["resumed"] == 2
    assert summary2["processed"] == 1
    assert len(fake2.models.calls) == 1
    usage_lines_2 = (cfg.trace_dir / "usage.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(usage_lines_2) == 3

    # Verify exact UTF-8 LF output.csv contract
    raw_bytes = out_csv.read_bytes()
    assert b"\r\n" not in raw_bytes
    text = raw_bytes.decode("utf-8")
    with out_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        rows = list(reader)

    assert tuple(header) == OUTPUT_CSV_COLUMNS
    assert len(header) == 8
    assert [row[0] for row in rows] == ["case_01", "case_02", "case_03"]
    for row in rows:
        for json_col_idx in (1, 3, 4, 5, 6):
            cell = row[json_col_idx]
            assert "\n" not in cell
            parsed = json.loads(cell)
            assert isinstance(parsed, list)
            # Compact JSON (no pretty whitespace)
            assert cell == json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))

    # Pass 3: --fresh + --case-ids + --prewarm-media re-runs selected cases cleanly
    fake3 = FakeGenAIClient([_dynamic_reply, _dynamic_reply])
    client3 = GeminiClient(cfg, client=fake3, sleep_fn=lambda _: None)
    summary3 = run_pipeline(
        config=cfg,
        input_path=SAMPLE_CSV,
        output_path=out_csv,
        case_ids=["case_01", "case_03"],
        fresh=True,
        prewarm_media=True,
        client=client3,
        store=store,
        media_inspector=inspector,
    )
    assert summary3["processed"] == 2
    assert summary3["resumed"] == 0
    assert len(fake3.models.calls) == 2
    assert len(inspector.prewarm_calls) == 1
    with out_csv.open("r", encoding="utf-8", newline="") as fh:
        rows3 = list(csv.DictReader(fh))
    assert [r["case_id"] for r in rows3] == ["case_01", "case_03"]
    store.close()


def test_cli_parses_flags_and_invokes_run_pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_run_pipeline(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {"total": 2, "processed": 2, "resumed": 0, "output_path": str(kwargs["output_path"])}

    monkeypatch.setattr("main.run_pipeline", fake_run_pipeline)
    rc = cli_main([
        "--input", str(SAMPLE_CSV),
        "--output", str(tmp_path / "out.csv"),
        "--limit", "5",
        "--case-ids", "case_01,case_02",
        "--fresh",
        "--prewarm-media",
        "--offline",
        "--from-checkpoints",
    ])
    assert rc == 0
    assert captured["input_path"] == SAMPLE_CSV
    assert captured["output_path"] == tmp_path / "out.csv"
    assert captured["limit"] == 5
    assert captured["case_ids"] == ["case_01", "case_02"]
    assert captured["fresh"] is True
    assert captured["prewarm_media"] is True
    assert captured["offline"] is True
    assert captured["from_checkpoints"] is True


# ---------------------------------------------------------------------------
# calibrate.py --mode full
# ---------------------------------------------------------------------------


def test_calibrate_full_mode_scores_agent_against_sample_output(tmp_path: Path) -> None:
    cfg = _test_config(tmp_path)
    store = EvidenceStore(DATASET_DIR)
    req = _load_sample_request("case_01")
    payload = _valid_plan_dict_for_request(store, req)

    fake_sdk = FakeGenAIClient([_make_fake_response(json.dumps(payload))])
    client = GeminiClient(cfg, client=fake_sdk, sleep_fn=lambda _: None)
    inspector = StubMediaInspector()

    rc = run_full(
        ["case_01"],
        verbose=True,
        config=cfg,
        client=client,
        store=store,
        media_inspector=inspector,
    )
    assert rc == 0
    assert len(fake_sdk.models.calls) == 1
    store.close()


def test_concurrent_pipeline_preserves_order_and_recovers_corrupt_checkpoint(tmp_path: Path) -> None:
    cfg = _test_config(tmp_path, max_concurrency=2)
    store = EvidenceStore(DATASET_DIR)
    reqs = EvidenceStore.load_requests(SAMPLE_CSV)[1:5]  # case_02..case_05
    target_ids = [r["case_id"] for r in reqs]
    out_csv = tmp_path / "concurrent_output.csv"

    # Pre-seed a corrupt checkpoint for case_02 to verify safe recovery
    cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    (cfg.checkpoint_dir / "case_02.json").write_text("{corrupt json", encoding="utf-8")

    def _dynamic_reply(*, model: str, contents: Any, config: Any = None) -> SimpleNamespace:
        text = _prompt_text(contents)
        for r in reqs:
            if f'"case_id": "{r["case_id"]}"' in text:
                return _make_fake_response(json.dumps(_valid_plan_dict_for_request(store, r)))
        raise AssertionError("Could not identify case_id in prompt")

    fake_sdk = FakeGenAIClient([_dynamic_reply for _ in reqs])
    client = GeminiClient(cfg, client=fake_sdk, sleep_fn=lambda _: None)

    summary = run_pipeline(
        config=cfg,
        input_path=SAMPLE_CSV,
        output_path=out_csv,
        case_ids=target_ids,
        client=client,
        store=store,
        media_inspector=StubMediaInspector(),
    )
    assert summary["processed"] == 4
    assert summary["resumed"] == 0
    with out_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["case_id"] for r in rows] == target_ids
    usage_lines = (cfg.trace_dir / "usage.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(usage_lines) == 4
    store.close()


def test_zero_budget_case_outputs_empty_allocations_and_zero_unallocated(tmp_path: Path) -> None:
    cfg = _test_config(tmp_path, escalation_mode="fast_only")
    store = EvidenceStore(DATASET_DIR)
    req = _load_sample_request("case_34")
    assert req["budget_usd"] == 0.0

    # Even on malformed LLM response, deterministic fallback produces valid zero-budget CasePlan
    fake_sdk = FakeGenAIClient([_make_fake_response("not valid json")])
    client = GeminiClient(cfg, client=fake_sdk, sleep_fn=lambda _: None)
    agent = CampaignAgent(cfg, store, client, StubMediaInspector())

    plan, trace = agent.solve_case(req)
    assert plan.allocations == []
    assert plan.unallocated_budget_usd == 0.0
    assert trace.verification.passed is True
    row = plan.to_csv_row()
    assert row["allocations_json"] == "[]"
    assert row["unallocated_budget_usd"] == "0"
    store.close()


def test_calibrate_full_mode_returns_nonzero_on_mismatch(tmp_path: Path) -> None:
    cfg = _test_config(tmp_path, escalation_mode="fast_only")
    store = EvidenceStore(DATASET_DIR)
    req = _load_sample_request("case_02")
    wrong_payload = _valid_plan_dict_for_request(store, req, exclude_scopes=["scope_40"])

    fake_sdk = FakeGenAIClient([
        _make_fake_response(
            text="",
            function_calls=[
                {
                    "name": "solve_allocation_tool",
                    "args": {"exclude_scopes": ["scope_40"]},
                }
            ],
        ),
        _make_fake_response(json.dumps(wrong_payload)),
    ])
    client = GeminiClient(cfg, client=fake_sdk, sleep_fn=lambda _: None)

    rc = run_full(
        ["case_02"],
        verbose=False,
        config=cfg,
        client=client,
        store=store,
        media_inspector=StubMediaInspector(),
    )
    assert rc == 1
    store.close()


# ---------------------------------------------------------------------------
# Meridian review fixes: P0 #1, P0 #2, P0 #3, P1 #5, P2 #7
# ---------------------------------------------------------------------------


def test_p0_1_unhandled_exception_falls_back_and_writes_output_csv(tmp_path: Path) -> None:
    cfg = _test_config(tmp_path, max_concurrency=1)
    store = EvidenceStore(DATASET_DIR)
    reqs = EvidenceStore.load_requests(SAMPLE_CSV)[:2]
    out_csv = tmp_path / "output.csv"

    class ExplodingOnFirstAgent:
        def __init__(self, inner: CampaignAgent) -> None:
            self._inner = inner

        def solve_case(self, req: dict[str, Any]) -> tuple[CasePlan, AgentTrace]:
            if req["case_id"] == reqs[0]["case_id"]:
                raise RuntimeError("503 quota exhausted")
            return self._inner.solve_case(req)

    fake_sdk = FakeGenAIClient([
        _make_fake_response(json.dumps(_valid_plan_dict_for_request(store, reqs[1]))),
    ])
    client = GeminiClient(cfg, client=fake_sdk, sleep_fn=lambda _: None)
    inner_agent = CampaignAgent(cfg, store, client, StubMediaInspector())
    agent = ExplodingOnFirstAgent(inner_agent)

    summary = run_pipeline(
        config=cfg,
        input_path=SAMPLE_CSV,
        output_path=out_csv,
        limit=2,
        client=client,
        store=store,
        media_inspector=StubMediaInspector(),
        agent=agent,  # type: ignore[arg-type]
    )

    assert out_csv.exists()
    assert summary["total"] == 2
    assert summary["processed"] == 2
    assert summary["failed_verification"] == 1

    # Checkpoint for failed case is tagged source='fallback'
    cp1 = json.loads((cfg.checkpoint_dir / f"{reqs[0]['case_id']}.json").read_text(encoding="utf-8"))
    assert cp1["source"] == "fallback"
    cp2 = json.loads((cfg.checkpoint_dir / f"{reqs[1]['case_id']}.json").read_text(encoding="utf-8"))
    assert cp2["source"] == "llm"

    # Trace records the exception string in verification.hard_errors
    trace1 = json.loads((cfg.trace_dir / f"{reqs[0]['case_id']}.json").read_text(encoding="utf-8"))
    assert trace1["verification"]["passed"] is False
    assert any("503 quota exhausted" in e for e in trace1["verification"]["hard_errors"])

    # output.csv contains both rows in exact order
    with out_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["case_id"] for r in rows] == [reqs[0]["case_id"], reqs[1]["case_id"]]
    store.close()


def test_p0_2_from_checkpoints_fills_missing_without_llm(tmp_path: Path) -> None:
    cfg = _test_config(tmp_path, gemini_api_key="")
    store = EvidenceStore(DATASET_DIR)
    reqs = EvidenceStore.load_requests(SAMPLE_CSV)[:3]
    out_csv = tmp_path / "salvaged.csv"

    # Seed only case_01 checkpoint with a distinctive rationale
    custom_plan_dict = _valid_plan_dict_for_request(
        store, reqs[0], rationale="Custom checkpointed rationale for case_01."
    )
    custom_plan = CasePlan(case_id=reqs[0]["case_id"], **custom_plan_dict)
    cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    (cfg.checkpoint_dir / f"{reqs[0]['case_id']}.json").write_text(
        json.dumps(
            {
                "case_id": reqs[0]["case_id"],
                "source": "llm",
                "plan": custom_plan.model_dump(mode="json", exclude_none=False),
            }
        ),
        encoding="utf-8",
    )

    summary = run_pipeline(
        config=cfg,
        input_path=SAMPLE_CSV,
        output_path=out_csv,
        limit=3,
        from_checkpoints=True,
        store=store,
    )

    assert out_csv.exists()
    assert summary["total"] == 3
    assert summary["resumed"] == 1
    assert summary["fallback_filled"] == 2
    with out_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["case_id"] for r in rows] == [r["case_id"] for r in reqs]
    assert rows[0]["rationale"] == "Custom checkpointed rationale for case_01."
    assert rows[1]["rationale"].strip() != ""
    assert rows[2]["rationale"].strip() != ""
    store.close()


def test_p0_3_offline_mode_zero_llm_calls_and_live_upgrade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Verify LLM_DISABLED=1 env var maps to Config.llm_disabled
    monkeypatch.setenv("LLM_DISABLED", "1")
    env_cfg = Config.from_env(env_file=tmp_path / "nonexistent.env")
    assert env_cfg.llm_disabled is True

    # Pass 1: offline run with NO API key and 0 LLM calls
    offline_cfg = _test_config(tmp_path, gemini_api_key="", llm_disabled=False)
    store = EvidenceStore(DATASET_DIR)
    reqs = EvidenceStore.load_requests(SAMPLE_CSV)[:3]
    out_csv = tmp_path / "output.csv"

    summary_offline = run_pipeline(
        config=offline_cfg,
        input_path=SAMPLE_CSV,
        output_path=out_csv,
        limit=2,
        offline=True,
        store=store,
    )
    assert summary_offline["processed"] == 2
    assert summary_offline["resumed"] == 0
    assert out_csv.exists()

    for cid in (reqs[0]["case_id"], reqs[1]["case_id"]):
        cp = json.loads((offline_cfg.checkpoint_dir / f"{cid}.json").read_text(encoding="utf-8"))
        assert cp["source"] == "offline"
        tr = json.loads((offline_cfg.trace_dir / f"{cid}.json").read_text(encoding="utf-8"))
        assert tr["attempts"] == 0
        assert tr["usage_records"] == []

    # Pass 2: live run upgrades offline checkpoints automatically and solves case_03
    def _dynamic_reply(*, model: str, contents: Any, config: Any = None) -> SimpleNamespace:
        text = _prompt_text(contents)
        for r in reqs:
            if f'"case_id": "{r["case_id"]}"' in text:
                return _make_fake_response(json.dumps(_valid_plan_dict_for_request(store, r)))
        raise AssertionError("Could not identify case_id in prompt")

    live_cfg = _test_config(tmp_path, llm_disabled=False)
    fake_live = FakeGenAIClient([_dynamic_reply, _dynamic_reply, _dynamic_reply])
    live_client = GeminiClient(live_cfg, client=fake_live, sleep_fn=lambda _: None)
    summary_live = run_pipeline(
        config=live_cfg,
        input_path=SAMPLE_CSV,
        output_path=out_csv,
        limit=3,
        client=live_client,
        store=store,
        media_inspector=StubMediaInspector(),
    )
    assert summary_live["resumed"] == 0
    assert summary_live["processed"] == 3
    assert len(fake_live.models.calls) == 3
    for r in reqs:
        cp = json.loads((live_cfg.checkpoint_dir / f"{r['case_id']}.json").read_text(encoding="utf-8"))
        assert cp["source"] == "llm"

    # Pass 3: subsequent live run skips all 3 completed source='llm' checkpoints
    fake_skip = FakeGenAIClient([])
    skip_client = GeminiClient(live_cfg, client=fake_skip, sleep_fn=lambda _: None)
    summary_skip = run_pipeline(
        config=live_cfg,
        input_path=SAMPLE_CSV,
        output_path=out_csv,
        limit=3,
        client=skip_client,
        store=store,
        media_inspector=StubMediaInspector(),
    )
    assert summary_skip["resumed"] == 3
    assert summary_skip["processed"] == 0
    assert len(fake_skip.models.calls) == 0
    store.close()


def test_p1_5_baseline_allocation_restored_without_tool_override(tmp_path: Path) -> None:
    cfg = _test_config(tmp_path)
    store = EvidenceStore(DATASET_DIR)
    req = _load_sample_request("case_01")

    # Model silently drops scope_110 without calling solve_allocation_tool with overrides,
    # while providing custom creative_recommendations, comparisons, evidence_refs, and rationale.
    drifted_payload = _valid_plan_dict_for_request(
        store,
        req,
        exclude_scopes=["scope_110"],
        rationale="Custom model rationale preserved after baseline restore.",
    )
    drifted_payload["evidence_refs"] = [
        {"source_id": "case_01", "detail": "Custom preserved evidence ref."}
    ]

    fake_sdk = FakeGenAIClient([
        # Even a solve_allocation_tool call with empty/None overrides must NOT permit silent drift
        _make_fake_response(
            text="",
            function_calls=[
                {
                    "name": "solve_allocation_tool",
                    "args": {
                        "exclude_scopes": [],
                        "exclude_ads": None,
                        "extra_scope_caps": {},
                        "extra_ad_caps": None,
                    },
                }
            ],
        ),
        _make_fake_response(json.dumps(drifted_payload)),
    ])
    client = GeminiClient(cfg, client=fake_sdk, sleep_fn=lambda _: None)
    agent = CampaignAgent(cfg, store, client, StubMediaInspector())

    plan, trace = agent.solve_case(req)

    # Baseline allocations and unallocated budget restored (scope_110=$55, scope_29=$110, unallocated=$15)
    assert {(a.ad_variant_id, a.scope.scope_id): a.allocation_usd for a in plan.allocations} == {
        ("ad_12", "scope_110"): 55.0,
        ("ad_13", "scope_29"): 110.0,
    }
    assert plan.unallocated_budget_usd == 15.0
    # Model's creative_recommendations, comparisons, evidence_refs, rationale preserved
    assert len(plan.creative_recommendations) == 1
    assert plan.creative_recommendations[0].ad_variant_id == "ad_13"
    assert len(plan.comparisons) == 2
    assert plan.evidence_refs[0].detail == "Custom preserved evidence ref."
    assert plan.rationale == "Custom model rationale preserved after baseline restore."
    assert trace.verification.passed is True
    store.close()


def test_p2_7_gemini_38_flash_pricing() -> None:
    assert MODEL_PRICING_USD_PER_1M["gemini-3.8-flash"] == (0.75, 3.75)
    assert estimate_cost_usd("gemini-3.8-flash", 1_000_000, 1_000_000) == 4.5


# ---------------------------------------------------------------------------
# Hard-case upgrades: served-creative auto-injection, A/B locking, pricing, checklist repair
# ---------------------------------------------------------------------------


def _load_marketing_request(case_id: str) -> dict[str, Any]:
    reqs = EvidenceStore.load_requests(MARKETING_CSV)
    for r in reqs:
        if r["case_id"] == case_id:
            return r
    raise KeyError(case_id)


def test_visually_gated_case_auto_injects_inspected_creatives_and_excludes_disqualified_ad(
    tmp_path: Path,
) -> None:
    cfg = _test_config(tmp_path)
    store = EvidenceStore(DATASET_DIR)
    req_78 = _load_marketing_request("case_78")
    raw_78 = store.get_case_raw_evidence(req_78)
    req_02 = _load_sample_request("case_02")
    raw_02 = store.get_case_raw_evidence(req_02)

    assert is_visually_gated_case(req_78, raw_78) is True
    assert is_visually_gated_case(req_02, raw_02) is False

    # Case 78 baseline funds ad_219 (black shoe) at $125; ad_limits requires white SKU -> exclude ad_219, fund ad_218.
    class CaseMediaStubInspector:
        def __init__(self) -> None:
            self.case_media_calls = 0

        def inspect_case_media(self, raw_evidence: dict[str, Any], case_id: str | None = None) -> dict[str, Any]:
            self.case_media_calls += 1
            return {
                "ad_219": {
                    "media_type": "image",
                    "visual_summary": "All-black Air Monarch IV shoe on turf.",
                    "visual_inventory": ["black leather upper", "black Swoosh"],
                },
                "ad_218": {
                    "media_type": "image",
                    "visual_summary": "White Air Monarch IV shoe with light upper and contrasting Swoosh.",
                    "visual_inventory": ["light white upper", "contrasting dark Swoosh"],
                },
            }

    metrics_78 = compute_decision_metrics(req_78, raw_78)
    excl_alloc = solve_allocation(req_78, metrics_78, raw_78, exclude_ads=["ad_219"])
    assert [(a["ad_variant_id"], a["scope"]["scope_id"], a["allocation_usd"]) for a in excl_alloc["allocations"]] == [
        ("ad_218", "scope_1104", 125)
    ]

    valid_78_payload = {
        "allocations": excl_alloc["allocations"],
        "unallocated_budget_usd": excl_alloc["unallocated_budget_usd"],
        "creative_recommendations": [
            {
                "ad_variant_id": "ad_218",
                "element": "SKU presentation",
                "proposed_change": "Keep white SKU still with light upper and contrasting Swoosh; test earlier size cue.",
                "reference": "white Air Monarch IV still with contrasting Swoosh",
                "source_id": "ad-limit_928",
            }
        ],
        "comparisons": [
            {
                "status": "analyzed",
                "comparison_id": "ab-test_78",
                "arms": ["arm_01", "arm_02"],
                "varied": ["shoe colorway and size cue"],
                "held_fixed": ["California audience", "placement", "CTA"],
                "finding": "arm_01 and arm_02 evaluated under white-SKU trafficking rule.",
            },
            {
                "status": "proposed",
                "comparison_id": None,
                "arms": ["current ad_218 cue", "earlier size cue on white SKU"],
                "varied": ["size cue timing"],
                "held_fixed": ["white SKU still", "California audience", "Shop Now CTA"],
                "decision_rule": "Switch if CPA drops with return rate <= 10%.",
            },
        ],
        "evidence_refs": [
            {"source_id": "case_78", "detail": "California Air Monarch IV request."},
            {"source_id": "ad-limit_928", "detail": "White SKU trafficking handoff."},
        ],
        "rationale": "Excluded ad_219 (black shoe) via solve_allocation_tool and funded approved white-SKU ad_218.",
    }

    gate_78_payload = {
        "requirement_summary": "White SKU trafficking handoff requires light white upper and contrasting Swoosh.",
        "approvals": [
            {"ad_variant_id": "ad_218", "approved": True, "reason": "White shoe matches.", "cited_evidence": ["light white upper"]},
            {"ad_variant_id": "ad_219", "approved": False, "reason": "All-black shoe violates rule.", "cited_evidence": ["black leather upper"]},
        ],
    }

    fake_sdk = FakeGenAIClient([
        _make_fake_response(json.dumps(gate_78_payload)),
        _make_fake_response(json.dumps(valid_78_payload)),
    ])
    inspector = CaseMediaStubInspector()
    client = GeminiClient(cfg, client=fake_sdk, sleep_fn=lambda _: None)
    agent = CampaignAgent(cfg, store, client, media_inspector=inspector)

    plan, trace = agent.solve_case(req_78)

    assert inspector.case_media_calls == 1
    strategist_prompt = _prompt_text(fake_sdk.models.calls[1]["contents"])
    assert '"inspected_creatives"' in strategist_prompt
    assert '"creative_approval_verdicts"' in strategist_prompt
    assert "All-black Air Monarch IV shoe" in strategist_prompt
    assert "solve_allocation_tool(exclude_ads=[...])" in strategist_prompt
    assert [(a.ad_variant_id, a.scope.scope_id, a.allocation_usd) for a in plan.allocations] == [
        ("ad_218", "scope_1104", 125.0)
    ]
    assert trace.verification.passed is True

    # Also verify graceful fallback to inspect_asset when inspect_case_media doesn't exist
    stub_inspector = StubMediaInspector()
    fake_fallback_sdk = FakeGenAIClient([
        _make_fake_response(json.dumps(gate_78_payload)),
        _make_fake_response(json.dumps(valid_78_payload)),
    ])
    fallback_agent = CampaignAgent(
        cfg, store, GeminiClient(cfg, client=fake_fallback_sdk, sleep_fn=lambda _: None), stub_inspector
    )
    fallback_plan, fallback_trace = fallback_agent.solve_case(req_78)
    assert len(stub_inspector.inspect_calls) >= 2
    assert '"inspected_creatives"' in _prompt_text(fake_fallback_sdk.models.calls[1]["contents"])
    assert fallback_trace.verification.passed is True
    assert fallback_plan.allocations[0].ad_variant_id == "ad_218"
    store.close()


def test_analyzed_ab_arm_id_locking_and_preservation(tmp_path: Path) -> None:
    cfg = _test_config(tmp_path, escalation_mode="fast_only")
    store = EvidenceStore(DATASET_DIR)
    req = _load_sample_request("case_01")
    raw = store.get_case_raw_evidence(req)

    # Direct helper test: invented arm names and null comparison_id are locked to ab_tests
    locked = _normalize_comparison(
        {
            "status": "analyzed",
            "comparison_id": None,
            "arms": ["Video ad_13", "Text-only ad_12"],
            "varied": ["format"],
            "held_fixed": ["audience"],
            "finding": "Text passed uninstall limit.",
        },
        ab_tests=raw["ab_tests"],
    )
    assert locked["comparison_id"] == "ab-test_01"
    assert locked["arms"] == ["arm_01", "arm_02"]

    # End-to-end solve_case with invented arms in model JSON -> locked and passes verifier
    invented_payload = _valid_plan_dict_for_request(
        store,
        req,
        comparisons=[
            {
                "status": "analyzed",
                "comparison_id": "ab_test_01",
                "arms": ["Seattle Video", "Seattle Text"],
                "varied": ["video vs text"],
                "held_fixed": ["audience", "placement"],
                "finding": "Text passed uninstall limit; video failed.",
            },
            {
                "status": "proposed",
                "comparison_id": None,
                "arms": ["current opening", "phone shot first"],
                "varied": ["opening scene"],
                "held_fixed": ["Seattle audience", "copy", "offer"],
                "decision_rule": "Switch if CPA improves with uninstalls <= 10%.",
            },
        ],
    )
    fake_sdk = FakeGenAIClient([_make_fake_response(json.dumps(invented_payload))])
    agent = CampaignAgent(
        cfg, store, GeminiClient(cfg, client=fake_sdk, sleep_fn=lambda _: None), StubMediaInspector()
    )
    plan, trace = agent.solve_case(req)

    analyzed = [c for c in plan.comparisons if c.status == "analyzed"]
    assert len(analyzed) == 1
    assert analyzed[0].comparison_id == "ab-test_01"
    assert analyzed[0].arms == ["arm_01", "arm_02"]
    assert trace.verification.passed is True

    # Also verify omitted analyzed entry is restored from cutoff-visible ab_tests
    omitted_payload = _valid_plan_dict_for_request(
        store,
        req,
        comparisons=[
            {
                "status": "proposed",
                "comparison_id": None,
                "arms": ["current opening", "phone shot first"],
                "varied": ["opening scene"],
                "held_fixed": ["Seattle audience", "copy", "offer"],
                "decision_rule": "Switch if CPA improves.",
            }
        ],
    )
    fake_sdk2 = FakeGenAIClient([_make_fake_response(json.dumps(omitted_payload))])
    agent2 = CampaignAgent(
        cfg, store, GeminiClient(cfg, client=fake_sdk2, sleep_fn=lambda _: None), StubMediaInspector()
    )
    plan2, trace2 = agent2.solve_case(req)
    analyzed2 = [c for c in plan2.comparisons if c.status == "analyzed"]
    assert len(analyzed2) == 1
    assert analyzed2[0].comparison_id == "ab-test_01"
    assert analyzed2[0].arms == ["arm_01", "arm_02"]
    assert trace2.verification.passed is True
    store.close()


def test_deterministic_proposed_test_cost_binding_case_121_pattern(tmp_path: Path) -> None:
    cfg = _test_config(tmp_path)
    store = EvidenceStore(DATASET_DIR)
    req_121 = _load_marketing_request("case_121")
    raw_121 = store.get_case_raw_evidence(req_121)

    parsed_121 = parse_explicit_test_pricing(req_121, raw_121)
    assert parsed_121 == {
        "arm_media_usd": 27.0,
        "setup_fee_usd": 6.0,
        "num_arms": 2,
        "estimated_cost_usd": 60.0,
    }
    # Warning-only legacy phrase must remain unbound so verifier warning tests stay unchanged
    assert parse_explicit_test_pricing({"question": "Each test arm costs $25. Can we run a 2-arm test?"}, {}) is None

    # Model omits estimated_cost_usd & fits_budget on proposed test -> deterministically bound (2*$27+$6=$60 vs $62)
    alloc_121 = solve_allocation(req_121, compute_decision_metrics(req_121, raw_121), raw_121)
    assert alloc_121["unallocated_budget_usd"] == 62

    omitted_cost_payload = {
        "allocations": alloc_121["allocations"],
        "unallocated_budget_usd": alloc_121["unallocated_budget_usd"],
        "creative_recommendations": [
            {
                "ad_variant_id": "ad_92",
                "element": "size cue placement",
                "proposed_change": "Move the Air Monarch IV size cue to the first line.",
                "reference": "Check available Air Monarch IV sizes before ordering",
                "source_id": "ad_92",
            }
        ],
        "comparisons": [
            {
                "status": "proposed",
                "comparison_id": None,
                "arms": ["current ad_92 copy", "earlier size cue"],
                "varied": ["size cue position"],
                "held_fixed": ["California audience", "image", "Shop Now CTA"],
                "decision_rule": "Switch if retained-order CPA improves with return rate <= 10%.",
            }
        ],
        "evidence_refs": [{"source_id": "case_121", "detail": "Request budget and test floor."}],
        "rationale": "Funded rollout caps ($52 + $70 = $122), leaving $62 for the $60 test ($2 headroom).",
    }

    fake_sdk = FakeGenAIClient([_make_fake_response(json.dumps(omitted_cost_payload))])
    agent = CampaignAgent(
        cfg, store, GeminiClient(cfg, client=fake_sdk, sleep_fn=lambda _: None), StubMediaInspector()
    )
    plan, trace = agent.solve_case(req_121)

    assert trace.attempts == 1
    assert trace.verification.passed is True
    assert len(plan.comparisons) == 1
    comp = plan.comparisons[0]
    assert comp.estimated_cost_usd == 60.0
    assert comp.available_for_test_usd == 62.0
    assert comp.fits_budget is True

    # Arithmetic mismatch from model (e.g., $33 = 27+6 forgetting 2 arms, fits_budget=False) is repaired deterministically
    mismatch_payload = json.loads(json.dumps(omitted_cost_payload))
    mismatch_payload["comparisons"][0]["estimated_cost_usd"] = 33.0
    mismatch_payload["comparisons"][0]["available_for_test_usd"] = 10.0
    mismatch_payload["comparisons"][0]["fits_budget"] = False

    fake_sdk_mm = FakeGenAIClient([_make_fake_response(json.dumps(mismatch_payload))])
    agent_mm = CampaignAgent(
        cfg, store, GeminiClient(cfg, client=fake_sdk_mm, sleep_fn=lambda _: None), StubMediaInspector()
    )
    plan_mm, trace_mm = agent_mm.solve_case(req_121)

    assert trace_mm.attempts == 1
    assert plan_mm.comparisons[0].estimated_cost_usd == 60.0
    assert plan_mm.comparisons[0].available_for_test_usd == 62.0
    assert plan_mm.comparisons[0].fits_budget is True
    assert trace_mm.verification.passed is True

    # Also test active ad_limits.reason pricing (case_50: $22/arm + $6 readout setup = $50)
    req_50 = _load_marketing_request("case_50")
    raw_50 = store.get_case_raw_evidence(req_50)
    assert parse_explicit_test_pricing(req_50, raw_50) == {
        "arm_media_usd": 22.0,
        "setup_fee_usd": 6.0,
        "num_arms": 2,
        "estimated_cost_usd": 50.0,
    }
    store.close()


def test_targeted_checklist_repair_names_only_missing_items_and_respects_max_retries(
    tmp_path: Path,
) -> None:
    cfg = _test_config(tmp_path, max_repair_retries=2)
    store = EvidenceStore(DATASET_DIR)

    # 1) case_01: attempt 1 passes hard_errors & includes comparisons, but omits creative_recommendations
    req_01 = _load_sample_request("case_01")
    checklist_01 = build_case_checklist(req_01)
    assert checklist_01["needs_creative_rec"] is True
    assert checklist_01["needs_proposed_comparison"] is True
    assert checklist_01["needs_test_pricing"] is False
    assert checklist_01["needs_visual_approval"] is False

    attempt1_missing_cr = _valid_plan_dict_for_request(store, req_01, creative_recommendations=[])
    attempt2_fixed_cr = _valid_plan_dict_for_request(store, req_01)

    fake_sdk_1 = FakeGenAIClient([
        _make_fake_response(json.dumps(attempt1_missing_cr)),
        _make_fake_response(json.dumps(attempt2_fixed_cr)),
    ])
    agent_1 = CampaignAgent(
        cfg, store, GeminiClient(cfg, client=fake_sdk_1, sleep_fn=lambda _: None), StubMediaInspector()
    )
    plan_1, trace_1 = agent_1.solve_case(req_01)

    assert len(fake_sdk_1.models.calls) == 2
    assert fake_sdk_1.models.calls[0]["model"] == cfg.fast_model
    assert fake_sdk_1.models.calls[1]["model"] == cfg.strong_model
    repair_prompt_1 = _prompt_text(fake_sdk_1.models.calls[1]["contents"])
    assert "TARGETED CHECKLIST REPAIR" in repair_prompt_1
    assert "[needs_creative_rec]" in repair_prompt_1
    assert "[needs_proposed_comparison]" not in repair_prompt_1
    assert "[needs_test_pricing]" not in repair_prompt_1
    assert "[needs_visual_approval]" not in repair_prompt_1
    assert trace_1.attempts == 2
    assert trace_1.escalated is True
    assert len(plan_1.creative_recommendations) == 1
    assert trace_1.verification.passed is True

    # 2) case_121: attempt 1 includes creative_recommendations, but omits proposed comparison -> targeted repair
    req_121 = _load_marketing_request("case_121")
    raw_121 = store.get_case_raw_evidence(req_121)
    alloc_121 = solve_allocation(req_121, compute_decision_metrics(req_121, raw_121), raw_121)

    attempt1_missing_cmp = {
        "allocations": alloc_121["allocations"],
        "unallocated_budget_usd": alloc_121["unallocated_budget_usd"],
        "creative_recommendations": [
            {
                "ad_variant_id": "ad_92",
                "element": "size cue",
                "proposed_change": "Surface size cue in headline.",
                "reference": "Check available Air Monarch IV sizes",
                "source_id": "ad_92",
            }
        ],
        "comparisons": [],
        "evidence_refs": [{"source_id": "case_121", "detail": "Request details."}],
        "rationale": "Funded approved rollout placements.",
    }
    attempt2_with_cmp = dict(attempt1_missing_cmp)
    attempt2_with_cmp["comparisons"] = [
        {
            "status": "proposed",
            "comparison_id": None,
            "arms": ["current ad_92 copy", "earlier size cue"],
            "varied": ["size cue timing"],
            "held_fixed": ["California audience", "image", "Shop Now CTA"],
            "decision_rule": "Switch if CPA drops with return rate <= 10%.",
        }
    ]

    fake_sdk_2 = FakeGenAIClient([
        _make_fake_response(json.dumps(attempt1_missing_cmp)),
        _make_fake_response(json.dumps(attempt2_with_cmp)),
    ])
    agent_2 = CampaignAgent(
        cfg, store, GeminiClient(cfg, client=fake_sdk_2, sleep_fn=lambda _: None), StubMediaInspector()
    )
    plan_2, trace_2 = agent_2.solve_case(req_121)

    assert len(fake_sdk_2.models.calls) == 2
    repair_prompt_2 = _prompt_text(fake_sdk_2.models.calls[1]["contents"])
    assert "[needs_proposed_comparison]" in repair_prompt_2
    assert "[needs_test_pricing]" in repair_prompt_2
    assert "[needs_creative_rec]" not in repair_prompt_2
    assert "[needs_visual_approval]" not in repair_prompt_2
    assert len(plan_2.comparisons) == 1
    assert plan_2.comparisons[0].estimated_cost_usd == 60.0
    assert plan_2.comparisons[0].available_for_test_usd == 62.0
    assert plan_2.comparisons[0].fits_budget is True
    assert trace_2.attempts == 2

    # 3) Respects max_repair_retries=0 (no checklist repair call)
    cfg_no_repair = _test_config(tmp_path, max_repair_retries=0)
    fake_sdk_3 = FakeGenAIClient([_make_fake_response(json.dumps(attempt1_missing_cr))])
    agent_3 = CampaignAgent(
        cfg_no_repair,
        store,
        GeminiClient(cfg_no_repair, client=fake_sdk_3, sleep_fn=lambda _: None),
        StubMediaInspector(),
    )
    _, trace_3 = agent_3.solve_case(req_01)
    assert len(fake_sdk_3.models.calls) == 1
    assert trace_3.attempts == 1
    assert trace_3.escalated is False
    store.close()
