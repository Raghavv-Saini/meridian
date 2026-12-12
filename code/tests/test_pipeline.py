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
from agent import CampaignAgent  # noqa: E402
from calibrate import run_full  # noqa: E402
from config import REPO_ROOT, Config  # noqa: E402
from db_loader import EvidenceStore  # noqa: E402
from llm_client import GeminiClient  # noqa: E402
from main import main as cli_main  # noqa: E402
from main import run_pipeline  # noqa: E402
from schemas import OUTPUT_CSV_COLUMNS, AgentTrace, CasePlan  # noqa: E402

DATASET_DIR = REPO_ROOT / "dataset"
SAMPLE_CSV = DATASET_DIR / "sample_marketing_requests.csv"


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

    # Attempt 1 passes hard invariants but omits estimated_cost_usd/fits_budget -> warning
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
    # Attempt 2 includes feasibility fields -> warning cleared
    clean_payload = _valid_plan_dict_for_request(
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
                "estimated_cost_usd": 50.0,
                "available_for_test_usd": 17.0,
                "fits_budget": False,
            }
        ],
    )

    fake_sdk = FakeGenAIClient([
        _make_fake_response(json.dumps(warn_payload)),
        _make_fake_response(json.dumps(clean_payload)),
    ])
    client = GeminiClient(cfg, client=fake_sdk, sleep_fn=lambda _: None)
    agent = CampaignAgent(cfg, store, client, StubMediaInspector())

    plan, trace = agent.solve_case(req)

    assert len(fake_sdk.models.calls) == 2
    assert fake_sdk.models.calls[0]["model"] == cfg.fast_model
    assert fake_sdk.models.calls[1]["model"] == cfg.strong_model
    assert trace.escalated is True
    assert trace.attempts == 2
    assert trace.verification.passed is True
    assert trace.verification.warnings == []
    assert plan.comparisons[0].fits_budget is False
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
    ])
    assert rc == 0
    assert captured["input_path"] == SAMPLE_CSV
    assert captured["output_path"] == tmp_path / "out.csv"
    assert captured["limit"] == 5
    assert captured["case_ids"] == ["case_01", "case_02"]
    assert captured["fresh"] is True
    assert captured["prewarm_media"] is True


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

    fake_sdk = FakeGenAIClient([_make_fake_response(json.dumps(wrong_payload))])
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
