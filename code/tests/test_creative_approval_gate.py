"""Unit tests for the deterministic per-ad creative approval gate."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent import CampaignAgent, run_creative_approval_gate
from config import Config
from db_loader import EvidenceStore
from schemas import UsageRecord


class _StubInspector:
    def inspect_case_media(self, raw_evidence: dict[str, Any], case_id: str | None = None) -> dict[str, Any]:
        return {
            "ad_200": {
                "ad_copy": "Signed up for a 5K training camp",
                "cta": "Shop Now",
                "media_path": "media/jbl.mp4",
                "played_window_sec": [0.4, 4.4],
                "inspection": {
                    "summary": "Forward-facing outdoor runner with training caption.",
                    "on_screen_text": ["Signed up for a 5K...training camp"],
                    "visual_inventory": ["forward-facing runner outdoors"],
                },
            },
            "ad_201": {
                "ad_copy": "Open-ear fit for any run",
                "cta": "Shop Now",
                "media_path": "media/jbl.mp4",
                "played_window_sec": [31.7, 35.8],
                "inspection": {
                    "summary": "Side-profile shot with no caption.",
                    "on_screen_text": [],
                    "visual_inventory": ["side-profile fit shot"],
                },
            },
        }


class _StubClient:
    def __init__(self, gate_json: dict[str, Any], strategist_json: dict[str, Any]) -> None:
        self._gate_json = gate_json
        self._strategist_json = strategist_json
        self._usage: list[UsageRecord] = []

    def get_usage_records(self) -> list[UsageRecord]:
        return list(self._usage)

    def generate(self, contents: Any, **kwargs: Any) -> Any:
        rec = UsageRecord(
            case_id=kwargs.get("case_id"),
            provider="google-ai-studio",
            model=kwargs.get("model") or "gemma-4-31b-it",
            stage=kwargs.get("stage") or "creative_gate",
            input_tokens=100,
            output_tokens=50,
            total_tokens=150,
            estimated_cost_usd=0.0,
            latency_ms=10,
        )
        self._usage.append(rec)
        # Wrap in markdown fences like Gemma outputs
        text = "```json\n" + json.dumps(self._gate_json) + "\n```"
        return SimpleNamespace(text=text, usage=rec, model=rec.model, function_calls=[])

    def generate_with_tools(self, prompt: Any, **kwargs: Any) -> tuple[Any, list[dict[str, Any]], list[UsageRecord]]:
        rec = UsageRecord(
            case_id=kwargs.get("case_id"),
            provider="google-ai-studio",
            model=kwargs.get("model") or "gemini-3.5-flash",
            stage=kwargs.get("stage") or "fast",
            input_tokens=200,
            output_tokens=100,
            total_tokens=300,
            estimated_cost_usd=0.0,
            latency_ms=10,
        )
        self._usage.append(rec)
        resp = SimpleNamespace(text=json.dumps(self._strategist_json), usage=rec, model=rec.model, function_calls=[])
        return resp, [], [rec]


def test_creative_approval_gate_enforces_exclusion_against_llm_drift() -> None:
    dataset_dir = CODE_DIR.parent / "dataset"
    store = EvidenceStore(str(dataset_dir))
    req = next(
        r for r in store.load_requests(dataset_dir / "marketing_requests.csv")
        if r["case_id"] == "case_71"
    )

    # Gate rejects ad_201 and approves ad_200; Strategist stubbornly tries to fund ad_201
    gate_payload = {
        "requirement_summary": "Must show forward-facing running footage with training caption.",
        "approvals": [
            {
                "ad_variant_id": "ad_200",
                "approved": True,
                "reason": "0.4-4.4s shows forward-facing runner with training caption.",
                "cited_evidence": ["00:00-00:04"],
            },
            {
                "ad_variant_id": "ad_201",
                "approved": False,
                "reason": "31.7-35.8s shows side-profile fit shot without caption.",
                "cited_evidence": ["00:31-00:35"],
            },
        ],
    }
    # Deliberately try to fund disqualified ad_201 to prove deterministic guard overrides it
    raw = store.get_case_raw_evidence(req)
    eligible_scope = next(s["scope_id"] for s in raw["scopes"] if s.get("eligible"))
    strategist_payload = {
        "allocations": [
            {"ad_variant_id": "ad_201", "scope": {"scope_id": eligible_scope}, "allocation_usd": 150.0}
        ],
        "unallocated_budget_usd": 0.0,
        "rationale": "Visual check: ad_200 approved at 00:00-00:04; ad_201 excluded.",
        "creative_recommendations": [],
        "comparisons": [],
        "evidence_refs": [],
    }

    cfg = Config(
        gemini_api_key="test-key",
        fast_model="gemini-3.5-flash",
        strong_model="gemma-4-31b-it",
        max_repair_retries=0,
    )
    client = _StubClient(gate_payload, strategist_payload)
    agent = CampaignAgent(cfg, store, client=client, media_inspector=_StubInspector())
    plan, trace = agent.solve_case(req)

    # Must fund ad_200, NOT ad_201!
    funded_ads = [a.ad_variant_id for a in plan.allocations]
    assert funded_ads == ["ad_200"]
    # Must record explicit solve_allocation_tool(exclude_ads=['ad_201']) in trace
    assert any(
        tc.get("name") == "solve_allocation_tool"
        and "ad_201" in ((tc.get("args") or {}).get("exclude_ads") or [])
        for tc in trace.tool_calls
    )


def test_creative_approval_gate_all_rejected_leaves_budget_unallocated() -> None:
    dataset_dir = CODE_DIR.parent / "dataset"
    store = EvidenceStore(str(dataset_dir))
    req = next(
        r for r in store.load_requests(dataset_dir / "marketing_requests.csv")
        if r["case_id"] == "case_71"
    )

    gate_payload = {
        "requirement_summary": "Neither ad satisfies the signed placement requirement.",
        "approvals": [
            {"ad_variant_id": "ad_200", "approved": False, "reason": "Does not match.", "cited_evidence": []},
            {"ad_variant_id": "ad_201", "approved": False, "reason": "Does not match.", "cited_evidence": []},
        ],
    }
    strategist_payload = {
        "allocations": [],
        "unallocated_budget_usd": float(req["budget_usd"]),
        "rationale": "No candidate ad complies with the visual placement rule; budget left unallocated.",
        "creative_recommendations": [],
        "comparisons": [],
        "evidence_refs": [],
    }
    cfg = Config(
        gemini_api_key="test-key",
        fast_model="gemini-3.5-flash",
        strong_model="gemma-4-31b-it",
        max_repair_retries=0,
    )
    client = _StubClient(gate_payload, strategist_payload)
    agent = CampaignAgent(cfg, store, client=client, media_inspector=_StubInspector())
    plan, trace = agent.solve_case(req)

    assert plan.allocations == []
    assert plan.unallocated_budget_usd == float(req["budget_usd"])
    assert any(tc.get("name") == "solve_allocation_tool" for tc in trace.tool_calls)
