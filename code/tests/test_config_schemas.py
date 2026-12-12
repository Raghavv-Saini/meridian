"""Tests for Config registry and output.csv CasePlan schemas."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import Config, estimate_cost_usd
from schemas import (
    OUTPUT_CSV_COLUMNS,
    AllocationItem,
    CasePlan,
    ComparisonItem,
    CreativeRecommendation,
    DecisionMetricItem,
    EvidenceRef,
    MetricValue,
    ScopeRef,
    SecondaryMetricValue,
)


def test_config_from_env_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-123")
    monkeypatch.setenv("FAST_MODEL", "gemini-2.5-flash-lite")
    monkeypatch.setenv("STRONG_MODEL", "gemini-2.5-pro")
    monkeypatch.setenv("MEDIA_MODEL", "gemini-2.5-flash")
    monkeypatch.setenv("EVAL_MODEL", "gemini-2.5-pro")
    monkeypatch.setenv("EXTRACTOR_MODEL", "gemini-2.5-flash-lite")
    monkeypatch.setenv("ENABLE_STAGE1_EXTRACTOR", "true")
    monkeypatch.setenv("ESCALATION_MODE", "always_strong")
    monkeypatch.setenv("EVAL_LLM_MODE", "off")

    cfg = Config.from_env(env_file=tmp_path / "nonexistent.env")
    assert cfg.gemini_api_key == "test-key-123"
    assert cfg.fast_model == "gemini-2.5-flash-lite"
    assert cfg.strong_model == "gemini-2.5-pro"
    assert cfg.media_model == "gemini-2.5-flash"
    assert cfg.eval_model == "gemini-2.5-pro"
    assert cfg.extractor_model == "gemini-2.5-flash-lite"
    assert cfg.enable_stage1_extractor is True
    assert cfg.escalation_mode == "always_strong"
    assert cfg.eval_llm_mode == "off"
    assert estimate_cost_usd("gemini-2.5-flash", 1_000_000, 1_000_000) == 2.8


def test_case_plan_to_csv_row_preserves_null_and_zero():
    plan = CasePlan(
        case_id="case_01",
        allocations=[
            AllocationItem(ad_variant_id="ad_12", scope=ScopeRef(scope_id="scope_110"), allocation_usd=55.0)
        ],
        unallocated_budget_usd=0.0,
        decision_metrics=[
            DecisionMetricItem(
                ad_variant_id="ad_12",
                scope=ScopeRef(scope_id="scope_110"),
                spend_usd=50.0,
                qualifying_outcomes=0,
                primary=MetricValue(name="cost_per_outcome", value=None, unit="USD", status="unavailable"),
                secondary=SecondaryMetricValue(
                    name="seven_day_uninstall_rate",
                    value=0,
                    unit="percent",
                    status="confirmed",
                    operator="<=",
                    limit=10,
                    meets_limit=True,
                ),
            ),
            DecisionMetricItem(
                ad_variant_id="ad_14",
                scope=ScopeRef(scope_id="scope_29"),
                spend_usd=40.0,
                qualifying_outcomes=None,
                primary=MetricValue(name="cost_per_outcome", value=None, unit="USD", status="pending"),
                secondary=SecondaryMetricValue(
                    name="seven_day_uninstall_rate",
                    value=None,
                    unit="percent",
                    status="pending",
                    operator="<=",
                    limit=10,
                    meets_limit=None,
                ),
            ),
        ],
        creative_recommendations=[
            CreativeRecommendation(
                ad_variant_id=None,
                element="video opening",
                proposed_change="Open with demo",
                reference="00:03-00:04",
            )
        ],
        comparisons=[
            ComparisonItem(
                status="proposed",
                comparison_id=None,
                arms=["A", "B"],
                varied=["opening"],
                held_fixed=["audience"],
                decision_rule="Switch if CPA drops and uninstalls <= 10%.",
                estimated_cost_usd=50.0,
                available_for_test_usd=60.0,
                fits_budget=True,
            )
        ],
        evidence_refs=[EvidenceRef(source_id="outcome-report_01", detail="Confirmed zero orders.")],
        rationale="Line one.\nLine two.",
    )

    row = plan.to_csv_row()
    assert tuple(row.keys()) == OUTPUT_CSV_COLUMNS
    assert row["unallocated_budget_usd"] == "0"
    assert "\n" not in row["rationale"]
    assert "\n" not in row["decision_metrics_json"]

    metrics = json.loads(row["decision_metrics_json"])
    assert metrics[0]["qualifying_outcomes"] == 0
    assert metrics[0]["primary"]["value"] is None
    assert metrics[0]["secondary"]["value"] == 0
    assert metrics[1]["secondary"]["meets_limit"] is None

    creatives = json.loads(row["creative_recommendations_json"])
    assert "ad_variant_id" in creatives[0] and creatives[0]["ad_variant_id"] is None
    assert "reason" not in creatives[0]

    comps = json.loads(row["comparisons_json"])
    assert comps[0]["comparison_id"] is None
    assert comps[0]["fits_budget"] is True
    assert "fits_deadline" not in comps[0]
