"""Pydantic data contracts for output.csv, agent traces, and token usage metering."""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

OUTPUT_CSV_COLUMNS: tuple[str, ...] = (
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
)

MetricStatus = Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]


def _compact_json(items: list[BaseModel]) -> str:
    """Serialize a list of Pydantic models to compact single-line JSON preserving null and 0."""
    payload = [item.model_dump(mode="json", exclude_none=False) for item in items]
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _compact_json_strip_optional(items: list[BaseModel], keep_null_keys: set[str]) -> str:
    """Serialize models omitting unset optional keys while preserving required null keys."""
    out: list[dict[str, Any]] = []
    for item in items:
        raw = item.model_dump(mode="json", exclude_none=False)
        cleaned: dict[str, Any] = {}
        for k, v in raw.items():
            if v is not None or k in keep_null_keys:
                cleaned[k] = v
        out.append(cleaned)
    return json.dumps(out, ensure_ascii=False, separators=(",", ":"))


def _format_budget_number(val: float) -> str:
    rounded = round(float(val), 2)
    if rounded == -0.0:
        rounded = 0.0
    if rounded.is_integer():
        return str(int(rounded))
    return f"{rounded:.2f}".rstrip("0").rstrip(".")


class ScopeRef(BaseModel):
    model_config = ConfigDict(extra="allow")
    scope_id: str


class AllocationItem(BaseModel):
    model_config = ConfigDict(extra="allow")
    ad_variant_id: str
    scope: ScopeRef
    allocation_usd: float


class MetricValue(BaseModel):
    model_config = ConfigDict(extra="allow")
    name: str
    value: float | int | None = None
    unit: str
    status: MetricStatus


class SecondaryMetricValue(BaseModel):
    model_config = ConfigDict(extra="allow")
    name: str
    value: float | int | None = None
    unit: str
    status: MetricStatus
    operator: Literal["<=", ">="]
    limit: float | int
    meets_limit: bool | None = None
    numerator: int | None = None
    denominator: int | None = None


class DecisionMetricItem(BaseModel):
    model_config = ConfigDict(extra="allow")
    ad_variant_id: str
    scope: ScopeRef
    spend_usd: float | None = None
    qualifying_outcomes: int | None = None
    primary: MetricValue
    secondary: SecondaryMetricValue


class CreativeRecommendation(BaseModel):
    model_config = ConfigDict(extra="allow")
    ad_variant_id: str | None = None
    element: str
    proposed_change: str
    reference: str | None = None
    reason: str | None = None
    source_id: str | None = None


class ComparisonItem(BaseModel):
    model_config = ConfigDict(extra="allow")
    status: Literal["analyzed", "proposed"]
    comparison_id: str | None = None
    arms: list[str]
    varied: list[str]
    held_fixed: list[str]
    finding: str | None = None
    decision_rule: str | None = None
    estimated_cost_usd: float | None = None
    available_for_test_usd: float | None = None
    fits_budget: bool | None = None
    fits_deadline: bool | None = None


class EvidenceRef(BaseModel):
    model_config = ConfigDict(extra="allow")
    source_id: str
    detail: str


class CasePlan(BaseModel):
    """Validated campaign plan matching one row of output.csv."""

    case_id: str
    allocations: list[AllocationItem] = Field(default_factory=list)
    unallocated_budget_usd: float
    decision_metrics: list[DecisionMetricItem] = Field(default_factory=list)
    creative_recommendations: list[CreativeRecommendation] = Field(default_factory=list)
    comparisons: list[ComparisonItem] = Field(default_factory=list)
    evidence_refs: list[EvidenceRef] = Field(default_factory=list)
    rationale: str

    def to_csv_row(self) -> dict[str, str]:
        """Convert plan into the exact 8-column dictionary expected by output.csv."""
        decision_serialized: list[dict[str, Any]] = []
        for dm in self.decision_metrics:
            d = dm.model_dump(mode="json", exclude_none=False)
            # Keep null for value / meets_limit / qualifying_outcomes, omit optional numerator/denominator if None
            if d["secondary"].get("numerator") is None:
                d["secondary"].pop("numerator", None)
            if d["secondary"].get("denominator") is None:
                d["secondary"].pop("denominator", None)
            if d.get("spend_usd") is None:
                d.pop("spend_usd", None)
            decision_serialized.append(d)

        return {
            "case_id": self.case_id,
            "allocations_json": _compact_json(self.allocations),
            "unallocated_budget_usd": _format_budget_number(self.unallocated_budget_usd),
            "decision_metrics_json": json.dumps(
                decision_serialized, ensure_ascii=False, separators=(",", ":")
            ),
            "creative_recommendations_json": _compact_json_strip_optional(
                self.creative_recommendations, keep_null_keys={"ad_variant_id"}
            ),
            "comparisons_json": _compact_json_strip_optional(
                self.comparisons, keep_null_keys={"comparison_id"}
            ),
            "evidence_refs_json": _compact_json(self.evidence_refs),
            "rationale": " ".join(self.rationale.split()),
        }


class UsageRecord(BaseModel):
    """Single LLM API call token and cost record."""

    case_id: str | None = None
    asset_id: str | None = None
    provider: str = "google-ai-studio"
    model: str
    stage: str
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    latency_ms: int = 0


class VerificationResult(BaseModel):
    passed: bool
    hard_errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class AgentTrace(BaseModel):
    """Structured per-case trace saved for independent evaluation and auditing."""

    case_id: str
    campaign_id: str
    as_of: str
    model_used: str
    escalated: bool = False
    escalation_reason: str | None = None
    attempts: int = 1
    retrieved_source_ids: list[str] = Field(default_factory=list)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    baseline_allocation: dict[str, Any] = Field(default_factory=dict)
    verification: VerificationResult = Field(
        default_factory=lambda: VerificationResult(passed=True)
    )
    usage_records: list[UsageRecord] = Field(default_factory=list)
    final_plan: CasePlan | None = None
