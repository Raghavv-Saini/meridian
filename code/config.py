"""Configuration registry and per-stage model routing settings for Meridian."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
CODE_DIR = Path(__file__).resolve().parent

# Approximate USD per 1M tokens (input, output) for Google AI Studio Gemini models.
# Used by usage_report.md; unknown models fall back to default flash pricing with a note.
MODEL_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.1-flash-lite": (0.10, 0.40),
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemma-4-31b-it": (0.10, 0.40),
    "gemini-3.5-flash": (0.30, 2.50),
    "gemini-3.6-flash": (0.30, 2.50),
    "gemini-3.7-flash": (0.35, 2.50),
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-4-carbon": (1.25, 10.00),
    "gemini-4-neon": (2.00, 12.00),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-2.0-flash-lite": (0.075, 0.30),
    "gemini-3-flash-preview": (0.50, 3.00),
    "gemini-3-pro-preview": (2.00, 12.00),
}

EscalationMode = Literal["auto", "always_strong", "fast_only"]
EvalLlmMode = Literal["selective", "all", "off"]


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate USD cost for a model call from input/output token counts."""
    in_rate, out_rate = MODEL_PRICING_USD_PER_1M.get(model, (0.30, 2.50))
    return round((input_tokens / 1_000_000.0) * in_rate + (output_tokens / 1_000_000.0) * out_rate, 6)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Config:
    """Runtime configuration supporting independent per-stage Gemini models and V1-V6 flags."""

    gemini_api_key: str = ""
    # Per-stage model configuration (V5)
    fast_model: str = "gemini-3.5-flash-lite"
    strong_model: str = "gemini-3.5-flash"
    creative_gate_model: str = ""
    media_model: str = "gemini-3.5-flash"
    eval_model: str = "gemini-3.5-flash-lite"
    extractor_model: str = "gemini-3.5-flash-lite"

    # Feature flags for modular variations (V1-V6)
    enable_stage1_extractor: bool = False  # V1 hook
    escalation_mode: EscalationMode = "auto"  # V5 hook
    eval_llm_mode: EvalLlmMode = "selective"  # V6 hook
    llm_disabled: bool = False  # Deterministic offline mode (0 LLM calls)

    # Reliability & rate-limit tuning
    max_repair_retries: int = 2
    max_api_retries: int = 5
    max_concurrency: int = 2
    rpm_limit: int = 15
    temperature: float = 0.0

    # Workspace paths
    dataset_dir: Path = field(default_factory=lambda: REPO_ROOT / "dataset")
    output_csv_path: Path = field(default_factory=lambda: REPO_ROOT / "output.csv")
    cache_dir: Path = field(default_factory=lambda: CODE_DIR / ".cache")
    checkpoint_dir: Path = field(default_factory=lambda: CODE_DIR / ".checkpoints")
    trace_dir: Path = field(default_factory=lambda: CODE_DIR / "traces")
    evaluation_dir: Path = field(default_factory=lambda: CODE_DIR / "evaluation")

    @classmethod
    def from_env(cls, env_file: Path | None = None) -> "Config":
        """Load configuration from environment variables (optionally reading a .env file)."""
        target_env = env_file or (REPO_ROOT / ".env")
        if target_env.exists():
            load_dotenv(dotenv_path=target_env, override=False)

        escalation = os.getenv("ESCALATION_MODE", "auto").strip().lower()
        if escalation not in ("auto", "always_strong", "fast_only"):
            escalation = "auto"

        eval_mode = os.getenv("EVAL_LLM_MODE", "selective").strip().lower()
        if eval_mode not in ("selective", "all", "off"):
            eval_mode = "selective"

        return cls(
            gemini_api_key=os.getenv("GEMINI_API_KEY", os.getenv("GOOGLE_API_KEY", "")).strip(),
            fast_model=os.getenv("FAST_MODEL", "gemini-3.5-flash-lite").strip(),
            strong_model=os.getenv("STRONG_MODEL", "gemini-3.5-flash").strip(),
            creative_gate_model=os.getenv("CREATIVE_GATE_MODEL", "").strip(),
            media_model=os.getenv("MEDIA_MODEL", "gemini-3.5-flash").strip(),
            eval_model=os.getenv("EVAL_MODEL", "gemini-3.5-flash-lite").strip(),
            extractor_model=os.getenv("EXTRACTOR_MODEL", "gemini-3.5-flash-lite").strip(),
            enable_stage1_extractor=_env_bool("ENABLE_STAGE1_EXTRACTOR", False),
            escalation_mode=escalation,  # type: ignore[arg-type]
            eval_llm_mode=eval_mode,  # type: ignore[arg-type]
            llm_disabled=_env_bool("LLM_DISABLED", False),
            max_repair_retries=int(os.getenv("MAX_REPAIR_RETRIES", "2")),
            max_api_retries=int(os.getenv("MAX_API_RETRIES", "5")),
            max_concurrency=int(os.getenv("MAX_CONCURRENCY", "2")),
            rpm_limit=int(os.getenv("RPM_LIMIT", "15")),
            temperature=float(os.getenv("LLM_TEMPERATURE", "0.0")),
            dataset_dir=Path(os.getenv("DATASET_DIR", str(REPO_ROOT / "dataset"))),
            output_csv_path=Path(os.getenv("OUTPUT_CSV_PATH", str(REPO_ROOT / "output.csv"))),
            cache_dir=Path(os.getenv("CACHE_DIR", str(CODE_DIR / ".cache"))),
            checkpoint_dir=Path(os.getenv("CHECKPOINT_DIR", str(CODE_DIR / ".checkpoints"))),
            trace_dir=Path(os.getenv("TRACE_DIR", str(CODE_DIR / "traces"))),
            evaluation_dir=Path(os.getenv("EVALUATION_DIR", str(CODE_DIR / "evaluation"))),
        )
