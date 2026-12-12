"""Escalation router: decides when a case should run on / be repaired by the strong model."""

from __future__ import annotations

import re
from typing import Any

from config import Config
from schemas import VerificationResult

_PRICE_RE = re.compile(r"\$\s?\d")


def _has_multi_delivery_pooling(raw_evidence: dict[str, Any]) -> bool:
    counts: dict[tuple[str, str], int] = {}
    for d in raw_evidence.get("deliveries", []):
        key = (str(d.get("scope_id")), str(d.get("ad_id")))
        counts[key] = counts.get(key, 0) + 1
    return any(n > 1 for n in counts.values())


def should_escalate(
    request: dict[str, Any],
    raw_evidence: dict[str, Any],
    verification: VerificationResult | None,
    config: Config,
) -> tuple[bool, str]:
    """Return (escalate, reason). Honors ``config.escalation_mode``."""
    mode = config.escalation_mode
    if mode == "always_strong":
        return True, "escalation_mode=always_strong"
    if mode == "fast_only":
        return False, "escalation_mode=fast_only"

    if verification is not None:
        if verification.hard_errors:
            return True, f"verifier hard error: {verification.hard_errors[0]}"
        if verification.warnings:
            return True, f"verifier prose smell-test: {verification.warnings[0]}"
        return False, "verification clean"

    pooling = _has_multi_delivery_pooling(raw_evidence)
    ab = bool(raw_evidence.get("ab_tests"))
    reasons = " ".join(str(r.get("reason") or "") for r in (raw_evidence.get("active_ad_limits") or {}).values())
    pricing = bool(_PRICE_RE.search(request.get("question") or "") or _PRICE_RE.search(reasons))
    if pooling and ab and pricing:
        return True, "high-complexity case: multi-delivery pooling + A/B comparison + test pricing"
    return False, "no complexity signals"
