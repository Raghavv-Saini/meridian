"""Escalation router: decides when a case should run on / be repaired by the strong model."""

from __future__ import annotations

import re
from typing import Any

from config import Config
from schemas import VerificationResult

_PRICE_RE = re.compile(r"\$\s?\d")

_VISUAL_GATE_RE = re.compile(
    r"trafficking\s+handoff"
    r"|placement\s+approval\s+requires"
    r"|actual\s+(?:still|clip|clips|video|shoe|art|artwork|image|product\s+image|asset|storefront)\b"
    r"|check\s+the\s+media\s+as\s+served"
    r"|outside\s+(?:the\s+placement|this\s+booking|this\s+slot|its\s+clearance)"
    r"|not\s+approved\s+for\s+(?:this\s+reservation|this\s+flight|this\s+placement|this\s+slot)"
    r"|does\s+not\s+satisfy\s+this\s+placement"
    r"|(?:artwork|still|card|creative|asset)\s+must\s+(?:visibly\s+|explicitly\s+)?(?:show|use)"
    r"|matching\s+image"
    r"|portion\s+(?:that\s+actually\s+ran|viewers\s+saw)"
    r"|footage\s+that\s+actually\s+played"
    r"|compare\s+the\s+video(?:\s+viewers)?"
    r"|(?:video\s+|served\s+)?playback\s+window"
    r"|opening[\s-]+shot"
    r"|opening\s+scene"
    r"|\btimestamps?\b"
    r"|keep\s+(?:[^.?!]{0,35}\s+)?visible"
    r"|check\s+the\s+(?:signed\s+render|current\s+sign-off|address\s+visible)"
    r"|compare\s+the\s+copy\s+and\s+artwork"
    r"|framing\s+of\s+the\s+actual"
    r"|caption-only\s+placement"
    r"|send\s+no\s+attached\s+image\s+or\s+video"
    r"|excluded\s+from\s+this\s+placement"
    r"|cannot\s+fill\s+this\s+(?:reservation|slot)"
    r"|not\s+the\s+accepted\s+render"
    r"|signed\s+(?:storefront\s+artwork\s+clearance|creative\s+and\s+destination\s+conditions|placement\s+note)",
    re.I,
)


def _collect_limit_reasons(request: dict[str, Any], raw_evidence: dict[str, Any]) -> str:
    as_of = str((request or {}).get("as_of") or "")
    chunks: list[str] = []
    seen_ids: set[str] = set()
    for row in ((raw_evidence or {}).get("active_ad_limits") or {}).values():
        if not isinstance(row, dict):
            continue
        if as_of:
            eff = str(row.get("effective_on") or "")
            rep = str(row.get("reported_on") or "")
            if (eff and eff > as_of) or (rep and rep > as_of):
                continue
        lid = str(row.get("limit_id") or "")
        if lid:
            seen_ids.add(lid)
        reason = str(row.get("reason") or "").strip()
        if reason:
            chunks.append(reason)
    for row in (raw_evidence or {}).get("visible_limit_notes") or []:
        if not isinstance(row, dict):
            continue
        lid = str(row.get("limit_id") or "")
        if lid and lid in seen_ids:
            continue
        reason = str(row.get("reason") or "").strip()
        if reason:
            chunks.append(reason)
    return " ".join(chunks)


def is_visually_gated_case(request: dict[str, Any], raw_evidence: dict[str, Any]) -> bool:
    """Return True when the request or active ad limits gate eligibility on creative/visual/window rules."""
    question = str((request or {}).get("question") or "")
    reasons = _collect_limit_reasons(request, raw_evidence)
    combined = f"{question}\n{reasons}".strip()
    return bool(combined and _VISUAL_GATE_RE.search(combined))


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
        return False, "verification clean"

    pooling = _has_multi_delivery_pooling(raw_evidence)
    ab = bool(raw_evidence.get("ab_tests"))
    reasons = " ".join(str(r.get("reason") or "") for r in (raw_evidence.get("active_ad_limits") or {}).values())
    pricing = bool(_PRICE_RE.search(request.get("question") or "") or _PRICE_RE.search(reasons))
    if pooling and ab and pricing:
        return True, "high-complexity case: multi-delivery pooling + A/B comparison + test pricing"
    return False, "no complexity signals"
