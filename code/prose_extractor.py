"""Optional V1 Stage-1 extractor: turns request/limit prose into structured solver constraints."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from config import Config

PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "prose_extract.md"


def _parse_json(text: str) -> dict[str, Any]:
    text = (text or "").strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fenced:
        text = fenced.group(1).strip()
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            return {}
        try:
            data = json.loads(text[start : end + 1])
        except (json.JSONDecodeError, ValueError):
            return {}
    return data if isinstance(data, dict) else {}


def _str_list(value: Any) -> list[str]:
    return [str(v) for v in value] if isinstance(value, list) else []


def _cap_map(value: Any) -> dict[str, float]:
    out: dict[str, float] = {}
    if isinstance(value, dict):
        for k, v in value.items():
            try:
                out[str(k)] = float(v)
            except (TypeError, ValueError):
                continue
    return out


def extract_prose_constraints(
    request: dict[str, Any],
    raw_evidence: dict[str, Any],
    client: Any,
    config: Config,
) -> dict[str, Any]:
    """Return solve_allocation kwargs extracted from prose, or ``{}`` when disabled or unparseable."""
    if not config.enable_stage1_extractor:
        return {}
    prompt = PROMPT_PATH.read_text(encoding="utf-8") if PROMPT_PATH.exists() else ""
    payload = {
        "question": request.get("question"),
        "as_of": request.get("as_of"),
        "scopes": [
            {k: s.get(k) for k in ("scope_id", "country", "region", "audience", "platform", "eligible", "max_spend_usd")}
            for s in raw_evidence.get("scopes", [])
        ],
        "ad_limit_reasons": [
            {"scope_id": r.get("scope_id"), "ad_id": r.get("ad_id"), "reason": r.get("reason")}
            for r in (raw_evidence.get("active_ad_limits") or {}).values()
        ],
    }
    try:
        resp = client.generate(
            json.dumps(payload, ensure_ascii=False),
            stage="extractor",
            system_instruction=prompt,
            response_mime_type="application/json",
            temperature=0.0,
            case_id=request.get("case_id"),
        )
    except Exception:  # noqa: BLE001 - optional hook must never break the pipeline
        return {}
    data = _parse_json(getattr(resp, "text", ""))
    if not data:
        return {}
    return {
        "exclude_scopes": _str_list(data.get("exclude_scopes")),
        "exclude_ads": _str_list(data.get("exclude_ads")),
        "extra_scope_caps": _cap_map(data.get("extra_scope_caps")),
        "extra_ad_caps": _cap_map(data.get("extra_ad_caps")),
        "notes": _str_list(data.get("notes")),
    }
