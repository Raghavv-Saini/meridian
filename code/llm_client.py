"""Google AI Studio (google-genai) client with per-stage routing, throttling, retries, and usage logging."""

from __future__ import annotations

import logging
import random
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from config import Config, estimate_cost_usd
from schemas import UsageRecord

logger = logging.getLogger(__name__)

RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})

STAGE_MODEL_ATTR: dict[str, str] = {
    "fast": "fast_model",
    "strategist_fast": "fast_model",
    "strong": "strong_model",
    "strategist_strong": "strong_model",
    "repair": "strong_model",
    "media": "media_model",
    "media_inspect": "media_model",
    "eval": "eval_model",
    "evaluator": "eval_model",
    "extractor": "extractor_model",
    "prose_extract": "extractor_model",
}


@dataclass
class LLMResponse:
    """Normalized response returned by GeminiClient.generate()."""

    text: str
    raw_response: Any
    usage: UsageRecord
    model: str
    function_calls: list[dict[str, Any]] = field(default_factory=list)


class _SlidingWindowRateLimiter:
    """Thread-safe RPM limiter enforcing at most `rpm_limit` calls per 60-second window."""

    def __init__(
        self,
        rpm_limit: int,
        time_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._rpm_limit = max(0, int(rpm_limit))
        self._time_fn = time_fn
        self._sleep_fn = sleep_fn
        self._lock = threading.Lock()
        self._timestamps: deque[float] = deque()

    def acquire(self) -> None:
        if self._rpm_limit <= 0:
            return
        while True:
            wait_seconds = 0.0
            with self._lock:
                now = self._time_fn()
                cutoff = now - 60.0
                while self._timestamps and self._timestamps[0] <= cutoff:
                    self._timestamps.popleft()
                if len(self._timestamps) < self._rpm_limit:
                    self._timestamps.append(now)
                    return
                oldest = self._timestamps[0]
                wait_seconds = max(0.0, (oldest + 60.0) - now)
            if wait_seconds > 0.0:
                self._sleep_fn(wait_seconds)


def _extract_status_code(exc: BaseException) -> int | None:
    """Best-effort HTTP status code extraction from google-genai APIError or similar exceptions."""
    for attr in ("code", "status_code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    msg = str(exc).upper()
    if "429" in msg or "RESOURCE_EXHAUSTED" in msg or "RATE LIMIT" in msg:
        return 429
    if "503" in msg or "UNAVAILABLE" in msg or "OVERLOADED" in msg:
        return 503
    if "500" in msg or "INTERNAL" in msg:
        return 500
    if "502" in msg or "504" in msg or "DEADLINE_EXCEEDED" in msg:
        return 504
    return None


def _is_retryable_error(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    status = _extract_status_code(exc)
    if status is not None:
        return status in RETRYABLE_STATUS_CODES
    if isinstance(exc, genai_errors.APIError):
        return False
    return False


def _extract_retry_after(exc: BaseException) -> float | None:
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None) if resp is not None else None
    if headers and "retry-after" in {k.lower(): v for k, v in headers.items()}:
        for k, v in headers.items():
            if k.lower() == "retry-after":
                try:
                    return max(0.0, float(v))
                except (TypeError, ValueError):
                    return None
    return None


def _extract_function_calls(response: Any) -> list[dict[str, Any]]:
    """Extract normalized function call dicts from a GenerateContentResponse."""
    fcs = getattr(response, "function_calls", None)
    if not fcs:
        return []
    out: list[dict[str, Any]] = []
    for fc in fcs:
        name = getattr(fc, "name", None)
        if not name:
            continue
        raw_args = getattr(fc, "args", None)
        if raw_args is None:
            args: dict[str, Any] = {}
        elif isinstance(raw_args, dict):
            args = dict(raw_args)
        else:
            try:
                args = dict(raw_args)
            except Exception:
                args = {"value": raw_args}
        out.append({"name": str(name), "args": args})
    return out


def _safe_extract_text(response: Any) -> str:
    """Safely extract text from a GenerateContentResponse even when only function calls exist."""
    try:
        txt = getattr(response, "text", None)
        if isinstance(txt, str):
            return txt
    except Exception:
        pass
    candidates = getattr(response, "candidates", None) or []
    parts_text: list[str] = []
    for cand in candidates:
        content = getattr(cand, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            pt = getattr(part, "text", None)
            if isinstance(pt, str) and pt:
                parts_text.append(pt)
    return "".join(parts_text)


def _extract_usage_tokens(response: Any) -> tuple[int, int, int]:
    meta = getattr(response, "usage_metadata", None)
    if meta is None:
        return 0, 0, 0
    in_tok = int(getattr(meta, "prompt_token_count", 0) or 0)
    out_tok = int(getattr(meta, "candidates_token_count", 0) or 0)
    tot_tok = int(getattr(meta, "total_token_count", 0) or (in_tok + out_tok))
    return in_tok, out_tok, tot_tok


class GeminiClient:
    """Thread-safe Google AI Studio client wrapper with per-stage routing, retries, and metering."""

    def __init__(
        self,
        config: Config,
        client: Any | None = None,
        usage_callback: Callable[[UsageRecord], None] | None = None,
        time_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
        base_backoff_seconds: float = 1.5,
        max_backoff_seconds: float = 60.0,
    ) -> None:
        self.config = config
        self._client = client
        self._client_lock = threading.Lock()
        self._usage_callback = usage_callback
        self._time_fn = time_fn
        self._sleep_fn = sleep_fn
        self._base_backoff = float(base_backoff_seconds)
        self._max_backoff = float(max_backoff_seconds)
        self._rate_limiter = _SlidingWindowRateLimiter(
            rpm_limit=config.rpm_limit,
            time_fn=time_fn,
            sleep_fn=sleep_fn,
        )
        self._usage_lock = threading.Lock()
        self._usage_records: list[UsageRecord] = []

    def _get_sdk_client(self) -> Any:
        if self._client is not None:
            return self._client
        with self._client_lock:
            if self._client is None:
                if not self.config.gemini_api_key:
                    raise ValueError(
                        "GEMINI_API_KEY is not configured. Set GEMINI_API_KEY in .env or environment."
                    )
                self._client = genai.Client(api_key=self.config.gemini_api_key)
        return self._client

    def model_for_stage(self, stage: str) -> str:
        """Resolve the configured Gemini model name for a logical pipeline stage."""
        attr = STAGE_MODEL_ATTR.get(stage.strip().lower(), "fast_model")
        return str(getattr(self.config, attr))

    def get_usage_records(self) -> list[UsageRecord]:
        with self._usage_lock:
            return list(self._usage_records)

    def reset_usage(self) -> None:
        with self._usage_lock:
            self._usage_records.clear()

    def _record_usage(self, record: UsageRecord) -> None:
        with self._usage_lock:
            self._usage_records.append(record)
        if self._usage_callback is not None:
            self._usage_callback(record)

    def _build_config(
        self,
        *,
        system_instruction: str | None = None,
        tools: list[Any] | None = None,
        response_mime_type: str | None = None,
        response_schema: Any | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        automatic_function_calling: bool = False,
    ) -> types.GenerateContentConfig:
        kwargs: dict[str, Any] = {
            "temperature": self.config.temperature if temperature is None else temperature,
        }
        if system_instruction is not None:
            kwargs["system_instruction"] = system_instruction
        if tools is not None:
            kwargs["tools"] = tools
            if not automatic_function_calling:
                kwargs["automatic_function_calling"] = types.AutomaticFunctionCallingConfig(
                    disable=True
                )
        if response_mime_type is not None:
            kwargs["response_mime_type"] = response_mime_type
        if response_schema is not None:
            kwargs["response_schema"] = response_schema
        if max_output_tokens is not None:
            kwargs["max_output_tokens"] = max_output_tokens
        return types.GenerateContentConfig(**kwargs)

    def generate(
        self,
        contents: Any,
        *,
        stage: str = "fast",
        model: str | None = None,
        system_instruction: str | None = None,
        tools: list[Any] | None = None,
        response_mime_type: str | None = None,
        response_schema: Any | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        automatic_function_calling: bool = False,
        case_id: str | None = None,
        asset_id: str | None = None,
    ) -> LLMResponse:
        """Execute a single Gemini generate_content call with throttling, retries, and usage logging."""
        sdk_client = self._get_sdk_client()
        resolved_model = model or self.model_for_stage(stage)
        is_gemma = resolved_model.lower().startswith("gemma")
        gen_config = self._build_config(
            system_instruction=system_instruction,
            tools=tools,
            response_mime_type=None if is_gemma else response_mime_type,
            response_schema=None if is_gemma else response_schema,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            automatic_function_calling=automatic_function_calling,
        )

        max_retries = max(0, int(self.config.max_api_retries))
        last_error: BaseException | None = None
        response: Any = None
        t0 = self._time_fn()

        for attempt in range(max_retries + 1):
            self._rate_limiter.acquire()
            try:
                response = sdk_client.models.generate_content(
                    model=resolved_model,
                    contents=contents,
                    config=gen_config,
                )
                break
            except BaseException as exc:
                last_error = exc
                if attempt >= max_retries or not _is_retryable_error(exc):
                    raise
                retry_after = _extract_retry_after(exc)
                if retry_after is not None:
                    delay = min(self._max_backoff, retry_after)
                else:
                    exp_delay = self._base_backoff * (2 ** attempt)
                    jitter = random.uniform(0.0, 0.25 * exp_delay)
                    delay = min(self._max_backoff, exp_delay + jitter)
                logger.warning(
                    "Gemini API retryable error on attempt %d/%d (model=%s, stage=%s): %s. Sleeping %.2fs",
                    attempt + 1,
                    max_retries + 1,
                    resolved_model,
                    stage,
                    exc,
                    delay,
                )
                self._sleep_fn(delay)
        else:  # pragma: no cover - defensive
            if last_error is not None:
                raise last_error

        latency_ms = max(0, int(round((self._time_fn() - t0) * 1000.0)))
        in_tok, out_tok, tot_tok = _extract_usage_tokens(response)
        usage = UsageRecord(
            case_id=case_id,
            asset_id=asset_id,
            provider="google-ai-studio",
            model=resolved_model,
            stage=stage,
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=tot_tok,
            estimated_cost_usd=estimate_cost_usd(resolved_model, in_tok, out_tok),
            latency_ms=latency_ms,
        )
        self._record_usage(usage)

        return LLMResponse(
            text=_safe_extract_text(response),
            raw_response=response,
            usage=usage,
            model=resolved_model,
            function_calls=_extract_function_calls(response),
        )

    def generate_with_tools(
        self,
        contents: Any,
        *,
        tool_handlers: dict[str, Callable[..., Any]],
        tools: list[Any],
        stage: str = "fast",
        model: str | None = None,
        system_instruction: str | None = None,
        response_mime_type: str | None = None,
        response_schema: Any | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        max_tool_rounds: int = 8,
        case_id: str | None = None,
        asset_id: str | None = None,
    ) -> tuple[LLMResponse, list[dict[str, Any]], list[UsageRecord]]:
        """Run a manual multi-turn tool-calling loop, recording every tool call and UsageRecord."""
        if isinstance(contents, str):
            conversation: list[Any] = [
                types.Content(role="user", parts=[types.Part.from_text(text=contents)])
            ]
        elif isinstance(contents, list):
            conversation = list(contents)
        else:
            conversation = [contents]

        tool_calls_log: list[dict[str, Any]] = []
        usage_records: list[UsageRecord] = []
        last_resp: LLMResponse | None = None

        for _ in range(max_tool_rounds + 1):
            resp = self.generate(
                conversation,
                stage=stage,
                model=model,
                system_instruction=system_instruction,
                tools=tools,
                response_mime_type=response_mime_type,
                response_schema=response_schema,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                automatic_function_calling=False,
                case_id=case_id,
                asset_id=asset_id,
            )
            last_resp = resp
            usage_records.append(resp.usage)

            if not resp.function_calls:
                return resp, tool_calls_log, usage_records

            # Append model turn content if available from raw_response
            candidates = getattr(resp.raw_response, "candidates", None) or []
            if candidates and getattr(candidates[0], "content", None) is not None:
                conversation.append(candidates[0].content)

            fn_response_parts: list[Any] = []
            for call in resp.function_calls:
                fn_name = call["name"]
                fn_args = call["args"]
                handler = tool_handlers.get(fn_name)
                if handler is None:
                    result_payload: dict[str, Any] = {"error": f"Unknown tool: {fn_name}"}
                else:
                    try:
                        raw_res = handler(**fn_args)
                        result_payload = (
                            raw_res if isinstance(raw_res, dict) else {"result": raw_res}
                        )
                    except Exception as exc:
                        result_payload = {"error": f"{type(exc).__name__}: {exc}"}

                tool_calls_log.append(
                    {
                        "name": fn_name,
                        "args": fn_args,
                        "result": result_payload,
                    }
                )
                fn_response_parts.append(
                    types.Part.from_function_response(
                        name=fn_name,
                        response=result_payload,
                    )
                )

            conversation.append(types.Content(role="user", parts=fn_response_parts))

        assert last_resp is not None
        return last_resp, tool_calls_log, usage_records
