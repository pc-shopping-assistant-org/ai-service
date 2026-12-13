"""Pure-observer LLM token, context window, and run performance telemetry.

Architectural invariants:
- Strictly observational: never influences Agent routing, retries, or decisions.
- Fail-safe: any telemetry error is swallowed so business execution is unaffected.
- Zero PII / low-cardinality metrics: never uses run_id, conversation_id, prompts,
  user messages, or tool payloads as metric labels or span attributes.
- Missing provider usage is recorded as MISSING/PARTIAL, never coerced to zero.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any

from opentelemetry.metrics import Counter, Histogram, Meter
from opentelemetry.trace import Span

from ai_service.config.qwen import QWEN_MAX_CONTEXT
from ai_service.infrastructure.token_breakdown import TokenBreakdown

logger = logging.getLogger(__name__)

# Known reference context windows used only when a provider does not expose an
# explicit configured ``context_window``. Unknown models stay ``None`` so
# utilization is never computed from a fabricated denominator.
_KNOWN_CONTEXT_WINDOWS: tuple[tuple[str, int], ...] = (
    ("gemini-3.5", 1_048_576),
    ("gemini-3.1", 1_048_576),
    ("gemini-2.5", 1_048_576),
    ("gemini-2.0", 1_048_576),
    ("gpt-4o", 128_000),
    ("gpt-4.1", 1_048_576),
    ("o3", 200_000),
    ("o4", 200_000),
    ("qwen3", QWEN_MAX_CONTEXT),
    ("qwen2.5", QWEN_MAX_CONTEXT),
)

_CONTEXT_OVERFLOW_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"REACT_MODEL_INPUT_TOO_LARGE", re.IGNORECASE),
    re.compile(r"context[_\s-]*length[_\s-]*exceeded", re.IGNORECASE),
    re.compile(r"maximum\s+context\s+length", re.IGNORECASE),
    re.compile(r"exceeds?\s+(?:the\s+)?(?:maximum|max)\s+(?:context|number\s+of\s+tokens|token\s+limit)", re.IGNORECASE),
    re.compile(r"(?:input|prompt)\s+(?:is\s+too\s+long|token\s+count\s+exceeds)", re.IGNORECASE),
    re.compile(r"too\s+many\s+tokens", re.IGNORECASE),
    re.compile(r"reduce\s+the\s+length\s+of\s+the\s+messages", re.IGNORECASE),
)


class UsageStatus(StrEnum):
    REPORTED = "REPORTED"
    PARTIAL = "PARTIAL"
    MISSING = "MISSING"


class LLMOperation(StrEnum):
    ACTION_ROUTE = "action_route"
    REACT_DECIDE = "react_decide"
    REACT_REPAIR = "react_repair"
    REQUIREMENT_EXTRACT = "requirement_extract"
    REQUIREMENT_AMEND = "requirement_amend"
    CLARIFICATION_UNIT = "clarification_unit"
    CLARIFICATION_CHOICE = "clarification_choice"
    TASK_EXTRACT = "task_extract"
    CLARIFICATION_TASK = "clarification_task"
    TASK_AMEND = "task_amend"
    ANSWER_GENERATE = "answer_generate"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """Normalized provider-reported token usage; None means unreported (not 0)."""

    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    reasoning_tokens: int | None = None
    cached_input_tokens: int | None = None

    @property
    def status(self) -> UsageStatus:
        if self.input_tokens is not None and self.output_tokens is not None:
            return UsageStatus.REPORTED
        if (
            self.input_tokens is not None
            or self.output_tokens is not None
            or self.total_tokens is not None
        ):
            return UsageStatus.PARTIAL
        return UsageStatus.MISSING

    @property
    def effective_total(self) -> int | None:
        if self.total_tokens is not None:
            return self.total_tokens
        if self.input_tokens is not None and self.output_tokens is not None:
            return self.input_tokens + self.output_tokens
        return None


@dataclass(frozen=True, slots=True)
class LLMCallContext:
    """Low-cardinality metadata describing one model invocation."""

    provider: str = "unknown"
    model: str = "unknown"
    operation: str = LLMOperation.UNKNOWN.value
    is_repair: bool = False
    context_window: int | None = None
    breakdown: TokenBreakdown | None = None


def _non_neg_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def _parse_usage_mapping(mapping: Mapping[str, Any]) -> TokenUsage:
    input_tokens = _non_neg_int(
        mapping.get(
            "input_tokens",
            mapping.get("prompt_tokens", mapping.get("prompt_token_count")),
        )
    )
    output_tokens = _non_neg_int(
        mapping.get(
            "output_tokens",
            mapping.get("completion_tokens", mapping.get("candidates_token_count")),
        )
    )
    total_tokens = _non_neg_int(
        mapping.get("total_tokens", mapping.get("total_token_count"))
    )
    if total_tokens is None and input_tokens is not None and output_tokens is not None:
        total_tokens = input_tokens + output_tokens

    reasoning_tokens = _non_neg_int(mapping.get("thoughts_token_count"))
    output_details = mapping.get("output_token_details") or mapping.get(
        "completion_tokens_details"
    )
    if reasoning_tokens is None and isinstance(output_details, Mapping):
        reasoning_tokens = _non_neg_int(
            output_details.get("reasoning", output_details.get("reasoning_tokens"))
        )

    cached_input_tokens = _non_neg_int(mapping.get("cached_content_token_count"))
    input_details = mapping.get("input_token_details") or mapping.get(
        "prompt_tokens_details"
    )
    if cached_input_tokens is None and isinstance(input_details, Mapping):
        cached_input_tokens = _non_neg_int(
            input_details.get("cache_read", input_details.get("cached_tokens"))
        )

    return TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        reasoning_tokens=reasoning_tokens,
        cached_input_tokens=cached_input_tokens,
    )


def extract_token_usage(response: object) -> TokenUsage:
    """Extract normalized provider usage from LangChain or raw SDK responses.

    Supports AIMessage, include_raw=True dicts (``{"raw": AIMessage, "parsed": ...}``),
    and raw provider usage mappings. Missing fields remain ``None``.
    """
    if response is None:
        return TokenUsage()

    target: object = response
    if isinstance(response, Mapping):
        if "raw" in response and response["raw"] is not None:
            target = response["raw"]
        elif any(
            key in response
            for key in (
                "input_tokens",
                "output_tokens",
                "total_tokens",
                "prompt_tokens",
                "completion_tokens",
                "prompt_token_count",
            )
        ):
            return _parse_usage_mapping(response)
        elif isinstance(response.get("usage"), Mapping):
            return _parse_usage_mapping(response["usage"])

    usage_meta = getattr(target, "usage_metadata", None)
    if isinstance(usage_meta, Mapping):
        parsed = _parse_usage_mapping(usage_meta)
        if parsed.status != UsageStatus.MISSING:
            return parsed

    resp_meta = getattr(target, "response_metadata", None)
    if isinstance(resp_meta, Mapping):
        for key in ("token_usage", "usage_metadata", "usage"):
            nested = resp_meta.get(key)
            if isinstance(nested, Mapping):
                parsed = _parse_usage_mapping(nested)
                if parsed.status != UsageStatus.MISSING:
                    return parsed

    return TokenUsage()


def provider_model_metadata(
    provider: object,
    *,
    model_override: str | None = None,
) -> tuple[str, str, int | None]:
    """Read (provider_name, model_name, context_window) safely from any provider."""
    provider_name = str(getattr(provider, "name", "unknown") or "unknown")
    model_name = (
        model_override
        or getattr(provider, "model_name", None)
        or getattr(provider, "_model_name", None)
        or "unknown"
    )
    model_str = str(model_name)
    context_window = _non_neg_int(
        getattr(provider, "context_window", getattr(provider, "_context_window", None))
    )
    if context_window is None:
        context_window = resolve_known_context_window(model_str)
    return provider_name, model_str, context_window


def resolve_known_context_window(model_name: str | None) -> int | None:
    if not model_name:
        return None
    lowered = model_name.casefold()
    for prefix, limit in _KNOWN_CONTEXT_WINDOWS:
        if prefix in lowered:
            return limit
    return None


def is_context_overflow_error(error: BaseException, message: str | None = None) -> bool:
    """Return True if an exception indicates preflight or provider context overflow."""
    candidates: list[str] = []
    if message:
        candidates.append(message)
    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen and len(seen) < 8:
        seen.add(id(current))
        candidates.append(str(current))
        raw_msg = getattr(current, "message", None)
        if isinstance(raw_msg, str):
            candidates.append(raw_msg)
        resp = getattr(current, "response", None)
        if resp is not None:
            text = getattr(resp, "text", None)
            if isinstance(text, str):
                candidates.append(text[:500])
        current = current.__cause__ or current.__context__
    joined = " ".join(candidates)
    return any(pattern.search(joined) for pattern in _CONTEXT_OVERFLOW_PATTERNS)


DURATION_MS_BUCKETS: tuple[float, ...] = (
    100.0,
    250.0,
    500.0,
    1000.0,
    2000.0,
    5000.0,
    10000.0,
    20000.0,
    30000.0,
    60000.0,
    120000.0,
    180000.0,
)
TOKEN_COUNT_BUCKETS: tuple[float, ...] = (
    64.0,
    128.0,
    256.0,
    512.0,
    1024.0,
    2048.0,
    4096.0,
    8192.0,
    12288.0,
    16384.0,
    24576.0,
    32768.0,
    49152.0,
    65536.0,
    98304.0,
    131072.0,
    262144.0,
)
UTILIZATION_RATIO_BUCKETS: tuple[float, ...] = (
    0.05,
    0.1,
    0.2,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
    0.85,
    0.9,
    0.95,
    1.0,
    1.25,
)
MODEL_CALLS_BUCKETS: tuple[float, ...] = (
    1.0,
    2.0,
    3.0,
    4.0,
    5.0,
    6.0,
    8.0,
    10.0,
    12.0,
    16.0,
    20.0,
)


def extract_executed_model_name(response: object) -> str | None:
    """Return concrete executed model_name from provider response metadata if safe."""
    if response is None:
        return None
    target: object = (
        response["raw"]
        if isinstance(response, Mapping) and response.get("raw") is not None
        else response
    )
    resp_meta = getattr(target, "response_metadata", None)
    if not isinstance(resp_meta, Mapping):
        return None
    raw_name = resp_meta.get("model_name") or resp_meta.get("model")
    if not isinstance(raw_name, str):
        return None
    cleaned = raw_name.strip()
    if not cleaned or len(cleaned) > 120 or any(ch.isspace() for ch in cleaned):
        return None
    return cleaned


def with_executed_model(
    ctx: LLMCallContext, response: object
) -> LLMCallContext:
    """Prefer concrete executed model (e.g. Qwen base head vs adapter) when reported."""
    executed = extract_executed_model_name(response)
    if executed is None or executed == ctx.model:
        return ctx
    resolved_window = (
        ctx.context_window
        if ctx.context_window is not None
        else resolve_known_context_window(executed)
    )
    return replace(ctx, model=executed, context_window=resolved_window)


@dataclass(frozen=True, slots=True)
class LLMMetrics:
    """OTel instruments for LLM call-level and Agent run-level observability."""

    calls_total: Counter
    call_duration_ms: Histogram
    tokens_total: Counter
    tokens_per_call: Histogram
    repair_tokens_total: Counter
    context_utilization_ratio: Histogram
    context_overflow_total: Counter
    usage_missing_total: Counter
    estimated_input_tokens: Histogram
    run_tokens: Histogram
    run_peak_input_tokens: Histogram
    run_context_utilization_ratio: Histogram
    run_model_calls: Histogram
    run_repair_tokens: Histogram

    @classmethod
    def from_meter(cls, meter: Meter) -> LLMMetrics:
        return cls(
            calls_total=meter.create_counter(
                name="ai_llm_calls",
                description="Total LLM invocations by provider, model, operation, and outcome",
            ),
            call_duration_ms=meter.create_histogram(
                name="ai_llm_call_duration_ms",
                unit="ms",
                description="Latency of individual LLM invocations in milliseconds",
                explicit_bucket_boundaries_advisory=DURATION_MS_BUCKETS,
            ),
            tokens_total=meter.create_counter(
                name="ai_llm_tokens",
                description="Provider-reported LLM tokens by token_type (input, output, total, reasoning, cached_input)",
            ),
            tokens_per_call=meter.create_histogram(
                name="ai_llm_tokens_per_call",
                description="Distribution of provider-reported tokens per LLM call",
                explicit_bucket_boundaries_advisory=TOKEN_COUNT_BUCKETS,
            ),
            repair_tokens_total=meter.create_counter(
                name="ai_llm_repair_tokens",
                description="Provider-reported LLM tokens consumed inside the ReAct repair loop",
            ),
            context_utilization_ratio=meter.create_histogram(
                name="ai_llm_context_utilization_ratio",
                description="Ratio of reported input_tokens to model context_window per call",
                explicit_bucket_boundaries_advisory=UTILIZATION_RATIO_BUCKETS,
            ),
            context_overflow_total=meter.create_counter(
                name="ai_llm_context_overflow",
                description="Count of preflight or provider context window overflow events",
            ),
            usage_missing_total=meter.create_counter(
                name="ai_llm_usage_missing",
                description="Count of completed LLM calls where provider omitted or partially reported token usage",
            ),
            estimated_input_tokens=meter.create_histogram(
                name="ai_llm_estimated_input_tokens",
                description="Tokenizer-estimated input tokens per logical prompt section (separate from provider usage)",
                explicit_bucket_boundaries_advisory=TOKEN_COUNT_BUCKETS,
            ),
            run_tokens=meter.create_histogram(
                name="ai_agent_run_tokens",
                description="Total provider-reported tokens per Agent execution run",
                explicit_bucket_boundaries_advisory=TOKEN_COUNT_BUCKETS,
            ),
            run_peak_input_tokens=meter.create_histogram(
                name="ai_agent_run_peak_input_tokens",
                description="Peak single-call input_tokens observed within an Agent run",
                explicit_bucket_boundaries_advisory=TOKEN_COUNT_BUCKETS,
            ),
            run_context_utilization_ratio=meter.create_histogram(
                name="ai_agent_run_context_utilization_ratio",
                description="Peak context window utilization ratio observed within an Agent run",
                explicit_bucket_boundaries_advisory=UTILIZATION_RATIO_BUCKETS,
            ),
            run_model_calls=meter.create_histogram(
                name="ai_agent_run_model_calls",
                description="Total LLM model calls executed within an Agent run",
                explicit_bucket_boundaries_advisory=MODEL_CALLS_BUCKETS,
            ),
            run_repair_tokens=meter.create_histogram(
                name="ai_agent_run_repair_tokens",
                description="Total provider-reported tokens consumed in repair calls within an Agent run",
                explicit_bucket_boundaries_advisory=TOKEN_COUNT_BUCKETS,
            ),
        )


_llm_metrics: ContextVar[LLMMetrics | None] = ContextVar("ai_llm_metrics", default=None)
_run_accumulator: ContextVar[RunTokenAccumulator | None] = ContextVar(
    "ai_run_token_accumulator", default=None
)


class RunTokenAccumulator:
    """In-memory per-execution aggregator; isolated per async run via ContextVar."""

    def __init__(self) -> None:
        self.model_calls: int = 0
        self.repair_calls: int = 0
        self.calls_with_usage: int = 0
        self.calls_missing_usage: int = 0
        self.input_tokens: int = 0
        self.output_tokens: int = 0
        self.total_tokens: int = 0
        self.has_input_usage: bool = False
        self.has_output_usage: bool = False
        self.has_total_usage: bool = False
        self.repair_input_tokens: int = 0
        self.repair_output_tokens: int = 0
        self.repair_total_tokens: int = 0
        self.has_repair_usage: bool = False
        self.peak_input_tokens: int | None = None
        self.peak_context_utilization: float | None = None
        self.context_overflows: int = 0
        self.primary_provider: str = "unknown"
        self.primary_model: str = "unknown"

    def record_call(
        self,
        ctx: LLMCallContext,
        usage: TokenUsage,
        utilization: float | None,
    ) -> None:
        self.model_calls += 1
        if ctx.provider != "unknown":
            self.primary_provider = ctx.provider
        if ctx.model != "unknown":
            self.primary_model = ctx.model
        if ctx.is_repair:
            self.repair_calls += 1

        if usage.status == UsageStatus.MISSING:
            self.calls_missing_usage += 1
            return

        self.calls_with_usage += 1
        if usage.input_tokens is not None:
            self.has_input_usage = True
            self.input_tokens += usage.input_tokens
            if (
                self.peak_input_tokens is None
                or usage.input_tokens > self.peak_input_tokens
            ):
                self.peak_input_tokens = usage.input_tokens
            if ctx.is_repair:
                self.has_repair_usage = True
                self.repair_input_tokens += usage.input_tokens
        if usage.output_tokens is not None:
            self.has_output_usage = True
            self.output_tokens += usage.output_tokens
            if ctx.is_repair:
                self.has_repair_usage = True
                self.repair_output_tokens += usage.output_tokens
        eff_total = usage.effective_total
        if eff_total is not None:
            self.has_total_usage = True
            self.total_tokens += eff_total
            if ctx.is_repair:
                self.has_repair_usage = True
                self.repair_total_tokens += eff_total
        if utilization is not None and (
            self.peak_context_utilization is None
            or utilization > self.peak_context_utilization
        ):
            self.peak_context_utilization = utilization

    def record_overflow(self, ctx: LLMCallContext) -> None:
        self.context_overflows += 1
        if ctx.provider != "unknown":
            self.primary_provider = ctx.provider
        if ctx.model != "unknown":
            self.primary_model = ctx.model

    def finalize(self, root_span: Span | None) -> None:
        """Attach run-level attributes to the root span and emit run histograms."""
        if self.model_calls == 0 and self.context_overflows == 0:
            return
        try:
            if root_span is not None:
                root_span.set_attribute("gen_ai.system", self.primary_provider)
                root_span.set_attribute("gen_ai.request.model", self.primary_model)
                root_span.set_attribute("ai.run.model_calls", self.model_calls)
                root_span.set_attribute("ai.run.repair_calls", self.repair_calls)
                root_span.set_attribute(
                    "ai.run.calls_missing_usage", self.calls_missing_usage
                )
                root_span.set_attribute(
                    "ai.run.context_overflows", self.context_overflows
                )
                if self.has_input_usage:
                    root_span.set_attribute(
                        "gen_ai.usage.input_tokens", self.input_tokens
                    )
                if self.has_output_usage:
                    root_span.set_attribute(
                        "gen_ai.usage.output_tokens", self.output_tokens
                    )
                if self.has_total_usage:
                    root_span.set_attribute("ai.run.total_tokens", self.total_tokens)
                if self.peak_input_tokens is not None:
                    root_span.set_attribute(
                        "ai.run.peak_input_tokens", self.peak_input_tokens
                    )
                if self.peak_context_utilization is not None:
                    root_span.set_attribute(
                        "ai.run.peak_context_utilization",
                        round(self.peak_context_utilization, 6),
                    )
                if self.has_repair_usage:
                    root_span.set_attribute(
                        "ai.run.repair_tokens", self.repair_total_tokens
                    )

            metrics = _llm_metrics.get()
            if metrics is not None:
                base_attrs = {
                    "provider": self.primary_provider,
                    "model": self.primary_model,
                }
                metrics.run_model_calls.record(self.model_calls, base_attrs)
                if self.has_input_usage:
                    metrics.run_tokens.record(
                        self.input_tokens, {**base_attrs, "token_type": "input"}
                    )
                if self.has_output_usage:
                    metrics.run_tokens.record(
                        self.output_tokens, {**base_attrs, "token_type": "output"}
                    )
                if self.has_total_usage:
                    metrics.run_tokens.record(
                        self.total_tokens, {**base_attrs, "token_type": "total"}
                    )
                if self.peak_input_tokens is not None:
                    metrics.run_peak_input_tokens.record(
                        self.peak_input_tokens, base_attrs
                    )
                if self.peak_context_utilization is not None:
                    metrics.run_context_utilization_ratio.record(
                        self.peak_context_utilization, base_attrs
                    )
                if self.has_repair_usage:
                    metrics.run_repair_tokens.record(
                        self.repair_total_tokens, base_attrs
                    )

            extra: dict[str, Any] = {
                "event": "run.usage_summary",
                "provider": self.primary_provider,
                "model": self.primary_model,
                "model_calls": self.model_calls,
                "repair_calls": self.repair_calls,
                "calls_missing_usage": self.calls_missing_usage,
                "context_overflow": self.context_overflows,
            }
            if self.has_input_usage:
                extra["input_tokens"] = self.input_tokens
            if self.has_output_usage:
                extra["output_tokens"] = self.output_tokens
            if self.has_total_usage:
                extra["total_tokens"] = self.total_tokens
            if self.peak_input_tokens is not None:
                extra["peak_input_tokens"] = self.peak_input_tokens
            if self.peak_context_utilization is not None:
                extra["context_utilization"] = round(self.peak_context_utilization, 4)
            if self.has_repair_usage:
                extra["repair_tokens"] = self.repair_total_tokens
            logger.info(
                "run.usage_summary provider=%s model=%s calls=%s repair_calls=%s "
                "total_tokens=%s peak_input=%s missing_usage=%s overflows=%s",
                self.primary_provider,
                self.primary_model,
                self.model_calls,
                self.repair_calls,
                self.total_tokens if self.has_total_usage else "MISSING",
                self.peak_input_tokens if self.peak_input_tokens is not None else "MISSING",
                self.calls_missing_usage,
                self.context_overflows,
                extra=extra,
            )
        except Exception:  # noqa: BLE001 -- telemetry never disrupts execution
            return


@contextmanager
def llm_metrics_scope(metrics: LLMMetrics) -> Iterator[None]:
    token = _llm_metrics.set(metrics)
    try:
        yield
    finally:
        _llm_metrics.reset(token)


@contextmanager
def run_token_scope() -> Iterator[RunTokenAccumulator]:
    accumulator = RunTokenAccumulator()
    token = _run_accumulator.set(accumulator)
    try:
        yield accumulator
    finally:
        _run_accumulator.reset(token)


def record_context_overflow(
    ctx: LLMCallContext,
    *,
    stage: str,
    span: Span | None = None,
) -> None:
    """Record a preflight or upstream provider context overflow event (fail-safe)."""
    try:
        if span is not None:
            span.set_attribute("gen_ai.system", ctx.provider)
            span.set_attribute("gen_ai.request.model", ctx.model)
            span.set_attribute("ai.operation", ctx.operation)
            span.set_attribute("ai.context.overflow", True)
            span.set_attribute("ai.context.overflow_stage", stage)
            if ctx.context_window is not None:
                span.set_attribute("ai.context.window", ctx.context_window)

        metrics = _llm_metrics.get()
        if metrics is not None:
            metrics.context_overflow_total.add(
                1,
                {
                    "provider": ctx.provider,
                    "model": ctx.model,
                    "operation": ctx.operation,
                    "stage": stage,
                },
            )
        accumulator = _run_accumulator.get()
        if accumulator is not None:
            accumulator.record_overflow(ctx)

        logger.warning(
            "llm.context_overflow provider=%s model=%s operation=%s stage=%s context_window=%s",
            ctx.provider,
            ctx.model,
            ctx.operation,
            stage,
            ctx.context_window,
            extra={
                "event": "llm.context_overflow",
                "provider": ctx.provider,
                "model": ctx.model,
                "operation": ctx.operation,
                "context_overflow": True,
                "context_window": ctx.context_window,
            },
        )
    except Exception:  # noqa: BLE001 -- fail-safe telemetry
        return


def record_llm_call(
    ctx: LLMCallContext,
    *,
    outcome: str,
    duration_ms: float,
    usage: TokenUsage | None = None,
    span: Span | None = None,
    context_overflow: bool = False,
) -> None:
    """Record per-call LLM telemetry (metrics, span attributes, run accumulator).

    Fail-safe: telemetry exceptions never propagate to callers.
    """
    try:
        resolved_usage = usage if usage is not None else TokenUsage()
        utilization: float | None = None
        if (
            resolved_usage.input_tokens is not None
            and ctx.context_window is not None
            and ctx.context_window > 0
        ):
            utilization = resolved_usage.input_tokens / ctx.context_window

        if span is not None:
            span.set_attribute("gen_ai.system", ctx.provider)
            span.set_attribute("gen_ai.request.model", ctx.model)
            span.set_attribute("gen_ai.operation.name", ctx.operation)
            span.set_attribute("ai.operation", ctx.operation)
            span.set_attribute("ai.is_repair", ctx.is_repair)
            span.set_attribute("ai.context.overflow", context_overflow)
            if ctx.context_window is not None:
                span.set_attribute("ai.context.window", ctx.context_window)
            if outcome == "SUCCEEDED":
                span.set_attribute("ai.usage.status", resolved_usage.status.value)
                if resolved_usage.input_tokens is not None:
                    span.set_attribute(
                        "gen_ai.usage.input_tokens", resolved_usage.input_tokens
                    )
                if resolved_usage.output_tokens is not None:
                    span.set_attribute(
                        "gen_ai.usage.output_tokens", resolved_usage.output_tokens
                    )
                if resolved_usage.effective_total is not None:
                    span.set_attribute(
                        "ai.usage.total_tokens", resolved_usage.effective_total
                    )
                if resolved_usage.reasoning_tokens is not None:
                    span.set_attribute(
                        "ai.usage.reasoning_tokens", resolved_usage.reasoning_tokens
                    )
                if resolved_usage.cached_input_tokens is not None:
                    span.set_attribute(
                        "ai.usage.cached_input_tokens",
                        resolved_usage.cached_input_tokens,
                    )
                if utilization is not None:
                    span.set_attribute(
                        "ai.context.utilization", round(utilization, 6)
                    )
            if ctx.breakdown is not None:
                span.set_attribute("ai.tokens.estimator", ctx.breakdown.estimator)
                span.set_attribute(
                    "ai.tokens.estimated.exact_template", ctx.breakdown.exact_template
                )
                span.set_attribute(
                    "ai.tokens.estimated.total_input",
                    ctx.breakdown.total_estimated_input,
                )
                for section, count in ctx.breakdown.as_section_dict().items():
                    span.set_attribute(f"ai.tokens.estimated.{section}", count)

        metrics = _llm_metrics.get()
        if metrics is not None:
            base_attrs = {
                "provider": ctx.provider,
                "model": ctx.model,
                "operation": ctx.operation,
            }
            metrics.calls_total.add(
                1,
                {
                    **base_attrs,
                    "outcome": outcome,
                    "is_repair": str(ctx.is_repair).lower(),
                },
            )
            metrics.call_duration_ms.record(
                duration_ms,
                {**base_attrs, "outcome": outcome},
            )
            if ctx.breakdown is not None:
                for section, count in ctx.breakdown.as_section_dict().items():
                    metrics.estimated_input_tokens.record(
                        count, {**base_attrs, "section": section}
                    )

            if outcome == "SUCCEEDED":
                if resolved_usage.status in {UsageStatus.MISSING, UsageStatus.PARTIAL}:
                    metrics.usage_missing_total.add(
                        1,
                        {
                            **base_attrs,
                            "reason": resolved_usage.status.value.lower(),
                        },
                    )
                token_pairs: list[tuple[str, int | None]] = [
                    ("input", resolved_usage.input_tokens),
                    ("output", resolved_usage.output_tokens),
                    ("total", resolved_usage.effective_total),
                    ("reasoning", resolved_usage.reasoning_tokens),
                    ("cached_input", resolved_usage.cached_input_tokens),
                ]
                for token_type, value in token_pairs:
                    if value is None:
                        continue
                    metrics.tokens_total.add(
                        value, {**base_attrs, "token_type": token_type}
                    )
                    if token_type in {"input", "output", "total"}:
                        metrics.tokens_per_call.record(
                            value, {**base_attrs, "token_type": token_type}
                        )
                        if ctx.is_repair:
                            metrics.repair_tokens_total.add(
                                value,
                                {
                                    "provider": ctx.provider,
                                    "model": ctx.model,
                                    "token_type": token_type,
                                },
                            )
                if utilization is not None:
                    metrics.context_utilization_ratio.record(utilization, base_attrs)

        accumulator = _run_accumulator.get()
        if accumulator is not None and outcome == "SUCCEEDED":
            accumulator.record_call(ctx, resolved_usage, utilization)

        if outcome == "SUCCEEDED":
            extra: dict[str, Any] = {
                "event": "llm.call_observed",
                "provider": ctx.provider,
                "model": ctx.model,
                "operation": ctx.operation,
                "is_repair": ctx.is_repair,
                "outcome": outcome,
                "duration_ms": duration_ms,
                "usage_status": resolved_usage.status.value,
                "context_overflow": context_overflow,
            }
            if resolved_usage.input_tokens is not None:
                extra["input_tokens"] = resolved_usage.input_tokens
            if resolved_usage.output_tokens is not None:
                extra["output_tokens"] = resolved_usage.output_tokens
            if resolved_usage.effective_total is not None:
                extra["total_tokens"] = resolved_usage.effective_total
            if ctx.context_window is not None:
                extra["context_window"] = ctx.context_window
            if utilization is not None:
                extra["context_utilization"] = round(utilization, 4)
            if ctx.breakdown is not None:
                extra["estimated_input_tokens"] = ctx.breakdown.total_estimated_input
                extra["token_estimator"] = ctx.breakdown.estimator
            logger.info(
                "llm.call_observed provider=%s model=%s op=%s repair=%s "
                "usage=%s in=%s out=%s total=%s util=%s duration_ms=%.1f",
                ctx.provider,
                ctx.model,
                ctx.operation,
                ctx.is_repair,
                resolved_usage.status.value,
                resolved_usage.input_tokens,
                resolved_usage.output_tokens,
                resolved_usage.effective_total,
                f"{utilization:.3f}" if utilization is not None else "N/A",
                duration_ms,
                extra=extra,
            )
    except Exception:  # noqa: BLE001 -- telemetry never interrupts business logic
        return
