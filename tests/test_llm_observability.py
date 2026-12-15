"""Comprehensive tests for Agent LLM Observability, Token Breakdown, and OTel invariants."""

from __future__ import annotations

import io
import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from uuid import uuid4

import httpx
import pytest
from langchain_core.messages import AIMessage, AIMessageChunk
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import BaseModel
from test_call_attempts import claim

from ai_service.application.call_attempts import (
    AttemptBoundary,
    AttemptKind,
    AttemptReservation,
    AttemptStatus,
    ExecutionClaim,
)
from ai_service.capabilities.assistant.public_contracts import (
    ClarificationItemV1,
    PublicClarificationV1,
)
from ai_service.capabilities.assistant.react.action_policy import (
    RequestIntent,
    TurnRoute,
)
from ai_service.capabilities.assistant.react.actions import (
    ActionKind,
    RepairFeedback,
)
from ai_service.capabilities.assistant.react.contracts import (
    DialogueTurn,
    ReactLimits,
    ToolContext,
    ToolName,
)
from ai_service.capabilities.assistant.requirements.contracts import (
    CanonicalRequirementState,
)
from ai_service.capabilities.assistant.source_quotes import (
    QuotedUnitChoice,
    QuotedUnitSelection,
)
from ai_service.config.models import ModelDefinition, ResolvedModelEntry
from ai_service.config.settings import Settings
from ai_service.infrastructure.llm_observability import (
    DURATION_MS_BUCKETS,
    MODEL_CALLS_BUCKETS,
    TOKEN_COUNT_BUCKETS,
    UTILIZATION_RATIO_BUCKETS,
    LLMCallContext,
    LLMOperation,
    TokenUsage,
    UsageStatus,
    extract_token_usage,
    is_context_overflow_error,
    record_llm_call,
    with_executed_model,
)
from ai_service.infrastructure.observability import (
    JsonLogFormatter,
    RunIdGenerator,
    execution_trace,
    metrics_scope,
    open_telemetry,
    telemetry_scope,
)
from ai_service.infrastructure.providers.failures import (
    invoke_provider,
    invoke_structured_output,
)
from ai_service.infrastructure.providers.model_answer_generator import (
    ModelAnswerGenerator,
)
from ai_service.infrastructure.providers.model_stream import stream_public_text
from ai_service.infrastructure.providers.openai import OpenAIModelProvider
from ai_service.infrastructure.providers.qwen import (
    QwenChatClient,
    QwenChatModel,
    QwenModelProvider,
)
from ai_service.infrastructure.providers.react_model import NativeFlexibleModel
from ai_service.infrastructure.providers.requirement_extractor import (
    NativeRequirementExtractor,
)
from ai_service.infrastructure.providers.task_extractor import NativeTaskExtractor
from ai_service.infrastructure.token_breakdown import estimate_react_breakdown

FORBIDDEN_METRIC_LABELS = frozenset(
    {"run_id", "conversation_id", "execution_id", "trace_id", "user_message", "prompt"}
)


class _InMemoryLedger:
    def __init__(self) -> None:
        self.count = 0

    async def reserve(
        self,
        claim_obj: ExecutionClaim,
        kind: AttemptKind,
        operation_key: str,
        request_hash: str,
    ) -> AttemptReservation:
        self.count += 1
        return AttemptReservation(
            id=uuid4(),
            claim=claim_obj,
            kind=kind,
            operation_key=operation_key,
            request_hash=request_hash,
            attempt_number=self.count,
        )

    async def finish(
        self, reservation: AttemptReservation, status: AttemptStatus
    ) -> None:
        return None


@pytest.fixture
def otel_harness():
    span_exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider(id_generator=RunIdGenerator())
    tracer_provider.add_span_processor(SimpleSpanProcessor(span_exporter))

    metric_reader = InMemoryMetricReader()
    meter_provider = MeterProvider(metric_readers=[metric_reader])

    log_buf = io.StringIO()
    handler = logging.StreamHandler(log_buf)
    handler.setFormatter(JsonLogFormatter())
    app_logger = logging.getLogger("ai_service")
    prev_level = app_logger.level
    app_logger.setLevel(logging.INFO)
    app_logger.addHandler(handler)
    try:
        with (
            telemetry_scope(tracer_provider.get_tracer("test-llm-obs")),
            metrics_scope(meter_provider.get_meter("test-llm-obs")),
        ):
            yield span_exporter, metric_reader, log_buf
    finally:
        app_logger.removeHandler(handler)
        app_logger.setLevel(prev_level)
        meter_provider.shutdown()
        tracer_provider.shutdown()


def _collect_metrics(reader: InMemoryMetricReader) -> dict[str, list[dict[str, Any]]]:
    data = reader.get_metrics_data()
    out: dict[str, list[dict[str, Any]]] = {}
    if data is None:
        return out
    for rm in data.resource_metrics:
        for sm in rm.scope_metrics:
            for metric in sm.metrics:
                points = out.setdefault(metric.name, [])
                for dp in metric.data.data_points:
                    attrs = dict(dp.attributes or {})
                    # Enforce low-cardinality label invariant on every emitted metric.
                    assert not (FORBIDDEN_METRIC_LABELS & set(attrs)), (
                        f"Forbidden high-cardinality label in {metric.name}: {attrs}"
                    )
                    entry: dict[str, Any] = {"attributes": attrs}
                    if hasattr(dp, "value"):
                        entry["value"] = dp.value
                    else:
                        entry["count"] = dp.count
                        entry["sum"] = dp.sum
                        entry["min"] = dp.min
                        entry["max"] = dp.max
                        if hasattr(dp, "explicit_bounds"):
                            entry["explicit_bounds"] = tuple(dp.explicit_bounds)
                    points.append(entry)
    return out


def test_extract_token_usage_handles_all_formats_and_never_fabricates_zero():
    # Standard LangChain usage_metadata with details
    ai_msg = AIMessage(
        content="ok",
        usage_metadata={
            "input_tokens": 1200,
            "output_tokens": 150,
            "total_tokens": 1350,
            "input_token_details": {"cache_read": 400},
            "output_token_details": {"reasoning": 30},
        },
    )
    usage = extract_token_usage(ai_msg)
    assert usage.status == UsageStatus.REPORTED
    assert usage.input_tokens == 1200
    assert usage.output_tokens == 150
    assert usage.effective_total == 1350
    assert usage.cached_input_tokens == 400
    assert usage.reasoning_tokens == 30

    # Gemini response_metadata style
    gemini_msg = AIMessage(
        content="ok",
        response_metadata={
            "usage_metadata": {
                "prompt_token_count": 500,
                "candidates_token_count": 80,
                "total_token_count": 580,
                "thoughts_token_count": 20,
            }
        },
    )
    g_usage = extract_token_usage(gemini_msg)
    assert g_usage.status == UsageStatus.REPORTED
    assert g_usage.input_tokens == 500
    assert g_usage.output_tokens == 80
    assert g_usage.reasoning_tokens == 20

    # include_raw=True structured output dict
    structured_usage = extract_token_usage({"raw": ai_msg, "parsed": object()})
    assert structured_usage.effective_total == 1350

    # Partial usage (only prompt_tokens reported)
    partial = extract_token_usage({"prompt_tokens": 300})
    assert partial.status == UsageStatus.PARTIAL
    assert partial.input_tokens == 300
    assert partial.output_tokens is None
    assert partial.effective_total is None

    # Missing usage stays None / MISSING, never 0
    missing = extract_token_usage(AIMessage(content="no usage"))
    assert missing.status == UsageStatus.MISSING
    assert missing.input_tokens is None
    assert missing.output_tokens is None
    assert missing.effective_total is None


@pytest.mark.asyncio
async def test_qwen_chat_model_preserves_usage_for_tool_and_structured_calls():
    class _StubSchema(BaseModel):
        answer: str

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        if "Return only a JSON object" in body["messages"][0]["content"]:
            content = json.dumps({"answer": "ok"})
            usage = {"prompt_tokens": 210, "completion_tokens": 15, "total_tokens": 225}
        else:
            content = "Xin chào"
            usage = {"prompt_tokens": 420, "completion_tokens": 35, "total_tokens": 455}
        return httpx.Response(
            200,
            json={
                "model": "Qwen/Qwen3-8B",
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
                "usage": usage,
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http_client:
        client = QwenChatClient("http://qwen.local/v1", client=http_client)
        model = QwenChatModel(client, "Qwen/Qwen3-8B", 512)

        ai = await model.ainvoke([("human", "hi")])
        assert isinstance(ai, AIMessage)
        assert ai.usage_metadata == {
            "input_tokens": 420,
            "output_tokens": 35,
            "total_tokens": 455,
        }

        structured_raw = await model.with_structured_output(
            _StubSchema, include_raw=True
        ).ainvoke([("human", "hi")])
        assert isinstance(structured_raw["parsed"], _StubSchema)
        assert structured_raw["parsed"].answer == "ok"
        assert extract_token_usage(structured_raw).effective_total == 225

        # Plain include_raw=False preserves existing BaseModel return contract
        structured_plain = await model.with_structured_output(_StubSchema).ainvoke(
            [("human", "hi")]
        )
        assert isinstance(structured_plain, _StubSchema)


@pytest.mark.asyncio
async def test_qwen_missing_usage_is_not_coerced_to_zero():
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "Qwen/Qwen3-8B",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "ok"},
                    }
                ],
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = QwenChatClient("http://qwen.local/v1", client=http_client)
        model = QwenChatModel(client, "Qwen/Qwen3-8B", 512)
        ai = await model.ainvoke([("human", "hi")])
        assert ai.usage_metadata is None
        assert extract_token_usage(ai).status == UsageStatus.MISSING


@pytest.mark.asyncio
async def test_stream_public_text_deduplicates_cumulative_usage_chunks():
    class _CumulativeStreamModel:
        async def astream(self, _messages):
            # Simulates providers (e.g. Gemini) repeating cumulative input/output tokens.
            yield AIMessageChunk(
                content="Chào ",
                usage_metadata={
                    "input_tokens": 1000,
                    "output_tokens": 10,
                    "total_tokens": 1010,
                },
            )
            yield AIMessageChunk(
                content="bạn ",
                usage_metadata={
                    "input_tokens": 1000,
                    "output_tokens": 25,
                    "total_tokens": 1025,
                },
            )
            yield AIMessageChunk(
                content="nhé!",
                usage_metadata={
                    "input_tokens": 1000,
                    "output_tokens": 40,
                    "total_tokens": 1040,
                },
            )

    emitted: list[str] = []

    async def sink(text: str, _replace: bool) -> None:
        emitted.append(text)

    response = await stream_public_text(_CumulativeStreamModel(), [], sink)
    usage = extract_token_usage(response)
    assert usage.input_tokens == 1000  # NOT 3000
    assert usage.output_tokens == 40  # NOT 75
    assert usage.effective_total == 1040


@pytest.mark.asyncio
async def test_retry_does_not_double_count_tokens(otel_harness):
    span_exporter, metric_reader, _ = otel_harness
    attempts = 0

    async def flaky_dispatch() -> AIMessage:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            req = httpx.Request("POST", "https://api.example/v1/chat/completions")
            raise httpx.HTTPStatusError(
                "503", request=req, response=httpx.Response(503, request=req)
            )
        return AIMessage(
            content="done",
            usage_metadata={"input_tokens": 600, "output_tokens": 100, "total_tokens": 700},
        )

    async def no_sleep(_: float) -> None:
        return None

    ctx = LLMCallContext(
        provider="gemini",
        model="gemini-2.5-flash",
        operation=LLMOperation.REACT_DECIDE.value,
        context_window=1_048_576,
    )
    with execution_trace(claim()):
        result = await invoke_provider(
            flaky_dispatch, sleep=no_sleep, call_context=ctx
        )
    assert result.content == "done"
    assert attempts == 2

    metrics = _collect_metrics(metric_reader)
    token_points = {
        p["attributes"]["token_type"]: p["value"] for p in metrics["ai_llm_tokens"]
    }
    assert token_points == {"input": 600, "output": 100, "total": 700}

    call_outcomes = {
        p["attributes"]["outcome"]: p["value"] for p in metrics["ai_llm_calls"]
    }
    assert call_outcomes == {"FAILED": 1, "SUCCEEDED": 1}

    root_span = next(s for s in span_exporter.get_finished_spans() if s.name == "run.execute")
    assert root_span.attributes["ai.run.model_calls"] == 1
    assert root_span.attributes["ai.run.total_tokens"] == 700


@pytest.mark.asyncio
async def test_react_normal_and_repair_calls_record_usage_utilization_and_breakdown(
    otel_harness,
):
    span_exporter, metric_reader, log_buf = otel_harness

    class _FakeBound:
        def __init__(self, responses: list[AIMessage]) -> None:
            self._responses = responses

        async def ainvoke(self, _messages):
            return self._responses.pop(0)

    class _FakeToolModel:
        def __init__(self, responses: list[AIMessage]) -> None:
            self._bound = _FakeBound(responses)

        def bind_tools(self, _tools, **_kwargs):
            return self._bound

    class _FakeProvider:
        name = "qwen"
        model_name = "Qwen/Qwen3-8B"
        context_window = 16_384

        def __init__(self, responses: list[AIMessage]) -> None:
            self._model = _FakeToolModel(responses)

        def create_model(self):
            return self._model

        async def aclose(self) -> None:
            return None

    responses = [
        AIMessage(
            content="Xin chào, mình có thể giúp gì cho bạn?",
            usage_metadata={
                "input_tokens": 2048,
                "output_tokens": 64,
                "total_tokens": 2112,
            },
        ),
        AIMessage(
            content="Xin chào, mình đã chỉnh lại câu trả lời.",
            usage_metadata={
                "input_tokens": 4096,
                "output_tokens": 96,
                "total_tokens": 4192,
            },
        ),
    ]
    provider = _FakeProvider(responses)
    model = NativeFlexibleModel(provider)
    ctx = ToolContext(
        account_id=uuid4(),
        conversation_id=uuid4(),
        run_id=uuid4(),
        requirements=CanonicalRequirementState(),
        read_catalog_allowed=True,
        execution_allowed=True,
        history=[DialogueTurn(user_text="SECRET_USER_PROMPT_XYZ", assistant_text="Hi")],
    )
    repair = RepairFeedback(
        code="INVALID_ACTION",
        missing_fields=["budget"],
        allowed_next_actions=[ActionKind.RESPOND],
    )

    with execution_trace(claim()):
        d1 = await model.decide(
            "PRIVATE_QUERY_999", [], (ToolName.SEARCH_CATALOG,), None, ctx
        )
        d2 = await model.decide(
            "PRIVATE_QUERY_999", [], (ToolName.SEARCH_CATALOG,), repair, ctx
        )
    assert d1 is not None and d2 is not None

    metrics = _collect_metrics(metric_reader)
    # Run-level peak input = 4096, peak utilization = 4096 / 16384 = 0.25
    assert metrics["ai_agent_run_peak_input_tokens"][0]["max"] == 4096
    assert metrics["ai_agent_run_context_utilization_ratio"][0]["max"] == pytest.approx(0.25)
    assert metrics["ai_agent_run_model_calls"][0]["sum"] == 2
    assert metrics["ai_agent_run_repair_tokens"][0]["sum"] == 4192

    # Repair tokens counter tracks only the repair call
    repair_by_type = {
        p["attributes"]["token_type"]: p["value"]
        for p in metrics["ai_llm_repair_tokens"]
    }
    assert repair_by_type == {"input": 4096, "output": 96, "total": 4192}

    # Estimated input token breakdown is separated into its own metric with section labels
    sections = {p["attributes"]["section"] for p in metrics["ai_llm_estimated_input_tokens"]}
    assert {
        "system_prompt",
        "tool_schema",
        "requirement_state",
        "conversation_history",
        "tool_observations",
        "repair_feedback",
    } <= sections

    # Zero PII leakage in spans or logs
    raw_logs = log_buf.getvalue()
    assert "SECRET_USER_PROMPT_XYZ" not in raw_logs
    assert "PRIVATE_QUERY_999" not in raw_logs
    for sp in span_exporter.get_finished_spans():
        assert "SECRET_USER_PROMPT_XYZ" not in str(sp.attributes)
        assert "PRIVATE_QUERY_999" not in str(sp.attributes)

    root = next(s for s in span_exporter.get_finished_spans() if s.name == "run.execute")
    assert root.attributes["ai.run.total_tokens"] == 2112 + 4192
    assert root.attributes["ai.run.peak_input_tokens"] == 4096
    assert root.attributes["ai.run.repair_tokens"] == 4192


@pytest.mark.asyncio
async def test_requirement_and_task_extractors_record_usage_via_include_raw(
    otel_harness,
):
    _spans, metric_reader, _ = otel_harness

    class _StructuredStub:
        def __init__(self, schema: type[BaseModel], include_raw: bool) -> None:
            self.schema = schema
            self.include_raw = include_raw

        async def ainvoke(self, _messages):
            parsed: Any
            if self.schema is QuotedUnitChoice:
                parsed = QuotedUnitChoice(
                    selections=[
                        QuotedUnitSelection(item_index=0, unit="GB", quote="GB")
                    ]
                )
            elif self.schema is TurnRoute:
                parsed = TurnRoute(
                    intents=[RequestIntent.BUILD],
                    slots=[],
                    sources=[],
                    mutation_intent=True,
                    requires_clarification=False,
                )
            else:
                raise AssertionError(f"Unexpected schema {self.schema}")
            raw = AIMessage(
                content="{}",
                usage_metadata={
                    "input_tokens": 300,
                    "output_tokens": 40,
                    "total_tokens": 340,
                },
            )
            return {"raw": raw, "parsed": parsed, "parsing_error": None} if self.include_raw else parsed

    class _StructuredModel:
        def with_structured_output(self, schema, *, method: str, include_raw: bool = False):
            assert method in {"json_schema", "function_calling"}
            return _StructuredStub(schema, include_raw)

    class _Provider:
        name = "gemini"
        model_name = "gemini-2.5-flash"
        context_window = 1_048_576

        def create_model(self):
            return _StructuredModel()

        async def aclose(self) -> None:
            return None

    execution = claim()
    attempts = AttemptBoundary(_InMemoryLedger(), execution)
    req_ext = NativeRequirementExtractor(_Provider(), attempts)
    task_ext = NativeTaskExtractor(_Provider(), attempts)

    unit_options = PublicClarificationV1(
        pending_message_id=uuid4(),
        constraints_revision=0,
        items=[
            ClarificationItemV1(
                item_index=0,
                reason="QUANTITY_UNIT_REQUIRED",
                quantity_amount=32,
                unit_options=["GB", "TB"],
            )
        ],
    )
    with execution_trace(execution):
        unit_choice = await req_ext.choose_unit("32 GB", unit_options)
        route = await task_ext.route({"user_message": "Build PC 25 triệu"})
    assert unit_choice.selections[0].unit == "GB"
    assert route.intents == [RequestIntent.BUILD]

    metrics = _collect_metrics(metric_reader)
    ops = {p["attributes"]["operation"] for p in metrics["ai_llm_calls"]}
    assert {
        LLMOperation.CLARIFICATION_UNIT.value,
        LLMOperation.ACTION_ROUTE.value,
    } <= ops
    assert metrics["ai_agent_run_model_calls"][0]["sum"] == 2
    total_run = next(
        p["sum"]
        for p in metrics["ai_agent_run_tokens"]
        if p["attributes"]["token_type"] == "total"
    )
    assert total_run == 680


@pytest.mark.asyncio
async def test_missing_usage_recorded_as_missing_not_zero(otel_harness):
    span_exporter, metric_reader, _ = otel_harness

    async def dispatch() -> AIMessage:
        return AIMessage(content="no usage reported")

    ctx = LLMCallContext(
        provider="openai",
        model="qwen3.5:9b",
        operation=LLMOperation.REACT_DECIDE.value,
        context_window=32_768,
    )
    with execution_trace(claim()):
        await invoke_provider(dispatch, call_context=ctx)

    metrics = _collect_metrics(metric_reader)
    assert "ai_llm_tokens" not in metrics
    assert metrics["ai_llm_usage_missing"][0]["value"] == 1
    assert metrics["ai_llm_usage_missing"][0]["attributes"]["reason"] == "missing"

    call_span = next(s for s in span_exporter.get_finished_spans() if s.name == "model.call")
    assert call_span.attributes["ai.usage.status"] == "MISSING"
    assert "gen_ai.usage.input_tokens" not in call_span.attributes


@pytest.mark.asyncio
async def test_context_overflow_preflight_and_provider_recorded(otel_harness):
    _spans, metric_reader, _ = otel_harness

    class _Provider:
        name = "qwen"
        model_name = "Qwen/Qwen3-8B"
        context_window = 16_384

        def create_model(self):
            raise AssertionError("Should fail preflight before calling model")

        async def aclose(self) -> None:
            return None

    # Preflight overflow via tiny max_model_input_bytes
    model = NativeFlexibleModel(
        _Provider(), limits=ReactLimits(max_model_input_bytes=1024)
    )
    with execution_trace(claim()), pytest.raises(ValueError, match="REACT_MODEL_INPUT_TOO_LARGE"):
        await model.decide("x" * 2000, [], (ToolName.SEARCH_CATALOG,), None, None)

    # Provider upstream HTTP 400 context overflow
    async def upstream_overflow() -> AIMessage:
        req = httpx.Request("POST", "https://api.example/v1/chat/completions")
        resp = httpx.Response(
            400,
            request=req,
            text='{"error":{"message":"This model\'s maximum context length is 32768 tokens."}}',
        )
        raise httpx.HTTPStatusError("400", request=req, response=resp)

    ctx = LLMCallContext(
        provider="qwen",
        model="Qwen/Qwen3-8B",
        operation=LLMOperation.REACT_DECIDE.value,
        context_window=32_768,
    )
    with execution_trace(claim()), pytest.raises(httpx.HTTPStatusError):
        await invoke_provider(upstream_overflow, call_context=ctx)

    metrics = _collect_metrics(metric_reader)
    stages = {
        p["attributes"]["stage"]: p["value"]
        for p in metrics["ai_llm_context_overflow"]
    }
    assert stages == {"preflight": 1, "provider": 1}
    assert is_context_overflow_error(ValueError("context_length_exceeded"))


@pytest.mark.asyncio
async def test_checkpoint_recovery_generations_do_not_double_count(otel_harness):
    _spans, metric_reader, _ = otel_harness
    gen1 = claim()
    gen2 = gen1.model_copy(update={"execution_id": uuid4(), "generation": 2})

    ctx = LLMCallContext(
        provider="gemini",
        model="gemini-2.5-flash",
        operation=LLMOperation.REACT_DECIDE.value,
        context_window=1_048_576,
    )

    async def call_with(inp: int, out: int) -> AIMessage:
        return AIMessage(
            content="ok",
            usage_metadata={"input_tokens": inp, "output_tokens": out, "total_tokens": inp + out},
        )

    # Generation 1 executes step 1 then crashes before step 2
    with execution_trace(gen1):
        await invoke_provider(lambda: call_with(500, 50), call_context=ctx)
    # Generation 2 resumes from checkpoint after step 1 and executes only step 2
    with execution_trace(gen2):
        await invoke_provider(lambda: call_with(700, 70), call_context=ctx)

    metrics = _collect_metrics(metric_reader)
    by_type = {
        p["attributes"]["token_type"]: p["value"] for p in metrics["ai_llm_tokens"]
    }
    # Exactly step1 + step2 (1200 in, 120 out, 1320 total) — zero replay double count
    assert by_type == {"input": 1200, "output": 120, "total": 1320}


@pytest.mark.asyncio
async def test_telemetry_failure_never_breaks_agent_call():
    class _BrokenSpan:
        def set_attribute(self, _k: str, _v: Any) -> None:
            raise RuntimeError("OTEL_SPAN_FAILURE")

    # Direct fail-safe check
    record_llm_call(
        LLMCallContext(provider="gemini", model="gemini-2.5-flash"),
        outcome="SUCCEEDED",
        duration_ms=10.0,
        usage=TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15),
        span=_BrokenSpan(),  # type: ignore[arg-type]
    )


def test_token_breakdown_separates_all_five_sections_and_openai_stream_usage_enabled():
    provider = OpenAIModelProvider(
        model_name="gpt-4o-mini",
        api_key="test-key",
        context_window=128_000,
    )
    model: Any = provider.create_model()
    assert model.stream_usage is True
    assert provider.context_window == 128_000
    assert provider.model_name == "gpt-4o-mini"

    entry = ModelDefinition(
        id="m1",
        label="Test",
        provider="qwen",
        model_name="Qwen/Qwen3-8B",
        base_url="http://localhost:8000/v1",
        context_window=16_384,
    )
    resolved = ResolvedModelEntry(
        id=entry.id,
        label=entry.label,
        provider=entry.provider,
        model_name=entry.model_name,
        base_url=entry.base_url,
        context_window=entry.context_window,
    )
    qwen_provider = QwenModelProvider.from_entry(resolved)
    assert qwen_provider.context_window == 16_384
    assert qwen_provider.model_name == "Qwen/Qwen3-8B"

    breakdown = estimate_react_breakdown(
        provider="gemini",
        model_name="gemini-2.5-flash",
        system_prompt_text="You are the gearPC assistant.",
        tool_schemas=[{"name": "search_catalog", "parameters": {"type": "object"}}],
        requirement_state_payload={"requirements": {"budget": 25_000_000}},
        conversation_history_payload={"history": [{"user": "hi", "assistant": "hello"}]},
        user_message="Build PC 25 triệu",
        observation_messages=[AIMessage(content="tool result observation")],
        repair_feedback_text="Application validation feedback: missing budget",
    )
    assert breakdown is not None
    assert breakdown.system_prompt > 0
    assert breakdown.tool_schema > 0
    assert breakdown.requirement_state > 0
    assert breakdown.conversation_history > 0
    assert breakdown.tool_observations > 0
    assert breakdown.repair_feedback > 0
    assert breakdown.total_estimated_input >= breakdown.sections_total


@pytest.mark.asyncio
async def test_otlp_http_exports_llm_metrics_and_span_attributes():
    from opentelemetry.proto.collector.metrics.v1.metrics_service_pb2 import (
        ExportMetricsServiceRequest,
    )
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
        ExportTraceServiceRequest,
    )

    requests: list[tuple[str, bytes]] = []

    class Receiver(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append(
                (self.path, self.rfile.read(int(self.headers["Content-Length"])))
            )
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Receiver)
    worker = threading.Thread(target=server.serve_forever)
    worker.start()
    try:
        settings = Settings(
            _env_file=None, otlp_endpoint=f"http://127.0.0.1:{server.server_port}"
        )
        ctx = LLMCallContext(
            provider="gemini",
            model="gemini-2.5-flash",
            operation=LLMOperation.REACT_DECIDE.value,
            context_window=1_048_576,
        )

        async def ok_call() -> AIMessage:
            return AIMessage(
                content="ok",
                usage_metadata={
                    "input_tokens": 1024,
                    "output_tokens": 128,
                    "total_tokens": 1152,
                },
            )

        with open_telemetry(settings), execution_trace(claim()):
            await invoke_provider(ok_call, call_context=ctx)
    finally:
        server.shutdown()
        worker.join()
        server.server_close()

    metric_names: set[str] = set()
    for path, body in requests:
        if path == "/v1/metrics":
            req = ExportMetricsServiceRequest.FromString(body)
            for rm in req.resource_metrics:
                for sm in rm.scope_metrics:
                    for m in sm.metrics:
                        metric_names.add(m.name)
    assert {
        "ai_llm_calls",
        "ai_llm_call_duration_ms",
        "ai_llm_tokens",
        "ai_llm_tokens_per_call",
        "ai_llm_context_utilization_ratio",
        "ai_agent_run_tokens",
        "ai_agent_run_peak_input_tokens",
        "ai_agent_run_model_calls",
    } <= metric_names

    span_names_and_attrs: dict[str, dict[str, Any]] = {}
    for path, body in requests:
        if path == "/v1/traces":
            req = ExportTraceServiceRequest.FromString(body)
            for rs in req.resource_spans:
                for ss in rs.scope_spans:
                    for sp in ss.spans:
                        span_names_and_attrs[sp.name] = {
                            a.key: (
                                a.value.string_value
                                or a.value.int_value
                                or a.value.double_value
                            )
                            for a in sp.attributes
                        }
    assert "model.call" in span_names_and_attrs
    assert span_names_and_attrs["model.call"]["gen_ai.usage.input_tokens"] == 1024
    assert span_names_and_attrs["run.execute"]["ai.run.total_tokens"] == 1152


@pytest.mark.asyncio
async def test_histogram_explicit_bucket_boundaries_cover_ratios_tokens_and_latency(
    otel_harness,
):
    _spans, metric_reader, _ = otel_harness

    async def ok_call() -> AIMessage:
        return AIMessage(
            content="ok",
            usage_metadata={
                "input_tokens": 4096,
                "output_tokens": 256,
                "total_tokens": 4352,
            },
        )

    ctx = LLMCallContext(
        provider="qwen",
        model="Qwen/Qwen3-8B",
        operation=LLMOperation.REACT_REPAIR.value,
        is_repair=True,
        context_window=16_384,
    )
    with execution_trace(claim()):
        await invoke_provider(ok_call, call_context=ctx)

    metrics = _collect_metrics(metric_reader)
    assert (
        metrics["ai_llm_context_utilization_ratio"][0]["explicit_bounds"]
        == UTILIZATION_RATIO_BUCKETS
    )
    assert (
        metrics["ai_agent_run_context_utilization_ratio"][0]["explicit_bounds"]
        == UTILIZATION_RATIO_BUCKETS
    )
    assert metrics["ai_llm_tokens_per_call"][0]["explicit_bounds"] == TOKEN_COUNT_BUCKETS
    assert metrics["ai_agent_run_tokens"][0]["explicit_bounds"] == TOKEN_COUNT_BUCKETS
    assert (
        metrics["ai_agent_run_peak_input_tokens"][0]["explicit_bounds"]
        == TOKEN_COUNT_BUCKETS
    )
    assert (
        metrics["ai_agent_run_repair_tokens"][0]["explicit_bounds"]
        == TOKEN_COUNT_BUCKETS
    )
    assert metrics["ai_llm_call_duration_ms"][0]["explicit_bounds"] == DURATION_MS_BUCKETS
    assert (
        metrics["ai_agent_run_model_calls"][0]["explicit_bounds"]
        == MODEL_CALLS_BUCKETS
    )


@pytest.mark.asyncio
async def test_failed_and_overflow_model_call_spans_carry_llm_attributes(otel_harness):
    span_exporter, _metric_reader, _ = otel_harness

    async def upstream_overflow() -> AIMessage:
        req = httpx.Request("POST", "https://api.example/v1/chat/completions")
        resp = httpx.Response(
            400,
            request=req,
            text='{"error":{"message":"This model\'s maximum context length is 32768 tokens."}}',
        )
        raise httpx.HTTPStatusError("400", request=req, response=resp)

    ctx = LLMCallContext(
        provider="qwen",
        model="Qwen/Qwen3-8B",
        operation=LLMOperation.REACT_DECIDE.value,
        context_window=32_768,
    )
    with execution_trace(claim()), pytest.raises(httpx.HTTPStatusError):
        await invoke_provider(upstream_overflow, call_context=ctx)

    call_span = next(
        s for s in span_exporter.get_finished_spans() if s.name == "model.call"
    )
    assert call_span.attributes["gen_ai.system"] == "qwen"
    assert call_span.attributes["gen_ai.request.model"] == "Qwen/Qwen3-8B"
    assert call_span.attributes["ai.operation"] == LLMOperation.REACT_DECIDE.value
    assert call_span.attributes["ai.outcome"] == "FAILED"
    assert call_span.attributes["ai.context.overflow"] is True
    assert call_span.attributes["ai.context.overflow_stage"] == "provider"


@pytest.mark.asyncio
async def test_executed_model_name_overrides_configured_adapter_for_qwen_auxiliary_head(
    otel_harness,
):
    span_exporter, metric_reader, _ = otel_harness

    class _AuxSchema(BaseModel):
        value: str

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        assert body["model"] == "Qwen/Qwen3-8B"
        return httpx.Response(
            200,
            json={
                "model": "Qwen/Qwen3-8B",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": json.dumps({"value": "ok"}),
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 180,
                    "completion_tokens": 20,
                    "total_tokens": 200,
                },
            },
        )

    base_ctx = LLMCallContext(
        provider="qwen",
        model="gearpc-qwen3-8b",
        operation=LLMOperation.REQUIREMENT_EXTRACT.value,
        context_window=32_768,
    )
    # Invalid/oversized model_name is ignored safely
    assert (
        with_executed_model(
            base_ctx, AIMessage(content="ok", response_metadata={"model_name": "x" * 200})
        ).model
        == "gearpc-qwen3-8b"
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = QwenChatClient("http://qwen.local/v1", client=http_client)
        model = QwenChatModel(client, "gearpc-qwen3-8b", 512)
        with execution_trace(claim()):
            parsed = await invoke_structured_output(
                model,
                _AuxSchema,
                [("human", "extract")],
                method="json_schema",
                call_context=base_ctx,
            )
    assert isinstance(parsed, _AuxSchema)
    assert parsed.value == "ok"

    metrics = _collect_metrics(metric_reader)
    call_models = {p["attributes"]["model"] for p in metrics["ai_llm_calls"]}
    assert call_models == {"Qwen/Qwen3-8B"}

    call_span = next(
        s for s in span_exporter.get_finished_spans() if s.name == "model.call"
    )
    assert call_span.attributes["gen_ai.request.model"] == "Qwen/Qwen3-8B"


@pytest.mark.asyncio
async def test_model_answer_generator_generate_and_stream_record_telemetry(
    otel_harness, monkeypatch
):
    from ai_service.schemas.agent import ShoppingAnswer

    span_exporter, metric_reader, _ = otel_harness

    class _StructuredStub:
        def __init__(self, include_raw: bool) -> None:
            self.include_raw = include_raw

        async def ainvoke(self, _messages):
            parsed = ShoppingAnswer(answer="RTX 4070 Super là lựa chọn hợp lý.")
            raw = AIMessage(
                content="{}",
                usage_metadata={
                    "input_tokens": 320,
                    "output_tokens": 45,
                    "total_tokens": 365,
                },
            )
            return {"raw": raw, "parsed": parsed, "parsing_error": None} if self.include_raw else parsed

    class _ChatModelStub:
        def __init__(self, *, fail_stream: bool = False) -> None:
            self.fail_stream = fail_stream

        def with_structured_output(self, _schema, *, method: str = "json_schema", include_raw: bool = False):
            assert method == "json_schema"
            return _StructuredStub(include_raw)

        async def astream(self, _messages):
            if self.fail_stream:
                raise RuntimeError("stream boom")
            yield AIMessageChunk(
                content="RTX 4070 ",
                usage_metadata={
                    "input_tokens": 500,
                    "output_tokens": 20,
                    "total_tokens": 520,
                },
            )
            yield AIMessageChunk(
                content="Super",
                usage_metadata={
                    "input_tokens": 500,
                    "output_tokens": 60,
                    "total_tokens": 560,
                },
            )

    class _ProviderStub:
        name = "gemini"
        model_name = "gemini-2.5-flash"
        context_window = 1_048_576

        def __init__(self, *, fail_stream: bool = False) -> None:
            self._model = _ChatModelStub(fail_stream=fail_stream)

        def create_model(self):
            return self._model

        async def aclose(self) -> None:
            return None

    monkeypatch.setattr(
        "ai_service.infrastructure.providers.model_answer_generator.build_model_provider",
        lambda _settings: _ProviderStub(),
    )
    gen = ModelAnswerGenerator(Settings(_env_file=None))
    with execution_trace(claim()):
        answer = await gen.generate("Tư vấn GPU 15 triệu", "fallback")
        chunks = [c async for c in gen.stream("Tư vấn GPU 15 triệu", "fallback")]

    assert answer == "RTX 4070 Super là lựa chọn hợp lý."
    assert "".join(chunks) == "RTX 4070 Super"

    metrics = _collect_metrics(metric_reader)
    by_type = {
        p["attributes"]["token_type"]: p["value"] for p in metrics["ai_llm_tokens"]
    }
    # 320 + 500 = 820 input (deduped stream), 45 + 60 = 105 output, 365 + 560 = 925 total
    assert by_type == {"input": 820, "output": 105, "total": 925}
    ops = {p["attributes"]["operation"] for p in metrics["ai_llm_calls"]}
    assert ops == {LLMOperation.ANSWER_GENERATE.value}

    # Failing stream before first token still yields fallback and annotates failed span
    monkeypatch.setattr(
        "ai_service.infrastructure.providers.model_answer_generator.build_model_provider",
        lambda _settings: _ProviderStub(fail_stream=True),
    )
    failing_gen = ModelAnswerGenerator(Settings(_env_file=None))
    with execution_trace(claim()):
        fallback_chunks = [
            c async for c in failing_gen.stream("Tư vấn GPU", "fallback text")
        ]
    assert fallback_chunks == ["fallback text"]
    failed_spans = [
        s
        for s in span_exporter.get_finished_spans()
        if s.name == "model.call" and s.attributes.get("ai.outcome") == "FAILED"
    ]
    assert len(failed_spans) == 1
    assert failed_spans[0].attributes["ai.operation"] == LLMOperation.ANSWER_GENERATE.value
    assert failed_spans[0].attributes["error.type"] == "RuntimeError"
