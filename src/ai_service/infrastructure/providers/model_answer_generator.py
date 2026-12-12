"""Direct model calls with Pydantic output validation, not an agent runtime."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Mapping
from time import perf_counter
from typing import Any, Protocol, cast

from pydantic import BaseModel

from ai_service.application.ports.answer_generator import (
    AnswerGenerator,
    StreamingAnswerGenerator,
)
from ai_service.application.ports.model_provider import ModelProvider
from ai_service.config.settings import Settings, get_settings
from ai_service.infrastructure.llm_observability import (
    LLMCallContext,
    LLMOperation,
    extract_token_usage,
    is_context_overflow_error,
    provider_model_metadata,
    record_context_overflow,
    record_llm_call,
    with_executed_model,
)
from ai_service.infrastructure.observability import StepOutcome, step
from ai_service.infrastructure.providers.factory import build_model_provider
from ai_service.infrastructure.providers.failures import invoke_structured_output
from ai_service.infrastructure.providers.model_stream import _dedup_stream_usage
from ai_service.infrastructure.token_breakdown import estimate_structured_breakdown
from ai_service.schemas.agent import ShoppingAnswer

LOGGER = logging.getLogger(__name__)
Messages = list[tuple[str, str]]


class StructuredModel(Protocol):
    async def ainvoke(self, input: Messages) -> object: ...


class TextChunk(Protocol):
    content: str | list[str | dict[str, object]]


class ChatModel(Protocol):
    def with_structured_output(
        self, schema: type[BaseModel], **kwargs: object
    ) -> StructuredModel: ...

    def astream(self, input: Messages) -> AsyncIterator[TextChunk]: ...


class ModelAnswerGenerator(AnswerGenerator, StreamingAnswerGenerator):
    """Lazy LangChain model adapter; application ports remain vendor-neutral.

    No tool loop, hidden conversation history or agent retries. Streaming uses
    plain text, while non-streaming output is validated with ShoppingAnswer.
    Partial stream failures propagate so the application emits an ERROR event.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._provider: ModelProvider | None = None
        self._model: ChatModel | None = None
        self._initialization_attempted = False

    def _get_model(self) -> ChatModel | None:
        if not self._initialization_attempted:
            self._initialization_attempted = True
            try:
                provider = build_model_provider(self.settings)
                if provider is not None:
                    self._provider = provider
                    self._model = cast(ChatModel, provider.create_model())
            except Exception as exc:  # noqa: BLE001 - optional provider initialization
                LOGGER.warning("Model initialization failed (%s)", type(exc).__name__)
        return self._model

    def _call_context(
        self, prompt: str, *, include_schema: bool
    ) -> LLMCallContext:
        provider_name, model_name, context_window = provider_model_metadata(
            self._provider
        )
        breakdown = estimate_structured_breakdown(
            provider=provider_name,
            model_name=model_name,
            system_prompt_text=self.settings.model_system_prompt,
            schema_dict=(
                ShoppingAnswer.model_json_schema() if include_schema else None
            ),
            user_message=prompt,
        )
        return LLMCallContext(
            provider=provider_name,
            model=model_name,
            operation=LLMOperation.ANSWER_GENERATE.value,
            is_repair=False,
            context_window=context_window,
            breakdown=breakdown,
        )

    def _messages(self, prompt: str) -> Messages:
        return [("system", self.settings.model_system_prompt), ("human", prompt)]

    async def generate(self, prompt: str, fallback: str) -> str:
        model = self._get_model()
        if model is None:
            return fallback
        try:
            result = await invoke_structured_output(
                model,
                ShoppingAnswer,
                self._messages(prompt),
                method="json_schema",
                call_context=self._call_context(prompt, include_schema=True),
                max_retries=0,
            )
            return ShoppingAnswer.model_validate(result).answer.strip() or fallback
        except Exception as exc:  # noqa: BLE001 - provider SDK/network/validation errors
            LOGGER.warning(
                "Model generation failed (%s); using fallback", type(exc).__name__
            )
            return fallback

    async def stream(self, prompt: str, fallback: str) -> AsyncIterator[str]:
        model = self._get_model()
        if model is None:
            yield fallback
            return
        yielded = False
        call_context = self._call_context(prompt, include_schema=False)
        usage_chunks: list[dict[str, Any]] = []
        last_chunk: object = None
        started = perf_counter()
        with step("model.call") as observation:
            try:
                async for chunk in model.astream(self._messages(prompt)):
                    last_chunk = chunk
                    chunk_usage = getattr(chunk, "usage_metadata", None)
                    if isinstance(chunk_usage, Mapping) and any(
                        isinstance(chunk_usage.get(k), int)
                        and not isinstance(chunk_usage.get(k), bool)
                        for k in ("input_tokens", "output_tokens", "total_tokens")
                    ):
                        usage_chunks.append(dict(chunk_usage))
                    content = chunk.content
                    parts = [content] if isinstance(content, str) else content
                    for part in parts:
                        text = (
                            part
                            if isinstance(part, str)
                            else (
                                part.get("text")
                                if part.get("type") == "text"
                                else None
                            )
                        )
                        if isinstance(text, str) and text:
                            yielded = True
                            yield text
            except Exception as exc:
                duration_ms = round((perf_counter() - started) * 1000, 3)
                observation.outcome = StepOutcome.FAILED
                observation.error_type = type(exc).__name__
                overflow = is_context_overflow_error(exc)
                if overflow:
                    record_context_overflow(
                        call_context, stage="provider", span=observation.span
                    )
                record_llm_call(
                    call_context,
                    outcome="FAILED",
                    duration_ms=duration_ms,
                    span=observation.span,
                    context_overflow=overflow,
                )
                LOGGER.warning("Model streaming failed (%s)", type(exc).__name__)
                if yielded:
                    raise
            else:
                duration_ms = round((perf_counter() - started) * 1000, 3)
                deduped = _dedup_stream_usage(usage_chunks)
                usage = (
                    extract_token_usage(deduped)
                    if deduped is not None
                    else extract_token_usage(last_chunk)
                )
                resolved_ctx = with_executed_model(call_context, last_chunk)
                record_llm_call(
                    resolved_ctx,
                    outcome="SUCCEEDED",
                    duration_ms=duration_ms,
                    usage=usage,
                    span=observation.span,
                )
        if not yielded:
            yield fallback


__all__ = ["ModelAnswerGenerator"]
