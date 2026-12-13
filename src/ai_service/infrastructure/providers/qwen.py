"""Opt-in Qwen/vLLM adapter. No GPU imports, cloud fallback or SDK retries."""

from typing import Any

import httpx
from langchain_core.messages import (
    AIMessage,
    convert_to_messages,
    convert_to_openai_messages,
)
from pydantic import BaseModel

from ai_service.capabilities.assistant.react.action_policy import TurnRoute
from ai_service.capabilities.assistant.source_quotes import (
    QuotedRequirementDraft,
    QuotedTaskBatch,
)
from ai_service.config.enums import AIProvider, ThinkingMode, ThinkingStrategy
from ai_service.config.models import ResolvedModelEntry
from ai_service.config.qwen import (
    QWEN_MAX_CONTEXT,
    QWEN_MODEL_ID,
    QWEN_REQUEST_TIMEOUT_SECONDS,
    SubmissionMode,
)
from ai_service.config.settings import Settings
from ai_service.infrastructure.providers.qwen_protocol import prepare_qwen_request

ADAPTER_STRUCTURED_SCHEMAS = frozenset({QuotedRequirementDraft, QuotedTaskBatch})
_TOOL_CHOICE_MODES = frozenset({"auto", "required", "none"})


class QwenChatClient:
    def __init__(
        self,
        base_url: str,
        *,
        api_key: str | None = None,
        timeout: float = QWEN_REQUEST_TIMEOUT_SECONDS,
        client: httpx.AsyncClient | None = None,
    ):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self._owns_client = client is None
        self.http = client if client is not None else httpx.AsyncClient(timeout=timeout)
        self.api_key = api_key

    async def complete(
        self,
        request: dict[str, Any],
        *,
        model: str,
        decoding: dict[str, Any] | None = None,
        native_schema: bool = False,
        enable_thinking: bool = False,
    ) -> dict[str, Any]:
        payload = {
            **(request if "response_format" in request and native_schema else prepare_qwen_request(request)),
            **(decoding or {}),
            "model": model,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
            "parallel_tool_calls": request.get("parallel_tool_calls", False),
        }
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        response = await self.http.post(self.url, json=payload, headers=headers)
        response.raise_for_status()
        result = response.json()
        choice = result["choices"][0]
        if choice.get("finish_reason") == "length":
            raise ValueError("QWEN_OUTPUT_TRUNCATED")
        if choice.get("finish_reason") not in {"stop", "tool_calls"}:
            raise ValueError("QWEN_RESPONSE_NOT_COMPLETED")
        return result

    async def aclose(self) -> None:
        if self._owns_client:
            await self.http.aclose()


def _usage_metadata_from_qwen(raw_usage: Any) -> dict[str, int] | None:
    """Normalize provider-reported OpenAI/vLLM usage without fabricating zeros."""
    if not isinstance(raw_usage, dict):
        return None
    prompt_raw = raw_usage.get("prompt_tokens", raw_usage.get("input_tokens"))
    completion_raw = raw_usage.get(
        "completion_tokens", raw_usage.get("output_tokens")
    )
    total_raw = raw_usage.get("total_tokens")
    input_tokens = (
        int(prompt_raw)
        if isinstance(prompt_raw, int) and not isinstance(prompt_raw, bool) and prompt_raw >= 0
        else None
    )
    output_tokens = (
        int(completion_raw)
        if isinstance(completion_raw, int)
        and not isinstance(completion_raw, bool)
        and completion_raw >= 0
        else None
    )
    total_tokens = (
        int(total_raw)
        if isinstance(total_raw, int) and not isinstance(total_raw, bool) and total_raw >= 0
        else (
            input_tokens + output_tokens
            if input_tokens is not None and output_tokens is not None
            else None
        )
    )
    if input_tokens is None and output_tokens is None and total_tokens is None:
        return None
    metadata: dict[str, int] = {}
    if input_tokens is not None:
        metadata["input_tokens"] = input_tokens
    if output_tokens is not None:
        metadata["output_tokens"] = output_tokens
    if total_tokens is not None:
        metadata["total_tokens"] = total_tokens
    return metadata


class QwenChatModel:
    """Implements the two model-call protocols used by existing native adapters."""

    def __init__(
        self,
        client: QwenChatClient,
        model_name: str,
        max_tokens: int,
        *,
        tools: list[dict[str, Any]] | None = None,
        schema: type[BaseModel] | None = None,
        include_raw: bool = False,
        parallel_tool_calls: bool = False,
        enable_thinking: bool = False,
        tool_choice: str | None = None,
        response_format: dict[str, Any] | None = None,
    ):
        self.client, self.model_name, self.max_tokens = client, model_name, max_tokens
        self.tools, self.schema = tools, schema
        self.include_raw = include_raw
        self.parallel_tool_calls = parallel_tool_calls
        self.enable_thinking = enable_thinking
        self.tool_choice = tool_choice
        self.response_format = response_format

    def bind_tools(self, tools: list[dict[str, Any]], **kwargs: Any) -> "QwenChatModel":
        return QwenChatModel(
            self.client,
            self.model_name,
            self.max_tokens,
            tools=tools,
            parallel_tool_calls=kwargs.get("parallel_tool_calls", False),
            enable_thinking=self.enable_thinking,
            tool_choice=kwargs.get("tool_choice"),
            response_format=kwargs.get("response_format"),
        )

    def with_structured_output(
        self, schema: type[BaseModel], **kwargs: Any
    ) -> "QwenChatModel":
        # Routing uses the selected endpoint's model and native JSON schema.
        # Auxiliary choice/amendment heads continue to use base weights.
        model = (
            self.model_name if schema is TurnRoute or schema in ADAPTER_STRUCTURED_SCHEMAS else QWEN_MODEL_ID
        )
        return QwenChatModel(
            self.client,
            model,
            self.max_tokens,
            schema=schema,
            include_raw=bool(kwargs.get("include_raw", False)),
            enable_thinking=False,
        )

    async def ainvoke(self, input: Any) -> Any:
        request: dict[str, Any] = {
            "messages": convert_to_openai_messages(convert_to_messages(input))
        }
        if self.response_format:
            request["response_format"] = self.response_format
        elif self.tools:
            request["parallel_tool_calls"] = self.parallel_tool_calls
            request["tools"] = [
                tool
                if tool.get("type") == "function"
                else {"type": "function", "function": tool}
                for tool in self.tools
            ]
            if self.tool_choice is not None:
                request["tool_choice"] = (
                    self.tool_choice
                    if self.tool_choice in _TOOL_CHOICE_MODES
                    else {"type": "function", "function": {"name": self.tool_choice}}
                )
        if self.schema is not None:
            request["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": self.schema.__name__,
                    "schema": self.schema.model_json_schema(),
                },
            }
        result = await self.client.complete(
            request,
            model=self.model_name,
            decoding={"max_tokens": self.max_tokens, "temperature": 0},
            native_schema=self.response_format is not None or self.schema is TurnRoute,
            enable_thinking=self.enable_thinking,
        )
        message = dict(result["choices"][0]["message"])
        message["content"] = message.get("content") or ""
        usage_metadata = _usage_metadata_from_qwen(result.get("usage"))
        response_metadata: dict[str, Any] = {
            "model_name": result.get("model") or self.model_name,
            "finish_reason": result["choices"][0].get("finish_reason"),
        }
        if isinstance(result.get("usage"), dict):
            response_metadata["token_usage"] = result["usage"]
        if self.schema is not None:
            if message.get("tool_calls"):
                raise ValueError("QWEN_STRUCTURED_RESPONSE_CALLED_TOOL")
            parsed = self.schema.model_validate_json(message["content"])
            if self.include_raw:
                raw_ai = AIMessage(
                    content=message["content"],
                    response_metadata=response_metadata,
                    **(
                        {"usage_metadata": usage_metadata}
                        if usage_metadata is not None
                        and "input_tokens" in usage_metadata
                        and "output_tokens" in usage_metadata
                        and "total_tokens" in usage_metadata
                        else {}
                    ),
                )
                return {"raw": raw_ai, "parsed": parsed, "parsing_error": None}
            return parsed
        converted = convert_to_messages([message])[0]
        if not isinstance(converted, AIMessage):
            raise TypeError("QWEN_ASSISTANT_RESPONSE_REQUIRED")
        update: dict[str, Any] = {"response_metadata": response_metadata}
        if (
            usage_metadata is not None
            and "input_tokens" in usage_metadata
            and "output_tokens" in usage_metadata
            and "total_tokens" in usage_metadata
        ):
            update["usage_metadata"] = usage_metadata
        return converted.model_copy(update=update)


class QwenModelProvider:
    name = AIProvider.QWEN

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        client: QwenChatClient | None = None,
        base_url: str | None = None,
        model_name: str | None = None,
        api_key: str | None = None,
        max_tokens: int | None = None,
        context_window: int | None = None,
        timeout: float | None = None,
        enable_thinking: bool = False,
    ):
        self.submission_mode = settings.qwen_submission_mode if settings else SubmissionMode.NATIVE
        if settings is not None:
            if settings.qwen_base_url is None and not base_url:
                raise ValueError("AI_QWEN_BASE_URL is required")
            self._base_url = base_url or str(settings.qwen_base_url)
            self._model_name = model_name or settings.qwen_model_name
            self._api_key = (
                api_key
                if api_key is not None
                else (
                    settings.qwen_api_key.get_secret_value()
                    if settings.qwen_api_key
                    else None
                )
            )
            self._max_tokens = max_tokens if max_tokens is not None else settings.qwen_max_tokens
            self._timeout = (
                timeout if timeout is not None else settings.qwen_request_timeout_seconds
            )
        else:
            if not base_url:
                raise ValueError("AI_QWEN_BASE_URL is required")
            self._base_url = base_url
            self._model_name = model_name or QWEN_MODEL_ID
            self._api_key = api_key
            self._max_tokens = max_tokens if max_tokens is not None else 2048
            self._timeout = timeout if timeout is not None else QWEN_REQUEST_TIMEOUT_SECONDS
        self._context_window = (
            context_window if context_window is not None else QWEN_MAX_CONTEXT
        )
        self._enable_thinking = enable_thinking
        self._client = client
        self._model: QwenChatModel | None = None
        self._closed = False

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def context_window(self) -> int | None:
        return self._context_window

    @classmethod
    def from_entry(
        cls,
        entry: ResolvedModelEntry,
        thinking_mode: ThinkingMode | None = None,
    ) -> "QwenModelProvider":
        enable_thinking = (
            entry.thinking.strategy == ThinkingStrategy.QWEN_THINKING
            and thinking_mode is not None
            and thinking_mode != ThinkingMode.OFF
        )
        return cls(
            base_url=entry.base_url,
            model_name=entry.model_name,
            api_key=entry.api_key.get_secret_value() if entry.api_key else None,
            max_tokens=entry.max_output_tokens,
            context_window=entry.context_window,
            timeout=entry.timeout_seconds,
            enable_thinking=enable_thinking,
        )

    def create_model(self) -> QwenChatModel:
        if self._closed:
            raise RuntimeError("Model provider is closed")
        if self._model is None:
            if self._client is None:
                self._client = QwenChatClient(
                    self._base_url,
                    api_key=self._api_key,
                    timeout=self._timeout,
                )
            self._model = QwenChatModel(
                self._client,
                self._model_name,
                self._max_tokens,
                enable_thinking=self._enable_thinking,
            )
        return self._model

    async def aclose(self) -> None:
        self._closed = True
        if self._client is not None:
            await self._client.aclose()
