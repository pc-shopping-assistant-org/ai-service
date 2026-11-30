"""Shared adapter for OpenAI-compatible chat-completions endpoints."""

from __future__ import annotations

import json
import time
from typing import Any

import httpx

from .base import AdapterResponse, BaseModelAdapter, ModelToolCall

CONTROL_ACTIONS = {
    "propose_requirements": "PROPOSE_REQUIREMENTS",
    "submit_result": "FINAL_ANSWER",
}


def _numeric_usage(value: Any) -> dict[str, int]:
    if not isinstance(value, dict):
        return {}
    return {
        key: int(amount)
        for key, amount in value.items()
        if isinstance(amount, (int, float)) and not isinstance(amount, bool)
    }


class OpenAICompatibleAdapter(BaseModelAdapter):
    def __init__(
        self,
        model_name: str,
        base_url: str,
        api_key: str,
        timeout: float = 120.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(model_name, **kwargs)
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    async def generate_turn(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        system_prompt: str | None = None,
    ) -> AdapterResponse:
        start = time.perf_counter()
        request_messages: list[dict[str, Any]] = []
        if system_prompt:
            request_messages.append({"role": "system", "content": system_prompt})
        request_messages.extend(messages)
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": request_messages,
            "temperature": self.kwargs.get("temperature", 0.0),
            "top_p": self.kwargs.get("top_p", 0.95),
            "max_tokens": self.kwargs.get("max_tokens", 2048),
        }
        if tools:
            payload.update(
                {"tools": tools, "tool_choice": "auto", "parallel_tool_calls": True}
            )
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(
                    f"{self.base_url}/chat/completions", json=payload, headers=headers
                )
                response.raise_for_status()
                data = response.json()
            choice = data["choices"][0]
            message = choice["message"]
            calls: list[ModelToolCall] = []
            valid = True
            error = None
            for item in message.get("tool_calls") or []:
                function = item.get("function") or {}
                raw_arguments = function.get("arguments", "{}")
                try:
                    arguments = (
                        json.loads(raw_arguments)
                        if isinstance(raw_arguments, str)
                        else raw_arguments
                    )
                    if not isinstance(arguments, dict):
                        raise TypeError("tool arguments must be a JSON object")
                except (json.JSONDecodeError, TypeError) as exc:
                    valid = False
                    error = f"Malformed tool arguments: {exc}"
                    arguments = {}
                calls.append(
                    ModelToolCall(
                        call_id=item.get("id") or f"call_{len(calls)}",
                        name=str(function.get("name") or ""),
                        arguments=arguments,
                        extra_content=item.get("extra_content")
                        if isinstance(item.get("extra_content"), dict)
                        else {},
                    )
                )
            text = message.get("content") or None
            if len(calls) > 1:
                action_kind = "CALL_TOOLS"
            elif calls:
                action_kind = CONTROL_ACTIONS.get(calls[0].name, "CALL_TOOL")
            elif text and ("?" in text or "vui lòng" in text.casefold()):
                action_kind = "ASK_CLARIFICATION"
            else:
                action_kind = "RESPOND"
            return AdapterResponse(
                raw_text=text,
                tool_calls=calls,
                action_kind=action_kind,  # type: ignore[arg-type]
                is_valid_format=valid,
                format_error=error,
                usage=_numeric_usage(data.get("usage")),
                latency_ms=(time.perf_counter() - start) * 1000,
                finish_reason=choice.get("finish_reason"),
                response_id=data.get("id"),
            )
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            # Never include request headers or secrets in persisted errors.
            status = (
                exc.response.status_code
                if isinstance(exc, httpx.HTTPStatusError)
                else None
            )
            message = f"Provider request failed{f' ({status})' if status else ''}: {type(exc).__name__}"
            return AdapterResponse(
                is_valid_format=False,
                format_error=message,
                latency_ms=(time.perf_counter() - start) * 1000,
                provider_error=True,
            )
