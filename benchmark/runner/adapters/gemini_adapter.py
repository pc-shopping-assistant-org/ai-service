"""Gemini adapter for the Antigravity OpenAI-compatible proxy."""

from __future__ import annotations

from typing import Any

from .openai_compatible import OpenAICompatibleAdapter


class GeminiAdapter(OpenAICompatibleAdapter):
    def __init__(
        self,
        model_name: str = "gemini-3.5-flash-lite",
        base_url: str = "http://127.0.0.1:8045/v1",
        api_key: str = "",
        timeout: float = 120.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(model_name, base_url, api_key, timeout, **kwargs)
