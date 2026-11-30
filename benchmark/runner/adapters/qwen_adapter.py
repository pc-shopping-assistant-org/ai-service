"""Qwen adapter for an OpenAI-compatible local endpoint."""

from __future__ import annotations

from typing import Any

from .openai_compatible import OpenAICompatibleAdapter


class QwenAdapter(OpenAICompatibleAdapter):
    def __init__(
        self,
        model_name: str = "Qwen/Qwen3.5-9B",
        base_url: str = "http://127.0.0.1:8000/v1",
        api_key: str = "EMPTY",
        timeout: float = 120.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(model_name, base_url, api_key, timeout, **kwargs)
