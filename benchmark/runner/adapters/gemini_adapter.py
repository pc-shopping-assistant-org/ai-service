"""Gemini benchmark credentials for OpenAI-compatible endpoints."""

from __future__ import annotations

import time
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from .openai_compatible import OpenAICompatibleAdapter


class GeminiKeyPool:
    """Sticky credentials shared by the sequential benchmark cases in one run."""

    def __init__(self, keys: tuple[str, ...], cooldown: int) -> None:
        self._keys = keys
        self._ready = [0.0] * len(keys)
        self._index = 0
        self.cooldown = cooldown

    def current(self) -> str | None:
        now = time.monotonic()
        for offset in range(len(self._keys)):
            idx = (self._index + offset) % len(self._keys)
            if self._ready[idx] <= now:
                self._index = idx
                return self._keys[idx]
        return None

    def reject(self, response: httpx.Response) -> str | None:
        invalid = response.status_code == 401
        if response.status_code in {400, 403}:
            try:
                body = response.json()
            except ValueError:
                return None
            error = body.get("error") if isinstance(body, dict) else None
            details = error.get("details") if isinstance(error, dict) else None
            invalid = isinstance(details, list) and any(
                isinstance(item, dict) and item.get("reason") == "API_KEY_INVALID"
                for item in details
            )
        if invalid:
            self._ready[self._index] = float("inf")
            return "unauthorized"
        if response.status_code != 429:
            return None
        delay = float(self.cooldown)
        header = response.headers.get("retry-after", "").strip()
        if header:
            try:
                seconds = (
                    float(header)
                    if header.isdecimal()
                    else parsedate_to_datetime(header).timestamp() - time.time()
                )
                if seconds > 0:
                    delay = seconds
            except (ValueError, TypeError, OverflowError):
                pass
        self._ready[self._index] = time.monotonic() + delay
        return "rate_limit"


class GeminiAdapter(OpenAICompatibleAdapter):
    def __init__(
        self,
        model_name: str = "gemini-3.5-flash-lite",
        base_url: str = "http://127.0.0.1:8045/v1",
        api_key: str = "",
        timeout: float = 120.0,
        api_keys: tuple[str, ...] = (),
        key_cooldown: int = 60,
        **kwargs: Any,
    ) -> None:
        self.key_pool = GeminiKeyPool(api_keys, key_cooldown) if len(api_keys) > 1 else None
        super().__init__(model_name, base_url, api_keys[0] if api_keys else api_key, timeout, **kwargs)
