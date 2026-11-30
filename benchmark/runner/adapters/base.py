"""Abstract Base Adapter for LLM Baseline Benchmark.

Defines the interface for model adapters (Gemini, Qwen, etc.) to participate
in the ReAct dialogue benchmark execution loop.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass
class ModelToolCall:
    call_id: str
    name: str
    arguments: dict[str, Any]
    # OpenAI-compatible Gemini proxies attach opaque thought signatures here.
    # They must be returned unchanged with the assistant tool call on the next turn.
    extra_content: dict[str, Any] = field(default_factory=dict)


@dataclass
class AdapterResponse:
    """Standardized output from a model adapter turn."""

    raw_text: str | None = None
    tool_calls: list[ModelToolCall] = field(default_factory=list)
    action_kind: Literal[
        "CALL_TOOL",
        "CALL_TOOLS",
        "PROPOSE_REQUIREMENTS",
        "ASK_CLARIFICATION",
        "FINAL_ANSWER",
        "RESPOND",
    ] = "RESPOND"
    is_valid_format: bool = True
    format_error: str | None = None
    # Captured before any tool-result follow-up. M7 is explicitly first-pass.
    first_pass_valid: bool | None = None
    first_pass_error: str | None = None
    usage: dict[str, int] = field(
        default_factory=dict
    )  # prompt_tokens, completion_tokens, etc.
    latency_ms: float = 0.0
    provider_error: bool = False
    finish_reason: str | None = None
    response_id: str | None = None


class BaseModelAdapter(ABC):
    """Abstract base class for LLM benchmark adapters."""

    def __init__(self, model_name: str, **kwargs: Any) -> None:
        self.model_name = model_name
        self.kwargs = kwargs

    @abstractmethod
    async def generate_turn(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        system_prompt: str | None = None,
    ) -> AdapterResponse:
        """Execute a single model turn given messages and available tools."""
