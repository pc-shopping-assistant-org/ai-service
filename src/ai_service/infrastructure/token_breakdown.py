"""Model-aware input token breakdown estimator (strictly separate from provider usage).

Never performs network downloads on the hot path: HuggingFace tokenizers are
loaded only with ``local_files_only=True``, falling back to ``tiktoken`` or a
conservative character heuristic so telemetry never slows or breaks agent runs.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from langchain_core.messages import BaseMessage, convert_to_openai_messages

from ai_service.config.qwen import QWEN_MODEL_ID


@dataclass(frozen=True, slots=True)
class TokenBreakdown:
    """Estimated input token allocation by logical prompt section."""

    system_prompt: int
    tool_schema: int
    requirement_state: int
    conversation_history: int
    tool_observations: int
    repair_feedback: int = 0
    estimator: str = "tiktoken_cl100k"
    exact_template: bool = False
    template_total: int | None = None

    @property
    def sections_total(self) -> int:
        return (
            self.system_prompt
            + self.tool_schema
            + self.requirement_state
            + self.conversation_history
            + self.tool_observations
            + self.repair_feedback
        )

    @property
    def total_estimated_input(self) -> int:
        if self.template_total is not None and self.template_total >= 0:
            return self.template_total
        return self.sections_total

    def as_section_dict(self) -> dict[str, int]:
        sections = {
            "system_prompt": self.system_prompt,
            "tool_schema": self.tool_schema,
            "requirement_state": self.requirement_state,
            "conversation_history": self.conversation_history,
            "tool_observations": self.tool_observations,
        }
        if self.repair_feedback > 0:
            sections["repair_feedback"] = self.repair_feedback
        return sections


def _approx_char_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


@lru_cache(maxsize=8)
def _load_tiktoken_encoding(name: str) -> Any | None:
    try:
        import tiktoken

        return tiktoken.get_encoding(name)
    except Exception:  # noqa: BLE001 -- offline container may lack cached BPE data
        return None


@lru_cache(maxsize=8)
def _load_tiktoken_for_model(model_name: str) -> tuple[Any | None, str]:
    try:
        import tiktoken

        return tiktoken.encoding_for_model(model_name), "tiktoken_model"
    except Exception:  # noqa: BLE001 -- unknown model falls back to base BPE encoding
        encoding = None
    encoding = _load_tiktoken_encoding("o200k_base")
    if encoding is not None:
        return encoding, "tiktoken_o200k"
    encoding = _load_tiktoken_encoding("cl100k_base")
    if encoding is not None:
        return encoding, "tiktoken_cl100k"
    return None, "char_approx"


@lru_cache(maxsize=4)
def _load_local_qwen_tokenizer(tokenizer_id: str) -> Any | None:
    """Load a cached Qwen tokenizer offline only; never download at runtime."""
    try:
        from transformers import AutoTokenizer

        cache_dir = os.environ.get("AI_TOKENIZER_CACHE_DIR") or os.environ.get(
            "AI_EMBEDDING_CACHE_DIR"
        )
        kwargs: dict[str, Any] = {"local_files_only": True}
        if cache_dir:
            kwargs["cache_dir"] = cache_dir
        return AutoTokenizer.from_pretrained(tokenizer_id, **kwargs)
    except Exception:  # noqa: BLE001 -- optional local cache; fall back cleanly
        return None


def _is_qwen_model(provider: str, model_name: str) -> bool:
    return provider == "qwen" or "qwen" in model_name.casefold()


def _count_text_with_encoding(text: str, encoding: Any | None) -> int:
    if not text:
        return 0
    if encoding is None:
        return _approx_char_tokens(text)
    try:
        return len(encoding.encode(text, disallowed_special=()))
    except TypeError:
        return len(encoding.encode(text))
    except Exception:  # noqa: BLE001
        return _approx_char_tokens(text)


def _count_text_with_hf(text: str, tokenizer: Any) -> int:
    if not text:
        return 0
    try:
        encoded = tokenizer.encode(text, add_special_tokens=False)
        return len(encoded)
    except Exception:  # noqa: BLE001
        return _approx_char_tokens(text)


def _count_qwen_template_total(
    tokenizer: Any,
    messages: Sequence[BaseMessage],
    tools: Sequence[dict[str, Any]],
) -> int | None:
    """Count full chat-templated prompt tokens using Qwen's native template."""
    try:
        openai_messages = convert_to_openai_messages(list(messages))
        formatted_tools = (
            [
                tool
                if tool.get("type") == "function"
                else {"type": "function", "function": tool}
                for tool in tools
            ]
            if tools
            else None
        )
        token_ids = tokenizer.apply_chat_template(
            openai_messages,
            tools=formatted_tools,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if isinstance(token_ids, list):
            return len(token_ids)
        if hasattr(token_ids, "get") and isinstance(token_ids.get("input_ids"), list):
            return len(token_ids["input_ids"])
    except Exception:  # noqa: BLE001
        return None
    return None


def _resolve_counter(
    provider: str,
    model_name: str,
    *,
    tokenizer_id: str | None = None,
) -> tuple[Any | None, Any | None, str]:
    """Return (hf_tokenizer, tiktoken_encoding, estimator_name)."""
    if _is_qwen_model(provider, model_name):
        hf_tok = _load_local_qwen_tokenizer(tokenizer_id or QWEN_MODEL_ID)
        if hf_tok is not None:
            return hf_tok, None, "hf_qwen_template"
        enc = _load_tiktoken_encoding("cl100k_base")
        return None, enc, "tiktoken_cl100k_fallback" if enc else "char_approx"
    if provider == "gemini" or "gemini" in model_name.casefold():
        enc = _load_tiktoken_encoding("o200k_base") or _load_tiktoken_encoding(
            "cl100k_base"
        )
        return None, enc, "tiktoken_o200k_approx" if enc else "char_approx"
    enc, label = _load_tiktoken_for_model(model_name)
    return None, enc, label


def _json_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def estimate_react_breakdown(
    *,
    provider: str,
    model_name: str,
    system_prompt_text: str,
    tool_schemas: Sequence[dict[str, Any]],
    requirement_state_payload: dict[str, Any] | None,
    conversation_history_payload: dict[str, Any] | None,
    user_message: str,
    observation_messages: Sequence[BaseMessage],
    repair_feedback_text: str = "",
    full_messages: Sequence[BaseMessage] | None = None,
    tokenizer_id: str | None = None,
) -> TokenBreakdown | None:
    """Estimate token breakdown across the 5 logical sections of a ReAct call.

    Never raises: telemetry estimation errors return None.
    """
    try:
        hf_tok, enc, estimator = _resolve_counter(
            provider, model_name, tokenizer_id=tokenizer_id
        )

        def count(text: str) -> int:
            if hf_tok is not None:
                return _count_text_with_hf(text, hf_tok)
            return _count_text_with_encoding(text, enc)

        sys_tokens = count(system_prompt_text)
        schema_tokens = count(_json_text(list(tool_schemas))) if tool_schemas else 0
        req_tokens = (
            count(_json_text(requirement_state_payload))
            if requirement_state_payload
            else 0
        )
        history_parts: list[str] = []
        if conversation_history_payload:
            history_parts.append(_json_text(conversation_history_payload))
        if user_message:
            history_parts.append(user_message)
        history_tokens = count("\n".join(history_parts)) if history_parts else 0

        obs_tokens = 0
        if observation_messages:
            serialized_obs = _json_text(
                convert_to_openai_messages(list(observation_messages))
            )
            obs_tokens = count(serialized_obs)

        repair_tokens = count(repair_feedback_text) if repair_feedback_text else 0

        template_total: int | None = None
        exact_template = False
        if hf_tok is not None and full_messages is not None:
            template_total = _count_qwen_template_total(
                hf_tok, full_messages, tool_schemas
            )
            exact_template = template_total is not None

        return TokenBreakdown(
            system_prompt=sys_tokens,
            tool_schema=schema_tokens,
            requirement_state=req_tokens,
            conversation_history=history_tokens,
            tool_observations=obs_tokens,
            repair_feedback=repair_tokens,
            estimator=estimator,
            exact_template=exact_template,
            template_total=template_total,
        )
    except Exception:  # noqa: BLE001 -- fail-safe telemetry
        return None


def estimate_structured_breakdown(
    *,
    provider: str,
    model_name: str,
    system_prompt_text: str,
    schema_dict: dict[str, Any] | None,
    requirement_state_payload: Any = None,
    conversation_history_payload: Any = None,
    user_message: str = "",
    tokenizer_id: str | None = None,
) -> TokenBreakdown | None:
    """Estimate section breakdown for structured extraction/clarification calls."""
    try:
        hf_tok, enc, estimator = _resolve_counter(
            provider, model_name, tokenizer_id=tokenizer_id
        )

        def count(text: str) -> int:
            if hf_tok is not None:
                return _count_text_with_hf(text, hf_tok)
            return _count_text_with_encoding(text, enc)

        history_parts: list[str] = []
        if conversation_history_payload:
            history_parts.append(_json_text(conversation_history_payload))
        if user_message:
            history_parts.append(user_message)

        return TokenBreakdown(
            system_prompt=count(system_prompt_text),
            tool_schema=count(_json_text(schema_dict)) if schema_dict else 0,
            requirement_state=(
                count(_json_text(requirement_state_payload))
                if requirement_state_payload
                else 0
            ),
            conversation_history=(
                count("\n".join(history_parts)) if history_parts else 0
            ),
            tool_observations=0,
            repair_feedback=0,
            estimator=estimator,
            exact_template=False,
        )
    except Exception:  # noqa: BLE001 -- fail-safe telemetry
        return None
