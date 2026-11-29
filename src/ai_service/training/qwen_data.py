"""Use the pinned native template and supervise only the final assistant completion."""

import json
from pathlib import Path
from typing import Any, Protocol

from ai_service.capabilities.assistant.provenance import canonical_hash
from ai_service.infrastructure.providers.qwen_protocol import prepare_qwen_request

IGNORE_LABEL = -100


def load_sft_jsonl_file(path: Path, *, split: str) -> list[dict[str, Any]]:
    """Load pre-exported chat-messages JSONL (e.g. merged_sft) into canonical examples."""
    examples: list[dict[str, Any]] = []
    for index, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue
        row = json.loads(line)
        messages = row.get("messages")
        if (
            not isinstance(messages, list)
            or len(messages) < 2
            or not isinstance(messages[-1], dict)
            or messages[-1].get("role") != "assistant"
        ):
            raise ValueError(
                f"INVALID_SFT_JSONL_ROW: {path.name}:{index} must end with an assistant turn"
            )
        request: dict[str, Any] = {"messages": messages[:-1]}
        if row.get("tools") is not None:
            request["tools"] = row["tools"]
        examples.append(
            {
                "sample_id": f"{split}-{index}",
                "request": request,
                "target": messages[-1],
                "request_hash": canonical_hash(request),
            }
        )
    return examples


def load_sft_jsonl_splits(
    directory: Path,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Path]]:
    train_path = directory / "train.jsonl"
    val_path = (
        directory / "validation.jsonl"
        if (directory / "validation.jsonl").exists()
        else directory / "val.jsonl"
    )
    if not train_path.is_file() or not val_path.is_file():
        raise ValueError("TRAIN_AND_VALIDATION_REQUIRED")
    splits = {
        "train": load_sft_jsonl_file(train_path, split="train"),
        "validation": load_sft_jsonl_file(val_path, split="validation"),
    }
    if not all(splits.values()):
        raise ValueError("TRAIN_AND_VALIDATION_REQUIRED")
    return splits, {"train": train_path, "validation": val_path}


class ChatTokenizer(Protocol):
    chat_template: str

    def apply_chat_template(self, messages: Any, **kwargs: Any) -> Any: ...
    def __call__(self, text: str, **kwargs: Any) -> Any: ...


def tokenize_example(
    example: dict[str, Any], tokenizer: ChatTokenizer, *, max_length: int
) -> dict[str, list[int]]:
    request = prepare_qwen_request(example["request"])
    messages = request["messages"]
    options = {
        "tools": request.get("tools"),
        "tokenize": False,
        "enable_thinking": False,
    }
    prompt = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, **options
    )
    full = tokenizer.apply_chat_template(
        [*messages, example["target"]], add_generation_prompt=False, **options
    )
    tokens = tokenizer(full, add_special_tokens=False)
    if len(tokens["input_ids"]) > max_length:
        raise ValueError(
            f"QWEN_EXAMPLE_TOO_LONG: {example.get('sample_id', 'example')}: {len(tokens['input_ids'])} > {max_length}"
        )
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    if (
        not full.startswith(prompt)
        or tokens["input_ids"][: len(prompt_ids)] != prompt_ids
    ):
        raise ValueError("QWEN_COMPLETION_PREFIX_MISMATCH")
    if len(tokens["input_ids"]) <= len(prompt_ids):
        raise ValueError("QWEN_COMPLETION_EMPTY")
    return {
        "input_ids": tokens["input_ids"],
        "attention_mask": tokens["attention_mask"],
        "labels": [IGNORE_LABEL] * len(prompt_ids)
        + tokens["input_ids"][len(prompt_ids) :],
    }
