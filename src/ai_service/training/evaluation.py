"""Score captured raw model calls offline; never fabricate an inference baseline."""

import argparse
import hashlib
import json
from collections import Counter
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from langchain_core.messages import AIMessage, convert_to_messages
from pydantic import Field, JsonValue

from ai_service.capabilities.assistant.conversation_core import Digest
from ai_service.capabilities.assistant.react.actions import (
    AskClarificationAction,
    CallToolAction,
    CallToolsAction,
    action_calls,
)
from ai_service.capabilities.assistant.react.contracts import TOOL_SCHEMAS, ToolName
from ai_service.capabilities.assistant.react.control_actions import ControlName
from ai_service.capabilities.assistant.react.model_contracts import (
    RequirementProposalInput,
)
from ai_service.capabilities.assistant.source_quotes import (
    QuotedRequirementDraft,
    QuotedTaskBatch,
)
from ai_service.capabilities.assistant.stateful_contracts import Contract, Text
from ai_service.infrastructure.providers.react_model import parse_flexible_response
from ai_service.training.artifacts import file_hash
from ai_service.training.dataset import (
    DatasetSplit,
    LoadedDataset,
    ReactDecisionSample,
    ReviewStatus,
    TaskExtractionSample,
    load_dataset,
    validate_label,
)
from ai_service.training.export import build_example
from ai_service.training.qwen_data import load_sft_jsonl_file


class CaseStatus(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"
    MISSING = "MISSING"


class EvaluationRun(Contract):
    model_id: Text
    model_revision: Text
    code_revision: Text
    # Record actual serving settings, not inferred defaults or secrets.
    decoding: dict[str, JsonValue]
    adapter_revision: Text | None = None
    seed: int | None = None


class CapturedResponse(Contract):
    sample_id: Text
    request_hash: Digest
    model_input_hash: Digest | None = None
    raw_response: JsonValue = None
    response: JsonValue = None
    error: Text | None = None
    latency_ms: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    usage: dict[str, JsonValue] = Field(default_factory=dict)


class FunctionCall(Contract):
    name: Text
    arguments: str


class NativeToolCall(Contract):
    id: Text
    type: Literal["function"]
    function: FunctionCall


class AssistantResponse(Contract):
    role: Literal["assistant"]
    content: str = ""
    tool_calls: list[NativeToolCall] = Field(default_factory=list)


def evaluate_responses(
    loaded: LoadedDataset,
    responses: list[dict[str, Any]],
    run: EvaluationRun,
    *,
    split: DatasetSplit = DatasetSplit.VALIDATION,
) -> dict[str, Any]:
    if any(sample.review_status != ReviewStatus.APPROVED for sample in loaded.samples):
        raise ValueError("DATASET_REVIEW_REQUIRED")
    samples = [sample for sample in loaded.samples if sample.split == split]
    if not samples:
        raise ValueError("EVALUATION_SPLIT_EMPTY")
    by_id = {sample.sample_id: sample for sample in samples}
    captured = {}
    for raw in responses:
        item = CapturedResponse.model_validate(raw)
        if item.sample_id not in by_id:
            raise ValueError(f"UNKNOWN_PREDICTION: {item.sample_id}")
        if item.sample_id in captured:
            raise ValueError(f"DUPLICATE_PREDICTION: {item.sample_id}")
        captured[item.sample_id] = item
    cases = []
    for sample in samples:
        snapshot = loaded.snapshots[sample.snapshot_id]
        example = build_example(sample, snapshot)
        capture = captured.get(sample.sample_id)
        row: dict[str, Any] = {
            "sample_id": sample.sample_id,
            "scenario_id": sample.scenario_id,
            "task": sample.task.value,
            "request_hash": example["request_hash"],
            "status": CaseStatus.MISSING.value,
            "raw_contract_valid": False,
            "error": "MISSING_RESPONSE",
            "matches_authored_target": None,
        }
        if capture is not None:
            if capture.request_hash != example["request_hash"]:
                raise ValueError(f"REQUEST_HASH_MISMATCH: {sample.sample_id}")
            row.update(capture.model_dump(mode="json"), status=CaseStatus.FAIL.value)
            try:
                if capture.error is not None:
                    raise ValueError("INFERENCE_FAILED: " + capture.error)
                wire = AssistantResponse.model_validate(capture.response)
                if isinstance(sample, ReactDecisionSample):
                    message = convert_to_messages([wire.model_dump()])[0]
                    if not isinstance(message, AIMessage):
                        raise TypeError("ASSISTANT_RESPONSE_REQUIRED")
                    parsed = parse_flexible_response(
                        message,
                        tuple(ToolName),
                        message=sample.message,
                        context=snapshot.context,
                        transcript=snapshot.records,
                    )
                    if parsed is None:
                        raise ValueError("NATIVE_PROTOCOL_OR_CONTRACT_INVALID")
                    target: Any = parsed
                else:
                    if wire.tool_calls:
                        raise ValueError("STRUCTURED_RESPONSE_CANNOT_CALL_TOOLS")
                    schema = (
                        QuotedTaskBatch
                        if isinstance(sample, TaskExtractionSample)
                        else QuotedRequirementDraft
                    )
                    target = schema.model_validate_json(wire.content).bind(
                        sample.message
                    )
                row["raw_contract_valid"] = True
                # Reuse canonical source/policy/grounding/completion checks, not a
                # second evaluator that only compares against the authored answer.
                validate_label(sample.model_copy(update={"target": target}), snapshot)
                matches = target == sample.target
                if isinstance(sample, ReactDecisionSample):
                    gold = sample.target.action
                    matches = target.action == gold
                    if isinstance(target.action, AskClarificationAction):
                        matches = isinstance(gold, AskClarificationAction)
                    elif isinstance(target.action, (CallToolAction, CallToolsAction)):
                        matches = isinstance(
                            gold, (CallToolAction, CallToolsAction)
                        ) and (
                            [
                                (call.name, call.arguments)
                                for call in action_calls(target.action)
                            ]
                            == [
                                (call.name, call.arguments)
                                for call in action_calls(gold)
                            ]
                        )
                row.update(
                    status=CaseStatus.PASS.value,
                    error=None,
                    matches_authored_target=matches,
                )
            except (ValueError, TypeError, KeyError) as error:
                row["error"] = str(error)
        cases.append(row)
    groups = {}
    for task in sorted({sample.task.value for sample in samples}):
        subset = [row for row in cases if row["task"] == task]
        groups[task] = {
            "total": len(subset),
            "raw_contract_valid": sum(row["raw_contract_valid"] for row in subset),
            "validated": sum(row["status"] == CaseStatus.PASS for row in subset),
        }
    return {
        "schema_version": 1,
        "run": run.model_dump(mode="json"),
        "dataset": loaded.manifest.model_dump(mode="json"),
        "split": split.value,
        "total": len(cases),
        "raw_contract_valid": sum(row["raw_contract_valid"] for row in cases),
        "validated": sum(row["status"] == CaseStatus.PASS for row in cases),
        "statuses": dict(Counter(row["status"] for row in cases)),
        "groups": groups,
        "cases": cases,
        "semantic_review": "REQUIRED",
        "repair_attempts": 0,
        "scope": "captured-model-calls; not conversation success or factuality",
    }


def _sft_tool_names(message: dict[str, Any]) -> list[str]:
    calls = message.get("tool_calls") or []
    return [str((call.get("function") or {}).get("name", "")) for call in calls]


def _sft_propose_keys(
    calls: list[dict[str, Any]],
) -> set[tuple[str, str, str]]:
    keys: set[tuple[str, str, str]] = set()
    for call in calls:
        fn = call.get("function") or {}
        if fn.get("name") != ControlName.PROPOSE_REQUIREMENTS.value:
            continue
        raw_args = fn.get("arguments", "{}")
        parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        for item in (parsed or {}).get("items", []):
            keys.add(
                (
                    str(item.get("subject", "")),
                    str(item.get("predicate", "")),
                    str(item.get("operator", "EQ")),
                )
            )
    return keys


def _sft_allowed_tool_names(example: dict[str, Any]) -> set[str]:
    tools = example["request"].get("tools") or []
    return {
        str((tool.get("function") or tool).get("name", ""))
        for tool in tools
        if isinstance(tool, dict)
    }


def _last_user_message(example: dict[str, Any]) -> str:
    for msg in reversed(example["request"].get("messages") or []):
        if isinstance(msg, dict) and msg.get("role") == "user":
            return str(msg.get("content") or "")
    return ""


def _validate_sft_wire_call(
    wire: AssistantResponse,
    *,
    allowed_tools: set[str],
    user_message: str,
) -> None:
    if not wire.tool_calls:
        if not wire.content.strip():
            raise ValueError("EMPTY_ASSISTANT_RESPONSE")
        if wire.content.lstrip().startswith('{"schema_version":'):
            raise ValueError("LEAKED_INTERNAL_DECISION_JSON")
        return
    for call in wire.tool_calls:
        name = call.function.name
        if allowed_tools and name not in allowed_tools:
            raise ValueError(f"TOOL_NOT_ALLOWED: {name}")
        try:
            args = json.loads(call.function.arguments)
        except json.JSONDecodeError as exc:
            raise ValueError(f"MALFORMED_TOOL_ARGUMENTS: {name}") from exc
        if not isinstance(args, dict):
            raise TypeError(f"TOOL_ARGUMENTS_MUST_BE_OBJECT: {name}")
        if name == ControlName.PROPOSE_REQUIREMENTS.value:
            proposal = RequirementProposalInput.model_validate(args)
            source = proposal.source_text or user_message
            proposal.quoted().bind(source)
        elif name == ControlName.SUBMIT_RESULT.value:
            results = args.get("results")
            if not isinstance(results, list) or not results:
                raise ValueError("SUBMIT_RESULT_REQUIRES_NON_EMPTY_RESULTS")
        elif name in {tool.value for tool in ToolName}:
            TOOL_SCHEMAS[ToolName(name)].model_validate(args)


def evaluate_sft_jsonl_responses(
    examples: list[dict[str, Any]],
    responses: list[dict[str, Any]],
    run: EvaluationRun,
    *,
    split: DatasetSplit = DatasetSplit.TEST,
    dataset_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Behavioral evaluation on pre-exported SFT JSONL (e.g. merged_sft/test.jsonl)."""
    if not examples:
        raise ValueError("EVALUATION_SPLIT_EMPTY")
    by_id = {example["sample_id"]: example for example in examples}
    captured: dict[str, CapturedResponse] = {}
    for raw in responses:
        item = CapturedResponse.model_validate(raw)
        if item.sample_id not in by_id:
            raise ValueError(f"UNKNOWN_PREDICTION: {item.sample_id}")
        if item.sample_id in captured:
            raise ValueError(f"DUPLICATE_PREDICTION: {item.sample_id}")
        captured[item.sample_id] = item

    cases: list[dict[str, Any]] = []
    for example in examples:
        sample_id = example["sample_id"]
        gold_target = example["target"]
        gold_tools = _sft_tool_names(gold_target)
        group_name = "+".join(gold_tools) if gold_tools else "TEXT"
        sys_content = str((example["request"].get("messages") or [{}])[0].get("content", ""))
        has_saved_build = '"saved_build":' in sys_content
        capture = captured.get(sample_id)
        row: dict[str, Any] = {
            "sample_id": sample_id,
            "task": group_name,
            "has_saved_build": has_saved_build,
            "request_hash": example["request_hash"],
            "status": CaseStatus.MISSING.value,
            "raw_contract_valid": False,
            "tool_names_matched": False,
            "propose_keys_matched": None,
            "error": "MISSING_RESPONSE",
        }
        if capture is not None:
            if capture.request_hash != example["request_hash"]:
                raise ValueError(f"REQUEST_HASH_MISMATCH: {sample_id}")
            row.update(capture.model_dump(mode="json"), status=CaseStatus.FAIL.value)
            try:
                if capture.error is not None:
                    raise ValueError("INFERENCE_FAILED: " + capture.error)
                wire = AssistantResponse.model_validate(capture.response)
                _validate_sft_wire_call(
                    wire,
                    allowed_tools=_sft_allowed_tool_names(example),
                    user_message=_last_user_message(example),
                )
                row["raw_contract_valid"] = True
                pred_tools = [call.function.name for call in wire.tool_calls]
                tools_ok = pred_tools == gold_tools
                row["tool_names_matched"] = tools_ok
                propose_ok: bool | None = None
                if ControlName.PROPOSE_REQUIREMENTS.value in gold_tools:
                    gold_keys = _sft_propose_keys(gold_target.get("tool_calls") or [])
                    pred_keys = _sft_propose_keys(
                        [call.model_dump() for call in wire.tool_calls]
                    )
                    propose_ok = pred_keys == gold_keys
                    row["propose_keys_matched"] = propose_ok
                if not tools_ok:
                    row["error"] = f"TOOL_MISMATCH: expected={gold_tools} got={pred_tools}"
                elif propose_ok is False:
                    row["error"] = "PROPOSE_KEYS_MISMATCH"
                else:
                    row.update(status=CaseStatus.PASS.value, error=None)
            except (ValueError, TypeError, KeyError) as error:
                row["error"] = str(error)
        cases.append(row)

    groups: dict[str, dict[str, int]] = {}
    for task in sorted({row["task"] for row in cases}):
        subset = [row for row in cases if row["task"] == task]
        groups[task] = {
            "total": len(subset),
            "raw_contract_valid": sum(row["raw_contract_valid"] for row in subset),
            "tool_names_matched": sum(row["tool_names_matched"] for row in subset),
            "validated": sum(row["status"] == CaseStatus.PASS for row in subset),
        }
    saved_subset = [row for row in cases if row["has_saved_build"]]
    propose_subset = [row for row in cases if row["propose_keys_matched"] is not None]
    return {
        "schema_version": 1,
        "run": run.model_dump(mode="json"),
        "dataset": dataset_meta or {"source_format": "sft_jsonl"},
        "split": split.value,
        "total": len(cases),
        "raw_contract_valid": sum(row["raw_contract_valid"] for row in cases),
        "tool_names_matched": sum(row["tool_names_matched"] for row in cases),
        "propose_keys_matched": sum(
            bool(row["propose_keys_matched"]) for row in propose_subset
        ),
        "propose_total": len(propose_subset),
        "saved_build_validated": sum(
            row["status"] == CaseStatus.PASS for row in saved_subset
        ),
        "saved_build_total": len(saved_subset),
        "validated": sum(row["status"] == CaseStatus.PASS for row in cases),
        "statuses": dict(Counter(row["status"] for row in cases)),
        "groups": groups,
        "cases": cases,
        "semantic_review": "REQUIRED",
        "repair_attempts": 0,
        "scope": "sft-jsonl-behavioral-eval; checks wire contract, quote_span, tool selection, and propose keys",
    }


def _sft_split_path(directory: Path, split: DatasetSplit) -> Path:
    candidates = {
        DatasetSplit.TRAIN: ("train.jsonl",),
        DatasetSplit.VALIDATION: ("validation.jsonl", "val.jsonl"),
        DatasetSplit.TEST: ("test.jsonl",),
    }[split]
    for filename in candidates:
        path = directory / filename
        if path.is_file():
            return path
    raise ValueError(f"SFT_SPLIT_FILE_NOT_FOUND: {split.value}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--run-config", type=Path, required=True)
    parser.add_argument(
        "--split",
        type=DatasetSplit,
        choices=list(DatasetSplit),
        default=DatasetSplit.VALIDATION,
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        run = EvaluationRun.model_validate_json(args.run_config.read_bytes())
        raw = args.responses.read_bytes()
        responses = [json.loads(line) for line in raw.splitlines() if line.strip()]
        if not (args.directory / "manifest.json").is_file() and any(
            (args.directory / name).is_file()
            for name in ("train.jsonl", "val.jsonl", "validation.jsonl", "test.jsonl")
        ):
            split_path = _sft_split_path(args.directory, args.split)
            examples = load_sft_jsonl_file(split_path, split=args.split.value)
            report = evaluate_sft_jsonl_responses(
                examples,
                responses,
                run,
                split=args.split,
                dataset_meta={
                    "source_format": "sft_jsonl",
                    "file": split_path.name,
                    "file_hash": file_hash(split_path),
                },
            )
        else:
            loaded = load_dataset(args.directory, require_approved=True)
            report = evaluate_responses(loaded, responses, run, split=args.split)
        report["responses_hash"] = hashlib.sha256(raw).hexdigest()
        report["dependency_lock_hash"] = hashlib.sha256(
            (Path(__file__).parents[3] / "uv.lock").read_bytes()
        ).hexdigest()
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    except (ValueError, OSError) as error:
        parser.exit(1, f"EVALUATION_FAILED: {error}\n")
    print(
        json.dumps(
            {key: value for key, value in report.items() if key != "cases"},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
