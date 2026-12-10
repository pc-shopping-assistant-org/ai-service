"""Rescore persisted raw benchmark traces without issuing provider requests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .adapters.base import AdapterResponse, ModelToolCall
from .config import load_config
from .evaluator import BenchmarkEvaluator, TestCaseEvaluation
from .runner import BenchmarkRunner, _evaluation_from_dict, _extract_control_text

CONTROL_TOOLS = {"propose_requirements", "submit_result"}


def _response_from_events(
    events: list[dict[str, Any]], history: list[dict[str, Any]]
) -> tuple[AdapterResponse, dict[str, Any]]:
    calls: list[ModelToolCall] = []
    executed: list[dict[str, Any]] = []
    final_text: str | None = None
    first_valid: bool | None = None
    first_error: str | None = None
    last_valid = True
    last_error: str | None = None
    provider_error = False
    finish_reason: str | None = None
    response_id: str | None = None
    agent_state: dict[str, Any] = {}

    for event in events:
        if event.get("event") == "model_response":
            if first_valid is None:
                first_valid = bool(event.get("valid", True))
                first_error = event.get("format_error")
            last_valid = bool(event.get("valid", True))
            last_error = event.get("format_error")
            provider_error = provider_error or bool(event.get("provider_error"))
            finish_reason = event.get("finish_reason")
            response_id = event.get("response_id")
            if event.get("text"):
                final_text = event["text"]
            event_calls = [
                ModelToolCall(
                    call_id=call.get("call_id") or call.get("id") or "call",
                    name=call.get("name") or "",
                    arguments=call.get("arguments") or {},
                    extra_content=call.get("extra_content") or {},
                )
                for call in event.get("tool_calls") or []
            ]
            calls.extend(event_calls)
            for call in event_calls:
                if call.name == "submit_result":
                    control_text = _extract_control_text(call.arguments)
                    if control_text:
                        final_text = control_text
            history.append(
                {
                    "role": "assistant",
                    "content": event.get("text") or "",
                    "tool_calls": [
                        {
                            **(
                                {"extra_content": call.extra_content}
                                if call.extra_content
                                else {}
                            ),
                            "id": call.call_id,
                            "type": "function",
                            "function": {
                                "name": call.name,
                                "arguments": json.dumps(
                                    call.arguments, ensure_ascii=False
                                ),
                            },
                        }
                        for call in event_calls
                    ],
                }
            )
        elif event.get("event") == "tool_result":
            result = event.get("result") or {}
            tool = event.get("tool") or ""
            projected = result
            if (
                isinstance(result, dict)
                and "schema_version" in result
                and isinstance(result.get("result"), dict)
            ):
                from .production_runtime import _observation

                projected = _observation({"call": {"name": tool}, "result": result})
            if tool not in CONTROL_TOOLS:
                executed.append(projected)
            history.append(
                {
                    "role": "tool",
                    "tool_call_id": event.get("call_id"),
                    "name": tool,
                    "content": json.dumps(projected, ensure_ascii=False),
                }
            )
        elif event.get("event") == "production_graph_error":
            detail = event.get("exception_detail") or "PRODUCTION_GRAPH_ERROR"
            stage = event.get("stage") or "graph_invoke"
            last_valid = False
            last_error = f"{stage}: {detail}"
            # Match ProductionAgentRuntime: a terminal graph failure invalidates
            # the turn even when its first provider payload parsed successfully.
            first_valid = False
            first_error = last_error
            status = event.get("http_status")
            provider_error = provider_error or (
                status == 429
                or isinstance(status, int)
                and 500 <= status <= 599
                or detail
                in {
                    "UPSTREAM_SERVER_ERROR",
                    "UPSTREAM_TIMEOUT",
                    "PROVIDER_TIMEOUT",
                }
            )
        elif event.get("event") == "agent_state":
            agent_state = {
                key: event.get(key)
                for key in (
                    "status",
                    "waiting_message",
                    "missing_fields",
                    "artifact",
                    "published_build",
                    "build_parts",
                    "previous_build_parts",
                    "requirements",
                )
            }

    action_kind = "RESPOND"
    if agent_state.get("status") == "WAITING_INPUT":
        action_kind = "ASK_CLARIFICATION"
    elif any(call.name == "submit_result" for call in calls):
        action_kind = "FINAL_ANSWER"
    elif len(calls) > 1:
        action_kind = "CALL_TOOLS"
    elif calls:
        action_kind = "CALL_TOOL"

    return (
        AdapterResponse(
            raw_text=final_text,
            tool_calls=calls,
            action_kind=action_kind,  # type: ignore[arg-type]
            is_valid_format=last_valid,
            format_error=last_error,
            first_pass_valid=first_valid,
            first_pass_error=first_error,
            provider_error=provider_error,
            finish_reason=finish_reason,
            response_id=response_id,
        ),
        {
            "status": "SUCCESS",
            "tools_executed": executed,
            "agent_state": agent_state,
        },
    )


def rescore_record(
    record: dict[str, Any],
    case: dict[str, Any],
    evaluator: BenchmarkEvaluator,
    run_id: str,
) -> TestCaseEvaluation:
    history: list[dict[str, Any]] = []
    turn_evaluations = []
    trace = record.get("trace") or []
    evaluated_turns = {
        item.get("turn_index") for item in record.get("turn_evaluations") or []
    }
    published_builds: set[int] = set()
    for turn in case.get("turns") or []:
        turn_index = turn.get("turn_index", 1)
        if evaluated_turns and turn_index not in evaluated_turns:
            continue
        dependency = turn.get("requires_build_from_turn")
        if dependency is not None and dependency not in published_builds:
            break
        history.append({"role": "user", "content": turn.get("user_input", "")})
        events = [event for event in trace if event.get("turn_index") == turn_index]
        response, observation = _response_from_events(events, history)
        if (observation.get("agent_state") or {}).get("published_build") is True:
            published_builds.add(turn_index)
        turn_evaluations.append(
            evaluator.evaluate_turn(turn, response, observation, history)
        )
    return evaluator.evaluate_test_case(
        case,
        record["model_name"],
        turn_evaluations,
        int(record.get("repetition", 1)),
        usage=record.get("usage") or {},
        latency_ms=float(record.get("latency_ms") or 0),
        trace=trace,
        run_id=run_id,
        trace_id=f"{record.get('trace_id', 'trace')}-rescored",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Source scenario-results.jsonl")
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--only-review-required",
        action="store_true",
        help="Preserve terminal outcomes and rescore only REVIEW_REQUIRED records",
    )
    args = parser.parse_args()

    config = load_config()
    runner = BenchmarkRunner(config, run_id=args.run_id)
    source_cases = runner.load_test_cases(list("ABCDEFGHIJKLM"), suite="all")
    core_cases = runner.load_test_cases(
        [f"S{index}" for index in range(1, 9)], suite="all"
    )
    cases = {case["id"]: case for case in source_cases}
    cases.update({case["benchmark_id"]: case for case in core_cases})
    records = [
        json.loads(line)
        for line in args.source.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    evaluator = runner.evaluator
    if any(str(record.get("case_id", "")).startswith("CORE-") for record in records):
        runner.active_suite = "core"
    results = []
    for record in records:
        if args.only_review_required and record.get("outcome") != "REVIEW_REQUIRED":
            results.append(_evaluation_from_dict(record))
        else:
            results.append(
                rescore_record(record, cases[record["case_id"]], evaluator, args.run_id)
            )
    output = runner.export_reports(results)
    print(f"Rescored {len(results)} results to {output}")


if __name__ == "__main__":
    main()
