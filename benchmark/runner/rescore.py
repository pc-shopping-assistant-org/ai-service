"""Rescore persisted raw benchmark traces without issuing provider requests."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

import httpx

from .adapters.base import AdapterResponse, ModelToolCall
from .config import load_config
from .evaluator import BenchmarkEvaluator, TestCaseEvaluation
from .runner import BenchmarkRunner, _evaluation_from_dict, _extract_control_text

CONTROL_TOOLS = {"propose_requirements", "submit_result"}


def _load_catalog_meta(catalog_path: Path | None) -> dict[str, dict[str, Any]]:
    if catalog_path is None or not catalog_path.exists():
        return {}
    raw_rows = json.loads(catalog_path.read_text(encoding="utf-8"))
    meta_by_pid: dict[str, dict[str, Any]] = {}
    for row in raw_rows if isinstance(raw_rows, list) else []:
        if not isinstance(row, dict):
            continue
        pid = str(row.get("product_id") or "")
        if not pid:
            continue
        variants = [v for v in (row.get("variants") or []) if isinstance(v, dict)]
        in_stock = any(
            int(v.get("quantity") or 0) > 0
            and str(v.get("status") or "ACTIVE").upper() == "ACTIVE"
            for v in variants
        )
        meta_by_pid[pid] = {
            "product_id": pid,
            "brand": row.get("brand_name"),
            "category": row.get("category_name"),
            "in_stock": in_stock,
        }
    return meta_by_pid


def _response_from_events(
    events: list[dict[str, Any]],
    history: list[dict[str, Any]],
    *,
    catalog_meta: dict[str, dict[str, Any]] | None = None,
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
    accepted_evidence_refs: list[str] | None = None
    selected_bindings: list[dict[str, Any]] | None = None
    published_cards: list[dict[str, Any]] | None = None
    published_facts: list[dict[str, Any]] | None = None
    incomplete_spec_products: list[str] | None = None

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

                projected = _observation(
                    {"call": {"name": tool}, "result": result}, catalog_meta=catalog_meta
                )
                if isinstance(projected, dict) and catalog_meta:
                    prods: list[dict[str, Any]] = []
                    if isinstance(projected.get("products"), list):
                        prods.extend(p for p in projected["products"] if isinstance(p, dict))
                    elif isinstance(projected.get("product"), dict):
                        prods.append(projected["product"])
                    for prod in prods:
                        meta = catalog_meta.get(str(prod.get("product_id") or ""))
                        if meta:
                            if not prod.get("brand"):
                                prod["brand"] = meta.get("brand")
                            if not prod.get("category"):
                                prod["category"] = meta.get("category")
                            if prod.get("in_stock") is None:
                                prod["in_stock"] = meta.get("in_stock")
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
                    "build_part_names",
                    "build_part_specs",
                    "total_spending_vnd",
                    "previous_build_parts",
                    "requirements",
                    "answer_outcome",
                    "answer_reason",
                )
            }
            if isinstance(event.get("published_text"), str) and event.get("published_text"):
                final_text = event["published_text"]
            if isinstance(event.get("accepted_evidence_refs"), list):
                accepted_evidence_refs = list(event["accepted_evidence_refs"])
            if isinstance(event.get("selected_bindings"), list):
                selected_bindings = list(event["selected_bindings"])
            if isinstance(event.get("published_cards"), list):
                published_cards = list(event["published_cards"])
            if isinstance(event.get("published_facts"), list):
                published_facts = list(event["published_facts"])
            if isinstance(event.get("incomplete_spec_products"), list):
                incomplete_spec_products = list(event["incomplete_spec_products"])

    action_kind = "RESPOND"
    if agent_state.get("status") == "WAITING_INPUT":
        action_kind = "ASK_CLARIFICATION"
    elif any(call.name == "submit_result" for call in calls):
        action_kind = "FINAL_ANSWER"
    elif len(calls) > 1:
        action_kind = "CALL_TOOLS"
    elif calls:
        action_kind = "CALL_TOOL"

    obs: dict[str, Any] = {
        "status": "SUCCESS",
        "tools_executed": executed,
        "agent_state": agent_state,
    }
    if accepted_evidence_refs is not None:
        obs["accepted_evidence_refs"] = accepted_evidence_refs
    if selected_bindings is not None:
        obs["selected_bindings"] = selected_bindings
    if published_cards is not None:
        obs["published_cards"] = published_cards
    if published_facts is not None:
        obs["published_facts"] = published_facts
    if incomplete_spec_products is not None:
        obs["incomplete_spec_products"] = incomplete_spec_products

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
        obs,
    )


def rescore_record(
    record: dict[str, Any],
    case: dict[str, Any],
    evaluator: BenchmarkEvaluator,
    run_id: str,
    *,
    catalog_meta: dict[str, dict[str, Any]] | None = None,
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
        response, observation = _response_from_events(
            events, history, catalog_meta=catalog_meta
        )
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


class _ReplayTransport(httpx.AsyncBaseTransport):
    """Deterministically serves recorded raw_response JSON payloads with zero network calls.

    A turn whose recorded router call failed upstream has no router response in the
    trace; ``router_failure_status`` replays that failure for TurnRoute requests so the
    remaining recorded responses stay aligned with the agent's requests.
    """

    def __init__(
        self,
        responses: list[dict[str, Any]],
        *,
        router_failure_status: int | None = None,
    ) -> None:
        self._responses = list(responses)
        self._index = 0
        self._router_failure_status = router_failure_status

    @staticmethod
    def _is_router_request(request: httpx.Request) -> bool:
        try:
            body = json.loads(request.content or b"{}")
        except ValueError:
            return False
        # The router is a structured-output call: json_schema response_format or a forced
        # function call, both named after the schema.
        schema = (body.get("response_format") or {}).get("json_schema") or {}
        choice = body.get("tool_choice")
        forced = (choice.get("function") or {}).get("name") if isinstance(choice, dict) else choice
        return "TurnRoute" in {schema.get("name"), forced}

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if self._router_failure_status is not None and self._is_router_request(request):
            return httpx.Response(
                self._router_failure_status,
                json={"error": {"message": "Replayed router upstream failure"}},
                request=request,
            )
        if self._index >= len(self._responses):
            return httpx.Response(
                500,
                json={"error": {"message": "Replay exhausted recorded model responses"}},
                request=request,
            )
        payload = self._responses[self._index]
        self._index += 1
        return httpx.Response(200, json=payload, request=request)


def _recorded_router_failure_status(trace: list[dict[str, Any]]) -> int | None:
    """Status of a recorded router failure that left no TurnRoute response in the trace."""

    if any(
        event.get("event") == "model_response" and event.get("structured_output") == "TurnRoute"
        for event in trace
    ):
        return None
    for event in trace:
        if event.get("event") == "turn_route" and event.get("fallback") and event.get("failure"):
            return int(event.get("status_code") or 500)
    return None


async def _replay_record_async(
    record: dict[str, Any],
    case: dict[str, Any],
    evaluator: BenchmarkEvaluator,
    run_id: str,
    *,
    catalog_path: Path,
    web_evidence_path: Path | None,
    submission_mode: str,
    action_policy_mode: str,
    routing_mode: str | None,
) -> TestCaseEvaluation:
    from .adapters.openai_compatible import OpenAICompatibleAdapter
    from .production_runtime import BenchmarkProductionProvider, ProductionAgentRuntime

    trace = record.get("trace") or []
    raw_responses = [
        event["raw_response"]
        for event in trace
        if event.get("event") == "model_response"
        and isinstance(event.get("raw_response"), dict)
    ]
    adapter = OpenAICompatibleAdapter(
        model_name=record["model_name"],
        base_url="http://replay.local/v1",
        api_key="replay",
        timeout=30.0,
        submission_mode=submission_mode,
    )
    provider = BenchmarkProductionProvider(adapter)
    provider.model.transport = _ReplayTransport(
        raw_responses, router_failure_status=_recorded_router_failure_status(trace)
    )
    runtime = ProductionAgentRuntime(
        adapter,
        catalog_path,
        max_model_calls=max(12, len(raw_responses) + 2),
        provider=provider,
        web_evidence_path=web_evidence_path,
        scenario_id=str(case.get("id") or case.get("benchmark_id") or record["case_id"]),
        action_policy_mode=action_policy_mode,
        routing_mode=routing_mode,
    )
    history: list[dict[str, Any]] = []
    turn_evaluations = []
    replayed_trace: list[dict[str, Any]] = []
    evaluated_turns = {
        item.get("turn_index") for item in record.get("turn_evaluations") or []
    }
    try:
        for turn in case.get("turns") or []:
            turn_index = turn.get("turn_index", 1)
            if evaluated_turns and turn_index not in evaluated_turns:
                continue
            history.append({"role": "user", "content": turn.get("user_input", "")})
            response, observation, turn_trace = await runtime.run_turn(turn)
            replayed_trace.extend(
                {"turn_index": turn_index, **ev} for ev in turn_trace
            )
            turn_evaluations.append(
                evaluator.evaluate_turn(turn, response, observation, history)
            )
            if response.raw_text:
                history.append({"role": "assistant", "content": response.raw_text})
    finally:
        await provider.aclose()

    return evaluator.evaluate_test_case(
        case,
        record["model_name"],
        turn_evaluations,
        int(record.get("repetition", 1)),
        usage=record.get("usage") or {},
        latency_ms=float(record.get("latency_ms") or 0),
        trace=replayed_trace or trace,
        run_id=run_id,
        trace_id=f"{record.get('trace_id', 'trace')}-rescored",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Source scenario-results.jsonl")
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--suite",
        default=None,
        choices=["all", "core", "smoke", "common", "unseen_holdout", "holdout"],
        help="Optional explicit suite hint (auto-detected from case IDs if omitted)",
    )
    parser.add_argument(
        "--replay-production",
        action="store_true",
        help="Replay recorded raw_response steps deterministically through ProductionAgentRuntime (0 LLM calls)",
    )
    parser.add_argument(
        "--only-review-required",
        action="store_true",
        help="Preserve terminal outcomes and rescore only REVIEW_REQUIRED records",
    )
    args = parser.parse_args()

    config = load_config()
    runner = BenchmarkRunner(config, run_id=args.run_id)
    records = [
        json.loads(line)
        for line in args.source.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    cases: dict[str, dict[str, Any]] = {}
    for suite_name, groups in (
        ("all", list("ABCDEFGHIJKLM")),
        ("core", [f"S{index}" for index in range(1, 9)]),
        ("smoke", [f"S{index}" for index in range(1, 9)]),
        ("common", [f"S{index}" for index in range(1, 9)]),
        ("unseen_holdout", [f"S{index}" for index in range(1, 9)]),
    ):
        try:
            loaded = runner.load_test_cases(groups, suite=suite_name)
        except (FileNotFoundError, ValueError):
            loaded = []
        for case in loaded:
            if case.get("id"):
                cases[str(case["id"])] = case
            if case.get("benchmark_id"):
                cases[str(case["benchmark_id"])] = case

    if args.suite:
        # "holdout" is the historical CLI spelling of the unseen_holdout suite.
        runner.active_suite = "unseen_holdout" if args.suite == "holdout" else args.suite
    elif any(str(record.get("case_id", "")).startswith("SMOKE-") for record in records):
        runner.active_suite = "smoke"
    elif any(str(record.get("case_id", "")).startswith("COMMON-") for record in records):
        runner.active_suite = "common"
    elif any(str(record.get("case_id", "")).startswith("HOLDOUT-") for record in records):
        runner.active_suite = "unseen_holdout"
    elif any(str(record.get("case_id", "")).startswith("CORE-") for record in records):
        runner.active_suite = "core"

    evaluator = runner.evaluator
    catalog_path = Path(config.catalog_path)
    catalog_meta = _load_catalog_meta(catalog_path)

    # Read original run metadata when available to preserve submission_mode / action_policy / routing_mode
    meta_path = args.source.parent / "run-metadata.json"
    run_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    submission_mode = str(run_meta.get("qwen_submission_mode") or "constrained")
    action_policy_mode = str(run_meta.get("action_policy_mode") or "D")
    routing_mode = run_meta.get("routing_mode")
    candidate_web = config.web_evidence_path_for_suite(runner.active_suite)
    web_fixture_path: Path | None = candidate_web if candidate_web.exists() else None

    results = []
    for record in records:
        if args.only_review_required and record.get("outcome") != "REVIEW_REQUIRED":
            results.append(_evaluation_from_dict(record))
        elif args.replay_production:
            results.append(
                asyncio.run(
                    _replay_record_async(
                        record,
                        cases[record["case_id"]],
                        evaluator,
                        args.run_id,
                        catalog_path=catalog_path,
                        web_evidence_path=web_fixture_path,
                        submission_mode=submission_mode,
                        action_policy_mode=action_policy_mode,
                        routing_mode=routing_mode,
                    )
                )
            )
        else:
            results.append(
                rescore_record(
                    record,
                    cases[record["case_id"]],
                    evaluator,
                    args.run_id,
                    catalog_meta=catalog_meta,
                )
            )
    output = runner.export_reports(results)
    print(f"Rescored {len(results)} results to {output}")


if __name__ == "__main__":
    main()
