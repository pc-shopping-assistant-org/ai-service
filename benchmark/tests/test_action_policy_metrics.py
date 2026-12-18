import httpx
import pytest

from benchmark.runner.action_policy_metrics import (
    action_policy_summary,
    action_turn_measurement,
)
from benchmark.runner.evaluator import TestCaseEvaluation as CaseEvaluation


def test_false_exclusion_counts_only_independently_required_eligible_actions():
    expected = {"tools": ["research_compatibility"], "tool_call_mode": "single"}
    schema = {
        "event": "action_schema",
        "tools": ["research_driver"],
        "controls": [],
        "schema_bytes": 80,
        "schema_tokens": 20,
        "token_estimator": "test",
    }
    offer = {
        "event": "action_offer",
        "eligible_tools": ["research_compatibility", "research_driver"],
        "tools": schema["tools"],
        "eligible_controls": [],
        "controls": [],
    }
    first = {"event": "model_response", "tool_calls": [{"name": "research_driver"}]}
    filtered = action_turn_measurement(expected, [offer, schema], [first], 15)
    ineligible = action_turn_measurement(expected, [schema], [first], 15)
    late = action_turn_measurement(
        expected | {"tool_call_mode": "sequential"}, [offer, schema], [first], 15
    )
    assert filtered["needed_actions_filtered"] == 1
    assert ineligible["eligible_required_actions"] == 0
    assert late == {"event": "action_measurement", "latency_ms": 15}
    result = CaseEvaluation(
        run_id="D",
        trace_id="trace",
        case_id="case",
        group="test",
        classification="LLM",
        model_name="scripted",
        outcome="PASS",
        passed=True,
        trace=[offer, schema, filtered, ineligible, {"event": "semantic_repair"}],
    )
    report = action_policy_summary([result], mode="D", model="scripted")
    assert report["false_exclusion_rate"] == 1
    assert report["first_tool_selection_accuracy"] == 0
    assert report["required_but_ineligible"] == 1
    assert report["mean_estimated_schema_tokens"] == 20
    assert report["semantic_repairs"] == 1 and report["routing_recoveries"] == 0


def test_router_is_metered_but_never_counts_as_the_first_tool_decision():
    expected = {"tools": ["search_catalog"], "tool_call_mode": "single"}
    schema = {
        "event": "action_schema",
        "tools": ["search_catalog", "get_product_details"],
        "controls": [],
        "schema_bytes": 50,
        "schema_tokens": 12,
    }
    router = {
        "event": "model_response",
        "structured_output": "TurnRoute",
        "usage": {"total_tokens": 15},
    }
    react = {"event": "model_response", "tool_calls": [{"name": "search_catalog"}]}
    measurement = action_turn_measurement(expected, [schema], [router, react], 20)
    row = CaseEvaluation(
        run_id="D",
        trace_id="trace",
        case_id="case",
        group="test",
        classification="LLM",
        model_name="fake",
        outcome="PASS",
        trace=[router, react, schema, measurement],
        usage={"total_tokens": 115},
    )
    summary = action_policy_summary([row], mode="D", model="fake")
    assert summary["routing_recall"] == summary["first_tool_selection_accuracy"] == 1
    assert summary["routing_precision"] == 0.5
    assert summary["router_tokens"] == 15
    assert summary["scenario_usage"][0]["provider_tokens"] == 115


@pytest.mark.asyncio
async def test_benchmark_transport_does_not_retry_router(monkeypatch):
    from ai_service.capabilities.assistant.react.action_policy import TurnRoute
    from benchmark.runner.production_runtime import BenchmarkNativeChatModel

    calls = []

    async def fail(client, url, **kwargs):
        calls.append(kwargs["json"])
        return httpx.Response(503, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx.AsyncClient, "post", fail)
    model = BenchmarkNativeChatModel(
        model_name="qwen",
        base_url="https://fake.invalid",
        api_key="",
        timeout=1,
        temperature=0,
        top_p=1,
        max_tokens=64,
    )
    with pytest.raises(httpx.HTTPStatusError):
        await model.with_structured_output(TurnRoute, method="json_schema").ainvoke(
            [("human", "Test")]
        )
    assert len(calls) == 1
    assert not model.events
    assert calls[0]["response_format"]["json_schema"]["name"] == "TurnRoute"


def _row(trace):
    return CaseEvaluation(
        run_id="D",
        trace_id="trace",
        case_id="case",
        group="test",
        classification="LLM",
        model_name="scripted",
        outcome="PASS",
        trace=trace,
    )


def test_repairs_are_counted_by_code_apart_from_routing_recovery():
    repair = {"event": "react_repair", "count": 1, "code": "MISSING_EVIDENCE"}
    trace = [
        {"event": "action_offer", "tools": ["a"], "eligible_tools": ["a"], "controls": []},
        repair,
        {
            "event": "action_offer",
            "tools": ["a"],
            "eligible_tools": ["a"],
            "controls": [],
            "widened": "missing_evidence_recovery",
        },
        {"event": "action_rejected", "reason": "NOT_OFFERED"},
        {"event": "routing_recovery", "action": "search_catalog"},
        {"event": "react_repair", "count": 2, "code": "INVALID_ACTION"},
        {"event": "react_repair", "count": 3, "code": "INVALID_ACTION"},
    ]
    report = action_policy_summary([_row(trace)], mode="D", model="scripted")
    assert report["react_repairs"] == 3
    assert report["validation_repairs"] == 2
    assert report["validation_repairs_by_code"] == {
        "MISSING_EVIDENCE": 1,
        "INVALID_ACTION": 1,
    }
    assert report["routing_recoveries"] == 1
    assert report["routing_recovery_repairs"] == 1
    assert report["offer_widenings"] == {"missing_evidence_recovery": 1}


def test_router_fallback_causes_keep_older_traces_readable():
    trace = [
        {"event": "turn_route", "fallback": True, "reason": "ExecutionFailed",
         "failure": "UPSTREAM_SERVER_ERROR", "status_code": 503, "latency_ms": 1},
        {"event": "turn_route", "fallback": True, "reason": "ExecutionFailed", "latency_ms": 1},
        {"event": "turn_route", "fallback": False, "reason": "classified", "latency_ms": 1},
    ]
    report = action_policy_summary([_row(trace)], mode="D", model="scripted")
    assert report["router_fallbacks"] == 2
    assert report["router_fallback_causes"] == {
        "ExecutionFailed:UPSTREAM_SERVER_ERROR:503": 1,
        "ExecutionFailed:-:-": 1,
    }
