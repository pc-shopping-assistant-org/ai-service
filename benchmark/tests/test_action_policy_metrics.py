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
