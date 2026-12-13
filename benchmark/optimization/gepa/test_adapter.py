"""The optimizer is real. Both model transports are offline doubles."""

import json
from time import monotonic

import pytest

from ai_service.capabilities.assistant.react.contracts import ToolName
from benchmark.runner.adapters.base import AdapterResponse, ModelToolCall

pytest.importorskip("gepa.core.adapter")

from .adapter import COMPONENT, SEED, Budget, BudgetExceeded, SelectionAdapter, request
from .dataset import TRAIN, VALIDATION, Example
from .feedback import argument_error, assess
from .optimize import optimize, preflight

IMPROVED = "Use catalog for store data and research for technical questions."


def test_arguments_distinguish_schema_category_and_capacity():
    def check(**args):
        return argument_error(
            VALIDATION[2],
            AdapterResponse(
                tool_calls=[ModelToolCall("lookup", "search_catalog", args)]
            ),
        )

    assert check(query="850W", category="POWER_SUPPLY") is None
    assert check(query="850W", category="GPU")
    assert check(query="750W", category="PSU")
    assert check(query="850W", invalid=True)


class Target:
    async def generate_turn(self, messages, tools):
        if IMPROVED not in messages[0]["content"]:
            return AdapterResponse()
        example = next(
            x for x in TRAIN + VALIDATION if x.message in messages[-1]["content"]
        )
        if example.expected == "RESPOND":
            return AdapterResponse(raw_text="Direct answer")
        return AdapterResponse(
            tool_calls=[ModelToolCall("first", example.expected.value, {})]
        )


class Reflection:
    async def generate_turn(self, messages, tools):
        assert tools is None
        assert "feedback" in messages[-1]["content"]
        assert all(x.message not in messages[-1]["content"] for x in VALIDATION)
        return AdapterResponse(raw_text=IMPROVED)


def test_selection_and_budget():
    preflight()
    adapter = SelectionAdapter(Target(), Reflection(), Budget(12, 13, monotonic() + 60))
    result = optimize(adapter)
    assert result.best_candidate == {COMPONENT: IMPROVED}
    # Correct tool, but the fake generated empty arguments for every tool.
    assert result.val_aggregate_scores == [0.0, 0.625]
    assert adapter.log[-1]["tool_arguments"] == 0
    assert adapter.budget.used == 13
    assert adapter.budget.evaluated == 12
    with pytest.raises(BudgetExceeded):
        adapter.budget.reserve(target=False)


def test_prompt_isolation():
    message = TRAIN[0].message
    old, tools = request(message, SEED)
    new, changed_tools = request(message, IMPROVED)
    assert old[1:] == new[1:] and tools == changed_tools
    assert old[0]["content"].replace(SEED, IMPROVED) == new[0]["content"]
    request(message, "é" * 125)
    with pytest.raises(ValueError):
        request(message, "é" * 125 + "x")


def test_reject_duplicate_before_inference_and_allow_stability_repeat():
    adapter = SelectionAdapter(Target(), Reflection(), Budget(16, 17, monotonic() + 60))
    candidate = {COMPONENT: SEED}
    observations = {COMPONENT: [{"feedback": "wrong tool"}]}
    assert adapter.propose_new_texts(candidate, observations, []) == {
        COMPONENT: IMPROVED
    }
    assert adapter.propose_new_texts(candidate, observations, []) == {}
    assert adapter.evaluate([TRAIN[0]], candidate).num_metric_calls == 1
    assert (
        adapter.evaluate([TRAIN[0]], candidate, capture_traces=True).num_metric_calls
        == 0
    )
    assert adapter.budget.evaluated == 1
    assert adapter.evaluate([TRAIN[0]], candidate, stability=True).num_metric_calls == 1
    assert adapter.budget.evaluated == 2


def test_schemas_and_production_category_resolution():
    def check(example, **args):
        response = AdapterResponse(
            tool_calls=[ModelToolCall("t", example.expected.value, args)]
        )
        return argument_error(example, response)

    for category in ("ssd", "Ổ cứng SSD"):
        assert check(TRAIN[-1], query="2TB", category=category) is None
    for category in ("HDD", "STORAGE", "unknown"):
        assert check(TRAIN[-1], query="2TB", category=category)
    assert check(VALIDATION[1], query="webcam", max_price=1000000) is None
    assert check(VALIDATION[1], query="webcam", category="WEBCAM", max_price=1000000)
    feedback = check(
        Example("Blender", ToolName.RESEARCH_WORKLOAD),
        workload="Blender",
        mode="REQUIREMENTS",
        max_sources=3,
    )
    assert "max_sources" in feedback and "3" in feedback and "maximum of 2" in feedback


def test_direct_answer_and_missing_tool_feedback():
    evaluator = SelectionAdapter(
        Target(), Reflection(), Budget(12, 13, monotonic() + 60)
    ).evaluator
    direct = AdapterResponse(raw_text="A general concept.")
    assert assess(evaluator, TRAIN[0], direct, set())[0] == 1
    assert assess(evaluator, TRAIN[0], AdapterResponse(), set())[0] == 0
    score, reason = assess(evaluator, TRAIN[3], direct, {"research_driver"})
    assert score == 0 and "research_driver" in reason and "catalog" not in reason
    tool = AdapterResponse(tool_calls=[ModelToolCall("x", "research_driver", {})])
    assert assess(evaluator, TRAIN[0], tool, {"research_driver"})[0] == 0


def test_semantic_failure_alone_triggers_gepa_reflection(monkeypatch):
    from . import optimize as experiment

    hardware = TRAIN[1]
    observations = []

    class HardwareTarget:
        async def generate_turn(self, messages, tools):
            assert "expected_arguments" not in json.dumps(messages)
            if hardware.message not in messages[-1]["content"]:
                return AdapterResponse(raw_text="Direct answer")
            model = (
                "Ryzen 7600" if IMPROVED in messages[0]["content"] else "Ryzen 7 600"
            )
            return AdapterResponse(
                tool_calls=[
                    ModelToolCall(
                        "research",
                        "research_hardware",
                        {"model": model, "focus": "OFFICIAL_SPECS"},
                    )
                ]
            )

    class Recorder(Reflection):
        async def generate_turn(self, messages, tools):
            observations.extend(json.loads(messages[-1]["content"])["observations"])
            return await super().generate_turn(messages, tools)

    monkeypatch.setattr(experiment, "TRAIN", TRAIN[:2])
    monkeypatch.setattr(experiment, "VALIDATION", VALIDATION[:1])
    adapter = SelectionAdapter(
        HardwareTarget(), Recorder(), Budget(6, 7, monotonic() + 15)
    )
    experiment.optimize(adapter)
    assert len(observations) == 2
    row = next(o for o in observations if o["input"] == hardware.message)
    assert row["tool_selection"] == 1 and row["tool_arguments"] == 0
    assert row["arguments"][0]["model"] == "Ryzen 7 600"
    assert "Ryzen 7600" in row["expected_arguments"]["model"]
    assert "Ryzen 7600" in row["feedback"] and "Ryzen 7 600" in row["feedback"]
    assert [t["score"] for t in adapter.log if t["input"] == hardware.message] == [
        0.5,
        1.0,
    ]


def test_research_labels_validate_subject_focus_and_unrequested_constraints():
    def check(example, **params):
        return argument_error(
            example,
            AdapterResponse(
                tool_calls=[ModelToolCall("1", example.expected.value, params)]
            ),
        )

    assert check(TRAIN[1], model="AMD Ryzen 5 7600", focus="OFFICIAL_SPECS") is None
    assert check(TRAIN[1], model="Ryzen 7600X", focus="OFFICIAL_SPECS")
    assert check(TRAIN[1], model="Ryzen 7600", focus="GENERAL")
    assert check(TRAIN[3], component_name="RX6600") is None
    assert check(TRAIN[3], component_name="RX 6600", operating_system="Windows 10")
    assert check(TRAIN[3], component_name="RX 6600 XT")
    pair = Example(
        "fit",
        ToolName.RESEARCH_COMPATIBILITY,
        expected_arguments={"part_a": "Ryzen 7600", "part_b": "B650"},
    )
    assert check(pair, part_a="B650", part_b="Ryzen 7600") is None
    assert check(pair, part_a="B650", part_b="Ryzen 7700")
    workload = Example(
        "requirements",
        ToolName.RESEARCH_WORKLOAD,
        expected_arguments={"workload": "Blender", "mode": "REQUIREMENTS"},
    )
    assert check(workload, workload="Blender", mode="REQUIREMENTS") is None
    assert check(workload, workload="Valorant", mode="REQUIREMENTS")
    assert check(workload, workload="Blender", mode="BENCHMARK", hardware=["RTX 3070"])


def test_three_duplicate_reflections_stop_without_child_requests():
    adapter = SelectionAdapter(Target(), Reflection(), Budget(36, 44, monotonic() + 60))
    adapter.seen.add(IMPROVED.casefold())
    result = optimize(adapter)
    assert adapter.consecutive_duplicates == 3
    assert len(result.candidates) == 1
    assert all(row["instruction"] == SEED for row in adapter.log)


def test_cache_accounts_for_tools_input_and_model_config():
    target = Target()
    adapter = SelectionAdapter(target, Reflection(), Budget(12, 13, monotonic() + 60))
    key = adapter.cache_key(SEED, ["first"], ["a"])
    assert key != adapter.cache_key(SEED, ["other"], ["a"])
    assert key != adapter.cache_key(SEED, ["first"], ["b"])
    target.kwargs = {"temperature": 0.1}
    assert key != adapter.cache_key(SEED, ["first"], ["a"])


def test_wrong_source_and_extra_tools_fail_even_if_catalog_was_called():
    adapter = SelectionAdapter(Target(), Reflection(), Budget(16, 17, monotonic() + 60))
    response = AdapterResponse(
        tool_calls=[ModelToolCall("web", "research_hardware", {})]
    )
    offered = {"research_hardware", "search_catalog"}
    assert assess(adapter.evaluator, TRAIN[-1], response, offered)[0] == 0
    response.tool_calls.append(ModelToolCall("shop", "search_catalog", {}))
    assert assess(adapter.evaluator, TRAIN[-1], response, offered)[0] == 0


def test_provider_failure_is_not_a_bad_prompt():
    adapter = SelectionAdapter(Target(), Reflection(), Budget(16, 17, monotonic() + 60))
    with pytest.raises(RuntimeError):
        assess(
            adapter.evaluator,
            TRAIN[0],
            AdapterResponse(provider_error=True),
            {"search_catalog"},
        )
    with pytest.raises(BudgetExceeded):
        Budget(1, 1, monotonic() - 1).reserve(target=True)
