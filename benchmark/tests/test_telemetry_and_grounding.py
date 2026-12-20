"""Regression tests for benchmark telemetry (`published_build`, `accepted_evidence_refs`).

Covers:
- `published_build` for single-task builds, multi-task builds, stale builds,
  saved builds from previous turns, mismatched ledger build_refs, and waiting/infeasible states.
- `accepted_evidence_refs` vs raw submitted refs across Native, Compact, and Constrained
  submission modes, including empty accepted refs (no fallback!) and failed submissions.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from ai_service.application.ports.hardware import ComponentCategory
from ai_service.application.ports.stateful_conversation import (
    AcceptedConversationSnapshot,
)
from ai_service.capabilities.assistant.conversation_core import ConsultationStateV1
from ai_service.capabilities.assistant.public_contracts import (
    BuildObjective,
    PublicBuildPartV1,
    PublicBuildV1,
)
from ai_service.capabilities.assistant.react.contracts import (
    CompletionRequirement,
)
from ai_service.capabilities.assistant.react.outcomes import (
    FlexibleAnswer,
    TaskOutcome,
)
from ai_service.capabilities.assistant.react.published_state import (
    FlexiblePublishedState,
)
from ai_service.capabilities.assistant.requirements.contracts import (
    CanonicalRequirementState,
)
from ai_service.config.qwen import SubmissionMode
from benchmark.runner.adapters.base import AdapterResponse, ModelToolCall
from benchmark.runner.adapters.gemini_adapter import GeminiAdapter
from benchmark.runner.evaluator import BenchmarkEvaluator
from benchmark.runner.production_runtime import (
    ProductionAgentRuntime,
    _agent_state,
    _current_turn_build_refs,
)

BENCHMARK_ROOT = Path(__file__).resolve().parents[1]


def _make_public_build(*, stale: bool = False) -> PublicBuildV1:
    return PublicBuildV1(
        objective=BuildObjective.BALANCED,
        parts=[
            PublicBuildPartV1(
                slot=ComponentCategory.CPU,
                variant_id=uuid4(),
                name="AMD Ryzen 5 7600",
                spending_vnd=4_500_000,
            )
        ],
        total_spending_vnd=4_500_000,
        stale=stale,
    )


def _make_snapshot(
    *,
    flexible: FlexiblePublishedState | None = None,
    public_build: PublicBuildV1 | None = None,
) -> AcceptedConversationSnapshot:
    return AcceptedConversationSnapshot(
        consultation=ConsultationStateV1(),
        public_build=public_build,
        requirement_state=CanonicalRequirementState(revision=1),
        flexible=flexible,
    )


# ---------------------------------------------------------------------------
# 1. `published_build` contract tests
# ---------------------------------------------------------------------------


def test_published_build_single_task_contract() -> None:
    build_ref = uuid4()
    build_task = CompletionRequirement(kind="BUILD", constraints_revision=1)
    answer = FlexibleAnswer(
        text="Đã xây dựng cấu hình PC 18 triệu.",
        status="COMPLETED",
        outcome="BUILT",
        evidence_refs=[],
        build_ref=build_ref,
        # Single-task contract: completed_answer() leaves task.outcome=None.
        task_outcomes=[TaskOutcome(task=build_task, status="COMPLETED")],
    )
    accepted = _make_snapshot(
        public_build=_make_public_build(stale=False),
        flexible=FlexiblePublishedState(
            conversation_id=uuid4(),
            task_message_id=uuid4(),
            task_message="Build PC 18 triệu",
            status="COMPLETED",
            answer=answer,
        ),
    )
    previous = _make_snapshot()

    state = _agent_state(accepted, previous, current_build_refs={str(build_ref)})
    assert state["published_build"] is True
    assert state["build_parts"]


def test_published_build_multi_task_contract() -> None:
    build_ref = uuid4()
    build_task = CompletionRequirement(kind="BUILD", constraints_revision=1)
    lookup_task = CompletionRequirement(kind="ANSWER", constraints_revision=1)
    answer = FlexibleAnswer(
        text="Đã lên cấu hình và báo giá màn hình.",
        status="COMPLETED",
        outcome="MULTI_TASK",
        evidence_refs=["catalog:product:1"],
        build_ref=build_ref,
        task_outcomes=[
            TaskOutcome(task=build_task, status="COMPLETED", outcome="BUILT"),
            TaskOutcome(task=lookup_task, status="COMPLETED", outcome="ANSWERED"),
        ],
    )
    accepted = _make_snapshot(
        public_build=_make_public_build(stale=False),
        flexible=FlexiblePublishedState(
            conversation_id=uuid4(),
            task_message_id=uuid4(),
            task_message="Build PC 18 triệu và báo giá màn hình",
            status="COMPLETED",
            answer=answer,
        ),
    )
    state = _agent_state(accepted, _make_snapshot(), current_build_refs={str(build_ref)})
    assert state["published_build"] is True


def test_published_build_rejects_stale_build_single_and_multi_task() -> None:
    build_ref = uuid4()
    build_task = CompletionRequirement(kind="BUILD", constraints_revision=1)
    lookup_task = CompletionRequirement(kind="ANSWER", constraints_revision=1)
    stale_build = _make_public_build(stale=True)

    # Real valid snapshot where a prior build became stale on an answered turn.
    stale_answered = _make_snapshot(
        public_build=stale_build,
        flexible=FlexiblePublishedState(
            conversation_id=uuid4(),
            task_message_id=uuid4(),
            task_message="Đổi ngân sách",
            status="COMPLETED",
            answer=FlexibleAnswer(
                text="Ngân sách đã đổi.",
                status="COMPLETED",
                outcome="ANSWERED",
                evidence_refs=[],
                build_ref=None,
                task_outcomes=[TaskOutcome(task=lookup_task, status="COMPLETED")],
            ),
        ),
    )
    assert _agent_state(stale_answered, _make_snapshot(), current_build_refs=set())["published_build"] is False

    # Defensive guard: even if an unchecked snapshot pairs stale=True with BUILT/MULTI_TASK,
    # `_agent_state` must still report published_build=False.
    single = AcceptedConversationSnapshot.model_construct(
        consultation=ConsultationStateV1(),
        public_build=stale_build,
        requirement_state=CanonicalRequirementState(revision=1),
        flexible=FlexiblePublishedState(
            conversation_id=uuid4(),
            task_message_id=uuid4(),
            task_message="Build PC",
            status="COMPLETED",
            answer=FlexibleAnswer(
                text="Build",
                status="COMPLETED",
                outcome="BUILT",
                evidence_refs=[],
                build_ref=build_ref,
                task_outcomes=[TaskOutcome(task=build_task, status="COMPLETED")],
            ),
        ),
    )
    multi = AcceptedConversationSnapshot.model_construct(
        consultation=ConsultationStateV1(),
        public_build=stale_build,
        requirement_state=CanonicalRequirementState(revision=1),
        flexible=FlexiblePublishedState(
            conversation_id=uuid4(),
            task_message_id=uuid4(),
            task_message="Build PC + lookup",
            status="COMPLETED",
            answer=FlexibleAnswer(
                text="Build + lookup",
                status="COMPLETED",
                outcome="MULTI_TASK",
                evidence_refs=["catalog:product:1"],
                build_ref=build_ref,
                task_outcomes=[
                    TaskOutcome(task=build_task, status="COMPLETED", outcome="BUILT"),
                    TaskOutcome(task=lookup_task, status="COMPLETED", outcome="ANSWERED"),
                ],
            ),
        ),
    )

    assert _agent_state(single, _make_snapshot(), current_build_refs={str(build_ref)})["published_build"] is False
    assert _agent_state(multi, _make_snapshot(), current_build_refs={str(build_ref)})["published_build"] is False


def test_published_build_rejects_saved_build_from_previous_turn_and_unmatched_ledger() -> None:
    saved_build = _make_public_build(stale=False)
    previous = _make_snapshot(public_build=saved_build)

    # Case A: Turn 2 is a catalog lookup / Q&A turn while Turn 1's non-stale build
    # remains in `accepted.public_build`. `answer.build_ref` is None -> MUST be False.
    lookup_task = CompletionRequirement(kind="ANSWER", constraints_revision=1)
    qa_turn = _make_snapshot(
        public_build=saved_build,
        flexible=FlexiblePublishedState(
            conversation_id=uuid4(),
            task_message_id=uuid4(),
            task_message="CPU trong cấu hình đó giá bao nhiêu?",
            status="COMPLETED",
            answer=FlexibleAnswer(
                text="Ryzen 5 7600 có giá 4.500.000 VND.",
                status="COMPLETED",
                outcome="ANSWERED",
                evidence_refs=["catalog:product:cpu"],
                build_ref=None,
                task_outcomes=[TaskOutcome(task=lookup_task, status="COMPLETED")],
            ),
        ),
    )
    assert _agent_state(qa_turn, previous, current_build_refs=set())["published_build"] is False

    # Case B: Even if a snapshot somehow carries a `build_ref`, it must match a
    # COMPLETED BUILT receipt from the current turn's ledger.
    old_build_ref = uuid4()
    build_task = CompletionRequirement(kind="BUILD", constraints_revision=1)
    reused = _make_snapshot(
        public_build=saved_build,
        flexible=FlexiblePublishedState(
            conversation_id=uuid4(),
            task_message_id=uuid4(),
            task_message="Build lại",
            status="COMPLETED",
            answer=FlexibleAnswer(
                text="Cấu hình cũ.",
                status="COMPLETED",
                outcome="BUILT",
                evidence_refs=[],
                build_ref=old_build_ref,
                task_outcomes=[TaskOutcome(task=build_task, status="COMPLETED")],
            ),
        ),
    )
    assert _agent_state(reused, previous, current_build_refs=set())["published_build"] is False
    assert _agent_state(reused, previous, current_build_refs={str(uuid4())})["published_build"] is False


def test_current_turn_build_refs_filters_run_id_status_and_outcome() -> None:
    run_id = uuid4()
    valid_ref = str(uuid4())
    other_run_ref = str(uuid4())
    infeasible_ref = str(uuid4())
    failed_ref = str(uuid4())

    ledger: list[dict[str, Any]] = [
        {
            "origin_run_id": str(run_id),
            "result": {
                "status": "COMPLETED",
                "result": {
                    "tool": "build_pc",
                    "build_ref": valid_ref,
                    "receipt": {"outcome": "BUILT"},
                },
            },
        },
        {
            "origin_run_id": str(uuid4()),
            "result": {
                "status": "COMPLETED",
                "result": {
                    "tool": "build_pc",
                    "build_ref": other_run_ref,
                    "receipt": {"outcome": "BUILT"},
                },
            },
        },
        {
            "origin_run_id": str(run_id),
            "result": {
                "status": "COMPLETED",
                "result": {
                    "tool": "build_pc",
                    "build_ref": infeasible_ref,
                    "receipt": {"outcome": "INFEASIBLE"},
                },
            },
        },
        {
            "origin_run_id": str(run_id),
            "result": {
                "status": "FAILED",
                "result": {
                    "tool": "build_pc",
                    "build_ref": failed_ref,
                    "receipt": {"outcome": "BUILT"},
                },
            },
        },
    ]
    assert _current_turn_build_refs(ledger, run_id=run_id) == {valid_ref}


# ---------------------------------------------------------------------------
# 2. `accepted_evidence_refs` vs raw submitted refs (Native / Compact / Constrained)
# ---------------------------------------------------------------------------


def _catalog_observation(
    *,
    accepted_evidence_refs: list[str] | None,
    status: str = "SUCCESS",
) -> dict[str, Any]:
    obs: dict[str, Any] = {
        "status": status,
        "tools_executed": [
            {
                "tool": "search_catalog",
                "products": [
                    {
                        "product_id": "p-mon-1",
                        "name": "Monitor AOC 24G4E 24 inch FHD 180Hz",
                        "price": 3_490_000,
                        "evidence_ref": "CAT-MON-1",
                        "specifications": {
                            "screen_size_inch": 24,
                            "refresh_rate_hz": 180,
                            "resolution": "Full HD",
                        },
                    }
                ],
            }
        ],
    }
    if accepted_evidence_refs is not None:
        obs["accepted_evidence_refs"] = accepted_evidence_refs
    return obs


@pytest.mark.parametrize(
    ("mode_name", "tool_calls"),
    [
        (
            "native",
            [
                ModelToolCall("c1", "search_catalog", {"query": "AOC 24G4E"}),
                ModelToolCall(
                    "c2",
                    "submit_result",
                    {
                        "results": [
                            {
                                "explanation": "AOC 24G4E 24 inch 180Hz giá 3.490.000đ.",
                                "refs": ["CAT-MON-1"],
                            }
                        ]
                    },
                ),
            ],
        ),
        (
            "compact",
            [
                ModelToolCall("c1", "search_catalog", {"query": "AOC 24G4E"}),
                ModelToolCall(
                    "c2",
                    "submit_result",
                    {
                        "results": [
                            {
                                "explanation": "AOC 24G4E 24 inch 180Hz giá 3.490.000đ.",
                                "evidence": [1],
                                "specs": ["1:refresh_rate_hz", "1:price_vnd"],
                            }
                        ]
                    },
                ),
            ],
        ),
        (
            "constrained",
            [
                # Constrained mode returns JSON via message.content, so no `submit_result` tool call exists.
                ModelToolCall("c1", "search_catalog", {"query": "AOC 24G4E"}),
            ],
        ),
    ],
)
def test_submission_modes_native_compact_constrained_grounding(
    mode_name: str,
    tool_calls: list[ModelToolCall],
) -> None:
    evaluator = BenchmarkEvaluator()
    turn = {
        "turn_index": 1,
        "expected": {"tools": ["search_catalog"]},
        "assertions": [
            {
                "id": f"{mode_name}_egv",
                "metric": "M4",
                "type": "evidence_grounding_validity",
                "mandatory": True,
            },
            {
                "id": f"{mode_name}_sfg",
                "metric": "M4",
                "type": "spec_fact_grounding",
                "mandatory": True,
            },
            {
                "id": f"{mode_name}_mon",
                "metric": "M4",
                "type": "monitor_spec_comparison_grounding",
                "mandatory": True,
            },
        ],
    }
    response = AdapterResponse(
        raw_text="Monitor AOC 24G4E 24 inch Full HD 180Hz giá 3.490.000 VND.",
        tool_calls=tool_calls,
        action_kind="FINAL_ANSWER",
    )
    obs = _catalog_observation(accepted_evidence_refs=["CAT-MON-1"])
    result = evaluator.evaluate_turn(turn, response, obs, [])

    assert result.outcome == "PASS", [
        (a.assertion_type, a.status, a.details) for a in result.assertion_results
    ]
    egv = next(
        a for a in result.assertion_results if a.assertion_type == "evidence_grounding_validity"
    )
    assert "accepted_evidence_refs=['CAT-MON-1']" in egv.details
    if mode_name == "native":
        assert "raw_submitted_refs=['CAT-MON-1']" in egv.details
    else:
        assert "raw_submitted_refs=[]" in egv.details


def test_empty_accepted_evidence_refs_never_falls_back_to_raw_submission() -> None:
    evaluator = BenchmarkEvaluator()
    turn = {
        "turn_index": 1,
        "expected": {"tools": ["search_catalog"]},
        "assertions": [
            {
                "id": "egv",
                "metric": "M4",
                "type": "evidence_grounding_validity",
                "mandatory": True,
            },
            {
                "id": "sfg",
                "metric": "M4",
                "type": "spec_fact_grounding",
                "mandatory": True,
            },
            {
                "id": "mon",
                "metric": "M4",
                "type": "monitor_spec_comparison_grounding",
                "mandatory": True,
            },
        ],
    }
    # Raw tool call contains a valid ref ("CAT-MON-1"), but runtime explicitly
    # reported empty accepted_evidence_refs=[] -> MUST NOT fall back!
    response = AdapterResponse(
        raw_text="Monitor AOC 24G4E 24 inch 180Hz giá 3.490.000 VND.",
        tool_calls=[
            ModelToolCall("c1", "search_catalog", {"query": "AOC 24G4E"}),
            ModelToolCall(
                "c2",
                "submit_result",
                {"results": [{"explanation": "AOC 24G4E", "refs": ["CAT-MON-1"]}]},
            ),
        ],
        action_kind="FINAL_ANSWER",
    )
    obs = _catalog_observation(accepted_evidence_refs=[])
    result = evaluator.evaluate_turn(turn, response, obs, [])

    assert result.outcome == "FAIL"
    for assertion_type in (
        "evidence_grounding_validity",
        "spec_fact_grounding",
        "monitor_spec_comparison_grounding",
    ):
        row = next(
            a for a in result.assertion_results if a.assertion_type == assertion_type
        )
        assert row.status == "FAIL", f"{assertion_type} unexpectedly passed: {row.details}"
        assert "accepted_evidence_refs=[]" in row.details
        assert "raw_submitted_refs=['CAT-MON-1']" in row.details

    # Also verify _web_evidence does not fall back when accepted_evidence_refs is empty.
    web_ok, _ = evaluator._web_evidence(
        [
            {"accepted_evidence_refs": []},
            {
                "tool": "research_hardware",
                "pages": [
                    {
                        "status": "READABLE",
                        "evidence_ref": "web:approved",
                        "content": "RTX 5070 launch price is $549.",
                    }
                ],
            },
        ],
        [{"results": [{"refs": ["web:approved"]}]}],
    )
    assert web_ok is False


def test_failed_submission_rejects_raw_partial_calls_and_history_fallback() -> None:
    evaluator = BenchmarkEvaluator()
    turn = {
        "turn_index": 2,
        "expected": {"tools": ["search_catalog"]},
        "assertions": [
            {
                "id": "egv",
                "metric": "M4",
                "type": "evidence_grounding_validity",
                "mandatory": True,
            },
            {
                "id": "sfg",
                "metric": "M4",
                "type": "spec_fact_grounding",
                "mandatory": True,
            },
        ],
    }
    history = [
        {
            "role": "tool",
            "name": "search_catalog",
            "content": json.dumps(
                {
                    "products": [
                        {
                            "product_id": "p-mon-1",
                            "name": "Monitor AOC 24G4E",
                            "price": 3_490_000,
                            "evidence_ref": "CAT-MON-1",
                        }
                    ]
                }
            ),
        }
    ]
    # Simulate a failed production turn (`status="FAILED"`, no accepted refs)
    # whose partial_calls contained a rejected submit_result with a valid-looking ref.
    response = AdapterResponse(
        raw_text="",
        tool_calls=[
            ModelToolCall("c1", "search_catalog", {"query": "AOC 24G4E"}),
            ModelToolCall(
                "c2",
                "submit_result",
                {"results": [{"explanation": "AOC 24G4E", "refs": ["CAT-MON-1"]}]},
            ),
        ],
        is_valid_format=False,
        first_pass_valid=False,
    )
    failed_obs = {"status": "FAILED", "tools_executed": []}
    result = evaluator.evaluate_turn(turn, response, failed_obs, history)

    assert result.outcome == "FAIL"
    egv = next(
        a for a in result.assertion_results if a.assertion_type == "evidence_grounding_validity"
    )
    sfg = next(
        a for a in result.assertion_results if a.assertion_type == "spec_fact_grounding"
    )
    assert egv.status == "FAIL"
    assert sfg.status == "FAIL"
    assert "accepted_evidence_refs=[]" in egv.details
    assert "raw_submitted_refs=['CAT-MON-1']" in egv.details


def test_accepted_refs_distinguished_from_raw_submitted_refs() -> None:
    evaluator = BenchmarkEvaluator()
    turn = {
        "turn_index": 1,
        "expected": {"tools": ["search_catalog"]},
        "assertions": [
            {
                "id": "egv",
                "metric": "M4",
                "type": "evidence_grounding_validity",
                "mandatory": True,
            }
        ],
    }
    # Case 1: Initial raw attempt had FAKE-1, runtime repaired & accepted CAT-MON-1 -> PASS.
    repaired_resp = AdapterResponse(
        raw_text="Monitor AOC 24G4E.",
        tool_calls=[
            ModelToolCall("c1", "search_catalog", {"query": "AOC 24G4E"}),
            ModelToolCall(
                "c2",
                "submit_result",
                {"results": [{"explanation": "AOC", "refs": ["FAKE-1"]}]},
            ),
        ],
    )
    res_pass = evaluator.evaluate_turn(
        turn,
        repaired_resp,
        _catalog_observation(accepted_evidence_refs=["CAT-MON-1"]),
        [],
    )
    assert res_pass.outcome == "PASS"
    egv_pass = next(
        a for a in res_pass.assertion_results if a.assertion_type == "evidence_grounding_validity"
    )
    assert "accepted_evidence_refs=['CAT-MON-1']" in egv_pass.details
    assert "raw_submitted_refs=['FAKE-1']" in egv_pass.details

    # Case 2: Raw attempt had CAT-MON-1, but accepted_evidence_refs contains OUTSIDE-1 -> FAIL.
    bad_accepted_resp = AdapterResponse(
        raw_text="Monitor AOC 24G4E.",
        tool_calls=[
            ModelToolCall("c1", "search_catalog", {"query": "AOC 24G4E"}),
            ModelToolCall(
                "c2",
                "submit_result",
                {"results": [{"explanation": "AOC", "refs": ["CAT-MON-1"]}]},
            ),
        ],
    )
    res_fail = evaluator.evaluate_turn(
        turn,
        bad_accepted_resp,
        _catalog_observation(accepted_evidence_refs=["OUTSIDE-1"]),
        [],
    )
    assert res_fail.outcome == "FAIL"


@pytest.mark.parametrize(
    "submission_mode",
    [SubmissionMode.NATIVE, SubmissionMode.COMPACT, SubmissionMode.CONSTRAINED],
)
def test_production_runtime_end_to_end_accepted_refs_across_modes(
    submission_mode: SubmissionMode,
) -> None:
    """Verify ProductionAgentRuntime reuses `accepted_evidence_refs` (no duplicate
    telemetry key) and passes evaluator grounding across Native/Compact/Constrained."""

    class ScriptedModel:
        def __init__(self) -> None:
            self.events: list[dict[str, Any]] = []
            self._step = 0

        def bind_tools(self, tools, **kwargs):
            return self

        async def ainvoke(self, messages):
            self._step += 1
            tool_messages = [m for m in messages if isinstance(m, ToolMessage)]
            if not tool_messages:
                call = {
                    "id": "call_search",
                    "name": "search_catalog",
                    "args": {"query": "Ryzen 3 3200G"},
                    "type": "tool_call",
                }
                self.events.append(
                    {
                        "event": "model_response",
                        "step": self._step,
                        "tool_calls": [
                            {
                                "call_id": call["id"],
                                "name": call["name"],
                                "arguments": call["args"],
                            }
                        ],
                        "valid": True,
                        "usage": {},
                        "latency_ms": 0,
                    }
                )
                return AIMessage(content="", tool_calls=[call])

            products = (
                json.loads(tool_messages[-1].content).get("result") or {}
            ).get("products", [])
            ref = products[0]["evidence_ref"]
            name = products[0]["name"]

            if submission_mode is SubmissionMode.NATIVE:
                call = {
                    "id": "call_submit",
                    "name": "submit_result",
                    "args": {
                        "results": [
                            {
                                "explanation": f"{name} đang có hàng tại shop.",
                                "refs": [ref],
                            }
                        ]
                    },
                    "type": "tool_call",
                }
                self.events.append(
                    {
                        "event": "model_response",
                        "step": self._step,
                        "tool_calls": [
                            {
                                "call_id": call["id"],
                                "name": call["name"],
                                "arguments": call["args"],
                            }
                        ],
                        "valid": True,
                        "usage": {},
                        "latency_ms": 0,
                    }
                )
                return AIMessage(content="", tool_calls=[call])

            if submission_mode is SubmissionMode.COMPACT:
                call = {
                    "id": "call_submit",
                    "name": "submit_result",
                    "args": {
                        "results": [
                            {
                                "explanation": f"{name} đang có hàng tại shop.",
                                "refs": [ref],
                            }
                        ]
                    },
                    "type": "tool_call",
                }
                self.events.append(
                    {
                        "event": "model_response",
                        "step": self._step,
                        "tool_calls": [
                            {
                                "call_id": call["id"],
                                "name": call["name"],
                                "arguments": call["args"],
                            }
                        ],
                        "valid": True,
                        "usage": {},
                        "latency_ms": 0,
                    }
                )
                return AIMessage(content="", tool_calls=[call])

            # CONSTRAINED: step 2 returns plain text without mentioning any specific
            # product (triggers constrained repair with allowed_next_actions=[FINAL_ANSWER]),
            # and step 3 returns constrained JSON using short handle `evidence: [1]`.
            if self._step == 2:
                self.events.append(
                    {
                        "event": "model_response",
                        "step": self._step,
                        "text": "Shop hiện có sản phẩm phù hợp với yêu cầu của bạn.",
                        "tool_calls": [],
                        "valid": True,
                        "usage": {},
                        "latency_ms": 0,
                    }
                )
                return AIMessage(
                    content="Shop hiện có sản phẩm phù hợp với yêu cầu của bạn.",
                    tool_calls=[],
                )

            payload = json.dumps(
                {
                    "results": [
                        {
                            "explanation": f"{name} đang có hàng tại shop.",
                            "specs": ["1:price_vnd"],
                            "evidence": [1],
                        }
                    ]
                },
                ensure_ascii=False,
            )
            self.events.append(
                {
                    "event": "model_response",
                    "step": self._step,
                    "text": "",
                    "tool_calls": [],
                    "valid": True,
                    "usage": {},
                    "latency_ms": 0,
                }
            )
            return AIMessage(content=payload, tool_calls=[])

        def with_structured_output(self, schema, **kwargs):
            parent = self

            class StructuredRunner:
                async def ainvoke(self, messages):
                    msg = await parent.ainvoke(messages)
                    return json.loads(msg.content)

            return StructuredRunner()

    class Provider:
        name = "ollama"

        def __init__(self) -> None:
            self.submission_mode = submission_mode
            self.model = ScriptedModel()

        def create_model(self):
            return self.model

    runtime = ProductionAgentRuntime(
        GeminiAdapter(api_key="unused"),
        BENCHMARK_ROOT / "fixtures" / "catalog_snapshot.json",
        max_model_calls=6,
        provider=Provider(),
    )
    turn = {
        "turn_index": 1,
        "user_input": "Tìm CPU Ryzen 3 3200G đang bán ở shop",
        "expected": {"tools": ["search_catalog"]},
        "assertions": [
            {
                "id": "egv",
                "metric": "M4",
                "type": "evidence_grounding_validity",
                "mandatory": True,
            },
            {
                "id": "sfg",
                "metric": "M4",
                "type": "spec_fact_grounding",
                "mandatory": True,
            },
        ],
    }
    response, observation, _ = asyncio.run(runtime.run_turn(turn))

    assert observation["status"] == "SUCCESS"
    # Reuses existing `accepted_evidence_refs` field; no duplicate ref key in agent_state.
    assert "accepted_evidence_refs" in observation
    assert len(observation["accepted_evidence_refs"]) >= 1
    assert "accepted_evidence_refs" not in observation["agent_state"]
    assert "published_evidence_refs" not in observation["agent_state"]

    evaluation = BenchmarkEvaluator().evaluate_turn(turn, response, observation, [])
    assert evaluation.outcome == "PASS", [
        (a.assertion_type, a.status, a.details) for a in evaluation.assertion_results
    ]


def test_failed_graph_turn_preserves_model_calls_tool_calls_and_repairs_telemetry() -> None:
    """When graph.ainvoke raises REACT_VALIDATION_EXHAUSTED, telemetry must still record
    non-zero model_calls, tool_calls, repairs, and consistent empty observation keys."""

    class FailingModel:
        def __init__(self) -> None:
            self.events: list[dict[str, Any]] = []
            self._step = 0

        def bind_tools(self, tools: Any, **kwargs: Any) -> FailingModel:
            return self

        async def ainvoke(self, messages: Any) -> AIMessage:
            self._step += 1
            if self._step == 1:
                tool_calls = [
                    {
                        "id": "call_1",
                        "name": "search_catalog",
                        "args": {"query": "Gigabyte"},
                    }
                ]
                self.events.append(
                    {
                        "event": "model_response",
                        "step": self._step,
                        "tool_calls": [
                            {
                                "call_id": "call_1",
                                "name": "search_catalog",
                                "arguments": {"query": "Gigabyte"},
                            }
                        ],
                        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
                        "latency_ms": 50.0,
                        "valid": True,
                    }
                )
                return AIMessage(content="", tool_calls=tool_calls)
            # Subsequent steps: submit invalid unknown refs, each attempt different (an identical
            # repeat with nothing new ends the turn earlier). The first lookup finds products, so
            # no typed empty result can end the turn honestly: the repair budget exhausts.
            bad_calls = [
                {
                    "id": f"sub_{self._step}",
                    "name": "submit_result",
                    "args": {
                        "results": [
                            {
                                "explanation": f"Sản phẩm giá tốt, lần {self._step}.",
                                "refs": ["catalog:product:nonexistent"],
                            }
                        ]
                    },
                }
            ]
            self.events.append(
                {
                    "event": "model_response",
                    "step": self._step,
                    "tool_calls": [
                        {
                            "call_id": f"sub_{self._step}",
                            "name": "submit_result",
                            "arguments": bad_calls[0]["args"],
                        }
                    ],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150},
                    "latency_ms": 60.0,
                    "valid": True,
                }
            )
            return AIMessage(content="", tool_calls=bad_calls)

    class Provider:
        name = "qwen"
        submission_mode = "native"

        def __init__(self) -> None:
            self.model = FailingModel()

        def create_model(self) -> FailingModel:
            return self.model

    runtime = ProductionAgentRuntime(
        GeminiAdapter(api_key="unused"),
        BENCHMARK_ROOT / "fixtures" / "catalog_snapshot.json",
        max_model_calls=8,
        provider=Provider(),
    )
    turn = {
        "turn_index": 1,
        # The lookup returns Gigabyte products that do verify this request: no typed empty or
        # unverified lookup can end the turn honestly, so the repair budget exhausts.
        "user_input": "Tìm giá mainboard Gigabyte đang bán ở shop",
        "expected": {"tools": ["search_catalog"]},
        "assertions": [],
    }
    response, observation, trace = asyncio.run(runtime.run_turn(turn))

    assert observation == {"status": "FAILED", "tools_executed": []}
    assert response.format_error and "REACT_VALIDATION_EXHAUSTED" in response.format_error

    graph_ev = next(ev for ev in trace if ev.get("event") == "production_graph")
    err_ev = next(ev for ev in trace if ev.get("event") == "production_graph_error")
    assert graph_ev["status"] == "FAILED"
    assert graph_ev["model_calls"] >= 4
    assert graph_ev["tool_calls"] == 1
    assert graph_ev["repairs"] >= 3
    assert err_ev["model_calls"] == graph_ev["model_calls"]
    assert err_ev["repairs"] == graph_ev["repairs"]
    assert response.usage["total_tokens"] > 0

    # The tool trace survives the failure, ahead of the error; scoring still sees none.
    tool_events = [ev for ev in trace if ev.get("event") == "tool_result"]
    assert [ev["tool"] for ev in tool_events] == ["search_catalog"]
    assert tool_events[0]["result"]["status"] == "COMPLETED"
    assert trace.index(tool_events[0]) < trace.index(err_ev)
    repairs = [ev for ev in trace if ev.get("event") == "react_repair"]
    assert repairs
    assert all(isinstance(ev["missing_fields"], list) and "reason" in ev for ev in repairs)
