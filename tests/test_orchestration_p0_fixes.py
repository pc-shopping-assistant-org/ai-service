"""Regression tests for P0 orchestration fixes:
1. Mixed control action + business tool batch contract (structured feedback, no empty
   INVALID_ACTION, parallel_tool_calls gating, zero state mutation on invalid batch).
"""

from __future__ import annotations

from typing import Any
from uuid import UUID, uuid4

import pytest
from langchain_core.messages import AIMessage
from test_native_tool_batches import Budget, Catalog, context
from test_real_catalog_pc_build import _real_catalog_rows

from ai_service.application.ports.stateful_conversation import (
    AcceptedConversationSnapshot,
)
from ai_service.capabilities.assistant.conversation_core import ConsultationStateV1
from ai_service.capabilities.assistant.react.actions import ActionKind, RepairFeedback
from ai_service.capabilities.assistant.react.contracts import (
    ToolContext,
    ToolName,
)
from ai_service.capabilities.assistant.react.snapshot_publication import (
    FlexiblePublicationInput,
)
from ai_service.capabilities.assistant.react.tools import ToolDispatcher
from ai_service.capabilities.assistant.requirements.contracts import (
    CanonicalRequirementState,
)
from ai_service.capabilities.pc_builder.application.service import (
    PCBuildApplicationService,
)
from ai_service.infrastructure.graph.flexible import build_flexible_graph
from ai_service.infrastructure.providers.react_model import (
    MAX_NATIVE_TOOL_CALLS,
    NativeFlexibleModel,
    parse_flexible_response,
)


class _ScriptedToolModel:
    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.invocations: list[dict[str, Any]] = []
        self._bound_tools: list[dict[str, Any]] = []
        self._bound_options: dict[str, Any] = {}

    def bind_tools(self, tools: list[dict[str, Any]], **kwargs: Any) -> _ScriptedToolModel:
        self._bound_tools = list(tools)
        self._bound_options = dict(kwargs)
        return self

    async def ainvoke(self, messages: list[Any]) -> AIMessage:
        self.invocations.append(
            {
                "messages": list(messages),
                "tools": [t["name"] for t in self._bound_tools],
                "options": dict(self._bound_options),
            }
        )
        return self._responses.pop(0)


class _ScriptedProvider:
    def __init__(self, responses: list[AIMessage], *, name: str = "qwen") -> None:
        self.name = name
        self.model = _ScriptedToolModel(responses)

    def create_model(self) -> _ScriptedToolModel:
        return self.model


def _publication(
    message: str,
    *,
    accepted: AcceptedConversationSnapshot | None = None,
) -> FlexiblePublicationInput:
    snap = accepted or AcceptedConversationSnapshot(
        consultation=ConsultationStateV1(),
        requirement_state=CanonicalRequirementState(revision=0),
    )
    return FlexiblePublicationInput(
        accepted=snap,
        task_message_id=uuid4(),
        task_message=message,
        request_message=message,
    )


class _MonitorCatalog(Catalog):
    def __init__(self) -> None:
        super().__init__()
        self.monitor_id = UUID("01a119fe-8e6b-79fb-8c0f-23a755806fe9")

    async def search_catalog(self, args: Any, ctx: ToolContext) -> dict[str, Any]:
        return {
            "products": [
                {
                    "product_id": self.monitor_id,
                    "name": "MÀN HÌNH AOC 24G4E (23.8 INCH/FHD/FAST IPS/180HZ/0.5MS)",
                    "price_vnd": 4_690_000,
                    "in_stock": True,
                    "specifications": {"screen_inch": 23.8, "refresh_hz": 180, "panel": "IPS"},
                }
            ]
        }


# ---------------------------------------------------------------------------
# P0-1: Mixed Control Action + Business Tool batch contract
# ---------------------------------------------------------------------------


def test_parse_flexible_response_explains_mixed_control_and_business_batch() -> None:
    msg = AIMessage(
        content="",
        tool_calls=[
            {
                "id": "c1",
                "name": "propose_requirements",
                "args": {
                    "items": [
                        {
                            "operation": "SET",
                            "subject": "SETUP",
                            "predicate": "budget",
                            "target": "GOAL",
                            "operator": "LTE",
                            "value": 20_000_000,
                            "unit": "VND",
                            "strength": "HARD",
                            "quote": "20 triệu",
                        }
                    ]
                },
            },
            {
                "id": "c2",
                "name": "search_catalog",
                "args": {"query": "AOC 24G4E"},
            },
        ],
    )
    rejections: list[str] = []
    decision = parse_flexible_response(
        msg,
        (ToolName.SEARCH_CATALOG,),
        None,
        message="Build PC 20 triệu và hỏi giá AOC 24G4E",
        context=context(),
        rejection_out=rejections,
    )
    assert decision is None
    assert len(rejections) == 1
    assert "propose_requirements" in rejections[0]
    assert "search_catalog" in rejections[0]
    assert "cannot be combined with" in rejections[0]


def test_parse_flexible_response_never_returns_empty_rejection_reason() -> None:
    ctx = context()
    # 1. Multiple control actions in one batch
    rej_multi_ctrl: list[str] = []
    assert (
        parse_flexible_response(
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "c1", "name": "propose_requirements", "args": {"items": []}},
                    {"id": "c2", "name": "submit_result", "args": {"results": []}},
                ],
            ),
            (ToolName.SEARCH_CATALOG,),
            context=ctx,
            rejection_out=rej_multi_ctrl,
        )
        is None
    )
    assert rej_multi_ctrl and "Only one control action" in rej_multi_ctrl[0]

    # 2. Single ineligible control action (submit_result before any tool evidence or saved_build)
    rej_inelig: list[str] = []
    assert (
        parse_flexible_response(
            AIMessage(
                content="",
                tool_calls=[{"id": "c1", "name": "submit_result", "args": {"results": []}}],
            ),
            (ToolName.SEARCH_CATALOG,),
            context=ctx,
            rejection_out=rej_inelig,
        )
        is None
    )
    assert rej_inelig and "not eligible" in rej_inelig[0]

    # 3. Malformed tool call in invalid_tool_calls
    rej_invalid: list[str] = []
    assert (
        parse_flexible_response(
            AIMessage(
                content="",
                invalid_tool_calls=[
                    {"name": "search_catalog", "args": "{bad", "id": "bad1", "error": "json"}
                ],
            ),
            (ToolName.SEARCH_CATALOG,),
            context=ctx,
            rejection_out=rej_invalid,
        )
        is None
    )
    assert rej_invalid and "Malformed tool call" in rej_invalid[0]

    # 4. Exceeding MAX_NATIVE_TOOL_CALLS
    rej_too_many: list[str] = []
    too_many = [
        {"id": f"c{i}", "name": "search_catalog", "args": {"query": f"item {i}"}}
        for i in range(MAX_NATIVE_TOOL_CALLS + 1)
    ]
    assert (
        parse_flexible_response(
            AIMessage(content="", tool_calls=too_many),
            (ToolName.SEARCH_CATALOG,),
            context=ctx,
            rejection_out=rej_too_many,
        )
        is None
    )
    assert rej_too_many and "Too many tool calls" in rej_too_many[0]

    # 5. Raw JSON text fallback
    rej_json: list[str] = []
    assert (
        parse_flexible_response(
            AIMessage(content='{"action": "search"}'),
            (ToolName.SEARCH_CATALOG,),
            context=ctx,
            rejection_out=rej_json,
        )
        is None
    )
    assert rej_json and "raw JSON" in rej_json[0]


@pytest.mark.asyncio
async def test_parallel_tool_calls_disabled_on_control_only_and_mixed_batch_retry() -> None:
    ctx = context()
    # Normal step with business tools -> parallel_tool_calls=True
    p_normal = _ScriptedProvider(
        [AIMessage(content="", tool_calls=[{"id": "s1", "name": "search_catalog", "args": {"query": "GPU"}}])]
    )
    await NativeFlexibleModel(p_normal).decide("GPU", [], (ToolName.SEARCH_CATALOG,), None, ctx)
    assert p_normal.model.invocations[0]["options"]["parallel_tool_calls"] is True

    # No business tools offered (control-only step) -> parallel_tool_calls=False
    p_ctrl = _ScriptedProvider([AIMessage(content="Ngân sách bao nhiêu?")])
    await NativeFlexibleModel(p_ctrl).decide("Build PC", [], (), None, ctx)
    assert p_ctrl.model.invocations[0]["options"]["parallel_tool_calls"] is False

    # Retry immediately after mixed control/business batch rejection -> parallel_tool_calls=False
    mixed_repair = RepairFeedback(
        code="INVALID_ACTION",
        missing_fields=[
            "Control action (propose_requirements) cannot be combined with business tools (search_catalog) in the same step."
        ],
        allowed_next_actions=list(ActionKind),
    )
    p_retry = _ScriptedProvider([AIMessage(content="OK")])
    await NativeFlexibleModel(p_retry).decide(
        "Build PC và hỏi màn hình", [], (ToolName.SEARCH_CATALOG,), mixed_repair, ctx
    )
    assert p_retry.model.invocations[0]["options"]["parallel_tool_calls"] is False


@pytest.mark.asyncio
async def test_graph_rejects_mixed_batch_without_mutating_revision_and_recovers_on_retry() -> None:
    """Step 1 mixes propose_requirements + search_catalog -> rejected with structured feedback,
    zero requirement mutation, parallel_tool_calls=False on retry -> Step 2 recovers cleanly."""
    catalog = _real_catalog_rows()
    provider = _ScriptedProvider(
        [
            # Step 1: invalid mixed batch (control + business tool)
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "mix_ctrl",
                        "name": "propose_requirements",
                        "args": {
                            "items": [
                                {
                                    "operation": "SET",
                                    "subject": "SETUP",
                                    "predicate": "budget",
                                    "target": "GOAL",
                                    "operator": "LTE",
                                    "value": 20_000_000,
                                    "unit": "VND",
                                    "strength": "HARD",
                                    "quote": "20 triệu",
                                },
                                {
                                    "operation": "SET",
                                    "subject": "WORKLOAD",
                                    "predicate": "use_case",
                                    "target": "GOAL",
                                    "operator": "EQ",
                                    "value": "GAMING_1080P",
                                    "strength": "HARD",
                                    "quote": "chơi game Full HD",
                                },
                            ]
                        },
                    },
                    {"id": "mix_tool", "name": "search_catalog", "args": {"query": "AOC 24G4E"}},
                ],
            ),
            # Step 2 (retry): calls propose_requirements alone
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "ctrl_only",
                        "name": "propose_requirements",
                        "args": {
                            "items": [
                                {
                                    "operation": "SET",
                                    "subject": "SETUP",
                                    "predicate": "budget",
                                    "target": "GOAL",
                                    "operator": "LTE",
                                    "value": 20_000_000,
                                    "unit": "VND",
                                    "strength": "HARD",
                                    "quote": "20 triệu",
                                },
                                {
                                    "operation": "SET",
                                    "subject": "WORKLOAD",
                                    "predicate": "use_case",
                                    "target": "GOAL",
                                    "operator": "EQ",
                                    "value": "GAMING_1080P",
                                    "strength": "HARD",
                                    "quote": "chơi game Full HD",
                                },
                            ]
                        },
                    }
                ],
            ),
            # Step 3 (after build_pc completes): submit build result
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "sub_1",
                        "name": "submit_result",
                        "args": {
                            "results": [
                                {
                                    "explanation": "Đã dựng cấu hình chơi game Full HD 20 triệu.",
                                    "calls": ["build"],
                                }
                            ]
                        },
                    }
                ],
            ),
        ]
    )
    trusted = context().model_copy(update={"catalog": catalog, "catalog_ready": True})
    msg = "Build PC chơi game Full HD 20 triệu và hỏi giá màn hình AOC 24G4E"
    store = _MonitorCatalog()
    graph = build_flexible_graph(
        NativeFlexibleModel(provider),
        ToolDispatcher(store, PCBuildApplicationService()),
        trusted,
        [],
        Budget(),
        conversation_revision=0,
        publication=_publication(msg),
        task_catalog=store,
    )
    result = await graph.ainvoke({"message": msg})
    assert result["phase"] == "READY_TO_PUBLISH"
    assert result["repairs"] == 1
    # Verify Step 2 received structured feedback AND parallel_tool_calls=False AND revision was still 0 before Step 2
    step2 = provider.model.invocations[1]
    assert step2["options"]["parallel_tool_calls"] is False
    sys_text = step2["messages"][0].content
    assert "cannot be combined with" in sys_text
    assert '"revision": 0' in sys_text
    # After Step 2 succeeded, working_requirements advanced to revision 1 cleanly
    assert result["working_requirements"]["revision"] == 1
