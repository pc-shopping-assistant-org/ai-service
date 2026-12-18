"""Deterministic P0 regression suite: fail-closed PC-build mutation authority,
task-aware obligations, multi-intent coverage, unauthorized publication rejection,
and legacy checkpoint recovery.
"""

from __future__ import annotations

import json
from copy import deepcopy
from datetime import UTC, datetime
from uuid import UUID, uuid4

import pytest
from test_build_authority_graph import build_route
from test_flexible_contracts import pending_proposal
from test_flexible_publication import base_snapshot
from test_flexible_unit_continuation import pending_amount
from test_react_graph import Budget
from test_react_tools import Catalog, context
from test_react_tools import state as build_state
from test_requirement_pipeline import rows
from test_saved_build_explanation import saved_context
from test_turn_routing import Router
from test_turn_routing import route as intents

from ai_service.capabilities.assistant.react.action_policy import (
    ActionPolicyConfig,
    RequestIntent,
    RouteClause,
    TurnRoute,
    derive_build_mutation_authority,
)
from ai_service.capabilities.assistant.react.actions import (
    AskClarificationAction,
    FinalAnswerAction,
    FlexibleDecision,
    ProposeRequirementsAction,
    RespondAction,
)
from ai_service.capabilities.assistant.react.build_clarification import (
    unsupported_limitation,
    unsupported_requirements,
)
from ai_service.capabilities.assistant.react.contracts import (
    AnswerCandidate,
    CompletionRequirement,
    DialogueTurn,
    ProductEvidence,
    ToolCall,
    ToolContext,
)
from ai_service.capabilities.assistant.react.control_actions import (
    ControlName,
    allowed_controls,
    normalize_control,
)
from ai_service.capabilities.assistant.react.outcomes import (
    InvalidTaskAnswer,
    TaskOutcome,
    validate_final_answer,
)
from ai_service.capabilities.assistant.react.publication import (
    bind_publication_context,
    prepare_answer_publication,
)
from ai_service.capabilities.assistant.react.published_state import (
    FlexiblePublishedState,
    build_authority_digest,
)
from ai_service.capabilities.assistant.react.snapshot_publication import (
    FlexibleExecutionContext,
    FlexiblePublicationInput,
    revalidate_flexible_publication,
)
from ai_service.capabilities.assistant.react.submissions import evidence_requirements
from ai_service.capabilities.assistant.react.tools import ToolDispatcher
from ai_service.capabilities.assistant.react.turn_contracts import TurnRequestV2
from ai_service.capabilities.assistant.react.waiting_publication import (
    prepare_waiting_publication,
)
from ai_service.capabilities.assistant.requirements.tasks import TaskDraftBatch
from ai_service.capabilities.assistant.requirements.user_admission import (
    admit_source_draft,
    apply_user_receipt,
)
from ai_service.capabilities.assistant.stateful_contracts import CheckpointRefV1
from ai_service.capabilities.pc_builder.application.service import (
    PCBuildApplicationService,
)
from ai_service.infrastructure.graph.flexible import build_flexible_graph
from ai_service.infrastructure.providers.react_model import build_react_request


def routed(route) -> dict:
    """Graph arguments that give the run a stored route: the only source of BUILD authority."""
    return {
        "router": Router(route),
        "action_policy": ActionPolicyConfig(routing_mode="llm"),
    }


def stored(route: TurnRoute) -> dict:
    return route.model_dump(mode="json")


# The standalone shopping route: the router ruled BUILD out, whatever the wording was.
SHOPPING = intents("SEARCH", sources=["STORE"])


class KeyboardCatalog(Catalog):
    def __init__(self) -> None:
        super().__init__()
        self.product = ProductEvidence(
            product_id=UUID("11111111-2222-3333-4444-555555555555"),
            name="Bàn phím cơ Keychron K8 Bluetooth 87 phím",
            price_vnd=1_790_000,
            in_stock=True,
            specifications={"layout": "87", "connectivity": "Bluetooth", "switch": "Mechanical"},
            evidence_ref="catalog:keyboard:k8",
            retrieved_at=datetime(2026, 12, 15, 0, 0, tzinfo=UTC),
        )

    async def search(self, query: str, limit: int, **kwargs):
        return await super().search(query, limit)


def _keyboard_unsupported_proposal(message: str, ctx: ToolContext) -> FlexibleDecision:
    return normalize_control(
        ToolCall(
            call_id="p_kbd_unsupported",
            name="propose_requirements",
            arguments={
                "items": [
                    {
                        "target": "REQUIREMENT",
                        "subject": "KEYBOARD",
                        "predicate": "selection",
                        "operator": "EQ",
                        "value": "Layout 87",
                        "quote": "Layout 87",
                    },
                    {
                        "target": "GOAL",
                        "subject": "SETUP",
                        "predicate": "budget",
                        "operator": "LTE",
                        "value": 2_000_000,
                        "unit": "VND",
                        "quote": "Dưới 2tr",
                    },
                ]
            },
        ),
        [],
        message,
        ctx,
    )


def _keyboard_supported_proposal(message: str, ctx: ToolContext) -> FlexibleDecision:
    return normalize_control(
        ToolCall(
            call_id="p_kbd_supported",
            name="propose_requirements",
            arguments={
                "items": [
                    {
                        "target": "GOAL",
                        "subject": "SETUP",
                        "predicate": "budget",
                        "operator": "LTE",
                        "value": 2_000_000,
                        "unit": "VND",
                        "quote": "Dưới 2tr",
                    },
                    {
                        "target": "GOAL",
                        "subject": "WORKLOAD",
                        "predicate": "use_case",
                        "operator": "EQ",
                        "value": "OFFICE",
                        "quote": "Văn phòng",
                    },
                ]
            },
        ),
        [],
        message,
        ctx,
    )


# ---------------------------------------------------------------------------
# 1. Original P0 reproduction paths (Path A unsupported + Turn 2 "Bỏ", Path B silent mutation)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["A_unsupported", "B_silent_supported"])
async def test_p0_repro_standalone_keyboard_blocks_mutation_and_recovers_to_catalog(path: str):
    ctx = context()
    ctx.history = [
        DialogueTurn(
            user_text="Tôi muốn mua bàn phím.",
            assistant_text="Bạn dùng bàn phím cho nhu cầu gì, layout bao nhiêu, cơ hay màng, kết nối gì và ngân sách tầm bao nhiêu?",
        )
    ]
    message = "1. Văn phòng\n2. Layout 87\n3. Cơ\n4. Bluetooth\n5. Dưới 2tr"
    accepted = base_snapshot(ctx)
    request = TurnRequestV2(
        conversation_id=ctx.conversation_id,
        request_id=uuid4(),
        expected_revision=0,
        message=message,
    )
    binding = FlexiblePublicationInput.for_request(accepted, request, owner=ctx.account_id)
    catalog = KeyboardCatalog()
    service = PCBuildApplicationService()

    class LeakyThenRecoverModel:
        def __init__(self) -> None:
            self.calls = 0
            self.seen_controls: list[tuple[str, ...]] = []
            self.seen_repairs = []

        async def decide(self, msg, transcript, allowed, repair, tool_ctx=None):
            self.calls += 1
            self.seen_controls.append(tuple(tool_ctx.offered_controls or ()))
            self.seen_repairs.append(repair)
            if self.calls == 1:
                assert ControlName.PROPOSE_REQUIREMENTS.value not in (tool_ctx.offered_controls or ())
                assert tool_ctx.build_mutation_allowed is False
                return (
                    _keyboard_unsupported_proposal(msg, tool_ctx)
                    if path == "A_unsupported"
                    else _keyboard_supported_proposal(msg, tool_ctx)
                )
            if not transcript:
                assert repair is not None and repair.code == "INVALID_ACTION"
                return FlexibleDecision(
                    action={
                        "kind": "CALL_TOOL",
                        "call": {
                            "call_id": "search_kbd",
                            "name": "search_catalog",
                            "arguments": {"query": "bàn phím cơ Bluetooth 87", "max_price": 2_000_000},
                        },
                    }
                )
            return FlexibleDecision(
                action={
                    "kind": "FINAL_ANSWER",
                    "outcome": "ANSWERED",
                    "answer": {
                        "text": "Gợi ý Keychron K8 Bluetooth 87 phím dưới 2 triệu.",
                        "evidence_refs": transcript[-1].result.evidence_refs,
                    },
                    "supporting_tool_call_ids": ["search_kbd"],
                }
            )

    model = LeakyThenRecoverModel()
    flow = build_flexible_graph(
        model,
        ToolDispatcher(catalog, service),
        ctx,
        [],
        Budget(),
        conversation_revision=0,
        publication=binding,
        task_catalog=catalog,
        **routed(SHOPPING),
    )
    terminal = await flow.ainvoke(request.execution_input())
    published = revalidate_flexible_publication(
        terminal,
        accepted,
        request,
        owner=ctx.account_id,
        run_id=ctx.run_id,
        base_ref=CheckpointRefV1(thread_id=ctx.conversation_id, checkpoint_id="c0"),
        service=service,
    )
    assert published.flexible.status == "COMPLETED"
    assert published.requirement_state == accepted.requirement_state
    assert published.public_build is None
    assert terminal["user_receipts"] == []
    assert terminal.get("unsupported_repair") is None
    assert all(task.task.kind != "BUILD" for task in published.flexible.task_outcomes)
    assert "Keychron K8" in published.flexible.assistant_message


@pytest.mark.asyncio
async def test_p0_repro_turn2_bo_on_corrupted_non_build_waiting_clarification_cannot_start_build(
    realistic_catalog,
):
    """Even if a stale/corrupted WAITING_INPUT clarification had a non-build task_message,
    Turn 2 ('Bỏ') must NOT get build_mutation_allowed or auto-run BUILD_PC."""
    ctx = context(build_state(), rows(realistic_catalog))
    accepted = base_snapshot(ctx)
    accepted.flexible = FlexiblePublishedState(
        conversation_id=ctx.conversation_id,
        task_message_id=uuid4(),
        task_message="1. Văn phòng 2. Layout 87 3. Cơ 4. Bluetooth 5. Dưới 2tr",
        status="WAITING_INPUT",
        waiting_message="Hiện mình chưa hỗ trợ KEYBOARD.selection...",
        waiting_tasks=[
            TaskOutcome(
                task=CompletionRequirement(kind="BUILD", constraints_revision=ctx.requirements.revision),
                status="UNRESOLVED",
            )
        ],
        clarification=AskClarificationAction(
            question="Hiện mình chưa hỗ trợ KEYBOARD.selection...",
            missing_fields=["UNSUPPORTED_CONSTRAINT"],
        ),
    )
    request = TurnRequestV2(
        conversation_id=ctx.conversation_id,
        request_id=uuid4(),
        expected_revision=1,
        message="Bỏ",
    )
    binding = FlexiblePublicationInput.for_request(accepted, request, owner=ctx.account_id)
    assert binding.build_mutation_allowed(side_read=False) is False

    class RespondOnly:
        async def decide(self, msg, transcript, allowed, repair, tool_ctx=None):
            assert not transcript  # BUILD_PC did NOT auto-execute!
            assert tool_ctx.build_mutation_allowed is False
            # No route and no runtime provenance: a proposal is eligible only for staging.
            assert tool_ctx.pending_build_continuation_available is False
            return FlexibleDecision(action=RespondAction(text="Bạn muốn mình tìm sản phẩm nào trong shop?"))

    service = PCBuildApplicationService()
    flow = build_flexible_graph(
        RespondOnly(),
        ToolDispatcher(KeyboardCatalog(), service),
        ctx,
        [CompletionRequirement(kind="BUILD", constraints_revision=ctx.requirements.revision)],
        Budget(),
        conversation_revision=1,
        publication=binding,
    )
    terminal = await flow.ainvoke(request.execution_input())
    assert terminal["ledger"] == []
    assert terminal["user_receipts"] == []


# ---------------------------------------------------------------------------
# 2. Wrong action under a correct SHOPPING task
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_wrong_action_under_correct_shopping_task_is_rejected_and_recovers():
    ctx = context()
    message = "Tôi muốn mua bàn phím dưới 2tr"
    accepted = base_snapshot(ctx)
    request = TurnRequestV2(
        conversation_id=ctx.conversation_id,
        request_id=uuid4(),
        expected_revision=0,
        message=message,
    )
    binding = FlexiblePublicationInput.for_request(accepted, request, owner=ctx.account_id)
    catalog = KeyboardCatalog()
    service = PCBuildApplicationService()

    class ShoppingModel:
        def __init__(self) -> None:
            self.step = 0

        async def decide(self, msg, transcript, allowed, repair, tool_ctx=None):
            self.step += 1
            if self.step == 1:
                return FlexibleDecision(
                    registration=TaskDraftBatch(
                        tasks=[{"kind": "ANSWER", "start": 0, "end": len(msg), "quote": msg}]
                    ),
                    action=AskClarificationAction(
                        question="Ngân sách PC?", missing_fields=["BUDGET_REQUIRED"]
                    ),
                )
            if self.step == 2:
                assert repair is not None and repair.code == "INVALID_ACTION"
                return FlexibleDecision(
                    action={
                        "kind": "CALL_TOOL",
                        "call": {
                            "call_id": "s_kbd",
                            "name": "search_catalog",
                            "arguments": {"query": "bàn phím", "max_price": 2_000_000},
                        },
                    }
                )
            return FlexibleDecision(
                action={
                    "kind": "FINAL_ANSWER",
                    "outcome": "ANSWERED",
                    "answer": {
                        "text": "Keychron K8",
                        "evidence_refs": transcript[-1].result.evidence_refs,
                    },
                    "supporting_tool_call_ids": ["s_kbd"],
                }
            )

    flow = build_flexible_graph(
        ShoppingModel(),
        ToolDispatcher(catalog, service),
        ctx,
        [],
        Budget(),
        conversation_revision=0,
        publication=binding,
        task_catalog=catalog,
    )
    terminal = await flow.ainvoke(request.execution_input())
    published = revalidate_flexible_publication(
        terminal,
        accepted,
        request,
        owner=ctx.account_id,
        run_id=ctx.run_id,
        base_ref=CheckpointRefV1(thread_id=ctx.conversation_id, checkpoint_id="c0"),
        service=service,
    )
    assert published.flexible.status == "COMPLETED"
    assert published.requirement_state == accepted.requirement_state
    assert [t.task.kind for t in published.flexible.task_outcomes] == ["ANSWER"]


# ---------------------------------------------------------------------------
# 3. Incorrect initial BUILD declaration (model-declared BUILD is NOT authority)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_incorrect_model_declared_build_task_is_rejected_at_registration_and_revalidation():
    ctx = context()
    message = "Tôi muốn mua bàn phím"
    accepted = base_snapshot(ctx)
    request = TurnRequestV2(
        conversation_id=ctx.conversation_id,
        request_id=uuid4(),
        expected_revision=0,
        message=message,
    )
    binding = FlexiblePublicationInput.for_request(accepted, request, owner=ctx.account_id)
    catalog = KeyboardCatalog()
    service = PCBuildApplicationService()

    class WrongBuildDeclarationModel:
        def __init__(self) -> None:
            self.step = 0
            self.repairs = []

        async def decide(self, msg, transcript, allowed, repair, tool_ctx=None):
            self.step += 1
            self.repairs.append(repair)
            if self.step == 1:
                return FlexibleDecision(
                    registration=TaskDraftBatch(
                        tasks=[{"kind": "BUILD", "start": 0, "end": len(msg), "quote": msg}]
                    ),
                    action=RespondAction(text="Mình bắt đầu dựng PC nhé"),
                )
            if not transcript:
                assert repair is not None and repair.code == "INVALID_ACTION"
                return FlexibleDecision(
                    registration=TaskDraftBatch(
                        tasks=[{"kind": "ANSWER", "start": 0, "end": len(msg), "quote": msg}]
                    ),
                    action={
                        "kind": "CALL_TOOL",
                        "call": {
                            "call_id": "lookup_kbd",
                            "name": "search_catalog",
                            "arguments": {"query": "bàn phím"},
                        },
                    },
                )
            return FlexibleDecision(
                action={
                    "kind": "FINAL_ANSWER",
                    "outcome": "ANSWERED",
                    "answer": {
                        "text": "Keychron K8",
                        "evidence_refs": transcript[-1].result.evidence_refs,
                    },
                    "supporting_tool_call_ids": ["lookup_kbd"],
                }
            )

    model = WrongBuildDeclarationModel()
    flow = build_flexible_graph(
        model,
        ToolDispatcher(catalog, service),
        ctx,
        [],
        Budget(),
        conversation_revision=0,
        publication=binding,
        task_catalog=catalog,
    )
    terminal = await flow.ainvoke(request.execution_input())
    published = revalidate_flexible_publication(
        terminal,
        accepted,
        request,
        owner=ctx.account_id,
        run_id=ctx.run_id,
        base_ref=CheckpointRefV1(thread_id=ctx.conversation_id, checkpoint_id="c0"),
        service=service,
    )
    assert model.step == 3
    assert published.flexible.status == "COMPLETED"
    assert [t.task.kind for t in published.flexible.task_outcomes] == ["ANSWER"]

    # Forging BUILD into task_draft must fail closed at revalidation.
    forged = deepcopy(terminal)
    forged["task_draft"]["tasks"][0]["kind"] = "BUILD"
    with pytest.raises(ValueError, match="Unauthorized BUILD task registration"):
        revalidate_flexible_publication(
            forged,
            accepted,
            request,
            owner=ctx.account_id,
            run_id=ctx.run_id,
            base_ref=CheckpointRefV1(thread_id=ctx.conversation_id, checkpoint_id="c0"),
            service=service,
        )


# ---------------------------------------------------------------------------
# 4. Shopping during pending BUILD (pending BUILD task existence alone != authority)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("pending_kind", ["proposal", "resolution", "side_read_clarification"])
async def test_shopping_during_pending_build_does_not_grant_mutation_authority(pending_kind: str):
    if pending_kind == "proposal":
        canonical, owner, conversation, proposal, _ = pending_proposal()
        ctx = context(canonical)
        ctx.account_id, ctx.conversation_id = owner, conversation
        accepted = base_snapshot(ctx)
        accepted.flexible = FlexiblePublishedState(
            conversation_id=conversation,
            task_message_id=uuid4(),
            task_message="Build PC",
            status="WAITING_INPUT",
            waiting_message="Xác nhận đề xuất?",
            waiting_tasks=[
                TaskOutcome(
                    task=CompletionRequirement(kind="BUILD", constraints_revision=canonical.revision),
                    status="UNRESOLVED",
                )
            ],
            pending_proposal=proposal,
        )
        msg = "Tôi muốn mua bàn phím dưới 2tr"
    elif pending_kind == "resolution":
        canonical, owner, conversation, pending_res = pending_amount()
        ctx = context(canonical)
        ctx.account_id, ctx.conversation_id = owner, conversation
        accepted = base_snapshot(ctx)
        accepted.flexible = FlexiblePublishedState(
            conversation_id=conversation,
            task_message_id=pending_res.draft.message_id,
            task_message="Build PC",
            status="WAITING_INPUT",
            waiting_message="Chọn đơn vị?",
            waiting_tasks=[
                TaskOutcome(
                    task=CompletionRequirement(kind="BUILD", constraints_revision=canonical.revision),
                    status="UNRESOLVED",
                )
            ],
            pending_resolution=pending_res,
        )
        msg = "Tôi muốn mua bàn phím dưới 2tr"
    else:
        ctx = context()
        accepted = base_snapshot(ctx)
        accepted.flexible = FlexiblePublishedState(
            conversation_id=ctx.conversation_id,
            task_message_id=uuid4(),
            task_message="Build PC",
            status="WAITING_INPUT",
            waiting_message="Ngân sách?",
            waiting_tasks=[
                TaskOutcome(
                    task=CompletionRequirement(kind="BUILD", constraints_revision=0),
                    status="UNRESOLVED",
                )
            ],
            clarification=AskClarificationAction(
                question="Ngân sách?", missing_fields=["BUDGET_REQUIRED"]
            ),
        )
        msg = "Tìm bàn phím dưới 2 triệu"

    request = TurnRequestV2(
        conversation_id=ctx.conversation_id,
        request_id=uuid4(),
        expected_revision=1,
        message=msg,
    )
    binding = FlexiblePublicationInput.for_request(accepted, request, owner=ctx.account_id)
    side_read = pending_kind == "side_read_clarification"
    assert binding.build_mutation_allowed(side_read=side_read) is False
    # A shopping reply is a side read only when the route says it is independent of the pending
    # question; otherwise it stays unclear and never reaches the pending BUILD.
    shopping = TurnRoute(
        intents=[RequestIntent.SEARCH],
        sources=[],
        slots=[],
        mutation_intent=False,
        requires_clarification=False,
        pending_relation="INDEPENDENT" if side_read else "UNCLEAR",
    )

    class SideShopModel:
        def __init__(self) -> None:
            self.step = 0

        async def decide(self, message, transcript, allowed, repair, tool_ctx=None):
            self.step += 1
            assert tool_ctx.build_mutation_allowed is False
            assert ControlName.PROPOSE_REQUIREMENTS.value not in (tool_ctx.offered_controls or ())
            if self.step == 1 and not side_read:
                return normalize_control(
                    ToolCall(
                        call_id="p_side_shop",
                        name="propose_requirements",
                        arguments={
                            "items": [
                                {
                                    "target": "GOAL",
                                    "subject": "SETUP",
                                    "predicate": "budget",
                                    "operator": "LTE",
                                    "value": 2_000_000,
                                    "unit": "VND",
                                    "quote": "dưới 2tr",
                                }
                            ]
                        },
                    ),
                    [],
                    message,
                    tool_ctx,
                )
            if not side_read and self.step == 2:
                # The forced proposal was rejected, not staged; the routed lookup is still owed.
                assert repair is not None and repair.code == "INVALID_ACTION"
            if not transcript:
                return FlexibleDecision(
                    action={
                        "kind": "CALL_TOOL",
                        "call": {
                            "call_id": "sr",
                            "name": "search_catalog",
                            "arguments": {"query": "bàn phím"},
                        },
                    }
                )
            return FlexibleDecision(
                action={
                    "kind": "FINAL_ANSWER",
                    "outcome": "ANSWERED",
                    "answer": {
                        "text": "Keychron K8",
                        "evidence_refs": transcript[-1].result.evidence_refs,
                    },
                    "supporting_tool_call_ids": ["sr"],
                }
            )

    service = PCBuildApplicationService()
    flow = build_flexible_graph(
        SideShopModel(),
        ToolDispatcher(KeyboardCatalog(), service),
        ctx,
        [CompletionRequirement(kind="BUILD", constraints_revision=ctx.requirements.revision)],
        Budget(),
        conversation_revision=1,
        publication=binding,
        **routed(shopping),
    )
    terminal = await flow.ainvoke(request.execution_input())
    published = revalidate_flexible_publication(
        terminal,
        accepted,
        request,
        owner=ctx.account_id,
        run_id=ctx.run_id,
        base_ref=CheckpointRefV1(thread_id=ctx.conversation_id, checkpoint_id="c1"),
        service=service,
    )
    assert published.requirement_state == accepted.requirement_state
    assert published.flexible.status == "WAITING_INPUT"
    assert published.flexible.pending_proposal == accepted.flexible.pending_proposal
    assert published.flexible.pending_resolution == accepted.flexible.pending_resolution
    assert published.flexible.clarification == accepted.flexible.clarification


# ---------------------------------------------------------------------------
# 5. Saved build + unrelated shopping
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_saved_build_plus_unrelated_shopping_preserves_build_and_requirements():
    ctx = saved_context()
    ctx.requirements = build_state()
    accepted = base_snapshot(ctx)
    accepted.public_build = ctx.saved_build.snapshot
    message = "Giờ mình muốn mua bàn phím dưới 2tr thôi"
    request = TurnRequestV2(
        conversation_id=ctx.conversation_id,
        request_id=uuid4(),
        expected_revision=2,
        message=message,
    )
    binding = FlexiblePublicationInput.for_request(accepted, request, owner=ctx.account_id)
    assert binding.build_mutation_allowed() is False
    catalog = KeyboardCatalog()
    service = PCBuildApplicationService()

    class UnrelatedShopModel:
        async def decide(self, msg, transcript, allowed, repair, tool_ctx=None):
            assert tool_ctx.build_mutation_allowed is False
            assert ControlName.PROPOSE_REQUIREMENTS.value not in (tool_ctx.offered_controls or ())
            if not transcript:
                return FlexibleDecision(
                    action={
                        "kind": "CALL_TOOL",
                        "call": {
                            "call_id": "kbd",
                            "name": "search_catalog",
                            "arguments": {"query": "bàn phím", "max_price": 2_000_000},
                        },
                    }
                )
            return FlexibleDecision(
                action={
                    "kind": "FINAL_ANSWER",
                    "outcome": "ANSWERED",
                    "answer": {
                        "text": "Keychron K8",
                        "evidence_refs": transcript[-1].result.evidence_refs,
                    },
                    "supporting_tool_call_ids": ["kbd"],
                }
            )

    flow = build_flexible_graph(
        UnrelatedShopModel(),
        ToolDispatcher(catalog, service),
        ctx,
        [],
        Budget(),
        conversation_revision=2,
        publication=binding,
        task_catalog=catalog,
        **routed(SHOPPING),
    )
    terminal = await flow.ainvoke(request.execution_input())
    published = revalidate_flexible_publication(
        terminal,
        accepted,
        request,
        owner=ctx.account_id,
        run_id=ctx.run_id,
        base_ref=ctx.saved_build.source_ref,
        service=service,
    )
    assert published.requirement_state == accepted.requirement_state
    assert published.public_build == accepted.public_build
    assert published.flexible.status == "COMPLETED"
    assert "Keychron K8" in published.flexible.assistant_message


# ---------------------------------------------------------------------------
# 6. Genuine implicit BUILD (explicitly documents conservative containment behavior)
# ---------------------------------------------------------------------------


def clauses(*pairs: tuple[RequestIntent, str]) -> TurnRoute:
    return TurnRoute(
        clauses=[RouteClause(kind=kind, quote=quote) for kind, quote in pairs],
        slots=[],
        sources=[],
        mutation_intent=any(kind == RequestIntent.BUILD for kind, _ in pairs),
        requires_clarification=False,
    )


# (message, saved, route). Direct authority comes only from an anchored BUILD clause of the
# stored route. No route (router off, timed out, malformed) fails closed whatever the wording;
# a shopping route rules BUILD out.
@pytest.mark.parametrize(("message", "saved", "route"), [
    ("Build PC văn phòng 20 triệu", False,
     clauses((RequestIntent.BUILD, "Build PC văn phòng 20 triệu"))),
    ("Build PC và tìm bàn phím", False,
     clauses((RequestIntent.BUILD, "Build PC"), (RequestIntent.SEARCH, "tìm bàn phím"))),
    ("Build PC và tra cứu driver", False,
     clauses((RequestIntent.BUILD, "Build PC"), (RequestIntent.DRIVER, "tra cứu driver"))),
    ("Thay GPU trong cấu hình sang RTX 4070", True,
     clauses((RequestIntent.BUILD, "Thay GPU trong cấu hình sang RTX 4070"))),
    ("Tư vấn cấu hình 20 triệu chơi Valorant", False, None),
    ("Cần máy tính làm đồ họa 3D tầm 30 triệu", False, None),
    ("Sửa GPU trong saved build", True, None),
    ("Đổi sang RTX 5070 đi", True, None),
    ("Mua GPU", False, SHOPPING),
    ("Mua RAM", False, SHOPPING),
    ("Mua SSD", True, SHOPPING),
])
@pytest.mark.asyncio
async def test_fresh_request_authority_without_injected_tasks(message, saved, route):
    ctx = saved_context() if saved else context()
    accepted = base_snapshot(ctx)
    if saved:
        accepted.public_build = ctx.saved_build.snapshot
    request = TurnRequestV2(
        conversation_id=ctx.conversation_id, request_id=uuid4(), expected_revision=0,
        message=message,
    )
    binding = FlexiblePublicationInput.for_request(accepted, request, owner=ctx.account_id)
    direct = route is not None and any(
        clause.kind == RequestIntent.BUILD for clause in getattr(route, "clauses", [])
    )
    stored_route = stored(route) if route is not None else None
    # Without the route the very same message grants nothing.
    assert not binding.build_mutation_allowed()
    assert binding.build_mutation_allowed(route=stored_route) is direct
    assert not binding.build_mutation_allowed(side_read=True, route=stored_route)
    assert binding.pending_build_continuation_task_id(route=stored_route) is None
    assert binding.authorizes_build(
        admitted_continuation=False, resolution_reply=False, side_read=False,
        route=stored_route,
    ) is direct
    if direct:
        return

    class AskWithoutMutation:
        async def decide(self, msg, transcript, allowed, repair, tool_ctx=None):
            if route is not None:
                assert ControlName.PROPOSE_REQUIREMENTS.value not in tool_ctx.offered_controls
            assert not tool_ctx.build_mutation_allowed
            return FlexibleDecision(action=RespondAction(text="Bạn muốn mình tư vấn theo hướng nào?"))

    service = PCBuildApplicationService()
    catalog = Catalog()
    graph = build_flexible_graph(
        AskWithoutMutation(), ToolDispatcher(catalog, service), ctx, [], Budget(),
        conversation_revision=0, publication=binding, task_catalog=catalog,
        **(routed(route) if route is not None else {}),
    )
    terminal = await graph.ainvoke(request.execution_input())
    published = revalidate_flexible_publication(
        terminal, accepted, request, owner=ctx.account_id, run_id=ctx.run_id,
        base_ref=ctx.saved_build.source_ref if saved else CheckpointRefV1(
            thread_id=ctx.conversation_id, checkpoint_id="c0"
        ),
        service=service,
    )
    assert published.requirement_state == accepted.requirement_state
    assert published.public_build == accepted.public_build
    assert not terminal.get("user_receipts")
    assert not terminal.get("unsupported_repair")
    assert not terminal.get("pending_proposal")
    assert not terminal.get("ledger")
    assert not published.flexible or published.flexible.status != "WAITING_INPUT"


def test_genuine_implicit_build_without_a_route_is_only_staged():
    """Without a validated route there is no direct authority (fail closed), but the model may
    still propose: the proposal is staged for confirmation, never admitted directly."""
    implicit_message = "Cần máy tính làm đồ họa 3D tầm 30 triệu"
    assert derive_build_mutation_authority(implicit_message) is False
    ctx = context()
    # A bare context exposes no BUILD control at all; the graph marks a turn the route did not
    # rule out as eligible to propose. Eligibility is never authority.
    assert ControlName.PROPOSE_REQUIREMENTS not in allowed_controls([], ctx, None, implicit_message)
    ctx.build_proposal_allowed = True
    assert ControlName.PROPOSE_REQUIREMENTS in allowed_controls([], ctx, None, implicit_message)
    assert ctx.build_mutation_allowed is False


# ---------------------------------------------------------------------------
# 7. Multi-turn clarification (standalone shopping + genuine build continuation)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_multi_turn_clarification_standalone_shopping_and_genuine_build_continuation():
    # Part A: Standalone shopping multi-turn clarification preserves history, no build mutation.
    ctx_shop = context()
    ctx_shop.history = [
        DialogueTurn(
            user_text="Tôi muốn mua bàn phím",
            assistant_text="Bạn cần layout nào và ngân sách khoảng bao nhiêu?",
        )
    ]
    msg_shop = "Layout 87, Bluetooth, dưới 2tr"
    messages, schemas = build_react_request(msg_shop, [], (), None, ctx_shop)
    assert "propose_requirements" not in {s["name"] for s in schemas}
    assert "Tôi muốn mua bàn phím" in messages[0].content

    # Part B: Genuine build clarification continuation allows answering missing budget automatically.
    ctx_build = context()
    accepted = base_snapshot(ctx_build)
    pending_task_id = uuid4()
    accepted.flexible = FlexiblePublishedState(
        conversation_id=ctx_build.conversation_id,
        task_message_id=pending_task_id,
        task_message="Build PC",
        # Runtime-written provenance: the BUILD authority held when this question was asked.
        build_authority=build_authority_digest(
            ctx_build.conversation_id, pending_task_id, "Build PC", accepted.requirement_state.revision
        ),
        status="WAITING_INPUT",
        waiting_message="Bạn dự kiến ngân sách khoảng bao nhiêu và dùng PC làm gì?",
        waiting_tasks=[
            TaskOutcome(
                task=CompletionRequirement(kind="BUILD", constraints_revision=0),
                status="UNRESOLVED",
            )
        ],
        clarification=AskClarificationAction(
            question="Bạn dự kiến ngân sách khoảng bao nhiêu và dùng PC làm gì?",
            missing_fields=["BUDGET_REQUIRED", "USE_CASE_REQUIRED"],
        ),
    )
    request = TurnRequestV2(
        conversation_id=ctx_build.conversation_id,
        request_id=uuid4(),
        expected_revision=1,
        message="30 triệu",
    )
    binding = FlexiblePublicationInput.for_request(accepted, request, owner=ctx_build.account_id)
    # The route says the reply answers the pending question; the wording alone never does.
    answers_pending = TurnRoute(
        clauses=[RouteClause(kind=RequestIntent.BUILD, quote="30 triệu")],
        slots=[],
        sources=[],
        mutation_intent=True,
        requires_clarification=False,
        pending_relation="CONTINUE",
    )
    assert binding.build_mutation_allowed(route=stored(answers_pending)) is False
    assert binding.pending_build_continuation_available() is False
    assert binding.pending_build_continuation_available(route=stored(answers_pending)) is True

    class BudgetAnswerModel:
        async def decide(self, msg, transcript, allowed, repair, tool_ctx=None):
            assert tool_ctx.build_mutation_allowed is False
            assert tool_ctx.pending_build_continuation_available is True
            assert ControlName.PROPOSE_REQUIREMENTS.value in (tool_ctx.offered_controls or ())
            return normalize_control(
                ToolCall(
                    call_id="budget_reply",
                    name="propose_requirements",
                    arguments={
                        "continuation_task_id": str(tool_ctx.pending.task_message_id),
                        "items": [
                            {
                                "target": "GOAL",
                                "subject": "SETUP",
                                "predicate": "budget",
                                "operator": "LTE",
                                "value": 30_000_000,
                                "unit": "VND",
                                "quote": "30 triệu",
                            }
                        ]
                    },
                ),
                [],
                msg,
                tool_ctx,
            )

    service = PCBuildApplicationService()
    flow = build_flexible_graph(
        BudgetAnswerModel(),
        ToolDispatcher(Catalog(), service),
        ctx_build,
        [CompletionRequirement(kind="BUILD", constraints_revision=0)],
        Budget(),
        conversation_revision=1,
        publication=binding,
        **routed(answers_pending),
    )
    terminal = await flow.ainvoke(request.execution_input())
    published = revalidate_flexible_publication(
        terminal,
        accepted,
        request,
        owner=ctx_build.account_id,
        run_id=ctx_build.run_id,
        base_ref=CheckpointRefV1(thread_id=ctx_build.conversation_id, checkpoint_id="c1"),
        service=service,
    )
    assert published.flexible.status == "WAITING_INPUT"
    assert published.flexible.clarification.missing_fields == ["USE_CASE_REQUIRED"]
    assert any(
        goal.predicate == "budget" and goal.value.amount == 30_000_000
        for goal in published.requirement_state.goals.values()
    )


# ---------------------------------------------------------------------------
# 8 & 9. Multi-intent BUILD + LOOKUP obligation projection & omitted obligations rejected
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_multi_intent_projects_obligations_and_rejects_omitted_obligation(realistic_catalog):
    ctx = context(build_state(), rows(realistic_catalog))
    tasks = [
        CompletionRequirement(kind="BUILD", constraints_revision=ctx.requirements.revision),
        CompletionRequirement(kind="ANSWER"),
    ]
    ctx_with_obligations = ctx.model_copy(
        update={"completion_requirements": tasks, "build_mutation_allowed": True}
    )
    messages, _ = build_react_request(
        "Build PC 30 triệu và tìm bàn phím Bluetooth", [], (), None, ctx_with_obligations
    )
    _, raw_data = messages[0].content.split(" Application context (data): ", 1)
    payload = json.loads(raw_data)
    assert payload["obligations"] == [
        {"index": 0, "kind": "BUILD"},
        {"index": 1, "kind": "ANSWER"},
    ]

    service = PCBuildApplicationService()
    dispatcher = ToolDispatcher(KeyboardCatalog(), service)
    build_res = await dispatcher.execute(
        ToolCall(call_id="b1", name="build_pc", arguments={}), ctx_with_obligations
    )
    search_res = await dispatcher.execute(
        ToolCall(call_id="s1", name="search_catalog", arguments={"query": "bàn phím"}),
        ctx_with_obligations,
    )

    # Omitting ANSWER obligation (only submitting BUILD) MUST be rejected.
    omitted_single = FinalAnswerAction(
        outcome="BUILT",
        answer=AnswerCandidate(
            text="Cấu hình",
            build_ref=build_res.result.build_ref,
            evidence_refs=build_res.evidence_refs,
        ),
        supporting_tool_call_ids=["b1"],
    )
    with pytest.raises(ValueError, match="BuildResult"):
        validate_final_answer(omitted_single, [build_res, search_res], ctx_with_obligations, tasks, service)

    # Omitting index 1 in MULTI_TASK MUST raise InvalidTaskAnswer([1]).
    omitted_multi = FinalAnswerAction(
        outcome="MULTI_TASK",
        answer=AnswerCandidate(text="Aggregate"),
        task_answers=[
            {
                "task_index": 0,
                "outcome": "BUILT",
                "answer": {
                    "text": "Cấu hình",
                    "build_ref": build_res.result.build_ref,
                    "evidence_refs": build_res.evidence_refs,
                },
                "supporting_tool_call_ids": ["b1"],
            }
        ],
    )
    with pytest.raises(InvalidTaskAnswer) as exc_info:
        validate_final_answer(omitted_multi, [build_res, search_res], ctx_with_obligations, tasks, service)
    assert exc_info.value.task_indices == [1]

    # Providing both BUILD and ANSWER obligations succeeds with MULTI_TASK COMPLETED.
    complete_multi = FinalAnswerAction(
        outcome="MULTI_TASK",
        answer=AnswerCandidate(text="Aggregate"),
        task_answers=[
            {
                "task_index": 0,
                "outcome": "BUILT",
                "answer": {
                    "text": "Cấu hình PC",
                    "build_ref": build_res.result.build_ref,
                    "evidence_refs": build_res.evidence_refs,
                },
                "supporting_tool_call_ids": ["b1"],
            },
            {
                "task_index": 1,
                "outcome": "ANSWERED",
                "answer": {
                    "text": "Keychron K8",
                    "evidence_refs": search_res.evidence_refs,
                },
                "supporting_tool_call_ids": ["s1"],
            },
        ],
    )
    answer = validate_final_answer(
        complete_multi, [build_res, search_res], ctx_with_obligations, tasks, service
    )
    assert answer.status == "COMPLETED"
    assert [row.task.kind for row in answer.task_outcomes] == ["BUILD", "ANSWER"]
    assert answer.build_ref == build_res.result.build_ref


# ---------------------------------------------------------------------------
# 10. Unauthorized publication fail-closed across all publication entrypoints
# ---------------------------------------------------------------------------


def test_unauthorized_publication_fails_closed_at_bind_waiting_and_answer():
    ctx = context()
    assert ctx.build_mutation_allowed is False
    accepted = base_snapshot(ctx)
    message = "1. Văn phòng 2. Layout 87 3. Cơ 4. Bluetooth 5. Dưới 2tr"
    decision = _keyboard_unsupported_proposal(message, ctx)
    action = decision.action
    assert isinstance(action, ProposeRequirementsAction)
    receipt = admit_source_draft(
        ctx.requirements,
        action,
        run_id=ctx.run_id,
        message=message,
        catalog=[],
    )
    changed = apply_user_receipt(
        ctx.requirements,
        receipt,
        run_id=ctx.run_id,
        message=message,
        catalog=[],
    )
    build_tasks = [CompletionRequirement(kind="BUILD", constraints_revision=0)]

    # 10a. evidence_requirements MUST NOT manufacture [BUILD] from AskClarificationAction without authority.
    clarify = AskClarificationAction(question="Ngân sách?", missing_fields=["BUDGET_REQUIRED"])
    assert evidence_requirements({"action": clarify.model_dump(mode="json")}, [], ctx) == []

    # 10b. bind_publication_context rejects unauthorized user_receipts even if build_tasks is passed.
    with pytest.raises(ValueError, match="not authorized"):
        bind_publication_context(
            accepted,
            ctx,
            build_tasks,
            user_receipts=[receipt],
            user_message=message,
        )

    # 10c. prepare_waiting_publication rejects unauthorized AskClarificationAction (unsupported limitation).
    unsupported = unsupported_requirements(changed, [])
    limitation = unsupported_limitation(unsupported)
    waiting_values = {
        "phase": "WAITING_INPUT",
        "message": message,
        "working_requirements": changed.model_dump(mode="json"),
        "decision": {"action": limitation.model_dump(mode="json")},
        "clarification": limitation.model_dump(mode="json"),
        "user_receipts": [receipt.model_dump(mode="json")],
    }
    with pytest.raises(ValueError, match="not authorized"):
        prepare_waiting_publication(
            waiting_values,
            accepted,
            ctx,
            build_tasks,
            source_message=message,
            conversation_revision=0,
            user_receipts=[receipt],
        )

    # Even without user_receipts, AskClarificationAction on unauthorized turn fails closed.
    waiting_no_receipt = {
        "phase": "WAITING_INPUT",
        "message": message,
        "working_requirements": ctx.requirements.model_dump(mode="json"),
        "decision": {"action": clarify.model_dump(mode="json")},
        "clarification": clarify.model_dump(mode="json"),
    }
    with pytest.raises(ValueError, match="prerequisites"):
        prepare_waiting_publication(
            waiting_no_receipt,
            accepted,
            ctx,
            build_tasks,
            source_message=message,
            conversation_revision=0,
        )

    # 10d. prepare_answer_publication rejects unauthorized user_receipts.
    answer_values = {
        "phase": "READY_TO_PUBLISH",
        "message": message,
        "working_requirements": changed.model_dump(mode="json"),
        "decision": {
            "action": FinalAnswerAction(
                outcome="ANSWERED",
                answer=AnswerCandidate(text="Keychron K8", evidence_refs=["catalog:keyboard:k8"]),
            ).model_dump(mode="json")
        },
        "ledger": [],
        "answer": {},
    }
    with pytest.raises(ValueError, match="not authorized"):
        prepare_answer_publication(
            answer_values,
            accepted,
            ctx,
            [CompletionRequirement(kind="ANSWER")],
            PCBuildApplicationService(),
            user_receipts=[receipt],
            user_message=message,
        )


# ---------------------------------------------------------------------------
# 11. Legacy checkpoint recovery without build_mutation_allowed field
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_legacy_checkpoint_recovery_without_build_mutation_allowed_field():
    # 11a. Raw legacy ToolContext payload without build_mutation_allowed deserializes safely and fails closed.
    ctx = context()
    legacy_ctx_payload = ctx.model_dump(mode="json")
    legacy_ctx_payload.pop("build_mutation_allowed", None)
    restored_ctx = ToolContext.model_validate(legacy_ctx_payload)
    assert restored_ctx.build_mutation_allowed is False
    assert ControlName.PROPOSE_REQUIREMENTS not in allowed_controls(
        [], restored_ctx, None, "Tôi muốn mua bàn phím"
    )

    # 11b. Genuine build checkpoint serialized without build_mutation_allowed still revalidates cleanly!
    accepted = base_snapshot(ctx)
    request = TurnRequestV2(
        conversation_id=ctx.conversation_id,
        request_id=uuid4(),
        expected_revision=0,
        message="Build PC 20 tr",
    )
    binding = FlexiblePublicationInput.for_request(accepted, request, owner=ctx.account_id)
    service = PCBuildApplicationService()

    class BuildBudgetModel:
        async def decide(self, msg, transcript, allowed, repair, tool_ctx=None):
            return normalize_control(
                ToolCall(
                    call_id="b20",
                    name="propose_requirements",
                    arguments={
                        "items": [
                            {
                                "target": "GOAL",
                                "subject": "SETUP",
                                "predicate": "budget",
                                "operator": "LTE",
                                "value": 20_000_000,
                                "unit": "VND",
                                "quote": "20 tr",
                            }
                        ]
                    },
                ),
                [],
                msg,
                tool_ctx,
            )

    flow = build_flexible_graph(
        BuildBudgetModel(),
        ToolDispatcher(Catalog(), service),
        ctx,
        [],
        Budget(),
        conversation_revision=0,
        publication=binding,
        task_catalog=Catalog(),
        **routed(build_route("Build PC 20 tr")),
    )
    terminal = await flow.ainvoke(request.execution_input())
    # Strip build_mutation_allowed from checkpointed publication_context to simulate a pre-fix checkpoint.
    legacy_terminal = deepcopy(terminal)
    legacy_terminal["publication_context"]["context"].pop("build_mutation_allowed", None)
    assert FlexibleExecutionContext.model_validate(legacy_terminal["publication_context"])
    revalidated = revalidate_flexible_publication(
        legacy_terminal,
        accepted,
        request,
        owner=ctx.account_id,
        run_id=ctx.run_id,
        base_ref=CheckpointRefV1(thread_id=ctx.conversation_id, checkpoint_id="legacy-c0"),
        service=service,
    )
    assert revalidated.flexible.status == "WAITING_INPUT"
    assert revalidated.flexible.clarification.missing_fields == ["USE_CASE_REQUIRED"]
