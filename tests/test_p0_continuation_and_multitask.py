"""Comprehensive P0/P1 regression suite covering:
- Pending BUILD continuation isolation & explicit task identity binding
- Side-answer preservation without is_read_request() regex dependency
- Pending BUILD -> standalone shopping -> resume BUILD 3-turn lifecycle
- Task-scoped BUILD provenance (SET/CLEAR/expanded-span rejection)
- Multi-task validate_task_answers() BuildResult rejection & BUILD-research allowance
- Task-aware context projection isolation
- Genuine BUILD continuation with extra requirements & unsupported accessory removal
- LOOKUP + RESEARCH unrelated to PC Builder
- Honest structural-vs-semantic misclassification boundary documentation
"""

from __future__ import annotations

import json
from copy import deepcopy
from datetime import UTC, datetime
from uuid import UUID, uuid4

import pytest
from test_build_authority_graph import build_route
from test_flexible_outcomes import fact_result
from test_flexible_publication import base_snapshot
from test_p0_build_authorization_and_tasks import (
    SHOPPING,
    KeyboardCatalog,
    routed,
    stored,
)
from test_react_graph import Budget
from test_react_research_tools import MockSearchClient, MockWebPageReader
from test_react_tools import context
from test_react_tools import state as build_state
from test_requirement_pipeline import rows
from test_saved_build_explanation import saved_context
from test_turn_routing import route as intents

from ai_service.capabilities.assistant.react.action_policy import (
    RequestIntent,
    RouteClause,
    TurnRoute,
)
from ai_service.capabilities.assistant.react.actions import (
    AskClarificationAction,
    FinalAnswerAction,
    FlexibleDecision,
    ProposeRequirementsAction,
    RespondAction,
)
from ai_service.capabilities.assistant.react.contracts import (
    AnswerCandidate,
    CompletionRequirement,
    ProductEvidence,
    ToolCall,
    ToolName,
)
from ai_service.capabilities.assistant.react.control_actions import (
    ControlName,
    normalize_control,
)
from ai_service.capabilities.assistant.react.outcomes import (
    InvalidTaskAnswer,
    TaskOutcome,
    validate_final_answer,
)
from ai_service.capabilities.assistant.react.publication import (
    bind_publication_context,
)
from ai_service.capabilities.assistant.react.published_state import (
    FlexiblePublishedState,
    build_authority_digest,
)
from ai_service.capabilities.assistant.react.snapshot_publication import (
    FlexiblePublicationInput,
    revalidate_flexible_publication,
)
from ai_service.capabilities.assistant.react.tools import ToolDispatcher
from ai_service.capabilities.assistant.react.turn_contracts import TurnRequestV2
from ai_service.capabilities.assistant.requirements.tasks import (
    TaskDraftBatch,
    validate_multi_task_spans,
)
from ai_service.capabilities.assistant.requirements.user_admission import (
    admit_source_draft,
)
from ai_service.capabilities.assistant.stateful_contracts import CheckpointRefV1
from ai_service.capabilities.pc_builder.application.service import (
    PCBuildApplicationService,
)
from ai_service.infrastructure.graph.flexible import build_flexible_graph
from ai_service.infrastructure.providers.react_model import build_react_request


def pending_reply_route(
    kind: RequestIntent, quote: str, relation: str | None, *, sources=()
) -> TurnRoute:
    """The router's reading of a reply to an open BUILD question (typed, never wording)."""
    return TurnRoute(
        clauses=[RouteClause(kind=kind, quote=quote)] if kind == RequestIntent.BUILD else [],
        intents=[] if kind == RequestIntent.BUILD else [kind],
        slots=[],
        sources=list(sources),
        mutation_intent=kind == RequestIntent.BUILD,
        requires_clarification=False,
        pending_relation=relation,
    )


class MultiProductCatalog(KeyboardCatalog):
    def __init__(self) -> None:
        super().__init__()
        now = datetime(2026, 12, 15, 0, 0, tzinfo=UTC)
        self.headset = ProductEvidence(
            product_id=UUID("22222222-3333-4444-5555-666666666666"),
            name="Tai nghe Gaming Logitech G431",
            price_vnd=1_390_000,
            in_stock=True,
            specifications={"driver": "50mm", "connectivity": "USB / 3.5mm"},
            evidence_ref="catalog:headset:g431",
            retrieved_at=now,
        )
        self.gpu = ProductEvidence(
            product_id=UUID("33333333-4444-5555-6666-777777777777"),
            name="ASUS Dual RTX 4070 Super 12GB",
            price_vnd=15_990_000,
            in_stock=True,
            specifications={"vram_gb": 12, "tdp_watts": 220},
            evidence_ref="catalog:gpu:rtx4070",
            retrieved_at=now,
        )
        self.ram = ProductEvidence(
            product_id=UUID("44444444-5555-6666-7777-888888888888"),
            name="Kingston Fury Beast 32GB DDR5",
            price_vnd=2_890_000,
            in_stock=True,
            specifications={"capacity_gb": 32, "memory_type": "DDR5"},
            evidence_ref="catalog:ram:32gb",
            retrieved_at=now,
        )

    async def search(self, query: str, limit: int = 10, **kwargs):
        self.calls += 1
        q = (query or "").casefold()
        if "tai nghe" in q or "headset" in q:
            return [self.headset]
        if "4070" in q or "gpu" in q:
            return [self.gpu]
        if "ram" in q:
            return [self.ram]
        return [self.product]


def _pending_build_clarification_snapshot(
    ctx, *, task_message: str = "Build PC chơi game.", provenance: bool = True
):
    accepted = base_snapshot(ctx)
    task_msg_id = uuid4()
    accepted.flexible = FlexiblePublishedState(
        conversation_id=ctx.conversation_id,
        task_message_id=task_msg_id,
        task_message=task_message,
        status="WAITING_INPUT",
        waiting_message="Bạn dự kiến ngân sách khoảng bao nhiêu cho bộ PC này?",
        waiting_tasks=[
            TaskOutcome(
                task=CompletionRequirement(
                    kind="BUILD", constraints_revision=ctx.requirements.revision
                ),
                status="UNRESOLVED",
            )
        ],
        clarification=AskClarificationAction(
            question="Bạn dự kiến ngân sách khoảng bao nhiêu cho bộ PC này?",
            missing_fields=["BUDGET_REQUIRED"],
        ),
        # Runtime-written provenance; a legacy or polluted pending has none.
        build_authority=build_authority_digest(
            ctx.conversation_id, task_msg_id, task_message, accepted.requirement_state.revision
        )
        if provenance
        else None,
    )
    return accepted, task_msg_id


# ---------------------------------------------------------------------------
# Negative 5 & 6 + Positive 17:
# Pending BUILD -> Standalone shopping (NOT starting with "Tìm") -> Resume BUILD
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "side_message,expected_product_name",
    [
        ("Tôi muốn mua bàn phím dưới 2tr.", "Keychron K8"),
        ("Giờ cần tai nghe thôi ấy.", "Logitech G431"),
    ],
)
async def test_pending_build_to_standalone_shopping_then_resume_build_3_turns(
    realistic_catalog, side_message: str, expected_product_name: str
):
    hw_rows = rows(realistic_catalog)
    ctx = context(catalog=hw_rows)
    catalog = MultiProductCatalog()
    service = PCBuildApplicationService()

    # Turn 1: "Build PC chơi game." -> admits WORKLOAD.use_case, asks BUDGET_REQUIRED (WAITING_INPUT).
    t1_msg = "Build PC chơi game 1440p."
    t1_req = TurnRequestV2(
        conversation_id=ctx.conversation_id,
        request_id=uuid4(),
        expected_revision=0,
        message=t1_msg,
    )
    accepted0 = base_snapshot(ctx)
    b1 = FlexiblePublicationInput.for_request(accepted0, t1_req, owner=ctx.account_id)
    t1_route = build_route(t1_msg)
    assert b1.build_mutation_allowed() is False  # no route, no authority
    assert b1.build_mutation_allowed(route=stored(t1_route)) is True

    class Turn1Model:
        async def decide(self, msg, transcript, allowed, repair, tool_ctx=None):
            return normalize_control(
                ToolCall(
                    call_id="t1_wc",
                    name="propose_requirements",
                    arguments={
                        "items": [
                            {
                                "target": "GOAL",
                                "subject": "WORKLOAD",
                                "predicate": "use_case",
                                "value": "GAMING_1440P",
                                "quote": "chơi game 1440p",
                            }
                        ]
                    },
                ),
                [],
                msg,
                tool_ctx,
            )

    flow1 = build_flexible_graph(
        Turn1Model(),
        ToolDispatcher(catalog, service),
        ctx,
        [],
        Budget(),
        conversation_revision=0,
        publication=b1,
        task_catalog=catalog,
        **routed(t1_route),
    )
    term1 = await flow1.ainvoke(t1_req.execution_input())
    accepted1 = revalidate_flexible_publication(
        term1,
        accepted0,
        t1_req,
        owner=ctx.account_id,
        run_id=ctx.run_id,
        base_ref=CheckpointRefV1(thread_id=ctx.conversation_id, checkpoint_id="c0"),
        service=service,
    )
    assert accepted1.flexible.status == "WAITING_INPUT"
    assert accepted1.flexible.clarification.missing_fields == ["BUDGET_REQUIRED"]
    pending_task_id = accepted1.flexible.task_message_id

    # Turn 2: Standalone shopping NOT starting with "Tìm".
    # Model first erroneously tries propose_requirements WITHOUT continuation_task_id -> REJECTED!
    # Then recovers to search_catalog + submit_result -> published as side answer preserving WAITING_INPUT!
    t2_req = TurnRequestV2(
        conversation_id=ctx.conversation_id,
        request_id=uuid4(),
        expected_revision=1,
        message=side_message,
    )
    b2 = FlexiblePublicationInput.for_request(accepted1, t2_req, owner=ctx.account_id)
    # The router reads the shopping reply as independent of the pending question: a side read.
    t2_route = pending_reply_route(RequestIntent.SEARCH, side_message, "INDEPENDENT")
    assert b2.build_mutation_allowed(route=stored(t2_route)) is False
    # The pending BUILD continues only for a CONTINUE route; the independent one never reaches it.
    assert b2.pending_build_continuation_task_id(route=stored(t2_route)) is None
    assert b2.pending_build_continuation_task_id(
        route=stored(pending_reply_route(RequestIntent.BUILD, side_message, "CONTINUE"))
    ) == pending_task_id

    class LeakyThenSideShopModel:
        def __init__(self) -> None:
            self.step = 0

        async def decide(self, msg, transcript, allowed, repair, tool_ctx=None):
            self.step += 1
            assert tool_ctx.build_mutation_allowed is False
            assert tool_ctx.pending_build_continuation_available is False
            assert tool_ctx.read_only_turn is True
            if self.step == 1:
                # Wrong: tries propose_requirements on a side read where it is not offered.
                return normalize_control(
                    ToolCall(
                        call_id="bad_propose",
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
                                    "quote": msg[: min(10, len(msg))],
                                }
                            ]
                        },
                    ),
                    [],
                    msg,
                    tool_ctx,
                )
            if not transcript:
                assert repair is not None and repair.code == "INVALID_ACTION"
                query = "tai nghe" if "tai nghe" in msg.casefold() else "bàn phím"
                return FlexibleDecision(
                    action={
                        "kind": "CALL_TOOL",
                        "call": {
                            "call_id": "side_shop",
                            "name": "search_catalog",
                            "arguments": {"query": query},
                        },
                    }
                )
            return FlexibleDecision(
                action={
                    "kind": "FINAL_ANSWER",
                    "outcome": "ANSWERED",
                    "answer": {
                        "text": expected_product_name,
                        "evidence_refs": transcript[-1].result.evidence_refs,
                    },
                    "supporting_tool_call_ids": ["side_shop"],
                }
            )

    ctx2 = ctx.model_copy(
        update={"run_id": uuid4(), "requirements": accepted1.requirement_state}
    )
    flow2 = build_flexible_graph(
        LeakyThenSideShopModel(),
        ToolDispatcher(catalog, service),
        ctx2,
        [item.task for item in accepted1.flexible.task_outcomes],
        Budget(),
        conversation_revision=1,
        publication=b2,
        **routed(t2_route),
    )
    term2 = await flow2.ainvoke(t2_req.execution_input())
    accepted2 = revalidate_flexible_publication(
        term2,
        accepted1,
        t2_req,
        owner=ctx.account_id,
        run_id=ctx2.run_id,
        base_ref=CheckpointRefV1(thread_id=ctx.conversation_id, checkpoint_id="c1"),
        service=service,
    )
    # Pending BUILD MUST remain intact (NOT COMPLETED, NOT mutated, ZERO BUILD_PC calls)!
    assert accepted2.requirement_state == accepted1.requirement_state
    assert accepted2.requirement_state.revision == accepted1.requirement_state.revision
    assert accepted2.public_build is None
    assert term2["user_receipts"] == []
    assert all(e["call"]["name"] != ToolName.BUILD_PC for e in term2["ledger"])
    assert accepted2.flexible.status == "WAITING_INPUT"
    assert accepted2.flexible.task_message_id == pending_task_id
    assert accepted2.flexible.clarification == accepted1.flexible.clarification
    assert accepted2.flexible.task_outcomes == accepted1.flexible.task_outcomes
    assert expected_product_name in accepted2.flexible.assistant_message

    # Turn 3: User resumes BUILD with "30 triệu" + extra valid RAM requirement outside missing_fields!
    t3_msg = "30 triệu, thêm RAM 32GB"
    t3_req = TurnRequestV2(
        conversation_id=ctx.conversation_id,
        request_id=uuid4(),
        expected_revision=2,
        message=t3_msg,
    )
    b3 = FlexiblePublicationInput.for_request(accepted2, t3_req, owner=ctx.account_id)
    t3_route = pending_reply_route(RequestIntent.BUILD, t3_msg, "CONTINUE")
    assert b3.build_mutation_allowed(route=stored(t3_route)) is False
    assert b3.pending_build_continuation_task_id() is None  # no route, no continuation
    assert b3.pending_build_continuation_task_id(route=stored(t3_route)) == pending_task_id

    class ResumeBuildModel:
        async def decide(self, msg, transcript, allowed, repair, tool_ctx=None):
            if not any(r.call.name == ToolName.BUILD_PC for r in transcript):
                return normalize_control(
                    ToolCall(
                        call_id="resume_budget",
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
                                },
                                {
                                    "target": "REQUIREMENT",
                                    "subject": "RAM",
                                    "predicate": "capacity",
                                    "operator": "GTE",
                                    "value": 32,
                                    "unit": "GB",
                                    "quote": "RAM 32GB",
                                },
                            ],
                        },
                    ),
                    [],
                    msg,
                    tool_ctx,
                )
            build_row = next(r for r in transcript if r.call.name == ToolName.BUILD_PC)
            return FlexibleDecision(
                action={
                    "kind": "FINAL_ANSWER",
                    "outcome": "BUILT",
                    "answer": {
                        "text": "Cấu hình PC 30 triệu với 32GB RAM đã sẵn sàng.",
                        "build_ref": build_row.result.result.build_ref,
                        "evidence_refs": build_row.result.evidence_refs,
                    },
                    "supporting_tool_call_ids": [build_row.call.call_id],
                }
            )

    ctx3 = ctx.model_copy(
        update={"run_id": uuid4(), "requirements": accepted2.requirement_state}
    )
    flow3 = build_flexible_graph(
        ResumeBuildModel(),
        ToolDispatcher(catalog, service),
        ctx3,
        [item.task for item in accepted2.flexible.task_outcomes],
        Budget(),
        conversation_revision=2,
        publication=b3,
        **routed(t3_route),
    )
    term3 = await flow3.ainvoke(t3_req.execution_input())
    accepted3 = revalidate_flexible_publication(
        term3,
        accepted2,
        t3_req,
        owner=ctx.account_id,
        run_id=ctx3.run_id,
        base_ref=CheckpointRefV1(thread_id=ctx.conversation_id, checkpoint_id="c2"),
        service=service,
    )
    assert accepted3.flexible.status == "COMPLETED"
    assert accepted3.public_build is not None
    assert len(term3["user_receipts"]) == 1
    assert sum(1 for e in term3["ledger"] if e["call"]["name"] == ToolName.BUILD_PC) == 1
    assert any(
        r.subject == "RAM" and r.predicate == "capacity" and r.value.amount == 32
        for r in accepted3.requirement_state.requirements.values()
    )


# ---------------------------------------------------------------------------
# Negative 5b: Honest semantic-misclassification boundary vs structural rejection
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pending_build_continuation_structural_rejection_vs_semantic_misclassification_boundary():
    ctx = context()
    accepted, pending_id = _pending_build_clarification_snapshot(ctx)
    msg = "Tôi muốn mua bàn phím dưới 2tr."
    req = TurnRequestV2(
        conversation_id=ctx.conversation_id,
        request_id=uuid4(),
        expected_revision=1,
        message=msg,
    )
    binding = FlexiblePublicationInput.for_request(accepted, req, owner=ctx.account_id)
    # Only a route that reads the reply as answering the pending question can continue it.
    cont = stored(pending_reply_route(RequestIntent.BUILD, "dưới 2tr", "CONTINUE"))
    independent = stored(pending_reply_route(RequestIntent.SEARCH, msg, "INDEPENDENT"))
    assert binding.pending_build_continuation_task_id() is None
    assert binding.pending_build_continuation_task_id(route=independent) is None
    assert binding.pending_build_continuation_task_id(route=cont) == pending_id

    # 1. Wrong continuation_task_id is structurally rejected at both runtime and publication.
    wrong_id_action = normalize_control(
        ToolCall(
            call_id="wrong_id",
            name="propose_requirements",
            arguments={
                "continuation_task_id": str(uuid4()),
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
                ],
            },
        ),
        [],
        msg,
        ctx,
    ).action
    assert isinstance(wrong_id_action, ProposeRequirementsAction)
    wrong_receipt = admit_source_draft(
        ctx.requirements, wrong_id_action, run_id=ctx.run_id, message=msg, catalog=[]
    )
    assert wrong_receipt is not None
    with pytest.raises(ValueError, match="not authorized"):
        bind_publication_context(
            accepted,
            ctx,
            [CompletionRequirement(kind="BUILD", constraints_revision=0)],
            user_receipts=[wrong_receipt],
            user_message=msg,
            build_mutation_allowed=binding.build_mutation_allowed(route=cont),
            expected_continuation_task_id=binding.pending_build_continuation_task_id(route=cont),
        )

    # 2. Honest boundary documentation: if a model explicitly supplies the exact
    # pending_id AND a verbatim quote ("dưới 2tr"), all structural contracts are
    # satisfied; structural validation cannot independently refute semantic error.
    spoofed_action = normalize_control(
        ToolCall(
            call_id="spoofed",
            name="propose_requirements",
            arguments={
                "continuation_task_id": str(pending_id),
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
                ],
            },
        ),
        [],
        msg,
        ctx,
    ).action
    assert isinstance(spoofed_action, ProposeRequirementsAction)
    spoofed_receipt = admit_source_draft(
        ctx.requirements, spoofed_action, run_id=ctx.run_id, message=msg, catalog=[]
    )
    assert spoofed_receipt is not None
    bound_ctx, _ = bind_publication_context(
        accepted,
        ctx,
        [CompletionRequirement(kind="BUILD", constraints_revision=0)],
        user_receipts=[spoofed_receipt],
        user_message=msg,
        build_mutation_allowed=binding.build_mutation_allowed(route=cont),
        expected_continuation_task_id=binding.pending_build_continuation_task_id(route=cont),
    )
    assert any(
        g.predicate == "budget" and g.value.amount == 2_000_000
        for g in bound_ctx.requirements.goals.values()
    )

    # 3. The same spoofed proposal under a route that does not continue the pending question
    # (independent, or no route at all) gets no continuation authority and is rejected.
    for other in (independent, None):
        with pytest.raises(ValueError, match="not authorized"):
            bind_publication_context(
                accepted,
                ctx,
                [CompletionRequirement(kind="BUILD", constraints_revision=0)],
                user_receipts=[spoofed_receipt],
                user_message=msg,
                build_mutation_allowed=binding.build_mutation_allowed(route=other),
                expected_continuation_task_id=binding.pending_build_continuation_task_id(
                    route=other
                ),
            )


# ---------------------------------------------------------------------------
# Negative 4: Full 5-turn Case B (Headset -> keyboard -> prefs -> "Bỏ" -> headset)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_case_b_five_turn_category_switches_zero_build_leakage():
    ctx = context()
    catalog = MultiProductCatalog()
    service = PCBuildApplicationService()
    accepted = base_snapshot(ctx)
    turns = [
        ("Hi tôi muốn mua tai nghe.", "respond", None),
        ("Đổi ý rồi tôi muốn mua bàn phím", "respond", None),
        ("1. Văn phòng 2. Layout 87 3. Cơ 4. Bluetooth 5. Dưới 2tr", "search", "bàn phím"),
        ("Bỏ", "respond", None),
        ("Giờ cần tai nghe thôi ấy.", "search", "tai nghe"),
    ]
    for rev, (msg, mode, query) in enumerate(turns):
        req = TurnRequestV2(
            conversation_id=ctx.conversation_id,
            request_id=uuid4(),
            expected_revision=rev,
            message=msg,
        )
        binding = FlexiblePublicationInput.for_request(accepted, req, owner=ctx.account_id)
        assert binding.build_mutation_allowed() is False
        assert binding.pending_build_continuation_available() is False

        # A lookup turn is routed as shopping, which rules BUILD out; a clarifying reply is routed
        # as general conversation, which leaves a proposal eligible (staging only).
        turn_route = SHOPPING if mode == "search" else intents("GENERAL")

        class TurnModel:
            def __init__(self, m: str, q: str | None, turn_rev: int) -> None:
                self.m = m
                self.q = q
                self.turn_rev = turn_rev

            async def decide(self, message, transcript, allowed, repair, tool_ctx=None):
                assert tool_ctx.build_mutation_allowed is False
                assert tool_ctx.pending_build_continuation_available is False
                if self.m == "search":
                    assert ControlName.PROPOSE_REQUIREMENTS.value not in (
                        tool_ctx.offered_controls or ()
                    )
                if self.m == "respond":
                    return FlexibleDecision(action=RespondAction(text="Bạn muốn tìm mẫu nào?"))
                if not transcript:
                    return FlexibleDecision(
                        action={
                            "kind": "CALL_TOOL",
                            "call": {
                                "call_id": f"s_{self.turn_rev}",
                                "name": "search_catalog",
                                "arguments": {"query": self.q},
                            },
                        }
                    )
                return FlexibleDecision(
                    action={
                        "kind": "FINAL_ANSWER",
                        "outcome": "ANSWERED",
                        "answer": {
                            "text": transcript[-1].result.result.products[0].name,
                            "evidence_refs": transcript[-1].result.evidence_refs,
                        },
                        "supporting_tool_call_ids": [f"s_{self.turn_rev}"],
                    }
                )

        run_ctx = ctx.model_copy(
            update={"run_id": uuid4(), "requirements": accepted.requirement_state}
        )
        flow = build_flexible_graph(
            TurnModel(mode, query, rev),
            ToolDispatcher(catalog, service),
            run_ctx,
            [],
            Budget(),
            conversation_revision=rev,
            publication=binding,
            task_catalog=catalog,
            **routed(turn_route),
        )
        term = await flow.ainvoke(req.execution_input())
        accepted = revalidate_flexible_publication(
            term,
            accepted,
            req,
            owner=ctx.account_id,
            run_id=run_ctx.run_id,
            base_ref=CheckpointRefV1(thread_id=ctx.conversation_id, checkpoint_id=f"c{rev}"),
            service=service,
        )
        assert accepted.requirement_state.goals == {}
        assert accepted.requirement_state.requirements == {}
        assert accepted.public_build is None
        assert term["user_receipts"] == []
        assert all(e["call"]["name"] != ToolName.BUILD_PC for e in term["ledger"])
    assert "Logitech G431" in accepted.flexible.assistant_message


# ---------------------------------------------------------------------------
# Negative 8: Legacy polluted WAITING_INPUT & unsupported_repair fails closed
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_legacy_polluted_waiting_and_unsupported_repair_fail_closed():
    ctx = context()
    accepted, _ = _pending_build_clarification_snapshot(
        ctx,
        task_message="1. Văn phòng 2. Layout 87 3. Cơ 4. Bluetooth 5. Dưới 2tr",
        provenance=False,  # legacy or polluted: no runtime proof that BUILD authority held
    )
    req = TurnRequestV2(
        conversation_id=ctx.conversation_id,
        request_id=uuid4(),
        expected_revision=1,
        message="Bỏ",
    )
    binding = FlexiblePublicationInput.for_request(accepted, req, owner=ctx.account_id)
    assert binding.build_mutation_allowed() is False
    assert binding.pending_build_continuation_available() is False
    assert binding.pending_build_continuation_task_id() is None

    # Even if a model tries propose_requirements with the polluted pending task_message_id, it fails closed!
    bad_action = normalize_control(
        ToolCall(
            call_id="polluted_prop",
            name="propose_requirements",
            arguments={
                "continuation_task_id": str(accepted.flexible.task_message_id),
                "items": [
                    {
                        "target": "REQUIREMENT",
                        "subject": "KEYBOARD",
                        "predicate": "selection",
                        "value": "Bỏ",
                        "quote": "Bỏ",
                    }
                ],
            },
        ),
        [],
        "Bỏ",
        ctx,
    )

    class PollutedModel:
        def __init__(self) -> None:
            self.calls = 0

        async def decide(self, msg, transcript, allowed, repair, tool_ctx=None):
            self.calls += 1
            if self.calls == 1:
                return bad_action
            assert repair is not None and repair.code == "INVALID_ACTION"
            return FlexibleDecision(action=RespondAction(text="Mình đã dừng lại, bạn cần tìm gì?"))

    service = PCBuildApplicationService()
    flow = build_flexible_graph(
        PollutedModel(),
        ToolDispatcher(MultiProductCatalog(), service),
        ctx,
        [CompletionRequirement(kind="BUILD", constraints_revision=0)],
        Budget(),
        conversation_revision=1,
        publication=binding,
    )
    term = await flow.ainvoke(req.execution_input())
    assert term["user_receipts"] == []
    assert term.get("unsupported_repair") is None
    assert term["ledger"] == []


# ---------------------------------------------------------------------------
# Negative 11 + Positive 20: Multi-task validate_task_answers() BuildResult
# rejected on standalone ANSWER, allowed on BUILD-related research_pc_build
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_multi_task_validate_task_answers_rejects_build_result_on_standalone_answer_but_allows_build_research(
    realistic_catalog,
):
    ctx = context(build_state(), rows(realistic_catalog))
    service = PCBuildApplicationService()
    dispatcher = ToolDispatcher(
        MultiProductCatalog(),
        service,
        search_client=MockSearchClient(),
        reader=MockWebPageReader(),
    )
    build_res = await dispatcher.execute(
        ToolCall(call_id="b1", name="build_pc", arguments={}), ctx
    )
    tasks = [
        CompletionRequirement(kind="BUILD", constraints_revision=ctx.requirements.revision),
        CompletionRequirement(kind="ANSWER"),
    ]

    # 11a. Standalone ANSWER citing ONLY BuildResult -> REJECTED with InvalidTaskAnswer([1])!
    cheating_build_only = FinalAnswerAction(
        outcome="MULTI_TASK",
        answer=AnswerCandidate(text="Aggregate"),
        task_answers=[
            {
                "task_index": 0,
                "outcome": "BUILT",
                "answer": {
                    "text": "PC build",
                    "build_ref": build_res.result.build_ref,
                    "evidence_refs": build_res.evidence_refs,
                },
                "supporting_tool_call_ids": ["b1"],
            },
            {
                "task_index": 1,
                "outcome": "ANSWERED",
                "answer": {
                    "text": "Fake standalone answer using BuildResult",
                    "evidence_refs": build_res.evidence_refs,
                },
                "supporting_tool_call_ids": ["b1"],
            },
        ],
    )
    with pytest.raises(InvalidTaskAnswer) as exc1:
        validate_final_answer(cheating_build_only, [build_res], ctx, tasks, service)
    assert exc1.value.task_indices == [1]

    # 11b. Standalone ANSWER mixing catalog result + unrelated build_ref -> REJECTED!
    cat_res = await dispatcher.execute(
        ToolCall(call_id="s1", name="search_catalog", arguments={"query": "bàn phím"}), ctx
    )
    cheating_mixed_ref = FinalAnswerAction(
        outcome="MULTI_TASK",
        answer=AnswerCandidate(text="Aggregate"),
        task_answers=[
            {
                "task_index": 0,
                "outcome": "BUILT",
                "answer": {
                    "text": "PC build",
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
                    "build_ref": build_res.result.build_ref,
                    "evidence_refs": [*cat_res.evidence_refs, *build_res.evidence_refs],
                },
                "supporting_tool_call_ids": ["s1", "b1"],
            },
        ],
    )
    with pytest.raises(InvalidTaskAnswer) as exc2:
        validate_final_answer(cheating_mixed_ref, [build_res, cat_res], ctx, tasks, service)
    assert exc2.value.task_indices == [1]

    # 20. Legitimate BUILD + research_pc_build citing build_ref + research evidence -> ACCEPTED!
    build_research_res = await dispatcher.execute(
        ToolCall(
            call_id="r1",
            name="research_pc_build",
            arguments={"build_ref": str(build_res.result.build_ref)},
        ),
        ctx,
        records=[],
    )
    # Execute research_pc_build with ledger containing build_res
    from ai_service.capabilities.assistant.react.contracts import ToolRecord

    build_research_res = await dispatcher.execute(
        ToolCall(
            call_id="r1",
            name="research_pc_build",
            arguments={"build_ref": str(build_res.result.build_ref)},
        ),
        ctx,
        records=[
            ToolRecord(
                call=ToolCall(call_id="b1", name="build_pc", arguments={}),
                result=build_res,
                origin_run_id=ctx.run_id,
            )
        ],
    )
    assert build_research_res.status == "COMPLETED"
    valid_build_research = FinalAnswerAction(
        outcome="MULTI_TASK",
        answer=AnswerCandidate(text="Aggregate"),
        task_answers=[
            {
                "task_index": 0,
                "outcome": "BUILT",
                "answer": {
                    "text": "PC build",
                    "build_ref": build_res.result.build_ref,
                    "evidence_refs": build_res.evidence_refs,
                },
                "supporting_tool_call_ids": ["b1"],
            },
            {
                "task_index": 1,
                "outcome": "ANSWERED",
                "answer": {
                    "text": "1440p Very High Average 78 FPS",
                    "build_ref": build_res.result.build_ref,
                    "evidence_refs": [*build_res.evidence_refs, *build_research_res.evidence_refs],
                    "web_excerpts": [
                        {
                            "evidence_ref": build_research_res.evidence_refs[0],
                            "quote": "Resolution: 1440p Very High -> Average 72 FPS.",
                        }
                    ],
                },
                "supporting_tool_call_ids": ["r1"],
            },
        ],
    )
    validated = validate_final_answer(
        valid_build_research, [build_res, build_research_res], ctx, tasks, service
    )
    assert validated.status == "COMPLETED"
    assert [t.status for t in validated.task_outcomes] == ["COMPLETED", "COMPLETED"]


# ---------------------------------------------------------------------------
# Negative 10 & 12 + Positive 19:
# Registered multi-intent task spans block cross-task budget mixing (SET & CLEAR),
# reject expanded BUILD spans, and block omitting secondary ANSWER task!
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_registered_multi_intent_blocks_cross_task_budget_mixing_and_omitted_secondary_task(
    realistic_catalog,
):
    hw_rows = rows(realistic_catalog)
    ctx = context(catalog=hw_rows)
    catalog = MultiProductCatalog()
    service = PCBuildApplicationService()
    msg = "Build PC chơi game 1440p 30 triệu và tìm bàn phím Bluetooth dưới 2 triệu."
    build_span_end = msg.index(" và ")
    ans_span_start = msg.index("tìm ")

    # Span sanity check: BUILD span swallowing ANSWER span is rejected.
    with pytest.raises(ValueError, match="swallow"):
        validate_multi_task_spans(
            TaskDraftBatch(
                tasks=[
                    {"kind": "BUILD", "start": 0, "end": len(msg), "quote": msg},
                    {
                        "kind": "ANSWER",
                        "start": ans_span_start,
                        "end": len(msg),
                        "quote": msg[ans_span_start:],
                    },
                ]
            )
        )

    accepted = base_snapshot(ctx)
    req = TurnRequestV2(
        conversation_id=ctx.conversation_id,
        request_id=uuid4(),
        expected_revision=0,
        message=msg,
    )
    binding = FlexiblePublicationInput.for_request(accepted, req, owner=ctx.account_id)
    # Tasks are registered from the route: each clause is one task with its own span.
    multi_route = TurnRoute(
        clauses=[
            RouteClause(kind=RequestIntent.BUILD, quote=msg[:build_span_end]),
            RouteClause(kind=RequestIntent.SEARCH, quote=msg[ans_span_start:]),
        ],
        slots=[],
        sources=[],
        mutation_intent=True,
        requires_clarification=False,
    )

    class MixedBudgetThenFixModel:
        def __init__(self) -> None:
            self.step = 0
            self.saw_span_rejection = False
            self.saw_omitted_rejection = False

        async def decide(self, message, transcript, allowed, repair, tool_ctx=None):
            self.step += 1
            if self.step == 1:
                # The route registered BUILD + ANSWER with disjoint spans; the model tries to
                # mix the keyboard budget (2M) into BUILD.
                return FlexibleDecision(
                    action=normalize_control(
                        ToolCall(
                            call_id="bad_budget_mix",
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
                                        "quote": "dưới 2 triệu",
                                    }
                                ]
                            },
                        ),
                        [],
                        message,
                        tool_ctx,
                    ).action,
                )
            if self.step == 2:
                assert repair is not None and repair.code == "INVALID_ACTION"
                assert "outside registered BUILD task spans" in repair.missing_fields[0]
                self.saw_span_rejection = True
                # Now propose the actual BUILD budget (30M) & workload from the BUILD span!
                return normalize_control(
                    ToolCall(
                        call_id="good_build_reqs",
                        name="propose_requirements",
                        arguments={
                            "items": [
                                {
                                    "target": "GOAL",
                                    "subject": "SETUP",
                                    "predicate": "budget",
                                    "operator": "LTE",
                                    "value": 30_000_000,
                                    "unit": "VND",
                                    "quote": "30 triệu",
                                },
                                {
                                    "target": "GOAL",
                                    "subject": "WORKLOAD",
                                    "predicate": "use_case",
                                    "value": "GAMING_1440P",
                                    "quote": "chơi game 1440p",
                                },
                            ]
                        },
                    ),
                    [],
                    message,
                    tool_ctx,
                )
            build_row = next(r for r in transcript if r.call.name == ToolName.BUILD_PC)
            if not any(r.call.name == ToolName.SEARCH_CATALOG for r in transcript):
                if not self.saw_omitted_rejection:
                    self.saw_omitted_rejection = True
                    # Try omitting the secondary ANSWER task!
                    return FlexibleDecision(
                        action={
                            "kind": "FINAL_ANSWER",
                            "outcome": "BUILT",
                            "answer": {
                                "text": "Only build",
                                "build_ref": build_row.result.result.build_ref,
                                "evidence_refs": build_row.result.evidence_refs,
                            },
                            "supporting_tool_call_ids": [build_row.call.call_id],
                        }
                    )
                assert repair is not None and repair.code == "TASK_INCOMPLETE"
                return FlexibleDecision(
                    action={
                        "kind": "CALL_TOOL",
                        "call": {
                            "call_id": "search_kbd",
                            "name": "search_catalog",
                            "arguments": {"query": "bàn phím", "max_price": 2_000_000},
                        },
                    }
                )
            kbd_row = next(r for r in transcript if r.call.name == ToolName.SEARCH_CATALOG)
            return FlexibleDecision(
                action={
                    "kind": "FINAL_ANSWER",
                    "outcome": "MULTI_TASK",
                    "answer": {"text": "Aggregate"},
                    "task_answers": [
                        {
                            "task_index": 0,
                            "outcome": "BUILT",
                            "answer": {
                                "text": "Cấu hình PC 30 triệu",
                                "build_ref": build_row.result.result.build_ref,
                                "evidence_refs": build_row.result.evidence_refs,
                            },
                            "supporting_tool_call_ids": [build_row.call.call_id],
                        },
                        {
                            "task_index": 1,
                            "outcome": "ANSWERED",
                            "answer": {
                                "text": "Keychron K8",
                                "evidence_refs": kbd_row.result.evidence_refs,
                            },
                            "supporting_tool_call_ids": ["search_kbd"],
                        },
                    ],
                }
            )

    model = MixedBudgetThenFixModel()
    flow = build_flexible_graph(
        model,
        ToolDispatcher(catalog, service),
        ctx,
        [],
        Budget(),
        conversation_revision=0,
        publication=binding,
        task_catalog=catalog,
        **routed(multi_route),
    )
    term = await flow.ainvoke(req.execution_input())
    published = revalidate_flexible_publication(
        term,
        accepted,
        req,
        owner=ctx.account_id,
        run_id=ctx.run_id,
        base_ref=CheckpointRefV1(thread_id=ctx.conversation_id, checkpoint_id="c0"),
        service=service,
    )
    assert model.saw_span_rejection is True
    assert model.saw_omitted_rejection is True
    assert published.flexible.status == "COMPLETED"
    assert published.public_build is not None
    assert [t.task.kind for t in published.flexible.task_outcomes] == ["BUILD", "ANSWER"]
    assert all(t.status == "COMPLETED" for t in published.flexible.task_outcomes)
    assert any(
        g.predicate == "budget" and g.value.amount == 30_000_000
        for g in published.requirement_state.goals.values()
    )

    # Forging a CLEAR or SET receipt quoting from the ANSWER span MUST fail at revalidation!
    forged_term = deepcopy(term)
    forged_term["user_receipts"][0]["proposed"]["draft"]["items"][0]["start"] = msg.index(
        "dưới 2 triệu"
    )
    forged_term["user_receipts"][0]["proposed"]["draft"]["items"][0]["end"] = msg.index(
        "dưới 2 triệu"
    ) + len("dưới 2 triệu")
    with pytest.raises(ValueError, match="outside registered BUILD task spans"):
        revalidate_flexible_publication(
            forged_term,
            accepted,
            req,
            owner=ctx.account_id,
            run_id=ctx.run_id,
            base_ref=CheckpointRefV1(thread_id=ctx.conversation_id, checkpoint_id="c0"),
            service=service,
        )


# ---------------------------------------------------------------------------
# Positive 16 & 18 & 21: Saved-build edit, genuine BUILD unsupported removal,
# and LOOKUP + RESEARCH unrelated to PC Builder
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_positive_saved_build_edit_and_lookup_plus_research_without_build_state():
    # Positive 16: Saved-build modification has build_mutation_allowed=True
    ctx_saved = saved_context()
    ctx_saved.requirements = build_state()
    accepted_saved = base_snapshot(ctx_saved)
    accepted_saved.public_build = ctx_saved.saved_build.snapshot
    edit_msg = "Thay GPU trong cấu hình sang RTX 4070"
    edit_req = TurnRequestV2(
        conversation_id=ctx_saved.conversation_id,
        request_id=uuid4(),
        expected_revision=2,
        message=edit_msg,
    )
    b_edit = FlexiblePublicationInput.for_request(
        accepted_saved, edit_req, owner=ctx_saved.account_id
    )
    # Direct authority for the edit is the route's anchored BUILD clause, not the wording.
    assert b_edit.build_mutation_allowed() is False
    assert b_edit.build_mutation_allowed(route=stored(build_route(edit_msg))) is True

    # Positive 21: LOOKUP + RESEARCH unrelated to PC Builder
    ctx_lr = context()
    catalog = MultiProductCatalog()
    service = PCBuildApplicationService()
    msg_lr = "RTX 4070 Super ở shop giá bao nhiêu và tra cứu hiệu năng 1440p của RTX 4070 Super?"
    req_lr = TurnRequestV2(
        conversation_id=ctx_lr.conversation_id,
        request_id=uuid4(),
        expected_revision=0,
        message=msg_lr,
    )
    b_lr = FlexiblePublicationInput.for_request(
        base_snapshot(ctx_lr), req_lr, owner=ctx_lr.account_id
    )
    assert b_lr.build_mutation_allowed() is False

    class LookupResearchModel:
        async def decide(self, msg, transcript, allowed, repair, tool_ctx=None):
            assert tool_ctx.build_mutation_allowed is False
            if not transcript:
                return FlexibleDecision(
                    action={
                        "kind": "CALL_TOOLS",
                        "calls": [
                            {
                                "call_id": "c_cat",
                                "name": "search_catalog",
                                "arguments": {"query": "RTX 4070"},
                            },
                            {
                                "call_id": "c_web",
                                "name": "research_hardware",
                                "arguments": {
                                    "subjects": ["RTX 4070 Super"],
                                    "query": "1440p benchmark FPS",
                                },
                            },
                        ],
                    }
                )
            cat_r = next(r.result for r in transcript if r.call.call_id == "c_cat")
            web_r = next(r.result for r in transcript if r.call.call_id == "c_web")
            return FlexibleDecision(
                action={
                    "kind": "FINAL_ANSWER",
                    "outcome": "ANSWERED",
                    "answer": {
                        "text": "ASUS Dual RTX 4070 giá 15.990.000 VND, nguồn khuyến nghị 650W.",
                        "evidence_refs": [*cat_r.evidence_refs, *web_r.evidence_refs],
                        "web_excerpts": [
                            {
                                "evidence_ref": web_r.evidence_refs[0],
                                "quote": "Resolution: 1440p Very High -> Average 72 FPS.",
                            }
                        ],
                    },
                    "supporting_tool_call_ids": ["c_cat", "c_web"],
                }
            )

    flow_lr = build_flexible_graph(
        LookupResearchModel(),
        ToolDispatcher(
            catalog,
            service,
            search_client=MockSearchClient(),
            reader=MockWebPageReader(),
        ),
        ctx_lr,
        [],
        Budget(),
        conversation_revision=0,
        publication=b_lr,
        task_catalog=catalog,
    )
    term_lr = await flow_lr.ainvoke(req_lr.execution_input())
    pub_lr = revalidate_flexible_publication(
        term_lr,
        base_snapshot(ctx_lr),
        req_lr,
        owner=ctx_lr.account_id,
        run_id=ctx_lr.run_id,
        base_ref=CheckpointRefV1(thread_id=ctx_lr.conversation_id, checkpoint_id="c0"),
        service=service,
    )
    assert pub_lr.flexible.status == "COMPLETED"
    assert pub_lr.requirement_state == ctx_lr.requirements
    assert pub_lr.public_build is None
    assert "72 FPS" in pub_lr.flexible.assistant_message


@pytest.mark.asyncio
async def test_positive_genuine_build_unsupported_accessory_then_user_clears_it(realistic_catalog):
    """Positive 18 & Adjustment 2: Genuine BUILD with unsupported accessory requirement
    still supports unsupported_repair/clarification, and clearing it on continuation unblocks BUILD_PC."""
    hw_rows = rows(realistic_catalog)
    ctx = context(catalog=hw_rows)
    service = PCBuildApplicationService()
    catalog = MultiProductCatalog()
    accepted0 = base_snapshot(ctx)
    msg1 = "Build PC chơi game 1440p, màn hình 165Hz, ngân sách 32 triệu"
    req1 = TurnRequestV2(
        conversation_id=ctx.conversation_id,
        request_id=uuid4(),
        expected_revision=0,
        message=msg1,
    )
    b1 = FlexiblePublicationInput.for_request(accepted0, req1, owner=ctx.account_id)

    items = [
        {
            "target": "GOAL",
            "subject": "SETUP",
            "predicate": "budget",
            "operator": "LTE",
            "value": 32_000_000,
            "unit": "VND",
            "quote": "ngân sách 32 triệu",
        },
        {
            "target": "GOAL",
            "subject": "WORKLOAD",
            "predicate": "use_case",
            "value": "GAMING_1440P",
            "quote": "chơi game 1440p",
        },
        {
            "target": "GOAL",
            "subject": "MONITOR",
            "predicate": "use_case",
            "value": "165Hz",
            "quote": "màn hình 165Hz",
        },
    ]

    class UnsupportedRepeatModel:
        async def decide(self, msg, transcript, allowed, repair, tool_ctx=None):
            return normalize_control(
                ToolCall(
                    call_id="retry" if repair else "first",
                    name="propose_requirements",
                    arguments={"items": items},
                ),
                [],
                msg,
                tool_ctx,
            )

    flow1 = build_flexible_graph(
        UnsupportedRepeatModel(),
        ToolDispatcher(catalog, service),
        ctx,
        [],
        Budget(),
        conversation_revision=0,
        publication=b1,
        task_catalog=catalog,
        **routed(build_route(msg1)),
    )
    term1 = await flow1.ainvoke(req1.execution_input())
    accepted1 = revalidate_flexible_publication(
        term1,
        accepted0,
        req1,
        owner=ctx.account_id,
        run_id=ctx.run_id,
        base_ref=CheckpointRefV1(thread_id=ctx.conversation_id, checkpoint_id="c0"),
        service=service,
    )
    assert accepted1.flexible.status == "WAITING_INPUT"
    assert "MONITOR.use_case" in accepted1.flexible.assistant_message
    monitor_goal = next(
        g for g in accepted1.requirement_state.goals.values() if g.subject == "MONITOR"
    )

    # Turn 2: User says "Bỏ yêu cầu màn hình đó đi" -> model clears monitor_goal with continuation_task_id -> BUILD_PC succeeds!
    msg2 = "Bỏ yêu cầu màn hình đó đi"
    req2 = TurnRequestV2(
        conversation_id=ctx.conversation_id,
        request_id=uuid4(),
        expected_revision=1,
        message=msg2,
    )
    b2 = FlexiblePublicationInput.for_request(accepted1, req2, owner=ctx.account_id)
    # The reply answers the pending question: the router says CONTINUE; wording alone never does.
    t2_route = pending_reply_route(RequestIntent.BUILD, msg2, "CONTINUE")
    assert b2.pending_build_continuation_task_id() is None
    assert (
        b2.pending_build_continuation_task_id(route=stored(t2_route))
        == accepted1.flexible.task_message_id
    )

    class ClearAndBuildModel:
        async def decide(self, msg, transcript, allowed, repair, tool_ctx=None):
            if not any(r.call.name == ToolName.BUILD_PC for r in transcript):
                return normalize_control(
                    ToolCall(
                        call_id="clear_mon",
                        name="propose_requirements",
                        arguments={
                            "continuation_task_id": str(tool_ctx.pending.task_message_id),
                            "items": [
                                {
                                    "operation": "CLEAR",
                                    "target": "GOAL",
                                    "target_id": str(monitor_goal.id),
                                    "subject": "MONITOR",
                                    "predicate": "use_case",
                                    "quote": "Bỏ yêu cầu màn hình đó đi",
                                }
                            ],
                        },
                    ),
                    [],
                    msg,
                    tool_ctx,
                )
            build_row = next(r for r in transcript if r.call.name == ToolName.BUILD_PC)
            return FlexibleDecision(
                action={
                    "kind": "FINAL_ANSWER",
                    "outcome": "BUILT",
                    "answer": {
                        "text": "Cấu hình PC 32 triệu không kèm màn hình.",
                        "build_ref": build_row.result.result.build_ref,
                        "evidence_refs": build_row.result.evidence_refs,
                    },
                    "supporting_tool_call_ids": [build_row.call.call_id],
                }
            )

    ctx2 = ctx.model_copy(
        update={"run_id": uuid4(), "requirements": accepted1.requirement_state}
    )
    flow2 = build_flexible_graph(
        ClearAndBuildModel(),
        ToolDispatcher(catalog, service),
        ctx2,
        [item.task for item in accepted1.flexible.task_outcomes],
        Budget(),
        conversation_revision=1,
        publication=b2,
        **routed(t2_route),
    )
    term2 = await flow2.ainvoke(req2.execution_input())
    accepted2 = revalidate_flexible_publication(
        term2,
        accepted1,
        req2,
        owner=ctx.account_id,
        run_id=ctx2.run_id,
        base_ref=CheckpointRefV1(thread_id=ctx.conversation_id, checkpoint_id="c1"),
        service=service,
    )
    assert accepted2.flexible.status == "COMPLETED"
    assert accepted2.public_build is not None
    assert monitor_goal.id not in accepted2.requirement_state.goals


# ---------------------------------------------------------------------------
# Context Projection Isolation (Adjustment 6)
# ---------------------------------------------------------------------------


def test_task_aware_context_projection_isolates_unrelated_build_requirements_and_frames_pending_build():
    populated = build_state()

    # 1. Standalone shopping turn with populated canonical requirements -> main requirements hides BUILD goals/items.
    ctx_shop = context(populated)
    ctx_shop.build_mutation_allowed = False
    msgs_shop, _ = build_react_request("Tôi muốn mua RAM 32GB rời", [], (), None, ctx_shop)
    _, raw_shop = msgs_shop[0].content.split(" Application context (data): ", 1)
    payload_shop = json.loads(raw_shop)
    assert payload_shop["requirements"] == {"revision": populated.revision}
    assert "goals" not in payload_shop["requirements"]
    assert "obligations" not in payload_shop

    # 2. Pending BUILD turn -> requirements minimal, waiting_requirements tucked under pending, obligations not forced to BUILD.
    ctx_wait = context(populated)
    ctx_wait.build_mutation_allowed = False
    ctx_wait.pending_build_continuation_available = True
    accepted, pending_id = _pending_build_clarification_snapshot(ctx_wait)
    from ai_service.capabilities.assistant.react.dialogue import pending_context

    ctx_wait.pending = pending_context(accepted.flexible)
    ctx_wait.completion_requirements = [
        CompletionRequirement(kind="BUILD", constraints_revision=populated.revision)
    ]
    msgs_wait, _ = build_react_request("Tôi muốn mua bàn phím dưới 2tr.", [], (), None, ctx_wait)
    instr_wait, raw_wait = msgs_wait[0].content.split(" Application context (data): ", 1)
    payload_wait = json.loads(raw_wait)
    assert payload_wait["requirements"] == {"revision": populated.revision}
    assert payload_wait["pending"]["task_message_id"] == str(pending_id)
    assert "waiting_requirements" in payload_wait["pending"]
    assert "obligations" not in payload_wait
    assert "NOT the default goal" in instr_wait
    assert str(pending_id) in instr_wait

    # 3. Active fresh BUILD turn -> full canonical requirements ARE projected.
    ctx_build = context(populated)
    ctx_build.build_mutation_allowed = True
    msgs_build, _ = build_react_request("Build PC chơi game 1440p", [], (), None, ctx_build)
    _, raw_build = msgs_build[0].content.split(" Application context (data): ", 1)
    payload_build = json.loads(raw_build)
    assert "goals" in payload_build["requirements"] or "requirements" in payload_build["requirements"]
    assert fact_result  # keeps helper import check clean
