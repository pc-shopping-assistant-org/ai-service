from uuid import uuid4

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from test_flexible_graph import ReadModel
from test_flexible_publication import base_snapshot
from test_flexible_unit_continuation import pending_amount
from test_react_graph import Budget
from test_react_tools import Catalog, context, state
from test_requirement_pipeline import rows

from ai_service.capabilities.assistant.react.actions import (
    FlexibleDecision,
    RespondAction,
)
from ai_service.capabilities.assistant.react.contracts import CompletionRequirement
from ai_service.capabilities.assistant.react.outcomes import TaskOutcome
from ai_service.capabilities.assistant.react.published_state import (
    FlexiblePublishedState,
)
from ai_service.capabilities.assistant.react.snapshot_publication import (
    FlexiblePublicationInput,
)
from ai_service.capabilities.assistant.react.tools import ToolDispatcher
from ai_service.capabilities.pc_builder.application.service import (
    PCBuildApplicationService,
)
from ai_service.infrastructure.graph.flexible import build_flexible_graph


@pytest.mark.asyncio
async def test_product_search_does_not_execute_ready_previous_requirements(realistic_catalog):
    ctx = context(state(), rows(realistic_catalog))
    message = "Tìm tản AM5 dưới 1 triệu"
    service = PCBuildApplicationService()

    class Model:
        async def decide(self, message, transcript, allowed, repair, context):
            assert not transcript
            return FlexibleDecision(action=RespondAction(text="Bạn cần tản khí hay tản nước?"))

    graph = build_flexible_graph(
        Model(), ToolDispatcher(Catalog(), service), ctx, [], Budget(),
        conversation_revision=0,
        publication=FlexiblePublicationInput(
            accepted=base_snapshot(ctx), task_message_id=uuid4(),
            task_message=message, request_message=message,
        ),
    )
    result = await graph.ainvoke({"message": message})
    assert not result["ledger"]
    assert result["accepted_snapshot"]["requirement_state"] == ctx.requirements.model_dump(mode="json")


@pytest.mark.asyncio
async def test_grounded_product_lookup_leaves_pending_build_resolution_intact():
    requirements, owner, conversation, pending = pending_amount()
    ctx = context(requirements)
    ctx.account_id, ctx.conversation_id = owner, conversation
    task = CompletionRequirement(kind="BUILD", constraints_revision=requirements.revision)
    accepted = base_snapshot(ctx)
    accepted.flexible = FlexiblePublishedState(
        conversation_id=conversation, task_message_id=pending.draft.message_id,
        task_message="Build PC", status="WAITING_INPUT", waiting_message="Which unit?",
        waiting_tasks=[TaskOutcome(task=task, status="UNRESOLVED")],
        pending_resolution=pending,
    )
    message = "Tìm GPU dưới 5 triệu"
    binding = FlexiblePublicationInput(
        accepted=accepted, task_message_id=accepted.flexible.task_message_id,
        task_message=accepted.flexible.task_message, request_message=message,
    )
    catalog = Catalog()
    graph = build_flexible_graph(
        ReadModel(), ToolDispatcher(catalog, PCBuildApplicationService()),
        ctx, [task], Budget(), conversation_revision=1, publication=binding,
    )
    result = await graph.ainvoke({"message": message})
    assert catalog.calls == 1
    assert result["accepted_snapshot"]["requirement_state"] == requirements.model_dump(mode="json")
    flexible = result["accepted_snapshot"]["flexible"]
    assert flexible["status"] == "WAITING_INPUT"
    assert flexible["pending_resolution"] == pending.model_dump(mode="json")
    assert "Canonical GPU" in flexible["response"]["text"]


@pytest.mark.asyncio
async def test_known_tool_missing_from_offer_cannot_run_after_build(realistic_catalog):
    ctx = context(state(), rows(realistic_catalog))
    task = CompletionRequirement(kind="BUILD", constraints_revision=ctx.requirements.revision)
    catalog = Catalog()
    message = "Build PC theo yêu cầu đã xác nhận"

    class Model:
        async def decide(self, message, transcript, allowed, repair, context):
            assert "search_catalog" not in allowed
            if len(transcript) == 1:
                return FlexibleDecision(action={
                    "kind": "CALL_TOOL", "call": {"call_id": "not-offered", "name": "search_catalog",
                                                    "arguments": {"query": "GPU"}},
                })
            assert transcript[-1].result.status == "REJECTED"
            build = transcript[0].result
            return FlexibleDecision(action={
                "kind": "FINAL_ANSWER", "outcome": "BUILT", "answer": {
                    "text": "BUILT", "evidence_refs": build.evidence_refs,
                    "build_ref": build.result.build_ref,
                },
            })

    graph = build_flexible_graph(
        Model(), ToolDispatcher(catalog, PCBuildApplicationService()),
        ctx, [task], Budget(), conversation_revision=0,
        publication=FlexiblePublicationInput(
            accepted=base_snapshot(ctx), task_message_id=uuid4(),
            task_message=message, request_message=message,
        ),
    )
    result = await graph.ainvoke({"message": message})
    assert catalog.calls == 0
    assert result["phase"] == "READY_TO_PUBLISH"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("Tìm tản AM5 dưới 1 triệu", {"search_catalog", "get_product_details"}),
        ("So sánh RTX 4060 và RTX 4070", {"search_catalog", "get_product_details", "compare_products"}),
        ("Tìm GPU rồi tra cứu driver mới nhất cho RTX 4070",
         {"search_catalog", "get_product_details", "research_driver"}),
        ("Tôi cần thêm thông tin", None),
    ],
)
async def test_soft_routing_narrows_without_losing_multi_intent(message, expected):
    from ai_service.capabilities.assistant.react.action_policy import ActionPolicyConfig

    class Model:
        async def decide(self, message, transcript, allowed, repair, context):
            if expected is None:
                assert len(allowed) >= 7
            else:
                assert set(allowed) == expected
                assert "propose_requirements" not in context.offered_controls
            return FlexibleDecision(action=RespondAction(text="Bạn có thể nói rõ hơn không?"))

    ctx = context()
    graph = build_flexible_graph(
        Model(), ToolDispatcher(Catalog(), PCBuildApplicationService()), ctx, [], Budget(),
        conversation_revision=0,
        publication=FlexiblePublicationInput(
            accepted=base_snapshot(ctx), task_message_id=uuid4(),
            task_message=message, request_message=message,
        ),
        action_policy=ActionPolicyConfig(soft_routing=True),
    )
    await graph.ainvoke({"message": message})


@pytest.mark.asyncio
async def test_recovery_uses_the_policy_pinned_before_a_flag_change():
    from ai_service.capabilities.assistant.react.action_policy import ActionPolicyConfig

    ctx, saver = context(), InMemorySaver()
    message = "Tìm GPU dưới 6 triệu"
    binding = FlexiblePublicationInput(
        accepted=base_snapshot(ctx), task_message_id=uuid4(),
        task_message=message, request_message=message,
    )
    config = {"configurable": {"thread_id": str(ctx.conversation_id)}}
    offers = []

    class Model:
        async def decide(self, message, transcript, allowed, repair, context):
            offers.append(allowed)
            if len(offers) == 1:
                raise TimeoutError("interrupted after begin_turn")
            return FlexibleDecision(action=RespondAction(text="Bạn muốn tìm hãng nào?"))

    def graph(enabled):
        return build_flexible_graph(
            Model(), ToolDispatcher(Catalog(), PCBuildApplicationService()), ctx, [], Budget(),
            conversation_revision=0, publication=binding, checkpointer=saver,
            action_policy=ActionPolicyConfig(soft_routing=enabled),
        )

    with pytest.raises(TimeoutError):
        await graph(True).ainvoke({"message": message}, config)
    terminal = await graph(False).ainvoke(None, config)
    assert offers[0] == offers[1] == ("search_catalog", "get_product_details")
    assert terminal["action_policy"]["soft_routing"] is True
    assert terminal["model_offer"]["tools"] == ["search_catalog", "get_product_details"]
