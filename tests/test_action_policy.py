from uuid import uuid4

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from test_flexible_graph import ReadModel
from test_flexible_publication import base_snapshot
from test_flexible_unit_continuation import pending_amount
from test_react_graph import Budget
from test_react_tools import Catalog, context, state
from test_requirement_pipeline import rows
from test_saved_build_explanation import saved_context

from ai_service.capabilities.assistant.react.actions import (
    ActionKind,
    FlexibleDecision,
    RespondAction,
)
from ai_service.capabilities.assistant.react.contracts import (
    CompletionRequirement,
    DialogueTurn,
)
from ai_service.capabilities.assistant.react.outcomes import TaskOutcome
from ai_service.capabilities.assistant.react.published_state import (
    FlexiblePublishedState,
)
from ai_service.capabilities.assistant.react.snapshot_publication import (
    FlexiblePublicationInput,
    revalidate_flexible_publication,
)
from ai_service.capabilities.assistant.react.tools import ToolDispatcher
from ai_service.capabilities.assistant.react.turn_contracts import TurnRequestV2
from ai_service.capabilities.assistant.stateful_contracts import CheckpointRefV1
from ai_service.capabilities.pc_builder.application.service import (
    PCBuildApplicationService,
)
from ai_service.infrastructure.graph.flexible import build_flexible_graph


@pytest.mark.asyncio
async def test_product_search_does_not_execute_ready_previous_requirements(
    realistic_catalog,
):
    ctx = context(state(), rows(realistic_catalog))
    message = "Tìm tản AM5 dưới 1 triệu"
    service = PCBuildApplicationService()

    class Model:
        async def decide(self, message, transcript, allowed, repair, context):
            assert not transcript
            return FlexibleDecision(
                action=RespondAction(text="Bạn cần tản khí hay tản nước?")
            )

    graph = build_flexible_graph(
        Model(),
        ToolDispatcher(Catalog(), service),
        ctx,
        [],
        Budget(),
        conversation_revision=0,
        publication=FlexiblePublicationInput(
            accepted=base_snapshot(ctx),
            task_message_id=uuid4(),
            task_message=message,
            request_message=message,
        ),
    )
    result = await graph.ainvoke({"message": message})
    assert not result["ledger"]
    assert result["accepted_snapshot"][
        "requirement_state"
    ] == ctx.requirements.model_dump(mode="json")


@pytest.mark.asyncio
async def test_grounded_product_lookup_leaves_pending_build_resolution_intact():
    requirements, owner, conversation, pending = pending_amount()
    ctx = context(requirements)
    ctx.account_id, ctx.conversation_id = owner, conversation
    task = CompletionRequirement(
        kind="BUILD", constraints_revision=requirements.revision
    )
    accepted = base_snapshot(ctx)
    accepted.flexible = FlexiblePublishedState(
        conversation_id=conversation,
        task_message_id=pending.draft.message_id,
        task_message="Build PC",
        status="WAITING_INPUT",
        waiting_message="Which unit?",
        waiting_tasks=[TaskOutcome(task=task, status="UNRESOLVED")],
        pending_resolution=pending,
    )
    message = "Tìm GPU dưới 5 triệu"
    request = TurnRequestV2(
        conversation_id=conversation, request_id=uuid4(), expected_revision=1, message=message
    )
    binding = FlexiblePublicationInput.for_request(accepted, request, owner=owner)
    service = PCBuildApplicationService()
    catalog = Catalog()
    graph = build_flexible_graph(
        ReadModel(),
        ToolDispatcher(catalog, service),
        ctx,
        [task],
        Budget(),
        conversation_revision=1,
        publication=binding,
    )
    result = await graph.ainvoke({"message": message})
    assert catalog.calls == 1
    assert result["accepted_snapshot"]["requirement_state"] == requirements.model_dump(
        mode="json"
    )
    flexible = result["accepted_snapshot"]["flexible"]
    assert flexible["status"] == "WAITING_INPUT"
    assert flexible["pending_resolution"] == pending.model_dump(mode="json")
    assert "Canonical GPU" in flexible["response"]["text"]
    revalidated = revalidate_flexible_publication(
        result, accepted, request, owner=owner, run_id=ctx.run_id,
        base_ref=CheckpointRefV1(thread_id=conversation, checkpoint_id="accepted"),
        service=service,
    )
    assert revalidated.model_dump(mode="json") == result["accepted_snapshot"]


@pytest.mark.parametrize("message", [
    "Tư vấn giúp mình dàn PC chơi game, tầm 25 triệu",
    "Gợi ý cho em một bộ PC làm đồ họa",
    "Mình cần một bộ PC chơi game dưới 20 triệu",
    "Tư vấn PC để học lập trình",
    "Đề xuất cấu hình PC văn phòng",
    "Recommend a full gaming PC",
])
def test_whole_system_advice_is_a_build_request(message):
    from ai_service.capabilities.assistant.react.action_policy import (
        RequestIntent,
        is_read_request,
        requests_build,
        turn_intents,
    )

    assert requests_build(message)
    assert not is_read_request(message)
    assert RequestIntent.BUILD in turn_intents(message, saved_context(), [])


@pytest.mark.parametrize("message", [
    "Tư vấn nguồn cho dàn PC 25 triệu",
    "Tư vấn giúp mình dàn PC đã lưu có chạy được game này không?",
    "Gợi ý bộ PC này cần cập nhật BIOS không?",
    "Tìm GPU cho cấu hình PC gaming",
    "Tìm dàn PC có sẵn tại shop",
    "Dàn PC chơi game này có nâng cấp được không?",
])
def test_advice_about_parts_or_existing_machine_does_not_start_build(message):
    from ai_service.capabilities.assistant.react.action_policy import requests_build

    assert not requests_build(message)


@pytest.mark.asyncio
async def test_shop_question_needs_selected_catalog_evidence():
    from ai_service.capabilities.assistant.react.action_policy import catalog_feedback
    from ai_service.capabilities.assistant.react.contracts import ToolCall, ToolRecord

    ctx = context()
    catalog = Catalog()
    call = ToolCall(call_id="lookup", name="search_catalog", arguments={"query": "GPU"})
    result = await ToolDispatcher(catalog, PCBuildApplicationService()).execute(call, ctx)
    records = [ToolRecord(call=call, result=result, origin_run_id=ctx.run_id)]
    question = "GPU ở shop giá bao nhiêu và tra cứu thông số theo hãng?"
    assert catalog_feedback(question, records, ["web:page"])
    assert catalog_feedback(question, records, result.evidence_refs + ["web:page"]) is None
    assert catalog_feedback("Thông số GPU theo hãng?", [], ["web:page"]) is None


def test_empty_search_projection_is_scoped_and_not_a_false_absence_claim():
    import json

    from ai_service.capabilities.assistant.react.action_policy import catalog_feedback
    from ai_service.capabilities.assistant.react.contracts import (
        CatalogResult,
        ToolCall,
        ToolRecord,
        ToolResult,
    )
    from ai_service.infrastructure.providers.tool_projection import observation_json

    call = ToolCall(
        call_id="read", name="search_catalog",
        arguments={"query": "Ultra", "category": "GPU", "in_stock_only": True},
    )
    result = ToolResult(
        tool=call.name, tool_call_id=call.call_id, input_hash="f" * 64,
        constraints_revision=0, status="COMPLETED", result=CatalogResult(products=[]),
    )
    original = result.model_dump()
    observation = json.loads(observation_json(result, 4096, call=call))["result"]
    assert observation["submitted_arguments"] == call.arguments
    assert observation["outcome"] == "NO_RESULTS"
    assert observation["returned_count"] == 0
    assert observation["guidance"]
    assert "empty searches=1" in catalog_feedback(
        "Shop có GPU nào?", [ToolRecord(call=call, result=result)], []
    )
    assert result.model_dump() == original
    call.arguments["semantic_query"] = "a" * 800
    small = json.loads(observation_json(result, 512, call=call))["result"]
    assert small["products"] == [] and "submitted_arguments" not in small


def test_saved_build_and_history_provide_references_without_locking_the_turn():
    from ai_service.capabilities.assistant.react.action_policy import (
        RequestIntent,
        requests_build,
        turn_intents,
    )

    ctx = saved_context()
    ctx.history = [DialogueTurn(user_text="Tìm GPU giá tốt", assistant_text="Có hai lựa chọn.")]
    assert turn_intents("Còn mẫu trước giá sao?", ctx, []) == {RequestIntent.SEARCH}
    message = "Cấu hình đã lưu chạy game này bao nhiêu FPS?"
    assert turn_intents(message, ctx, []) == {RequestIntent.SAVED_BUILD, RequestIntent.WORKLOAD}
    assert not requests_build(message)
    message = "Thay GPU trong cấu hình sang RTX 4070"
    assert turn_intents(message, ctx, []) == {RequestIntent.BUILD}
    assert requests_build(message)


@pytest.mark.asyncio
async def test_known_tool_missing_from_offer_cannot_run_after_build(realistic_catalog):
    ctx = context(state(), rows(realistic_catalog))
    task = CompletionRequirement(
        kind="BUILD", constraints_revision=ctx.requirements.revision
    )
    catalog = Catalog()
    message = "Build PC theo yêu cầu đã xác nhận"

    class Model:
        async def decide(self, message, transcript, allowed, repair, context):
            assert "search_catalog" not in allowed
            if len(transcript) == 1:
                return FlexibleDecision(
                    action={
                        "kind": "CALL_TOOL",
                        "call": {
                            "call_id": "not-offered",
                            "name": "search_catalog",
                            "arguments": {"query": "GPU"},
                        },
                    }
                )
            assert transcript[-1].result.status == "REJECTED"
            build = transcript[0].result
            return FlexibleDecision(
                action={
                    "kind": "FINAL_ANSWER",
                    "outcome": "BUILT",
                    "answer": {
                        "text": "BUILT",
                        "evidence_refs": build.evidence_refs,
                        "build_ref": build.result.build_ref,
                    },
                }
            )

    graph = build_flexible_graph(
        Model(),
        ToolDispatcher(catalog, PCBuildApplicationService()),
        ctx,
        [task],
        Budget(),
        conversation_revision=0,
        publication=FlexiblePublicationInput(
            accepted=base_snapshot(ctx),
            task_message_id=uuid4(),
            task_message=message,
            request_message=message,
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
        ("Thông số GPU RTX 5070", {"research_hardware", "get_product_details"}),
        (
            "So sánh RTX 4060 và RTX 4070",
            {"search_catalog", "get_product_details", "compare_products"},
        ),
        (
            "Tìm GPU rồi tra cứu driver mới nhất cho RTX 4070",
            {"search_catalog", "get_product_details", "research_driver"},
        ),
        ("Tôi cần thêm thông tin", None),
        (
            "CPU Ryzen 9800X3D gắn lên mainboard B650 có chạy được luôn không hay cần cập nhật BIOS?",
            {"research_compatibility"},
        ),
        (
            "CPU Ryzen 7600 có tương thích với mainboard B650 không? Cho mình driver chipset cho main này.",
            {"research_compatibility", "research_driver"},
        ),
        (
            "Kiểm tra CPU Ryzen 7600 tương thích với mainboard B650 và cho mình driver chipset.",
            {"research_compatibility", "research_driver"},
        ),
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
            return FlexibleDecision(
                action=RespondAction(text="Bạn có thể nói rõ hơn không?")
            )

    ctx = context()
    graph = build_flexible_graph(
        Model(),
        ToolDispatcher(Catalog(), PCBuildApplicationService()),
        ctx,
        [],
        Budget(),
        conversation_revision=0,
        publication=FlexiblePublicationInput(
            accepted=base_snapshot(ctx),
            task_message_id=uuid4(),
            task_message=message,
            request_message=message,
        ),
        action_policy=ActionPolicyConfig(soft_routing=True),
    )
    await graph.ainvoke({"message": message})


@pytest.mark.asyncio
@pytest.mark.parametrize(("message", "web"), [
    ("Quạt của bộ nguồn 650W đang bán ở shop quay bao nhiêu RPM?", False),
    ("Shop còn hàng GPU này không?", False),
    ("GPU tại shop giá bao nhiêu và tra cứu thông số theo hãng?", True),
])
async def test_shop_scope_routes_catalog_and_preserves_explicit_web_task(message, web):
    from ai_service.capabilities.assistant.react.action_policy import ActionPolicyConfig

    class Model(ReadModel):
        async def decide(self, message, transcript, allowed, repair, context=None):
            assert "search_catalog" in allowed
            assert ("research_hardware" in allowed) == web
            if repair is None and not transcript:
                return FlexibleDecision(action=RespondAction(text="Shop còn hàng."))
            if not transcript:
                assert repair.code == "MISSING_EVIDENCE"
            return await super().decide(message, transcript, allowed, repair, context)

    catalog = Catalog()
    if "650W" in message:
        catalog.product.name = "Nguồn máy tính 650W"
    catalog.product.in_stock = True
    graph = build_flexible_graph(
        Model(), ToolDispatcher(catalog, PCBuildApplicationService()), context(),
        [CompletionRequirement(kind="ANSWER")],
        Budget(), conversation_revision=0, action_policy=ActionPolicyConfig(soft_routing=True),
    )
    if web:
        # The stub cites only catalog data, never the second, manufacturer source.
        with pytest.raises(ValueError, match="REACT_VALIDATION_EXHAUSTED"):
            await graph.ainvoke({"message": message})
    else:
        result = await graph.ainvoke({"message": message})
        assert result["phase"] == "READY_TO_PUBLISH"
    assert catalog.calls == 1


@pytest.mark.asyncio
async def test_plain_store_response_with_matching_products_repairs_submission_only():
    class Model(ReadModel):
        async def decide(self, message, transcript, allowed, repair, context=None):
            if transcript and repair is None:
                return FlexibleDecision(action=RespondAction(text="Chưa thấy thông số."))
            if repair:
                assert repair.allowed_next_actions == [ActionKind.FINAL_ANSWER]
            return await super().decide(message, transcript, allowed, repair, context)

    catalog = Catalog()
    graph = build_flexible_graph(
        Model(), ToolDispatcher(catalog, PCBuildApplicationService()), context(),
        [CompletionRequirement(kind="ANSWER")], Budget(), conversation_revision=0,
    )
    result = await graph.ainvoke({"message": "Shop có GPU nào?"})
    assert result["repairs"] == 1 and catalog.calls == 1


def test_explicit_chipset_driver_request_is_eligible_in_a_mixed_turn():
    from ai_service.capabilities.assistant.react.action_policy import (
        required_read,
        semantic_feedback,
    )
    from ai_service.capabilities.assistant.react.contracts import ToolName
    from ai_service.capabilities.web_search.research_contracts import ResearchDriverArgs

    args = ResearchDriverArgs(component_name="B650", software_type="CHIPSET_DRIVER")
    message = "CPU Ryzen 7600 có tương thích với mainboard B650 không? Cho mình driver chipset cho main này."
    assert semantic_feedback(args, message, context()) is None
    assert required_read(ToolName.RESEARCH_COMPATIBILITY, message, context(), [])


@pytest.mark.asyncio
async def test_recovery_uses_the_policy_pinned_before_a_flag_change():
    from ai_service.capabilities.assistant.react.action_policy import ActionPolicyConfig

    ctx, saver = context(), InMemorySaver()
    message = "Tìm GPU dưới 6 triệu"
    binding = FlexiblePublicationInput(
        accepted=base_snapshot(ctx),
        task_message_id=uuid4(),
        task_message=message,
        request_message=message,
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
            Model(),
            ToolDispatcher(Catalog(), PCBuildApplicationService()),
            ctx,
            [],
            Budget(),
            conversation_revision=0,
            publication=binding,
            checkpointer=saver,
            action_policy=ActionPolicyConfig(soft_routing=enabled),
        )

    with pytest.raises(TimeoutError):
        await graph(True).ainvoke({"message": message}, config)
    terminal = await graph(False).ainvoke(None, config)
    assert offers[0] == offers[1] == ("search_catalog", "get_product_details")
    assert terminal["action_policy"]["soft_routing"] is True
    assert terminal["model_offer"]["tools"] == ["search_catalog", "get_product_details"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("recovery", "parallel"),
    [(False, False), (True, False), (False, True)],
    ids=["semantic", "routing", "semantic_parallel"],
)
async def test_repair_distinguishes_wrong_exposed_action_from_filtered_required_action(
    monkeypatch,
    recovery,
    parallel,
):
    from ai_service.capabilities.assistant.react.action_policy import ActionPolicyConfig
    from ai_service.infrastructure.action_observability import capture_actions
    from ai_service.infrastructure.graph import flexible_loop

    if recovery:
        original = flexible_loop.relevant_offer

        def drop_compatibility(eligible, intents):
            offer = original(eligible, intents)
            return offer.model_copy(
                update={
                    "tools": tuple(
                        name for name in offer.tools if name != "research_compatibility"
                    )
                }
            )

        monkeypatch.setattr(flexible_loop, "relevant_offer", drop_compatibility)

    message = (
        "CPU Ryzen 7600 có tương thích với mainboard B650 không? Nhờ giải thích thêm."
    )
    if parallel:
        message += " Tìm luôn GPU dưới 5 triệu."
    wrong = "research_compatibility" if recovery else "research_driver"
    args = (
        {"part_a": "Ryzen 7600", "part_b": "B650"}
        if recovery
        else {"component_name": "Ryzen 7600", "software_type": "VGA_DRIVER"}
    )

    class Model:
        async def decide(self, message, transcript, allowed, repair, context):
            if not transcript:
                assert (wrong in allowed) is not recovery
                calls = [{"call_id": "first", "name": wrong, "arguments": args}]
                if parallel:
                    calls.append(
                        {
                            "call_id": "search",
                            "name": "search_catalog",
                            "arguments": {"query": "GPU"},
                        }
                    )
                return FlexibleDecision(action={"kind": "CALL_TOOLS", "calls": calls})
            assert transcript[0].result.status == "REJECTED"
            if parallel:
                assert transcript[1].result.status == "COMPLETED"
            assert "research_compatibility" in allowed
            assert "propose_requirements" not in context.offered_controls
            assert repair and "research_compatibility" in " ".join(
                repair.missing_fields
            )
            return FlexibleDecision(
                action=RespondAction(text="Bạn cho mình tên mainboard đầy đủ nhé.")
            )

    class Dispatcher(ToolDispatcher):
        async def execute(self, call, *args, **kwargs):
            assert parallel and call.name == "search_catalog"
            return await super().execute(call, *args, **kwargs)

    ctx = context()
    catalog = Catalog()
    graph = build_flexible_graph(
        Model(),
        Dispatcher(catalog, PCBuildApplicationService()),
        ctx,
        [],
        Budget(),
        conversation_revision=0,
        publication=FlexiblePublicationInput(
            accepted=base_snapshot(ctx),
            task_message_id=uuid4(),
            task_message=message,
            request_message=message,
        ),
        action_policy=ActionPolicyConfig(
            soft_routing=True,
            routing_recovery=True,
            semantic_repair=True,
        ),
    )
    events = []
    with capture_actions(events.append):
        await graph.ainvoke({"message": message})
    assert sum(event["event"] == "routing_recovery" for event in events) == int(
        recovery
    )
    assert sum(event["event"] == "semantic_repair" for event in events) == int(
        not recovery
    )
    assert catalog.calls == int(parallel)
