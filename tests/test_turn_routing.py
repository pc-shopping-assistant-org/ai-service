from uuid import uuid4

import httpx
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from test_flexible_publication import base_snapshot
from test_native_requirement_extractor import Budget, Provider
from test_react_tools import Catalog, context

from ai_service.application.call_attempts import ROUTER_OPERATION, RouteAlreadyAttempted
from ai_service.capabilities.assistant.react.action_policy import (
    ActionPolicyConfig,
    TurnRoute,
)
from ai_service.capabilities.assistant.react.actions import (
    FlexibleDecision,
    RespondAction,
)
from ai_service.capabilities.assistant.react.contracts import DialogueTurn
from ai_service.capabilities.assistant.react.snapshot_publication import (
    FlexiblePublicationInput,
)
from ai_service.capabilities.assistant.react.tools import ToolDispatcher, allowed_tools
from ai_service.capabilities.pc_builder.application.service import (
    PCBuildApplicationService,
)
from ai_service.infrastructure.action_observability import capture_actions
from ai_service.infrastructure.graph.flexible import build_flexible_graph
from ai_service.infrastructure.providers.task_extractor import NativeTaskExtractor


def route(*intents, sources=(), slots=()):
    return TurnRoute(
        intents=list(intents),
        sources=list(sources),
        slots=list(slots),
        mutation_intent="BUILD" in intents,
        requires_clarification=False,
    )


class Router:
    def __init__(self, result):
        self.result, self.inputs = result, []

    async def route(self, payload):
        self.inputs.append(payload)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class Agent:
    def __init__(self, interrupt=False, claim=False):
        self.interrupt, self.claim = interrupt, claim
        self.offers = []

    async def decide(self, message, transcript, allowed, repair, context):
        self.offers.append((set(allowed), context.offered_controls))
        if self.interrupt and len(self.offers) == 1:
            raise TimeoutError("after route checkpoint")
        if self.claim and not repair:
            return FlexibleDecision(action=RespondAction(text="CPU có 999 luồng."))
        return FlexibleDecision(
            action=RespondAction(text="Mình chưa đủ dữ liệu để xác nhận.")
        )


def graph(
    ctx, message, agent, router, mode="llm", saver=None, budget=None, task_catalog=None
):
    return build_flexible_graph(
        agent,
        ToolDispatcher(Catalog(), PCBuildApplicationService()),
        ctx,
        [],
        budget or Budget(),
        conversation_revision=0,
        checkpointer=saver,
        router=router,
        task_catalog=task_catalog,
        publication=FlexiblePublicationInput(
            accepted=base_snapshot(ctx),
            task_message_id=ctx.run_id,
            task_message=message,
            request_message=message,
        ),
        action_policy=ActionPolicyConfig(
            routing_mode=mode, routing_recovery=True, semantic_repair=True
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("message", "prediction", "tools"),
    [
        ("TDP là gì?", route("GENERAL"), set()),
        (
            "Theo Intel, i5-12400 có bao nhiêu luồng?",
            route("HARDWARE", sources=["MANUFACTURER"]),
            {"research_hardware", "get_product_details"},
        ),
        (
            "Tìm driver mới nhất cho RX 6600",
            route("DRIVER", sources=["MANUFACTURER"]),
            {"research_driver"},
        ),
        (
            "Shop có ổ SSD nào?",
            route("SEARCH", sources=["STORE"]),
            {"search_catalog", "get_product_details"},
        ),
        (
            "Tìm GPU và tra driver",
            route("SEARCH", "DRIVER"),
            {"search_catalog", "get_product_details", "research_driver"},
        ),
        (
            "Mình cần tư vấn một bộ máy",
            route("BUILD"),
            {"search_catalog", "get_product_details"},
        ),
    ],
)
async def test_route_only_filters_the_existing_offer(message, prediction, tools):
    agent, router, budget, ctx = Agent(), Router(prediction), Budget(), context()
    state = await graph(ctx, message, agent, router, budget=budget).ainvoke(
        {"message": message}
    )
    assert agent.offers[0][0] == tools
    assert tools <= set(allowed_tools(ctx))
    assert state["working_requirements"] == ctx.requirements.model_dump(mode="json")
    assert not state["ledger"] and not state["control_history"]
    assert [r[1] for r in budget.reservations].count(ROUTER_OPERATION) == 1
    assert state["model_calls"] == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prediction",
    [
        TimeoutError(),
        {"intents": ["INVALID"]},
        route("UNCLEAR"),
        route("DRIVER", slots=[{"kind": "OS", "quote": "Windows 11"}]),
        route("SAVED_BUILD"),
    ],
)
async def test_invalid_or_unavailable_route_preserves_hard_offer(prediction):
    agent, ctx, message = Agent(), context(), "Bạn tư vấn giúp"
    log = []
    with capture_actions(log.append):
        await graph(ctx, message, agent, Router(prediction)).ainvoke(
            {"message": message}
        )
    assert agent.offers[0][0] == set(allowed_tools(ctx))
    assert next(e for e in log if e["event"] == "action_offer")["broad_fallback"]


@pytest.mark.asyncio
async def test_followup_preserves_verbatim_slots_in_native_provider():
    ctx, budget = context(), Budget()
    ctx.history = [
        DialogueTurn(user_text="Tìm RX 6600", assistant_text="Bạn muốn hãng nào?")
    ]
    prediction = route(
        "SEARCH",
        slots=[
            {"kind": "PRODUCT", "quote": "RX 6600"},
            {"kind": "QUANTITY", "quote": "5 triệu"},
        ],
    )
    provider = Provider(prediction)
    message = "Mẫu đó dưới 5 triệu được không?"
    result = await graph(
        ctx, message, Agent(), NativeTaskExtractor(provider, budget), budget=budget
    ).ainvoke({"message": message})
    assert provider.model.schema is TurnRoute
    assert "RX 6600" in provider.model.messages[-1][1]
    assert result["turn_route"] == prediction.model_dump(mode="json")


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["off", "llm"])
async def test_wrong_general_route_cannot_publish_a_business_claim(mode):
    ctx, agent, router = context(), Agent(claim=True), Router(route("GENERAL"))
    message = "Theo Intel thì i5-12400 có bao nhiêu luồng?"
    state = await graph(ctx, message, agent, router, mode).ainvoke({"message": message})
    assert state["repairs"] == 1 and "999" not in state["response"]["text"]
    assert len(router.inputs) == int(mode == "llm")
    assert "research_hardware" in agent.offers[-1][0]
    if mode == "llm":
        assert not agent.offers[0][0]


@pytest.mark.asyncio
async def test_read_only_cannot_gain_mutation_and_resume_never_reclassifies():
    ctx, agent, router, saver = (
        context(),
        Agent(interrupt=True),
        Router(route("BUILD")),
        InMemorySaver(),
    )
    ctx.read_only_turn = True
    message = "Xem GPU"
    config = {"configurable": {"thread_id": str(uuid4())}}
    with pytest.raises(TimeoutError):
        await graph(ctx, message, agent, router, saver=saver).ainvoke(
            {"message": message}, config
        )
    result = await graph(ctx, message, agent, router, mode="off", saver=saver).ainvoke(
        None, config
    )
    assert len(router.inputs) == 1 and agent.offers[0] == agent.offers[1]
    assert "propose_requirements" not in agent.offers[0][1]
    assert result["action_policy"]["routing_mode"] == "llm" and not result["ledger"]


@pytest.mark.asyncio
async def test_lost_route_receipt_falls_back_but_budget_denial_propagates():
    class Lost(Budget):
        async def invoke(self, kind, key, digest, dispatch):
            if key == ROUTER_OPERATION:
                raise RouteAlreadyAttempted(key)
            return await super().invoke(kind, key, digest, dispatch)

    agent, router, ctx, message = (
        Agent(),
        Router(route("GENERAL")),
        context(),
        "Xin chào",
    )
    await graph(ctx, message, agent, router, budget=Lost()).ainvoke(
        {"message": message}
    )
    assert not router.inputs and agent.offers[0][0] == set(allowed_tools(ctx))
    with pytest.raises(ValueError, match="CALL_BUDGET_EXHAUSTED"):
        await graph(ctx, message, agent, router, budget=Budget(denied=True)).ainvoke(
            {"message": message}
        )


@pytest.mark.asyncio
async def test_failed_route_traces_the_provider_cause_without_its_message():
    request = httpx.Request("POST", "https://provider.test/v1/chat/completions")
    response = httpx.Response(503, request=request, text="echoed-credential")
    error = httpx.HTTPStatusError("upstream", request=request, response=response)
    log = []
    message = "Bạn tư vấn giúp"
    with capture_actions(log.append):
        await graph(context(), message, Agent(), Router(error)).ainvoke(
            {"message": message}
        )
    event = next(e for e in log if e["event"] == "turn_route")
    assert event["fallback"] and event["reason"] == "HTTPStatusError"
    assert event["failure"] == "UPSTREAM_SERVER_ERROR" and event["status_code"] == 503
    assert "echoed-credential" not in repr(event)


@pytest.mark.asyncio
async def test_classified_route_carries_no_failure_fields():
    log = []
    message = "Shop có ổ SSD nào?"
    with capture_actions(log.append):
        await graph(
            context(), message, Agent(), Router(route("SEARCH", sources=["STORE"]))
        ).ainvoke({"message": message})
    event = next(e for e in log if e["event"] == "turn_route")
    assert not event["fallback"] and "failure" not in event


@pytest.mark.asyncio
async def test_repair_cause_and_recovery_widening_are_traced():
    agent, router = Agent(claim=True), Router(route("GENERAL"))
    message = "Theo Intel thì i5-12400 có bao nhiêu luồng?"
    log = []
    with capture_actions(log.append):
        await graph(context(), message, agent, router).ainvoke({"message": message})
    offers = [e for e in log if e["event"] == "action_offer"]
    repair = next(e for e in log if e["event"] == "react_repair")
    assert repair["code"] == "MISSING_EVIDENCE"
    assert isinstance(repair["missing_fields"], list) and "reason" in repair
    assert offers[0]["widened"] is None and not offers[0]["broad_fallback"]
    assert offers[-1]["widened"] == "missing_evidence_recovery"
    assert offers[-1]["broad_fallback"]
