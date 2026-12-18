"""BUILD authority through the production graph: scripted model, router fixture, real admission.

No test here sets build_mutation_allowed or fixed tasks: authority has to come from the stored
turn route, and anything else may only stage a proposal for confirmation.
"""

from uuid import uuid4

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from test_react_tools import Catalog, context
from test_turn_routing import Agent, Router
from test_turn_routing import graph as turn_graph
from test_turn_routing import route as intents

from ai_service.capabilities.assistant.react.action_policy import (
    ActionPolicyConfig,
    RequestIntent,
    RouteClause,
    TurnRoute,
)
from ai_service.capabilities.assistant.react.actions import (
    FlexibleDecision,
    RespondAction,
)
from ai_service.capabilities.assistant.react.contracts import ToolCall
from ai_service.capabilities.assistant.react.control_actions import normalize_control
from ai_service.config.enums import RoutingMode


def graph(*args, **kwargs):
    """The production graph registers tasks from the route, which needs a product catalog."""
    return turn_graph(*args, task_catalog=Catalog(), **kwargs)


BUILD_MESSAGE = "Build PC chơi game 1440p"


def build_route(message: str = BUILD_MESSAGE) -> TurnRoute:
    return TurnRoute(
        clauses=[RouteClause(kind=RequestIntent.BUILD, quote=message)],
        slots=[],
        sources=[],
        mutation_intent=True,
        requires_clarification=False,
    )


ROUTING = ActionPolicyConfig(routing_mode=RoutingMode.LLM, routing_recovery=True)


def routed(message):
    """The user's own BUILD request, as the route a real turn stores: it is the only source of
    direct requirement authority."""
    return Router(build_route(message))


async def exhausted_state(compiled, message: str) -> dict:
    """The scripted model only ever offers invalid actions: the turn ends on validation
    exhaustion and the last checkpoint is what the user's state would have been."""
    config = {"configurable": {"thread_id": str(uuid4())}}
    with pytest.raises(ValueError, match="REACT_VALIDATION_EXHAUSTED"):
        await compiled.ainvoke({"message": message}, config)
    return (await compiled.aget_state(config)).values


class Proposer:
    """Proposes one quoted requirement, then gives up; records the controls it was offered."""

    def __init__(self, item: dict | None = None):
        self.controls, self.calls = [], 0
        self.item = item or {
            "target": "GOAL",
            "subject": "WORKLOAD",
            "predicate": "use_case",
            "value": "GAMING_1440P",
            "quote": "chơi game 1440p",
        }

    async def decide(self, message, transcript, allowed, repair, tool_ctx=None):
        self.controls.append(tuple(tool_ctx.offered_controls or ()))
        self.calls += 1
        if self.calls == 1:
            return normalize_control(
                ToolCall(
                    call_id="p1",
                    name="propose_requirements",
                    arguments={"items": [self.item]},
                ),
                [],
                message,
                tool_ctx,
            )
        return FlexibleDecision(action=RespondAction(text="Mình sẽ dừng ở đây."))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("message", "result", "mode", "offered"),
    [
        ("Mình cần tư vấn một bộ máy", intents("BUILD"), "llm", True),
        ("Shop có ổ SSD nào?", intents("SEARCH", sources=["STORE"]), "llm", False),
        # Unavailable or unusable routes leave the model free; a proposal is only staged.
        ("Mình cần tư vấn một bộ máy", TimeoutError(), "llm", True),
        ("Mình cần tư vấn một bộ máy", {"intents": ["INVALID"]}, "llm", True),
        ("Mình cần tư vấn một bộ máy", intents("UNCLEAR"), "llm", True),
        ("Mình cần tư vấn một bộ máy", intents("GENERAL"), "off", True),
    ],
)
async def test_proposal_offer_distinguishes_unavailable_from_explicit_non_build(
    message, result, mode, offered
):
    agent, ctx = Agent(), context()
    await graph(ctx, message, agent, Router(result), mode).ainvoke({"message": message})
    assert ("propose_requirements" in agent.offers[0][1]) is offered


@pytest.mark.asyncio
async def test_anchored_build_clause_admits_the_users_own_quote_directly():
    ctx, agent = context(), Proposer()
    state = await graph(
        ctx, BUILD_MESSAGE, agent, Router(build_route())
    ).ainvoke({"message": BUILD_MESSAGE})
    assert len(state["user_receipts"]) == 1
    assert not state.get("pending_proposal")
    assert state["working_requirements"] != ctx.requirements.model_dump(mode="json")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("result", "mode"),
    [
        (TimeoutError(), "llm"),  # router timeout
        ({"intents": ["INVALID"]}, "llm"),  # malformed output
        (intents("BUILD"), "llm"),  # BUILD intent without an anchored clause
        (intents("GENERAL"), "off"),  # router off
    ],
)
async def test_without_an_anchored_clause_the_same_proposal_is_only_staged(result, mode):
    ctx, agent = context(), Proposer()
    state = await graph(ctx, BUILD_MESSAGE, agent, Router(result), mode).ainvoke(
        {"message": BUILD_MESSAGE}
    )
    assert not state.get("user_receipts")
    assert state["pending_proposal"] is not None
    # Staging leaves the canonical requirements untouched until the exact patch is confirmed.
    assert state["working_requirements"] == ctx.requirements.model_dump(mode="json")


@pytest.mark.asyncio
async def test_explicit_non_build_route_hides_the_proposal_and_rejects_a_forced_one():
    ctx, agent = context(), Proposer()
    compiled = graph(
        ctx,
        BUILD_MESSAGE,
        agent,
        Router(intents("SEARCH", sources=["STORE"])),
        saver=InMemorySaver(),
    )
    state = await exhausted_state(compiled, BUILD_MESSAGE)
    assert "propose_requirements" not in agent.controls[0]
    # The forced proposal was rejected as an invalid action, not staged or admitted.
    assert not state.get("user_receipts") and not state.get("pending_proposal")
    assert [row["code"] for row in state["control_history"]] == ["REPAIR"]
    assert state["working_requirements"] == ctx.requirements.model_dump(mode="json")


@pytest.mark.asyncio
async def test_route_cannot_grant_authority_on_a_read_only_turn():
    ctx, agent = context(), Proposer()
    ctx.read_only_turn = True
    state = await graph(
        ctx, BUILD_MESSAGE, agent, Router(build_route())
    ).ainvoke({"message": BUILD_MESSAGE})
    assert "propose_requirements" not in agent.controls[0]
    assert not state.get("user_receipts") and not state.get("pending_proposal")


def budget(quote: str, amount: int) -> dict:
    return {
        "target": "GOAL",
        "subject": "SETUP",
        "predicate": "budget",
        "operator": "LTE",
        "value": amount,
        "unit": "VND",
        "quote": quote,
    }


@pytest.mark.asyncio
async def test_implicit_vietnamese_build_with_an_anchored_clause_is_admitted_directly():
    message = "Cần máy tính làm đồ họa 3D tầm 30 triệu"
    ctx, agent = context(), Proposer(budget("30 triệu", 30_000_000))
    state = await graph(ctx, message, agent, Router(build_route(message))).ainvoke(
        {"message": message}
    )
    assert len(state["user_receipts"]) == 1 and not state.get("pending_proposal")


@pytest.mark.asyncio
async def test_shopping_budget_cannot_enter_a_build_in_a_multi_intent_turn():
    message = "Tìm bàn phím Bluetooth dưới 2 triệu và build PC chơi game 30 triệu"
    stored = TurnRoute(
        clauses=[
            RouteClause(kind=RequestIntent.SEARCH, quote="Tìm bàn phím Bluetooth dưới 2 triệu"),
            RouteClause(kind=RequestIntent.BUILD, quote="build PC chơi game 30 triệu"),
        ],
        slots=[],
        sources=[],
        mutation_intent=True,
        requires_clarification=False,
    )
    ctx, agent = context(), Proposer(budget("dưới 2 triệu", 2_000_000))
    state = await graph(ctx, message, agent, Router(stored)).ainvoke({"message": message})
    assert not state.get("user_receipts") and not state.get("pending_proposal")
    assert state["working_requirements"] == ctx.requirements.model_dump(mode="json")
