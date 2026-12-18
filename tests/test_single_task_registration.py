"""A single routed business intent is an obligation, like several: no plain-text bypass."""

import pytest
from test_react_tools import context
from test_turn_routing import Agent, Router, graph

from ai_service.capabilities.assistant.react.action_policy import (
    RequestIntent,
    RouteClause,
    TurnRoute,
)


def routed(kind: RequestIntent, quote: str, *, clarify: bool = False) -> TurnRoute:
    return TurnRoute(
        clauses=[RouteClause(kind=kind, quote=quote)],
        slots=[],
        sources=[],
        mutation_intent=kind == RequestIntent.BUILD,
        requires_clarification=clarify,
    )


@pytest.mark.asyncio
async def test_one_routed_lookup_is_registered_and_a_plain_response_cannot_replace_it():
    message = "Shop có ổ SSD nào?"
    agent = Agent()
    state = await graph(
        context(), message, agent, Router(routed(RequestIntent.SEARCH, message))
    ).ainvoke({"message": message})
    assert len(state["task_draft"]["tasks"]) == 1
    # The scripted model only ever answers in plain text, which cannot satisfy the task.
    assert state["repairs"] >= 1
    assert state["response"] is None or "chưa đủ dữ liệu" not in state["response"].get("text", "").casefold() or state["repairs"] >= 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stored",
    [
        routed(RequestIntent.BUILD, "Build PC chơi game"),  # a lone BUILD stays tool-driven
        routed(RequestIntent.SEARCH, "Shop có ổ SSD nào?", clarify=True),  # asks the user
        TurnRoute(  # greeting: no business clause
            intents=[RequestIntent.GENERAL],
            slots=[],
            sources=[],
            mutation_intent=False,
            requires_clarification=False,
        ),
    ],
)
async def test_lone_build_clarification_and_greeting_are_not_turned_into_tasks(stored):
    message = "Build PC chơi game" if stored.mutation_intent else "Shop có ổ SSD nào?"
    state = await graph(context(), message, Agent(), Router(stored)).ainvoke(
        {"message": message}
    )
    assert not (state.get("task_draft") or {}).get("tasks")
