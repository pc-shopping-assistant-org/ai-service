"""A free-text reply is read against the stored route, never against its wording.

CONTINUE or no/unclear route keeps the pending question open and gives no read shortcut;
INDEPENDENT with a non-build route is answered as a side read and leaves the pending untouched.
"""

from uuid import uuid4

import pytest
from test_p0_continuation_and_multitask import (
    _pending_build_clarification_snapshot,
    context,
)
from test_react_graph import Budget
from test_react_tools import Catalog
from test_turn_routing import Agent, Router

from ai_service.capabilities.assistant.react.action_policy import (
    ActionPolicyConfig,
    RequestIntent,
    RouteClause,
    TurnRoute,
)
from ai_service.capabilities.assistant.react.route_tasks import (
    continues_pending,
    independent_of_pending,
)
from ai_service.capabilities.assistant.react.snapshot_publication import (
    FlexiblePublicationInput,
)
from ai_service.capabilities.assistant.react.tools import ToolDispatcher
from ai_service.capabilities.assistant.react.turn_contracts import TurnRequestV2
from ai_service.capabilities.pc_builder.application.service import (
    PCBuildApplicationService,
)
from ai_service.infrastructure.graph.flexible import build_flexible_graph

SHOPPING = "Tôi muốn mua bàn phím dưới 2tr"


def stored(kind: RequestIntent, quote: str, relation: str | None, *, mutation=False) -> dict:
    return TurnRoute(
        clauses=[RouteClause(kind=kind, quote=quote)],
        slots=[],
        sources=[],
        mutation_intent=mutation,
        requires_clarification=False,
        pending_relation=relation,
    ).model_dump(mode="json")


def test_pending_relation_is_data_and_never_widens_authority():
    shopping = stored(RequestIntent.SEARCH, SHOPPING, "INDEPENDENT")
    assert independent_of_pending(shopping) and not continues_pending(shopping)
    answer = stored(RequestIntent.BUILD, "Dưới 20 triệu", "CONTINUE", mutation=True)
    assert continues_pending(answer) and not independent_of_pending(answer)
    # Unclear, absent, malformed or an independent route that builds: nothing is decided.
    for route in (
        stored(RequestIntent.SEARCH, SHOPPING, "UNCLEAR"),
        stored(RequestIntent.SEARCH, SHOPPING, None),
        stored(RequestIntent.BUILD, "Build PC khác", "INDEPENDENT", mutation=True),
        {},
        None,
        {"pending_relation": "CONTINUE"},
    ):
        assert not independent_of_pending(route)
    assert not continues_pending(stored(RequestIntent.SEARCH, SHOPPING, "UNCLEAR"))


def pending_graph(router, mode="llm", agent=None):
    ctx = context()
    accepted, _ = _pending_build_clarification_snapshot(ctx)
    request = TurnRequestV2(
        conversation_id=ctx.conversation_id,
        request_id=uuid4(),
        expected_revision=1,
        message=SHOPPING,
    )
    binding = FlexiblePublicationInput.for_request(accepted, request, owner=ctx.account_id)
    graph = build_flexible_graph(
        agent or Agent(),
        ToolDispatcher(Catalog(), PCBuildApplicationService()),
        ctx,
        [],
        Budget(),
        conversation_revision=1,
        publication=binding,
        router=router,
        action_policy=ActionPolicyConfig(routing_mode=mode, routing_recovery=True),
    )
    return graph, request, ctx


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("router_result", "mode", "side_read"),
    [
        (stored(RequestIntent.SEARCH, SHOPPING, "INDEPENDENT"), "llm", True),
        (stored(RequestIntent.SEARCH, SHOPPING, "CONTINUE"), "llm", False),
        (stored(RequestIntent.SEARCH, SHOPPING, "UNCLEAR"), "llm", False),
        (TimeoutError(), "llm", False),
        (stored(RequestIntent.SEARCH, SHOPPING, "INDEPENDENT"), "off", False),
    ],
)
async def test_only_an_independent_non_build_route_makes_a_side_read(
    router_result, mode, side_read
):
    result = router_result
    if isinstance(result, dict):
        result = TurnRoute.model_validate(result)
    graph, request, ctx = pending_graph(Router(result), mode)
    state = await graph.ainvoke(request.execution_input())
    assert bool(state["side_read"]) is side_read
    # Whatever the route said, nothing mutated the requirements.
    assert not state.get("user_receipts")
    assert state["working_requirements"] == ctx.requirements.model_dump(mode="json")
