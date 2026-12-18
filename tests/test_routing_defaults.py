"""Routing is on by default with recovery; OFF stays available as the fallback switch."""

from ai_service.capabilities.assistant.react.action_policy import (
    ActionPolicyConfig,
    RequestIntent,
    RouteClause,
    TurnRoute,
)
from ai_service.config.enums import RoutingMode
from ai_service.config.settings import Settings


def test_routing_and_recovery_are_on_by_default():
    settings = Settings(_env_file=None)
    assert settings.action_routing_mode == RoutingMode.LLM
    assert settings.action_routing_recovery is True
    policy = ActionPolicyConfig(
        routing_mode=settings.action_routing_mode,
        routing_recovery=settings.action_routing_recovery,
    )
    assert policy.mode == RoutingMode.LLM


def test_routing_can_still_be_switched_off():
    settings = Settings(_env_file=None, action_routing_mode="off")
    assert settings.action_routing_mode == RoutingMode.OFF
    assert ActionPolicyConfig(routing_mode=settings.action_routing_mode).mode == RoutingMode.OFF


def test_stored_route_with_clauses_reloads_unchanged_for_resume():
    route = TurnRoute(
        clauses=[
            RouteClause(kind=RequestIntent.SEARCH, quote="tìm chuột"),
            RouteClause(kind=RequestIntent.COMPARE, quote="so sánh", uses=[0]),
        ],
        slots=[],
        sources=[],
        mutation_intent=False,
        requires_clarification=False,
    )
    assert TurnRoute.model_validate(route.model_dump(mode="json")) == route
