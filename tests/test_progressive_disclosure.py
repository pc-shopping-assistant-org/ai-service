"""Progressive disclosure: a routed lane that found nothing widens the next offer.

The router says which tools to introduce first, the runtime keeps the hard eligibility, and the
model still picks the call. These tests drive the production graph with a scripted model; the
widening decision itself is never replaced.
"""

from datetime import UTC, datetime
from uuid import uuid4

import pytest
from test_flexible_publication import base_snapshot
from test_react_graph import Budget
from test_react_tools import Catalog, context
from test_react_web_flow import MockWebPageReader
from test_turn_routing import Router
from test_turn_routing import route as intents

from ai_service.application.ports.web_search import WebSearchResult
from ai_service.capabilities.assistant.react.action_policy import ActionPolicyConfig
from ai_service.capabilities.assistant.react.actions import FlexibleDecision
from ai_service.capabilities.assistant.react.contracts import ProductEvidence
from ai_service.capabilities.assistant.react.snapshot_publication import (
    FlexiblePublicationInput,
)
from ai_service.capabilities.assistant.react.submissions import (
    ResultSelection,
    SubmitResults,
    derive_final_action,
)
from ai_service.capabilities.assistant.react.tools import ToolDispatcher
from ai_service.capabilities.pc_builder.application.service import (
    PCBuildApplicationService,
)
from ai_service.config.enums import RoutingMode
from ai_service.infrastructure.action_observability import capture_actions
from ai_service.infrastructure.graph.flexible import build_flexible_graph

MESSAGE = "Màn hình AOC 24G4E kích thước bao nhiêu inch?"
LANE = {"get_product_details", "research_hardware"}
READS = {
    "search_catalog",
    "get_product_details",
    "compare_products",
    "research_hardware",
    "research_compatibility",
    "research_workload",
    "research_driver",
}


class EmptySearchClient:
    async def search(self, query):
        return WebSearchResult(query=query.query, category=query.category, items=[])


def call(call_id, name, arguments):
    return FlexibleDecision(
        action={
            "kind": "CALL_TOOL",
            "call": {"call_id": call_id, "name": name, "arguments": arguments},
        }
    )


class ScriptedModel:
    """Plays one call per step and records what each step was allowed to see."""

    def __init__(self, *steps):
        self.steps = list(steps)
        self.allowed: list[set[str]] = []
        self.controls: list[tuple[str, ...]] = []

    async def decide(self, message, transcript, allowed, repair, ctx=None):
        self.allowed.append(set(allowed))
        self.controls.append(tuple(ctx.offered_controls or ()))
        step = self.steps[min(len(self.allowed) - 1, len(self.steps) - 1)]
        return step(transcript) if callable(step) else step


def give_up(*call_ids):
    def decide(transcript):
        submission = SubmitResults(
            results=[
                ResultSelection(
                    text="Chưa tìm thấy nguồn xác nhận.",
                    supporting_tool_call_ids=list(call_ids),
                )
            ]
        )
        return FlexibleDecision(action=derive_final_action(submission, transcript))

    return decide


async def run(
    model, route, *, recovery=True, router=None, message=MESSAGE, products=None
):
    ctx = context()
    products = products or Catalog()
    graph = build_flexible_graph(
        model,
        ToolDispatcher(
            products,
            PCBuildApplicationService(),
            EmptySearchClient(),
            MockWebPageReader(content="unused"),
        ),
        ctx,
        [],
        Budget(),
        conversation_revision=0,
        task_catalog=products,
        publication=FlexiblePublicationInput(
            accepted=base_snapshot(ctx),
            task_message_id=uuid4(),
            task_message=message,
            request_message=message,
        ),
        router=router or Router(route),
        action_policy=ActionPolicyConfig(
            routing_mode=RoutingMode.LLM, routing_recovery=recovery
        ),
    )
    events: list[dict] = []
    with capture_actions(events.append):
        result = await graph.ainvoke({"message": message})
    return result, events, products


def widenings(events):
    return [e["widened"] for e in events if e["event"] == "action_offer" and e.get("widened")]


@pytest.mark.asyncio
async def test_empty_lane_lookup_opens_the_catalog_on_the_next_step():
    model = ScriptedModel(
        call("res", "research_hardware", {"model": "AOC 24G4E"}),
        call("shop", "search_catalog", {"query": "AOC 24G4E"}),
        give_up("res"),
    )
    _, events, products = await run(model, intents("HARDWARE"))
    # The first offer is the route's own; nothing was learned yet.
    assert model.allowed[0] == LANE
    # The lane answered with nothing, so the rest of the hard offer is readable.
    assert model.allowed[1] == READS
    assert "propose_requirements" not in model.controls[1]
    assert widenings(events) == ["unresolved_lookup", "unresolved_lookup"]
    # The model chose the catalog itself; the runtime never called it.
    assert products.calls == 1


@pytest.mark.asyncio
async def test_recovery_off_keeps_the_routed_offer():
    model = ScriptedModel(
        call("res", "research_hardware", {"model": "AOC 24G4E"}),
        give_up("res"),
    )
    _, events, _ = await run(model, intents("HARDWARE"), recovery=False)
    assert model.allowed[1] == LANE
    assert widenings(events) == []


@pytest.mark.asyncio
async def test_a_malformed_call_is_a_submission_problem_not_a_missing_source():
    model = ScriptedModel(
        call("bad", "research_hardware", {}),
        call("res", "research_hardware", {"model": "AOC 24G4E"}),
        give_up("res"),
    )
    _, events, _ = await run(model, intents("HARDWARE"))
    # The rejected call says nothing about the source, so the lane stays as routed ...
    assert model.allowed[1] == LANE
    # ... until a lookup really comes back empty.
    assert model.allowed[2] == READS
    assert widenings(events) == ["unresolved_lookup"]


@pytest.mark.asyncio
async def test_a_lookup_that_found_evidence_keeps_the_narrow_offer():
    model = ScriptedModel(
        call("shop", "search_catalog", {"query": "GPU"}),
        give_up("shop"),
    )
    _, events, products = await run(
        model, intents("SEARCH"), message="Tìm GPU dưới 10 triệu"
    )
    assert model.allowed[0] == {"search_catalog", "get_product_details"}
    assert model.allowed[1] == {"search_catalog", "get_product_details"}
    assert widenings(events) == []
    assert products.calls == 1


@pytest.mark.asyncio
async def test_a_failed_route_keeps_the_existing_broad_fallback():
    model = ScriptedModel(
        call("res", "research_hardware", {"model": "AOC 24G4E"}),
        give_up("res"),
    )
    _, events, _ = await run(model, None, router=Router(RuntimeError("router down")))
    # A failed route was already broad; there is nothing left to disclose.
    assert model.allowed[0] == READS
    assert widenings(events) == []


def product(name, ref, **specs):
    return ProductEvidence(
        product_id=uuid4(),
        name=name,
        price_vnd=3_000_000,
        specifications=specs,
        evidence_ref=ref,
        retrieved_at=datetime.now(UTC),
    )


class Shop(Catalog):
    """A store that knows the products of the question."""

    def __init__(self, *items):
        super().__init__()
        self.items = list(items)

    async def search(self, query, limit):
        self.calls += 1
        return self.items


def answer_from(*refs, calls=("shop",)):
    def decide(transcript):
        selection = ResultSelection(
            text="Theo catalog của shop.",
            evidence_refs=list(refs),
            supporting_tool_call_ids=list(calls),
        )
        return FlexibleDecision(
            action=derive_final_action(SubmitResults(results=[selection]), transcript)
        )

    return decide


def repairs(events):
    return [(e["code"], e["missing_fields"]) for e in events if e["event"] == "react_repair"]


@pytest.mark.asyncio
async def test_catalog_answer_is_accepted_after_the_lane_found_nothing():
    monitor = product("Màn hình AOC 24G4E 24 inch", "catalog:aoc:1", panel="IPS")
    model = ScriptedModel(
        call("res", "research_hardware", {"model": "AOC 24G4E"}),
        call("shop", "search_catalog", {"query": "AOC 24G4E"}),
        answer_from("catalog:aoc:1"),
    )
    result, events, _ = await run(model, intents("HARDWARE"), products=Shop(monitor))
    assert result["phase"] == "READY_TO_PUBLISH"
    assert result["answer"]["evidence_refs"] == ["catalog:aoc:1"]
    assert repairs(events) == []


@pytest.mark.asyncio
async def test_an_official_source_request_is_not_relaxed_by_disclosure():
    monitor = product("Màn hình AOC 24G4E 24 inch", "catalog:aoc:1", panel="IPS")
    model = ScriptedModel(
        call("res", "research_hardware", {"model": "AOC 24G4E"}),
        call("shop", "search_catalog", {"query": "AOC 24G4E"}),
        answer_from("catalog:aoc:1"),
        give_up("res"),
    )
    result, events, _ = await run(
        model, intents("HARDWARE", sources=("MANUFACTURER",)), products=Shop(monitor)
    )
    # Store facts never stand in for an official source: the catalog answer is rejected and the
    # honest outcome is the missing source, exactly as without disclosure.
    assert [code for code, _ in repairs(events)] == ["MISSING_EVIDENCE"]
    assert result["answer"]["outcome"] == "INSUFFICIENT_EVIDENCE"


@pytest.mark.asyncio
async def test_a_compatibility_verdict_needs_every_named_part():
    cpu = product("CPU Intel Core i5-13400", "catalog:cpu:1", socket="LGA1700")
    board = product("Mainboard Gigabyte B650M Gaming X AX", "catalog:board:1", socket="AM5")
    message = (
        "Cho mình hỏi CPU Intel Core i5-13400 có lắp chung được với mainboard "
        "Gigabyte B650M Gaming X AX không?"
    )
    lookup = call(
        "res",
        "research_compatibility",
        {"part_a": "Intel Core i5-13400", "part_b": "Gigabyte B650M Gaming X AX"},
    )
    shop = call("shop", "search_catalog", {"query": "i5-13400 B650M"})

    both = ScriptedModel(lookup, shop, answer_from("catalog:cpu:1", "catalog:board:1"))
    result, events, _ = await run(
        both, intents("COMPATIBILITY"), message=message, products=Shop(cpu, board)
    )
    assert result["phase"] == "READY_TO_PUBLISH"
    assert result["answer"]["outcome"] == "ANSWERED"
    assert repairs(events) == []

    one = ScriptedModel(lookup, shop, answer_from("catalog:cpu:1"), give_up("res"))
    result, events, _ = await run(
        one, intents("COMPATIBILITY"), message=message, products=Shop(cpu, board)
    )
    assert [code for code, _ in repairs(events)] == ["MISSING_EVIDENCE"]
    assert result["answer"]["outcome"] == "INSUFFICIENT_EVIDENCE"


@pytest.mark.asyncio
async def test_a_sibling_call_that_supplied_the_evidence_keeps_the_narrow_offer():
    gpu = product("Canonical GPU", "catalog:gpu:1")
    batch = FlexibleDecision(
        action={
            "kind": "CALL_TOOLS",
            "calls": [
                {"call_id": "shop", "name": "search_catalog", "arguments": {"query": "GPU"}},
                {
                    "call_id": "res",
                    "name": "research_hardware",
                    "arguments": {"model": "Canonical GPU"},
                },
            ],
        }
    )
    model = ScriptedModel(batch, answer_from("catalog:gpu:1"))
    _, events, _ = await run(
        model,
        intents("SEARCH", "HARDWARE"),
        message="Tìm GPU dưới 10 triệu",
        products=Shop(gpu),
    )
    assert model.allowed[1] == {"search_catalog", "get_product_details", "research_hardware"}
    assert widenings(events) == []


@pytest.mark.asyncio
async def test_disclosure_stays_within_the_budget_and_ends():
    model = ScriptedModel(
        call("res", "research_hardware", {"model": "AOC 24G4E"}),
        call("res2", "research_compatibility", {"part_a": "AOC 24G4E", "part_b": "GPU"}),
        give_up("res", "res2"),
    )
    result, _events, _ = await run(model, intents("HARDWARE"))
    assert result["phase"] == "READY_TO_PUBLISH"
    # The route plus one call per scripted step: disclosure added no model call of its own.
    assert len(model.allowed) == 3
    assert result["model_calls"] == len(model.allowed) + 1
    assert result["tool_calls"] == 2
    assert result["repairs"] == 0
