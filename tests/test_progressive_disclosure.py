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
CATALOG_READS = {"search_catalog", "get_product_details", "compare_products"}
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
        self.repairs: list = []

    async def decide(self, message, transcript, allowed, repair, ctx=None):
        self.allowed.append(set(allowed))
        self.repairs.append(repair)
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
    result = None
    with capture_actions(events.append):
        try:
            result = await graph.ainvoke({"message": message})
        except ValueError as exc:  # a scripted model may give up before a valid answer
            assert "REACT_VALIDATION_EXHAUSTED" in str(exc)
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
    # The lane answered with nothing, so the store's reads open beside it (the lanes that could
    # not settle the lookup stay closed; see test_selective_disclosure).
    assert model.allowed[1] == LANE | {"search_catalog", "compare_products"}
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
    assert model.allowed[2] == LANE | {"search_catalog", "compare_products"}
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
async def test_an_official_source_request_does_not_open_a_tool_the_validator_rejects():
    model = ScriptedModel(
        call("res", "research_hardware", {"model": "AOC 24G4E"}),
        give_up("res"),
    )
    result, events, _ = await run(
        model, intents("HARDWARE", sources=("MANUFACTURER",))
    )
    # Store facts never stand in for an official source, so opening the catalog would only
    # invite an answer the validator rejects. The lane stays as routed and the honest
    # outcome (the source is missing) is published, exactly as before disclosure.
    assert model.allowed[1] == LANE
    assert widenings(events) == []
    assert repairs(events) == []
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
        call("res2", "search_catalog", {"query": "AOC 24G4E"}),
        give_up("res", "res2"),
    )
    result, _events, _ = await run(model, intents("HARDWARE"))
    assert result["phase"] == "READY_TO_PUBLISH"
    # The route plus one call per scripted step: disclosure added no model call of its own.
    assert len(model.allowed) == 3
    assert result["model_calls"] == len(model.allowed) + 1
    assert result["tool_calls"] == 2
    assert result["repairs"] == 0


# --- partial research: the tool completed, but named subjects it could not cover ---------------

PAIR = (
    "Cho mình hỏi CPU Intel Core i5-13400 có lắp chung được với mainboard "
    "Gigabyte B650M Gaming X AX không?"
)
CPU_BOARD = ("Intel Core i5-13400", "Gigabyte B650M Gaming X AX")
COMPAT = {"part_a": CPU_BOARD[0], "part_b": CPU_BOARD[1]}


def research(call, context, *, missing, content):
    from ai_service.application.ports.web_search import WebPageReadStatus
    from ai_service.capabilities.assistant.provenance import canonical_hash
    from ai_service.capabilities.assistant.react.contracts import (
        WEB_PASSAGE_SEGMENTATION_VERSION,
        ReadWebPageResult,
        ResearchResult,
        ResearchSection,
        SearchWebItem,
        ToolName,
        ToolResult,
        WebPassageRecord,
    )
    from ai_service.capabilities.assistant.react.tools import call_hash

    ref = "web:partial:1"
    url = "https://www.intel.com/i5-13400"
    page = ReadWebPageResult(
        url=url,
        final_url=url,
        title="Intel Core i5-13400",
        status=WebPageReadStatus.READABLE,
        content=content,
        content_hash=canonical_hash(content),
        segmentation_version=WEB_PASSAGE_SEGMENTATION_VERSION,
        passages=[
            WebPassageRecord(
                passage_id="p1", evidence_ref=f"{ref}#p1", source_url=url, text=content
            )
        ],
        evidence_ref=ref,
    )
    from ai_service.capabilities.assistant.react.contracts import ResearchSourceStatus

    covered = [s for s in CPU_BOARD if s not in missing]
    section = ResearchSection(
        subjects=list(CPU_BOARD),
        focus="GENERAL",
        query="compatibility",
        status=ResearchSourceStatus.READABLE,
        results=[SearchWebItem(title="Intel Core i5-13400", url=url, snippet=content)],
        pages=[page],
        covered_subjects=covered,
        missing_subjects=list(missing),
        page_subjects={ref: covered},
    )
    return ToolResult(
        tool_call_id=call.call_id,
        tool=ToolName.RESEARCH_COMPATIBILITY,
        status="COMPLETED",
        input_hash=call_hash(call, context),
        constraints_revision=context.requirements.revision,
        result=ResearchResult(
            tool=ToolName.RESEARCH_COMPATIBILITY,
            source_policy_version="v1",
            source_policy_hash="b" * 64,
            sections=[section],
        ),
        evidence_refs=[ref],
    )


class PartialResearch(ToolDispatcher):
    """Research that read a page about the CPU only (or, with `missing=[]`, about both)."""

    def __init__(self, *args, missing=(CPU_BOARD[1],), **kwargs):
        super().__init__(*args, **kwargs)
        self.missing = list(missing)

    async def execute(self, call, context, **kwargs):
        if call.name == "research_compatibility":
            content = (
                "The Intel Core i5-13400 uses socket LGA1700."
                if self.missing
                else "The Intel Core i5-13400 is compatible with the Gigabyte B650M Gaming X AX."
            )
            return research(call, context, missing=self.missing, content=content)
        return await super().execute(call, context, **kwargs)


async def run_partial(model, route, *, missing=(CPU_BOARD[1],), products=None):
    ctx = context()
    products = products or Catalog()
    graph = build_flexible_graph(
        model,
        PartialResearch(
            products, PreferredBuild(), EmptySearchClient(), MockWebPageReader(content="unused"),
            missing=missing,
        ),
        ctx,
        [],
        Budget(),
        conversation_revision=0,
        task_catalog=products,
        publication=FlexiblePublicationInput(
            accepted=base_snapshot(ctx),
            task_message_id=uuid4(),
            task_message=PAIR,
            request_message=PAIR,
        ),
        router=Router(route),
        action_policy=ActionPolicyConfig(routing_mode=RoutingMode.LLM, routing_recovery=True),
    )
    events: list[dict] = []
    result = None
    with capture_actions(events.append):
        try:
            result = await graph.ainvoke({"message": PAIR})
        except ValueError as exc:  # a scripted model may give up before a valid answer
            assert "REACT_VALIDATION_EXHAUSTED" in str(exc)
    return result, events


def PreferredBuild():
    return PCBuildApplicationService()


@pytest.mark.asyncio
async def test_partial_research_opens_the_store_and_the_answer_must_cover_every_part():
    cpu = product("CPU Intel Core i5-13400", "catalog:cpu:1", socket="LGA1700")
    board = product("Mainboard Gigabyte B650M Gaming X AX", "catalog:board:1", socket="AM5")
    lookup = call("res", "research_compatibility", COMPAT)
    shop = call("shop", "search_catalog", {"query": "i5-13400 B650M"})

    both = ScriptedModel(lookup, shop, answer_from("catalog:cpu:1", "catalog:board:1"))
    result, events = await run_partial(both, intents("COMPATIBILITY"), products=Shop(cpu, board))
    assert both.allowed[0] == {"research_compatibility"}
    assert both.allowed[1] == {"research_compatibility", *CATALOG_READS}
    # Opened while the second part is uncovered; the offer narrows again once the store covers it.
    assert widenings(events) == ["unresolved_lookup"]
    assert result["answer"]["outcome"] == "ANSWERED"
    assert repairs(events) == []

    # The partial page stays valid evidence, but a verdict resting on one part is not enough.
    one = ScriptedModel(lookup, shop, answer_from("catalog:cpu:1"), answer_from("catalog:cpu:1"))
    _, events = await run_partial(one, intents("COMPATIBILITY"), products=Shop(cpu, board))
    assert repairs(events) and {code for code, _ in repairs(events)} == {"MISSING_EVIDENCE"}
    assert one.allowed[2] == {"research_compatibility"}  # the store already covers both parts


@pytest.mark.asyncio
async def test_a_sibling_call_that_covered_the_missing_part_keeps_the_narrow_offer():
    cpu = product("CPU Intel Core i5-13400", "catalog:cpu:1", socket="LGA1700")
    board = product("Mainboard Gigabyte B650M Gaming X AX", "catalog:board:1", socket="AM5")
    batch = FlexibleDecision(
        action={
            "kind": "CALL_TOOLS",
            "calls": [
                {"call_id": "res", "name": "research_compatibility", "arguments": COMPAT},
                {"call_id": "shop", "name": "search_catalog", "arguments": {"query": "i5-13400 B650M"}},
            ],
        }
    )
    model = ScriptedModel(batch, answer_from("catalog:cpu:1", "catalog:board:1"))
    _, events = await run_partial(model, intents("COMPATIBILITY", "SEARCH"), products=Shop(cpu, board))
    assert model.allowed[1] == {"research_compatibility", "search_catalog", "get_product_details"}
    assert widenings(events) == []


@pytest.mark.asyncio
async def test_complete_research_does_not_open_anything():
    model = ScriptedModel(
        call("res", "research_compatibility", COMPAT),
        give_up("res"),
    )
    _, events = await run_partial(model, intents("COMPATIBILITY"), missing=())
    assert model.allowed[1] == {"research_compatibility"}
    assert "unresolved_lookup" not in widenings(events)


@pytest.mark.asyncio
async def test_partial_research_does_not_replace_an_official_source():
    model = ScriptedModel(
        call("res", "research_compatibility", COMPAT),
        give_up("res"),
    )
    _result, events = await run_partial(
        model, intents("COMPATIBILITY", sources=("MANUFACTURER",))
    )
    assert model.allowed[1] == {"research_compatibility"}
    assert "unresolved_lookup" not in widenings(events)


def test_a_partial_result_is_unresolved_but_not_a_tool_failure():
    from ai_service.capabilities.assistant.react.submissions import (
        is_negative_lookup_result,
        is_unresolved_lookup_result,
    )

    ctx = context()
    lookup = research(
        __import__("ai_service.capabilities.assistant.react.contracts", fromlist=["ToolCall"]).ToolCall(
            call_id="res", name="research_compatibility", arguments=COMPAT
        ),
        ctx,
        missing=[CPU_BOARD[1]],
        content="The Intel Core i5-13400 uses socket LGA1700.",
    )
    assert lookup.status == "COMPLETED"
    assert is_unresolved_lookup_result(lookup)
    assert not is_negative_lookup_result(lookup)


# --- neutral repair feedback: what is missing and which source rule applies, not a tool name ---


async def hint_for(route):
    lookup = call("res", "research_compatibility", COMPAT)
    unsupported = answer_from("web:partial:1#p1", calls=("res",))
    model = ScriptedModel(lookup, unsupported, unsupported, unsupported, unsupported)
    await run_partial(model, route)
    hints = [
        hint
        for repair in model.repairs
        if repair and repair.code == "MISSING_EVIDENCE"
        for hint in repair.missing_fields
    ]
    assert hints, "the unsupported answer must be sent back for evidence"
    return hints[0]


@pytest.mark.asyncio
async def test_the_hint_names_the_uncovered_subject_and_no_tool():
    hint = await hint_for(intents("COMPATIBILITY"))
    assert "Gigabyte B650M Gaming X AX" in hint
    assert "research_" not in hint and "search_catalog" not in hint
    assert "insufficient evidence" in hint
    assert "official" not in hint.lower() and "store" not in hint.lower()
    assert len(hint) < 220


@pytest.mark.asyncio
async def test_the_hint_states_an_official_source_only_when_it_is_required():
    assert "An official source is required." in await hint_for(
        intents("COMPATIBILITY", sources=("MANUFACTURER",))
    )


@pytest.mark.asyncio
async def test_a_store_exclusion_is_not_reported_as_an_official_requirement():
    # Router sources WEB name no manufacturer: the store is out, an official source is not required.
    hint = await hint_for(intents("COMPATIBILITY", sources=("WEB",)))
    assert "Store data does not count here." in hint
    assert "official" not in hint.lower()


@pytest.mark.asyncio
async def test_a_request_with_no_named_model_is_not_handed_to_the_store():
    # "Monster Hunter Wilds" names no model a product could be checked against: the store can
    # never satisfy it, so a partial or empty workload lookup does not open the catalog.
    message = "Theo cấu hình chính thức, chơi Monster Hunter Wilds mức Recommended cần cấu hình gì?"
    model = ScriptedModel(
        call("res", "research_workload", {"workload": "Monster Hunter Wilds"}),
        give_up("res"),
    )
    _, events, _ = await run(model, intents("WORKLOAD"), message=message)
    assert model.allowed[1] == {"research_workload"}
    assert "unresolved_lookup" not in widenings(events)
