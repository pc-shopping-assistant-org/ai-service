"""Selective progressive disclosure: recovery opens what can settle the open need, not every read.

Driven through the production graph with a scripted model. The route still narrows the first
offer; once a lookup comes back unresolved the next offer adds only the tools the validator
accepts for the evidence still missing (the need's own lane plus the store's reads). The model
still picks the call, nothing is called for it, and the broad offer stays the fallback when the
selective one is spent. See `test_progressive_disclosure.py` for the disclosure rules themselves.
"""

import pytest
from test_progressive_disclosure import (
    COMPAT,
    CPU_BOARD,
    PAIR,
    READS,
    ScriptedModel,
    Shop,
    answer_from,
    call,
    give_up,
    intents,
    product,
    repairs,
    run,
    run_partial,
    widenings,
)
from test_turn_routing import Router

from ai_service.capabilities.assistant.react.contracts import ToolName
from ai_service.infrastructure.graph.flexible_loop import recovery_tools

CATALOG = {"search_catalog", "get_product_details", "compare_products"}
RESEARCH = {"research_hardware", "research_compatibility", "research_workload", "research_driver"}


class QueryShop(Shop):
    """A store that answers each query with the products whose name contains it."""

    async def search(self, query, limit):
        self.calls += 1
        return [item for item in self.items if query.casefold() in item.name.casefold()]


# --- the selective offer: one case per lane -----------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message",
    [
        "Màn hình AOC 24G4E kích thước bao nhiêu inch?",  # SMOKE-S2-503/505/512 shape
        "Vỏ case Antec NX300 hỗ trợ card dài tối đa bao nhiêu mm?",
    ],
)
async def test_a_hardware_lookup_that_found_nothing_opens_the_catalog_reads_only(message):
    model = ScriptedModel(
        call("res", "research_hardware", {"model": "AOC 24G4E"}), give_up("res")
    )
    _, events, _ = await run(model, intents("HARDWARE"), message=message)
    assert model.allowed[0] == {"research_hardware", "get_product_details"}
    assert model.allowed[1] == {"research_hardware"} | CATALOG
    assert not model.allowed[1] & {"research_compatibility", "research_workload", "research_driver"}
    assert widenings(events)[0] == "unresolved_lookup"


@pytest.mark.asyncio
async def test_a_compatibility_lookup_that_left_a_part_open_does_not_offer_hardware_research():
    # SMOKE-S4-511: every live run took research_hardware here, which is none of the lane's
    # evidence nor a store read.
    model = ScriptedModel(call("res", "research_compatibility", COMPAT), give_up("res"))
    _, events = await run_partial(model, intents("COMPATIBILITY"))
    assert model.allowed[0] == {"research_compatibility"}
    assert model.allowed[1] == {"research_compatibility"} | CATALOG
    assert not model.allowed[1] & {"research_hardware", "research_workload", "research_driver"}
    assert widenings(events)[0] == "unresolved_lookup"


@pytest.mark.asyncio
async def test_a_workload_lookup_that_names_a_model_opens_the_catalog_reads_only():
    message = "Ryzen 5 5600 chơi Cyberpunk 2077 ở mức Ultra có ổn không?"
    model = ScriptedModel(
        call("res", "research_workload", {"workload": "Cyberpunk 2077", "hardware": ["Ryzen 5 5600"]}), give_up("res")
    )
    _, events, _ = await run(model, intents("WORKLOAD"), message=message)
    assert model.allowed[0] == {"research_workload"}
    assert model.allowed[1] == {"research_workload"} | CATALOG
    assert widenings(events)[0] == "unresolved_lookup"


@pytest.mark.asyncio
async def test_a_driver_lookup_stays_with_its_lane_because_only_an_official_source_counts():
    message = "Cho mình driver mới nhất của NVIDIA RTX 4070"
    model = ScriptedModel(
        call("res", "research_driver", {"device": "NVIDIA RTX 4070"}), give_up("res")
    )
    _, events, _ = await run(model, intents("DRIVER"), message=message)
    assert model.allowed[1] == {"research_driver"}
    assert "unresolved_lookup" not in widenings(events)


@pytest.mark.asyncio
async def test_an_official_only_request_still_opens_nothing():
    model = ScriptedModel(call("res", "research_compatibility", COMPAT), give_up("res"))
    _, events = await run_partial(
        model, intents("COMPATIBILITY", sources=("MANUFACTURER",))
    )
    assert model.allowed[1] == {"research_compatibility"}
    assert "unresolved_lookup" not in widenings(events)


# --- several tasks, several subjects, parallel calls --------------------------------------------


@pytest.mark.asyncio
async def test_several_open_lookups_open_the_union_of_their_own_lanes():
    model = ScriptedModel(call("res", "research_compatibility", COMPAT), give_up("res"))
    _, events = await run_partial(model, intents("COMPATIBILITY", "HARDWARE"))
    # Each open need contributes its lane; the workload and driver lanes serve no open need.
    assert model.allowed[1] == {"research_compatibility", "research_hardware"} | CATALOG
    assert widenings(events)[0] == "unresolved_lookup"


@pytest.mark.asyncio
async def test_a_tool_that_was_called_once_stays_offered_for_the_other_subject():
    cpu = product("CPU Intel Core i5-13400", "catalog:cpu:1", socket="LGA1700")
    model = ScriptedModel(
        call("res", "research_compatibility", COMPAT),
        call("shop", "search_catalog", {"query": "i5-13400"}),
        give_up("res"),
    )
    _, events = await run_partial(model, intents("COMPATIBILITY"), products=QueryShop(cpu))
    # The store was asked about the CPU only: the board is still open, so the same tool stays
    # offered and the broad offer is not needed.
    assert model.allowed[2] == {"research_compatibility"} | CATALOG
    assert "unresolved_lookup_broad" not in widenings(events)


@pytest.mark.asyncio
async def test_parallel_lookups_of_both_lanes_open_one_selective_offer():
    from ai_service.capabilities.assistant.react.actions import FlexibleDecision

    batch = FlexibleDecision(
        action={
            "kind": "CALL_TOOLS",
            "calls": [
                {"call_id": "res", "name": "research_compatibility", "arguments": COMPAT},
                {"call_id": "hw", "name": "research_hardware", "arguments": {"model": CPU_BOARD[0]}},
            ],
        }
    )
    model = ScriptedModel(batch, give_up("res", "hw"))
    _, events = await run_partial(model, intents("COMPATIBILITY", "HARDWARE"))
    assert model.allowed[1] == {"research_compatibility", "research_hardware"} | CATALOG
    assert widenings(events)[0] == "unresolved_lookup"


# --- the selective offer is spent: broad fallback ------------------------------------------------


@pytest.mark.asyncio
async def test_once_the_store_was_asked_about_every_named_part_the_offer_goes_broad():
    cpu = product("CPU Intel Core i5-13400", "catalog:cpu:1", socket="LGA1700")
    model = ScriptedModel(
        call("res", "research_compatibility", COMPAT),
        call("cpu", "search_catalog", {"query": "i5-13400"}),
        call("board", "search_catalog", {"query": "B650M Gaming X AX"}),  # the store has no board
        give_up("res", "board"),
    )
    _, events = await run_partial(model, intents("COMPATIBILITY"), products=QueryShop(cpu))
    assert model.allowed[1] == {"research_compatibility"} | CATALOG
    assert model.allowed[2] == {"research_compatibility"} | CATALOG
    # Every part the request names was looked up in the store (found or empty): selective
    # recovery has nothing left to try, so the whole hard offer opens.
    assert model.allowed[3] == READS
    assert "unresolved_lookup_broad" in widenings(events)


@pytest.mark.asyncio
async def test_a_failed_route_and_a_missing_lane_keep_their_broad_offers():
    model = ScriptedModel(call("res", "research_hardware", {"model": "AOC 24G4E"}), give_up("res"))
    _, events, _ = await run(model, None, router=Router(RuntimeError("down")))
    assert model.allowed[0] == READS
    assert widenings(events) == []


def test_the_selective_set_that_adds_no_tool_is_not_a_recovery():
    eligible = tuple(ToolName(name) for name in sorted(READS))
    lane = frozenset({ToolName.RESEARCH_COMPATIBILITY})
    # An undetermined set (None) and one the lane already covers both fall back to every read.
    for opened in (None, frozenset({ToolName.RESEARCH_COMPATIBILITY})):
        tools, label = recovery_tools(eligible, lane, opened)
        assert set(tools) == set(eligible) and label == "unresolved_lookup_broad"
    tools, label = recovery_tools(
        eligible, lane, frozenset({ToolName.RESEARCH_COMPATIBILITY, ToolName.SEARCH_CATALOG})
    )
    assert set(tools) == {ToolName.RESEARCH_COMPATIBILITY, ToolName.SEARCH_CATALOG}
    assert label == "unresolved_lookup"


# --- evidence acceptance is untouched ------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_tool_the_selective_offer_hid_is_recovered_when_the_model_asks_for_it():
    model = ScriptedModel(
        call("res", "research_compatibility", COMPAT),
        call("hw", "research_hardware", {"model": CPU_BOARD[0]}),  # hidden by the selective offer
        call("hw2", "research_hardware", {"model": CPU_BOARD[0]}),
        give_up("res"),
    )
    _, events = await run_partial(model, intents("COMPATIBILITY"))
    assert "research_hardware" not in model.allowed[1]
    # The existing routing recovery hands the requested read back; no new path was added.
    assert any(e["event"] == "routing_recovery" for e in events)
    assert "research_hardware" in model.allowed[2]


@pytest.mark.asyncio
async def test_the_answer_is_still_checked_against_every_named_part():
    cpu = product("CPU Intel Core i5-13400", "catalog:cpu:1", socket="LGA1700")
    board = product("Mainboard Gigabyte B650M Gaming X AX", "catalog:board:1", socket="AM5")
    lookup = call("res", "research_compatibility", COMPAT)
    shop = call("shop", "search_catalog", {"query": "i5-13400 B650M"})
    one = ScriptedModel(lookup, shop, answer_from("catalog:cpu:1"), give_up("res"))
    result, events, _ = await run(
        one, intents("COMPATIBILITY"), message=PAIR, products=Shop(cpu, board)
    )
    assert {code for code, _ in repairs(events)} == {"MISSING_EVIDENCE"}
    assert result["answer"]["outcome"] == "INSUFFICIENT_EVIDENCE"
    both = ScriptedModel(lookup, shop, answer_from("catalog:cpu:1", "catalog:board:1"))
    result, events, _ = await run(
        both, intents("COMPATIBILITY"), message=PAIR, products=Shop(cpu, board)
    )
    assert result["answer"]["outcome"] == "ANSWERED" and repairs(events) == []


@pytest.mark.asyncio
async def test_selective_recovery_adds_no_model_or_tool_call():
    model = ScriptedModel(
        call("res", "research_hardware", {"model": "AOC 24G4E"}),
        call("res2", "search_catalog", {"query": "AOC 24G4E"}),
        give_up("res", "res2"),
    )
    result, _events, _ = await run(model, intents("HARDWARE"))
    assert len(model.allowed) == 3
    assert result["model_calls"] == len(model.allowed) + 1
    assert result["tool_calls"] == 2 and result["repairs"] == 0
