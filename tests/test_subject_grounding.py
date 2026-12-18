"""A catalog answer must be about what the user named, with or without a route.

When the router is off, times out or fails there is no route, and the wording floor may not
recognise the request at all. The products the answer cites must still be the ones the
message names (typed ids when the request resolved them, identity checks otherwise). A product
the model chose is never the proof that it chose the right one.
"""

import pytest
from test_progressive_disclosure import (
    PAIR,
    Router,
    ScriptedModel,
    Shop,
    answer_from,
    call,
    product,
    repairs,
    run,
)

SEARCH = call("shop", "search_catalog", {"query": "mainboard"})
DOWN = Router(RuntimeError("router down"))


def boards():
    cpu = product("CPU Intel Core i5-13400", "catalog:cpu:1", socket="LGA1700")
    board = product("Mainboard Gigabyte B650M Gaming X AX", "catalog:board:1", socket="AM5")
    other = product("Mainboard MSI PRO B760M-E DDR4", "catalog:other:1", socket="LGA1700")
    return cpu, board, other


@pytest.mark.asyncio
async def test_a_failed_router_does_not_publish_products_the_message_never_named():
    _, _, other = boards()
    model = ScriptedModel(SEARCH, answer_from("catalog:other:1"))
    result, events, _ = await run(model, None, router=DOWN, message=PAIR, products=Shop(other))
    assert [code for code, _ in repairs(events)] == ["MISSING_EVIDENCE"] * len(repairs(events))
    assert repairs(events), "the unrelated product must be sent back, not published"
    assert result is None or result["answer"]["evidence_refs"] != ["catalog:other:1"]


@pytest.mark.asyncio
async def test_a_failed_router_still_accepts_the_products_the_message_named():
    cpu, board, other = boards()
    model = ScriptedModel(SEARCH, answer_from("catalog:cpu:1", "catalog:board:1"))
    result, events, _ = await run(
        model, None, router=DOWN, message=PAIR, products=Shop(cpu, board, other)
    )
    assert repairs(events) == []
    assert result["answer"]["outcome"] == "ANSWERED"


@pytest.mark.asyncio
async def test_a_message_that_names_nothing_is_not_held_to_an_identity():
    _, _, other = boards()
    message = "Gợi ý cho mình một mainboard tầm trung nhé"
    model = ScriptedModel(SEARCH, answer_from("catalog:other:1"))
    result, events, _ = await run(
        model, None, router=DOWN, message=message, products=Shop(other)
    )
    assert repairs(events) == []
    assert result["answer"]["outcome"] == "ANSWERED"
