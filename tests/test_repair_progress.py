"""Repair feedback says why a submission was refused; a repeat with nothing new ends the turn."""

import pytest
from test_progressive_disclosure import (
    COMPAT,
    ScriptedModel,
    call,
    give_up,
    intents,
    run_partial,
)


def hints(model):
    return [
        hint
        for repair in model.repairs
        if repair and repair.code == "MISSING_EVIDENCE"
        for hint in repair.missing_fields
    ]


@pytest.mark.asyncio
async def test_a_refused_missing_data_claim_says_why_and_what_is_still_open():
    lookup = call("res", "research_compatibility", COMPAT)
    model = ScriptedModel(lookup, give_up("res"), give_up("res"), give_up("res"), give_up("res"))
    await run_partial(model, intents("COMPATIBILITY"))
    first = hints(model)[0]
    assert "missing-data claim" in first  # the validator's own reason
    assert "Gigabyte B650M Gaming X AX" in first  # what the cited lookup left uncovered
    assert "supporting_tool_call_ids" not in first
    assert "research_" not in first and "search_catalog" not in first
