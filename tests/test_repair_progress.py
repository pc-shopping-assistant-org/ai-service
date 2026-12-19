"""Repair feedback says why a submission was refused; a repeat with nothing new ends the turn."""

import pytest
from test_progressive_disclosure import (
    COMPAT,
    MESSAGE,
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
)

from ai_service.capabilities.assistant.react.actions import FlexibleDecision
from ai_service.capabilities.assistant.react.submissions import (
    ResultSelection,
    SubmitResults,
    derive_final_action,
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


# --- no-progress detection: the same refusal with nothing new is not a retry that can succeed ---


def calls_seen(model):
    return len(model.allowed)


@pytest.mark.asyncio
async def test_the_same_refused_submission_with_nothing_new_ends_the_turn_early():
    lookup = call("res", "research_compatibility", COMPAT)
    same = give_up("res")
    model = ScriptedModel(lookup, same, same, same, same, same)
    result, events = await run_partial(model, intents("COMPATIBILITY"))
    # lookup, first submission, then one identical resubmission that still sees something new
    # (the refusal widens the selective offer to every read, which is new information), and a
    # second identical resubmission that does not: that refusal never happens.
    assert result is None
    assert calls_seen(model) == 4
    assert len(repairs(events)) == 3


def i5_12400f():
    return "Intel Core i5-12400F có mấy nhân mấy luồng?", product(
        "CPU Intel Core i5-13400", "catalog:cpu:13400", cores=10
    )


@pytest.mark.asyncio
async def test_a_stalled_turn_publishes_the_honest_outcome_its_lookups_prove():
    # The lane found nothing; the store only has another model, which the model keeps citing.
    message, other = i5_12400f()
    model = ScriptedModel(
        call("res", "research_hardware", {"model": "Intel Core i5-12400F"}),
        call("shop", "search_catalog", {"query": "i5-12400F"}),
        answer_from("catalog:cpu:13400"),
    )
    result, _events, _ = await run(
        model, intents("HARDWARE"), message=message, products=Shop(other)
    )
    assert result is not None
    assert result["answer"]["outcome"] == "INSUFFICIENT_EVIDENCE"
    assert result["answer"]["evidence_refs"] == []
    # two lookups, the refused answer, its repeat once the offer widened, the repeat with nothing new
    assert calls_seen(model) == 5


@pytest.mark.asyncio
async def test_a_corrected_submission_keeps_going():
    cpu = product("CPU Intel Core i5-13400", "catalog:cpu:1", socket="LGA1700")
    board = product("Mainboard Gigabyte B650M Gaming X AX", "catalog:board:1", socket="AM5")
    model = ScriptedModel(
        call("res", "research_compatibility", COMPAT),
        call("shop", "search_catalog", {"query": "i5-13400"}),
        answer_from("catalog:cpu:1"),  # refused: one part of two
        answer_from("catalog:cpu:1", "catalog:board:1"),  # corrected
    )
    result, events = await run_partial(
        model, intents("COMPATIBILITY"), products=Shop(cpu, board)
    )
    assert result["answer"]["outcome"] == "ANSWERED"
    assert len(repairs(events)) == 1


@pytest.mark.asyncio
async def test_new_evidence_between_identical_submissions_is_progress():
    cpu = product("CPU Intel Core i5-13400", "catalog:cpu:1", socket="LGA1700")
    board = product("Mainboard Gigabyte B650M Gaming X AX", "catalog:board:1", socket="AM5")
    one_part = answer_from("catalog:cpu:1")
    model = ScriptedModel(
        call("res", "research_compatibility", COMPAT),
        call("shop", "search_catalog", {"query": "i5-13400"}),
        one_part,  # refused
        call("more", "search_catalog", {"query": "B650M"}),  # new tool result
        one_part,  # the same submission, but the evidence changed since
        answer_from("catalog:cpu:1", "catalog:board:1", calls=("shop", "more")),
    )
    result, events = await run_partial(
        model, intents("COMPATIBILITY"), products=Shop(cpu, board)
    )
    assert result["answer"]["outcome"] == "ANSWERED"
    assert len(repairs(events)) == 2


@pytest.mark.asyncio
async def test_a_widened_offer_is_new_information():
    # Refused on the narrow offer, resubmitted unchanged on the widened one: the offer changed,
    # so the second refusal is not a repeat; only a third identical one would be.
    def bare(transcript):
        selection = ResultSelection(text="Chắc là 6 nhân.")
        return FlexibleDecision(
            action=derive_final_action(SubmitResults(results=[selection]), transcript)
        )

    model = ScriptedModel(bare, bare, bare, bare, bare)
    await run(model, intents("HARDWARE"), message=MESSAGE)
    assert calls_seen(model) == 3
    assert model.allowed[0] != model.allowed[1] == model.allowed[2]


@pytest.mark.asyncio
async def test_the_hint_names_uncovered_subjects_even_without_a_route():
    lookup = call("res", "research_compatibility", COMPAT)
    model = ScriptedModel(lookup, give_up("res"), give_up("res"), give_up("res"))
    await run_partial(model, None)
    assert "Gigabyte B650M Gaming X AX" in hints(model)[0]


@pytest.mark.asyncio
async def test_an_exhausted_turn_with_a_typed_empty_lookup_publishes_it_honestly():
    # Every refusal differs (no stall), the budget runs out, and the lane's own empty result
    # is still a lookup the validator accepts as the honest outcome.
    message, other = i5_12400f()

    def vary(n):
        def decide(transcript):
            selection = ResultSelection(
                text=f"Theo catalog của shop, lần {n}.",
                evidence_refs=["catalog:cpu:13400"],
                supporting_tool_call_ids=["shop"],
            )
            return FlexibleDecision(
                action=derive_final_action(SubmitResults(results=[selection]), transcript)
            )

        return decide

    model = ScriptedModel(
        call("res", "research_hardware", {"model": "Intel Core i5-12400F"}),
        call("shop", "search_catalog", {"query": "i5-12400F"}),
        vary(1), vary(2), vary(3), vary(4),
    )
    result, _events, _ = await run(
        model, intents("HARDWARE"), message=message, products=Shop(other)
    )
    assert result["answer"]["outcome"] == "INSUFFICIENT_EVIDENCE"


# --- wording alone is not progress, unless the refusal is about the wording -------------------


def worded(text, *call_ids):
    def decide(transcript):
        selection = ResultSelection(text=text, supporting_tool_call_ids=list(call_ids))
        return FlexibleDecision(
            action=derive_final_action(SubmitResults(results=[selection]), transcript)
        )

    return decide


@pytest.mark.asyncio
async def test_rewording_the_same_refused_submission_is_not_progress():
    lookup = call("res", "research_compatibility", COMPAT)
    model = ScriptedModel(
        lookup,
        worded("Chưa tìm thấy nguồn xác nhận.", "res"),
        worded("Hiện chưa có nguồn nào xác nhận điều này.", "res"),
        worded("Tôi chưa xác nhận được từ nguồn.", "res"),
        worded("Không có nguồn xác nhận.", "res"),
    )
    result, events = await run_partial(model, intents("COMPATIBILITY"))
    # Same as an identical resubmission: the refusal is about missing evidence, not wording.
    assert result is None
    assert calls_seen(model) == 4
    assert len(repairs(events)) == 3


@pytest.mark.asyncio
async def test_the_repair_event_traces_the_cause_and_both_fingerprints():
    lookup = call("res", "research_compatibility", COMPAT)
    model = ScriptedModel(
        lookup,
        worded("Chưa tìm thấy nguồn xác nhận.", "res"),
        worded("Hiện chưa có nguồn nào xác nhận điều này.", "res"),
        worded("Tôi chưa xác nhận được từ nguồn.", "res"),
    )
    _, events = await run_partial(model, intents("COMPATIBILITY"))
    traced = [e for e in events if e["event"] == "react_repair"]
    assert traced and all(e.get("cause") for e in traced)
    first, second = traced[1], traced[2]  # the first refusal widens the offer: not a repeat
    assert first["fingerprint"] != second["fingerprint"]  # the words differ
    assert first["structural_fingerprint"] == second["structural_fingerprint"]  # nothing else does


def _fingerprints(text, *, reason=None, missing=None):
    from types import SimpleNamespace

    from ai_service.infrastructure.graph.flexible_state import FlexibleRuntime

    stub = SimpleNamespace(
        current=lambda _state: SimpleNamespace(requirements=SimpleNamespace(revision=1)),
        projection=lambda _state: [],
    )
    state = {"decision": {"action": {"answer": {"text": text, "evidence_refs": ["r"]}}}}
    return FlexibleRuntime.repair_fingerprints(stub, state, "MISSING_EVIDENCE", missing, None, reason, None)


def test_a_refusal_about_the_wording_still_sees_a_rewrite_as_progress():
    from ai_service.capabilities.assistant.react.actions import SubmissionReason

    for reason, missing in (
        (SubmissionReason.PRICE, None),
        (SubmissionReason.SPEC, None),
        (None, ["submit_result.explanation"]),
        (None, ["remove_urls"]),
    ):
        old = _fingerprints("Giá 1.000.000 VND", reason=reason, missing=missing)
        new = _fingerprints("Giá 2.000.000 VND", reason=reason, missing=missing)
        assert old[1] != new[1], (reason, missing)


def test_a_refusal_about_evidence_ignores_the_wording():
    old = _fingerprints("Chưa có nguồn.", missing=["submit_result.specs"])
    new = _fingerprints("Không tìm thấy nguồn.", missing=["submit_result.specs"])
    assert old[0] != new[0] and old[1] == new[1]
