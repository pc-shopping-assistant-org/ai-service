"""Phase 6H: grounding is hard, attribute completeness is advice the router cannot verify.

Real production checkpoints of one sentence ("tai nghe dưới 2 triệu chơi game Valorant của
Logitech") are replayed through the real validator. Run A and its retry failed with
REACT_VALIDATION_EXHAUSTED only because the router labelled the budget (and the brand) an ATTRIBUTE,
which demanded a `specs` binding that proves acknowledgement, not correctness. B1 and B2 (the same
need in two turns) passed because the router used other slot kinds. The fixtures hold the decision
the model submitted, the catalog results it saw and the route the router returned.
"""

from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import pytest

from ai_service.capabilities.assistant.react.actions import FlexibleDecision
from ai_service.capabilities.assistant.react.contracts import (
    CatalogBinding,
    CompletionRequirement,
    ToolContext,
    ToolResult,
)
from ai_service.capabilities.assistant.react.outcomes import (
    AnswerValidationError,
    InvalidTaskAnswer,
    validate_final_answer,
)
from ai_service.capabilities.assistant.react.route_tasks import route_projection
from ai_service.capabilities.assistant.requirements.contracts import (
    CanonicalRequirementState,
)
from ai_service.capabilities.pc_builder.application.service import (
    PCBuildApplicationService,
)

FIXTURES = Path(__file__).parent / "fixtures" / "phase6h_headset"
RUNS = ("A", "A_retry", "B1", "B2")
BUDGET = {"kind": "QUANTITY", "quote": "dưới 2 triệu"}
TOLD = {"kind": "ATTRIBUTE", "quote": "dưới 2 triệu"}


def load(name: str) -> dict:
    return json.loads((FIXTURES / f"{name}.json").read_text())


def validate(captured: dict, *, slots=None, route="captured", mutate=None):
    ledger = [ToolResult.model_validate(item) for item in captured["ledger"]]
    action = FlexibleDecision.model_validate(captured["decision"]).action
    if mutate is not None:
        mutate(action, ledger)
    raw = captured["route"] if slots is None else {**captured["route"], "slots": slots}
    projection = (
        None if route is None
        else route_projection(raw, captured["message"], captured.get("task_resolution"))
    )
    context = ToolContext(
        account_id=uuid4(), conversation_id=uuid4(), run_id=uuid4(),
        requirements=CanonicalRequirementState(), read_catalog_allowed=True,
        execution_allowed=True, task_message=captured["message"], route=projection,
        completion_requirements=[CompletionRequirement(kind="ANSWER")],
    )
    return validate_final_answer(
        action, ledger, context, context.completion_requirements,
        PCBuildApplicationService(), user_message=captured["message"],
    )


def ref_of(captured: dict, name_part: str) -> str:
    for item in captured["ledger"]:
        for product in (item.get("result") or {}).get("products") or []:
            if name_part in product["name"]:
                return product["evidence_ref"]
    raise AssertionError(name_part)


def rewrite(old: str, new: str):
    def apply(action, _ledger):
        answer = action.answer
        assert old in answer.text, old
        answer.text = answer.text.replace(old, new)
        if answer.explanation is not None:
            answer.explanation.text = answer.explanation.text.replace(old, new)
    return apply


@pytest.mark.parametrize("name", RUNS)
def test_every_captured_production_decision_now_publishes(name):
    answer = validate(load(name))
    assert (answer.status, answer.outcome) == ("COMPLETED", "ANSWERED")


def test_the_captured_failure_was_only_an_attribute_slot():
    for name in ("A", "A_retry"):
        slots = load(name)["route"]["slots"]
        assert TOLD in slots  # the budget was labelled an attribute: the single difference from B
    assert BUDGET in load("B1")["route"]["slots"]
    assert not any(s["kind"] == "ATTRIBUTE" for s in load("B1")["route"]["slots"])


@pytest.mark.parametrize(
    "slots",
    [
        None,  # as the router returned it
        [],  # a route that missed every slot
        [BUDGET],  # the labelling run B got
        [TOLD],  # only the budget mislabelled
        [TOLD, {"kind": "ATTRIBUTE", "quote": "logitech"}],  # budget and brand mislabelled
        [TOLD, {"kind": "ATTRIBUTE", "quote": "chơi game valorant"}],
    ],
)
def test_the_routers_slot_labels_never_decide_whether_a_grounded_answer_publishes(slots):
    answer = validate(load("A"), slots=slots)
    assert answer.status == "COMPLETED"


def test_a_router_fallback_without_any_route_publishes_the_same_grounded_answer():
    assert validate(load("A"), route=None).status == "COMPLETED"


# --- grounding stays hard: the same decision with one unsupported fact is still refused -------


def test_a_wrong_price_is_still_refused_whatever_the_route():
    # Prose spec claims on a line that does not name its product are a pre-existing limit of
    # the grounding check (they pass at 88a321b too); prices are hard-checked.
    captured = load("A")
    assert ref_of(captured, "G435")
    for slots in (None, []):
        with pytest.raises((AnswerValidationError, InvalidTaskAnswer)):
            validate(captured, slots=slots, mutate=rewrite("(1.390.000 VND)", "(1.090.000 VND)"))


def test_an_answer_that_cites_no_product_is_still_refused():
    def drop_refs(action, _ledger):
        action.answer.evidence_refs = []
        if action.answer.explanation is not None:
            action.answer.explanation.evidence_refs = []

    with pytest.raises((AnswerValidationError, InvalidTaskAnswer, ValueError)):
        validate(load("A"), mutate=drop_refs)


def test_an_unbound_ref_from_another_task_or_run_is_not_evidence():
    def foreign(action, _ledger):
        action.answer.evidence_refs = [*action.answer.evidence_refs, "catalog:product:not-in-ledger:ab"]

    with pytest.raises((AnswerValidationError, InvalidTaskAnswer, ValueError)):
        validate(load("A"), mutate=foreign)


# --- completeness: an explicit report of missing data is still never completion ---------------


def test_an_explicit_gap_report_stays_unresolved_and_a_real_binding_completes():
    captured = load("A")
    g435 = ref_of(captured, "G435 LightSpeed Wireless Black")
    g431 = ref_of(captured, "G431")

    def bind(*bindings):
        def apply(action, _ledger):
            action.answer.catalog_bindings = list(bindings)
        return apply

    bound = validate(captured, mutate=bind(CatalogBinding(ref=g435, key="gear_weight")))
    assert bound.status == "COMPLETED"
    # G431 has no specifications at all: the model reports the gap, which is never completion.
    gap = validate(captured, mutate=bind(CatalogBinding(ref=g431, key=None)))
    assert gap.status == "UNRESOLVED"
    assert gap.reason == "PRODUCT_FOUND_BUT_SPEC_MISSING"
