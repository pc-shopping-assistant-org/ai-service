"""ATTRIBUTE slots are the requirement on routed turns; the floor only reads unrouted ones."""

from datetime import UTC, datetime
from uuid import uuid4

import pytest
from test_react_tools import context
from test_route_coverage import with_route

from ai_service.capabilities.assistant.react.action_policy import (
    RequestIntent,
    RouteClause,
    RouteSlot,
    TurnRoute,
)
from ai_service.capabilities.assistant.react.contracts import (
    AnswerCandidate,
    CatalogBinding,
    ProductEvidence,
    ToolName,
)
from ai_service.capabilities.assistant.react.evidence_requirements import (
    catalog_fields,
    evidence_needs,
    requests_catalog_specs,
)
from ai_service.capabilities.assistant.react.route_tasks import route_projection

MESSAGE = "CPU này có bao nhiêu luồng?"


def cpu() -> ProductEvidence:
    identifier = uuid4()
    return ProductEvidence(
        product_id=identifier,
        name="Ryzen 5 7600",
        specifications={"threads": 12, "cores": 6},
        evidence_ref=f"catalog:product:{identifier}:x",
        retrieved_at=datetime(2026, 12, 18, tzinfo=UTC),
    )


def projection(*, attributes=()):
    return route_projection(
        TurnRoute(
            clauses=[RouteClause(kind=RequestIntent.SEARCH, quote=MESSAGE)],
            slots=[RouteSlot(kind="ATTRIBUTE", quote=a) for a in attributes],
            sources=["STORE"],
            mutation_intent=False,
            requires_clarification=False,
        ).model_dump(mode="json"),
        MESSAGE,
    )


def answer(product, *keys):
    return AnswerCandidate(
        text="Kết quả",
        evidence_refs=[product.evidence_ref],
        catalog_bindings=[CatalogBinding(ref=product.evidence_ref, key=k) for k in keys],
    )


def fields(product, candidate, route):
    return catalog_fields(MESSAGE, candidate, product, catalog_only=True, route=route)


def test_a_bound_key_satisfies_the_attribute_slot_with_the_snapshot_value():
    product = cpu()
    present, missing = fields(product, answer(product, "threads"), projection(attributes=["luồng"]))
    assert present == {"threads": "12"} and missing is False


def test_an_attribute_the_floor_does_not_know_cannot_vanish_because_nothing_was_bound():
    product = cpu()
    _, missing = fields(product, answer(product), projection(attributes=["xung nhịp"]))
    assert missing is True


def test_an_explicit_missing_report_is_kept_honest_not_treated_as_complete():
    product = cpu()
    _, missing = fields(product, answer(product, None), projection(attributes=["luồng"]))
    assert missing is True


def test_a_routed_turn_without_attribute_slots_adds_no_requirement():
    product = cpu()
    _, missing = fields(product, answer(product), projection())
    assert missing is False
    assert requests_catalog_specs(MESSAGE, _ctx(projection())) is False
    assert requests_catalog_specs(MESSAGE, _ctx(projection(attributes=["luồng"]))) is True


def test_an_unrouted_turn_keeps_the_wording_floor():
    product = cpu()
    message = "How many threads does it have?"
    present, missing = catalog_fields(message, answer(product), product, catalog_only=True)
    # The floor knows the key, so it renders the snapshot value even with no binding.
    assert present == {"threads": "12"} and missing is False
    assert requests_catalog_specs(message, None) is True


def _ctx(route):
    ctx = context()
    ctx.route = route
    return ctx


@pytest.mark.parametrize(
    ("message", "extra"),
    [
        ("Shop có card tương thích với B650 không?", []),  # one sentence: the route's label stands
        (
            "Shop có card đồ họa nào không? Card đó tương thích với B650 không?",
            [ToolName.RESEARCH_COMPATIBILITY],  # one clause spanning two requests
        ),
    ],
)
def test_the_floor_only_searches_inside_a_clause_that_spans_several_sentences(message, extra):
    ctx = with_route(message, ("SEARCH", message, []))
    tools = [need.tool for need in evidence_needs(message, ctx)]
    assert tools.count(ToolName.SEARCH_CATALOG) == 1
    assert [t for t in tools if t != ToolName.SEARCH_CATALOG] == extra


def test_the_attribute_slot_reaches_every_submission_mode_the_same_way():
    """A requested attribute makes specs/missing_specs_for part of the submission in each mode."""
    from test_catalog_recommendation_rendering import HEADSET_MSG, _five_headsets, _make_turn

    from ai_service.capabilities.assistant.react.contracts import ControlName
    from ai_service.config.qwen import SubmissionMode
    from ai_service.infrastructure.providers.react_model import _build_react_request_internal

    ctx, records = _make_turn(HEADSET_MSG, _five_headsets())

    def item(mode):
        _, schemas, _ = _build_react_request_internal(
            HEADSET_MSG, records, (ToolName.SEARCH_CATALOG,), None, ctx, submission_mode=mode
        )
        submit = next(s for s in schemas if s["name"] == ControlName.SUBMIT_RESULT.value)
        return submit["parameters"]["properties"]["results"]["items"]

    for mode in (SubmissionMode.NATIVE, SubmissionMode.COMPACT, SubmissionMode.CONSTRAINED):
        assert "specs" not in item(mode).get("required", [])  # no attribute asked
    ctx.route = projection(attributes=["thời lượng pin"])
    for mode in (SubmissionMode.NATIVE, SubmissionMode.COMPACT, SubmissionMode.CONSTRAINED):
        assert "specs" in item(mode).get("required", []), mode  # the slot makes it required
