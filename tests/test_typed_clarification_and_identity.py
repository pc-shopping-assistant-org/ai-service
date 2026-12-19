"""Typed replacements for wording heuristics: clarification contract and product identity."""

import pytest
from test_react_tools import Catalog, context
from test_turn_evidence import catalog_record

from ai_service.capabilities.assistant.react.action_policy import (
    RequestIntent,
    RouteClause,
    RouteSlot,
    TurnRoute,
)
from ai_service.capabilities.assistant.react.actions import LookupField, RespondAction
from ai_service.capabilities.assistant.react.contracts import (
    AnswerCandidate,
    CompletionRequirement,
    ToolName,
)
from ai_service.capabilities.assistant.react.control_actions import (
    ControlName,
    allowed_controls,
)
from ai_service.capabilities.assistant.react.dialogue import (
    lookup_clarification,
    validate_response,
)
from ai_service.capabilities.assistant.react.evidence_requirements import (
    require_evidence,
)
from ai_service.capabilities.assistant.react.outcomes import AnswerValidationError
from ai_service.capabilities.assistant.react.route_tasks import route_projection


def test_greeting_and_concept_answers_stay_plain_conversation():
    ctx = context()
    for text in ("Xin chào!", "TDP là lượng nhiệt tối đa mà tản nhiệt cần xử lý."):
        assert validate_response(RespondAction(text=text), ctx, [], []).text == text


def test_only_the_server_rendering_of_a_typed_field_is_published():
    ctx = context()
    typed = lookup_clarification(LookupField.OPERATING_SYSTEM)
    assert validate_response(typed, ctx, [], []).text == typed.text
    # One answer task may be waiting for the field; a model-authored question never publishes.
    one = [CompletionRequirement(kind="ANSWER")]
    assert validate_response(typed, ctx, one, []).text == typed.text
    forged = typed.model_copy(update={"text": "Driver 999 đã phát hành. Bạn dùng OS nào?"})
    with pytest.raises(ValueError):
        validate_response(forged, ctx, one, [])
    unknown = typed.model_copy(update={"clarification_fields": ["gpu_vendor"]})
    with pytest.raises(ValueError):
        validate_response(unknown, ctx, [], [])


def test_clarification_control_never_depends_on_wording_and_never_spans_tasks():
    ctx = context()
    ctx.task_message = "Bất kỳ câu nào"
    assert ControlName.ASK_CLARIFICATION in allowed_controls([], ctx, None)
    ctx.completion_requirements = [CompletionRequirement(kind="ANSWER")]
    assert ControlName.ASK_CLARIFICATION in allowed_controls([], ctx, None)
    ctx.completion_requirements = [CompletionRequirement(kind="ANSWER")] * 2
    assert ControlName.ASK_CLARIFICATION not in allowed_controls([], ctx, None)
    ctx.completion_requirements = [CompletionRequirement(kind="BUILD", constraints_revision=0)]
    assert ControlName.ASK_CLARIFICATION not in allowed_controls([], ctx, None)


def _answer_for(product):
    row = catalog_record([product])
    return row, AnswerCandidate(text="Kết quả", evidence_refs=row.evidence_refs)


def test_resolved_product_id_is_the_identity_and_wording_only_decides_when_unresolved():
    product = Catalog().product
    product.name, product.price_vnd = "RTX 4070 Super", 15_000_000
    row, answer = _answer_for(product)
    message = "Shop có RTX 4070 giá bao nhiêu?"
    ctx = context()
    # Nothing resolved: a different variant is not evidence for the requested model.
    with pytest.raises(AnswerValidationError):
        require_evidence(message, ctx, [row], [answer])
    # The resolver bound the mention to this product, so its id is the request's identity.
    ctx.completion_requirements = [
        CompletionRequirement(kind="ANSWER", product_ids=[product.product_id])
    ]
    require_evidence(message, ctx, [row], [answer])
    # A different product is still not covered by the resolved identity.
    other = Catalog().product
    other.product_id, other.name, other.price_vnd = type(product.product_id)(int=7), "RTX 4070", 1
    other.evidence_ref = "other-ref"
    other_row, other_answer = _answer_for(other)
    with pytest.raises(AnswerValidationError):
        require_evidence(message, ctx, [other_row], [other_answer])


@pytest.mark.parametrize(
    ("route_products", "name", "supported"),
    [(["RX 6600"], "RX 6600", True), (["RX 6600"], "RX 6700", False)],
)
def test_a_history_reference_resolves_through_validated_route_slots(
    route_products, name, supported
):
    product = Catalog().product
    product.name, product.price_vnd = name, 5_000_000
    row, answer = _answer_for(product)
    message = "Mẫu đó giá bao nhiêu?"
    ctx = routed_context(message, "SEARCH", sources=["STORE"], products=route_products)
    if supported:
        require_evidence(message, ctx, [row], [answer])
    else:
        with pytest.raises(AnswerValidationError):
            require_evidence(message, ctx, [row], [answer])
    assert ToolName.SEARCH_CATALOG  # the need is a catalog lookup of the resolved product


def routed_context(message, kind, *, sources=(), products=()):
    """Context carrying the projection the production resolution derives from a stored route."""
    ctx = context()
    ctx.route = route_projection(
        TurnRoute(
            clauses=[RouteClause(kind=RequestIntent(kind), quote=message)],
            slots=[RouteSlot(kind="PRODUCT", quote=p) for p in products],
            sources=list(sources),
            mutation_intent=kind == "BUILD",
            requires_clarification=False,
        ).model_dump(mode="json"),
        message,
    )
    return ctx


def test_a_routed_lookup_is_an_obligation_even_when_the_wording_names_none():
    from test_turn_evidence import source

    message = "Con này bao nhiêu luồng?"  # no shop, brand or official wording at all
    ctx = routed_context(message, "HARDWARE", sources=["MANUFACTURER"], products=["i5-12400"])
    page, excerpt = source(ctx, "i5-12400: 12 threads", "www.intel.com")
    answer = AnswerCandidate(
        text="Kết quả", evidence_refs=["page"], web_excerpts=[excerpt]
    )
    with pytest.raises(AnswerValidationError):
        require_evidence(message, ctx, [], [answer])
    require_evidence(message, ctx, [page.result], [answer])
    # The route asked for the manufacturer: a page outside its domains cannot satisfy it.
    other, other_excerpt = source(ctx, "i5-12400: 12 threads", "example.org")
    answer = AnswerCandidate(
        text="Kết quả", evidence_refs=["page"], web_excerpts=[other_excerpt]
    )
    with pytest.raises(AnswerValidationError):
        require_evidence(message, ctx, [other.result], [answer])


def test_store_facts_do_not_satisfy_a_routed_official_request():
    message = "Con này bao nhiêu luồng?"
    ctx = routed_context(message, "HARDWARE", sources=["MANUFACTURER"], products=["Ryzen 5 7600"])
    product = Catalog().product
    product.name, product.specifications = "Ryzen 5 7600", {"threads": 12}
    row, answer = _answer_for(product)
    with pytest.raises(AnswerValidationError):
        require_evidence(message, ctx, [row], [answer])


def test_general_or_unrouted_turns_keep_the_wording_floor():
    from test_turn_evidence import CLAIM, INTEL

    ctx = routed_context(INTEL, "GENERAL")  # wrong GENERAL route
    with pytest.raises(AnswerValidationError, match="No current evidence"):
        validate_response(RespondAction(text=CLAIM), ctx, [], [], user_message=INTEL)
    with pytest.raises(AnswerValidationError, match="No current evidence"):
        validate_response(
            RespondAction(text=CLAIM), context(), [], [], user_message=INTEL
        )
