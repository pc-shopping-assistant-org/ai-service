"""Typed replacements for wording heuristics: clarification contract and product identity."""

import pytest
from test_react_tools import Catalog, context
from test_turn_evidence import catalog_record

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
from ai_service.capabilities.assistant.react.evidence_requirements import require_evidence
from ai_service.capabilities.assistant.react.outcomes import AnswerValidationError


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
    ctx = context()
    ctx.route_products = route_products
    message = "Mẫu đó giá bao nhiêu ở shop?"
    if supported:
        require_evidence(message, ctx, [row], [answer])
    else:
        with pytest.raises(AnswerValidationError):
            require_evidence(message, ctx, [row], [answer])
    assert ToolName.SEARCH_CATALOG  # the need is a catalog lookup of the resolved product
