"""The answer is split by owner without touching its text: ``presentation.narrative`` is the
validated explanation, ``details`` are the canonical blocks the published cards do not carry."""

import pytest
from test_phase1_catalog_comparison import (
    _comparison_record,
    _ctx,
    _g435_g733_hs55,
    _rkx_and_g331,
)

from ai_service.capabilities.assistant.react.contracts import (
    AnswerCandidate,
    CompletionRequirement,
    ConsultationExplanation,
    ProductEvidence,
)
from ai_service.capabilities.assistant.react.model_contracts import EvidenceResultInput
from ai_service.capabilities.assistant.react.outcomes import completed_answer
from ai_service.capabilities.assistant.react.tools import (
    _format_product_fallback_lines,
    validate_answer,
)
from ai_service.capabilities.assistant.stateful_contracts import AnswerPresentationV1


def _compare(products: list[ProductEvidence], text: str):
    ctx = _ctx("So sánh hai sản phẩm", attached_products=products)
    record = _comparison_record(ctx, products)
    refs = [p.evidence_ref for p in products]
    candidate = AnswerCandidate(
        text="Submitted",
        evidence_refs=refs,
        explanation=ConsultationExplanation(text=text, evidence_refs=refs),
    )
    return products, validate_answer(candidate, [record.result], ctx, ctx.completion_requirements)


def test_the_listing_the_cards_already_carry_is_not_part_of_the_details() -> None:
    products, answer = _compare(
        _g435_g733_hs55()[:2], "Logitech G435 nhẹ hơn, G733 có RGB Lightsync."
    )
    listing = _format_product_fallback_lines(products)
    assert answer.presentation == AnswerPresentationV1(
        narrative="Logitech G435 nhẹ hơn, G733 có RGB Lightsync.", details=[]
    )
    # The canonical text keeps the block: evaluator, API consumers and history read it.
    assert answer.text == f"{answer.presentation.narrative}\n\n{listing}"


def test_blocks_no_card_carries_stay_in_the_details() -> None:
    products, answer = _compare(_rkx_and_g331(), "RKX rẻ hơn nhiều, G331 là mẫu cao hơn.")
    assert answer.presentation is not None
    assert answer.presentation.narrative == "RKX rẻ hơn nhiều, G331 là mẫu cao hơn."
    # No spec data for either product: that note is a canonical fact no card shows.
    assert len(answer.presentation.details) == 1
    assert "thông số kỹ thuật" in answer.presentation.details[0]
    assert _format_product_fallback_lines(products) not in answer.presentation.details


def test_without_an_explanation_there_is_nothing_to_separate() -> None:
    products = _g435_g733_hs55()[:2]
    ctx = _ctx("Cho mình xem tai nghe", attached_products=None)
    record = _comparison_record(ctx, products)
    candidate = AnswerCandidate(
        text="Submitted", evidence_refs=[p.evidence_ref for p in products], explanation=None
    )
    answer = validate_answer(
        candidate, [record.result], ctx, [CompletionRequirement(kind="ANSWER")]
    )
    assert answer.presentation is None


def test_the_presentation_survives_publication_as_part_of_the_flexible_answer() -> None:
    products, answer = _compare(_g435_g733_hs55()[:2], "G435 nhẹ hơn, G733 có RGB.")
    ctx = _ctx("So sánh", attached_products=products)
    flexible = completed_answer(answer, ctx.completion_requirements)
    assert flexible.presentation == answer.presentation
    assert flexible.text == answer.text


@pytest.mark.parametrize(
    ("sent", "expected"),
    [
        ("Dòng 1:\\n\\n- Mục A\\n- Mục B", "Dòng 1:\n\n- Mục A\n- Mục B"),
        ("A\\r\\nB", "A\nB"),
        # A real line break means the model wrote the Markdown as intended: untouched.
        ("Dòng 1\nghi chú \\n literal", "Dòng 1\nghi chú \\n literal"),
        ("Không có xuống dòng", "Không có xuống dòng"),
    ],
)
def test_a_double_escaped_explanation_is_decoded_at_the_tool_contract(sent: str, expected: str) -> None:
    assert EvidenceResultInput(explanation=sent).explanation == expected


def test_an_empty_explanation_is_still_absent() -> None:
    assert EvidenceResultInput(explanation="   ").explanation is None



def test_a_spec_block_keeps_the_asked_fields_but_not_what_the_card_shows() -> None:
    from test_catalog_recommendation_rendering import (
        _five_headsets,
        _make_turn,
        _submit_native,
    )

    subset = _five_headsets()[:3]
    msg = "Shop đang bán mẫu tai nghe nào chơi game ổn nhất?"
    ctx, records = _make_turn(msg, subset)
    answer = _submit_native(
        msg,
        ctx,
        records,
        explanation="HyperX Cloud III Wireless nổi bật nhờ pin lâu; RKX là lựa chọn rẻ.",
        refs=[p.evidence_ref for p in subset],
        specs=["gear_connection", "gear_battery_life"],
    )
    presentation = answer.presentation
    assert presentation is not None and presentation.details
    for block in presentation.details:
        # The card shows price and stock; the detail keeps the name and the asked fields.
        assert "VND" not in block and "Còn hàng" not in block
        assert block.startswith("- **")
    # The canonical text is untouched and still carries them (evaluator reads these lines).
    assert "VND" in answer.text and "Còn hàng" in answer.text
