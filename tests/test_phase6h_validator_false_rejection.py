"""Phase 6H group 3: validators must not reject a correctly bound answer.

Each positive case is a recorded Gemini CORE-60 rejection (S3-02, S3-05, S3-06); each
negative case keeps the guard that the repair would otherwise weaken (SKU, spec, price).
"""

from __future__ import annotations

import pytest
from phase6h_support import (
    catalog_record,
    make_context,
    snapshot_product,
)

from ai_service.capabilities.assistant.react.outcomes import (
    AnswerValidationError,
    validate_final_answer,
)
from ai_service.capabilities.assistant.react.submissions import (
    ResultSelection,
    SubmitResults,
    derive_final_action,
)
from ai_service.capabilities.assistant.react.tools import (
    _verify_catalog_explanation_grounding,
)
from ai_service.capabilities.pc_builder.application.service import (
    PCBuildApplicationService,
)

BOARDS = (
    "TUF GAMING B650M-E DDR5",
    "TUF GAMING B650M-E WIFI DDR5",
    "MSI B650M GAMING PLUS WIFI",
)
BOARD_MESSAGE = "So sánh 3 mẫu mainboard B650 tầm giá 3 đến 5 triệu xem con nào nhiều khe M.2 và khe RAM hơn."


def _validate(message: str, products: list, selection_text: str, specs: list[str]):
    ctx = make_context(message)
    record = catalog_record(ctx, products, compare=len(products) > 1)
    submission = SubmitResults(
        results=[
            ResultSelection(
                text=selection_text,
                explanation=selection_text,
                evidence_refs=[p.evidence_ref for p in products],
                supporting_tool_call_ids=[record.call.call_id],
                specs=specs,
            )
        ]
    )
    action = derive_final_action(submission, [record], context=ctx)
    assert record.result is not None
    return validate_final_answer(
        action,
        [record.result],
        ctx,
        ctx.completion_requirements,
        PCBuildApplicationService(),
        user_message=message,
        records=[record],
    )


def test_chipset_in_request_is_matched_by_the_typed_chipset_not_the_board_model() -> None:
    boards = [snapshot_product(name) for name in BOARDS]
    assert {b.specifications["chipset"] for b in boards} == {"B650"}
    specs = [f"{i}:{key}" for i in (1, 2, 3) for key in ("m2_slots", "ram_slots")]
    answer = _validate(BOARD_MESSAGE, boards, "Cả ba bo mạch đều có 2 khe M.2 và 4 khe RAM.", specs)
    assert answer.status == "COMPLETED"


def test_a_different_chipset_is_still_rejected() -> None:
    boards = [snapshot_product(name) for name in BOARDS]
    specs = [f"{i}:{key}" for i in (1, 2, 3) for key in ("m2_slots", "ram_slots")]
    with pytest.raises(AnswerValidationError):
        _validate(
            BOARD_MESSAGE.replace("B650", "B550"), boards, "Cả ba bo mạch đều có 2 khe M.2.", specs
        )


def test_a_cpu_sku_suffix_is_never_collapsed() -> None:
    cpu = snapshot_product("Ryzen 5 7600X (")
    with pytest.raises(AnswerValidationError):
        _validate(
            "Xem chi tiết thông số kỹ thuật của AMD Ryzen 5 7600 đang bán trong shop.",
            [cpu],
            "Ryzen 5 7600 dùng socket AM5.",
            ["1:socket"],
        )


def test_polling_rate_is_not_a_refresh_rate_claim() -> None:
    mice = [snapshot_product("Razer Basilisk V3 X"), snapshot_product("Logitech G703 HERO")]
    assert "gear_polling_rate" in mice[1].specifications
    text = (
        "- **Logitech G703 HERO Wireless** sử dụng cảm biến HERO, tần số phản hồi 1000Hz "
        "mang lại độ chính xác cao."
    )
    _verify_catalog_explanation_grounding(text, mice, catalog_only=True)


def test_an_invented_hz_figure_on_a_product_without_that_spec_is_still_rejected() -> None:
    mice = [snapshot_product("Razer Basilisk V3 X"), snapshot_product("Logitech G703 HERO")]
    text = "- **Logitech G703 HERO Wireless** có tần số 144Hz rất mượt."
    with pytest.raises(AnswerValidationError):
        _verify_catalog_explanation_grounding(text, mice, catalog_only=True)


def test_a_generic_remark_in_the_clause_is_not_assigned_to_the_product() -> None:
    monitors = [
        snapshot_product("ViewSonic VA2708-2K-MHD"),
        snapshot_product("SAMSUNG Odyssey G5 G50F"),
    ]
    refresh = monitors[0].specifications["refresh_hz"]
    text = (
        f"- **{monitors[0].name}**: tần số quét {refresh}Hz, cao hơn các dòng văn phòng "
        "thông thường (75Hz)."
    )
    _verify_catalog_explanation_grounding(text, monitors, catalog_only=True)


def test_a_clause_whose_only_figure_contradicts_the_product_is_still_rejected() -> None:
    monitors = [
        snapshot_product("ViewSonic VA2708-2K-MHD"),
        snapshot_product("SAMSUNG Odyssey G5 G50F"),
    ]
    text = f"- **{monitors[0].name}**: tần số quét 75Hz."
    with pytest.raises(AnswerValidationError):
        _verify_catalog_explanation_grounding(text, monitors, catalog_only=True)


def _mice():
    return [snapshot_product("Razer Basilisk V3 X"), snapshot_product("Logitech G703 HERO")]


def test_a_comparison_sentence_may_state_both_verified_prices() -> None:
    razer, logitech = _mice()
    text = (
        f"- **Về giá thành:** Razer Basilisk V3 X dễ tiếp cận hơn ({razer.price_vnd:,} VND so với "
        f"{logitech.price_vnd:,} VND của Logitech G703 HERO)."
    ).replace(",", ".")
    _verify_catalog_explanation_grounding(text, [razer, logitech], catalog_only=True)


def test_a_price_no_cited_product_has_is_still_rejected() -> None:
    razer, logitech = _mice()
    text = "- Razer Basilisk V3 X có giá 999.000 VND so với Logitech G703 HERO."
    with pytest.raises(AnswerValidationError, match="price"):
        _verify_catalog_explanation_grounding(text, [razer, logitech], catalog_only=True)


def test_a_swapped_price_under_the_full_product_name_is_still_rejected() -> None:
    razer, logitech = _mice()
    text = f"- **{razer.name}**: giá bán {logitech.price_vnd:,} VND.".replace(",", ".")
    with pytest.raises(AnswerValidationError, match="price"):
        _verify_catalog_explanation_grounding(text, [razer, logitech], catalog_only=True)


def test_a_figure_swapped_under_a_heading_is_still_rejected() -> None:
    """A bullet under a product heading belongs to that product (existing guard, kept)."""
    razer, logitech = _mice()
    text = f"1. {razer.name}\n- Giá: {logitech.price_vnd:,} VND".replace(",", ".")
    with pytest.raises(AnswerValidationError, match="price"):
        _verify_catalog_explanation_grounding(text, [razer, logitech], catalog_only=True)
