"""Phase 6H group 2: the specs contract is consistent and its feedback names the constraint."""

from __future__ import annotations

import pytest
from phase6h_support import catalog_record, make_context, snapshot_product
from pydantic import ValidationError

from ai_service.capabilities.assistant.react.contracts import (
    MAX_CATALOG_BINDINGS,
    MAX_CATALOG_FIELDS_PER_PRODUCT,
    AnswerCandidate,
    CatalogBinding,
    RouteProjection,
)
from ai_service.capabilities.assistant.react.model_contracts import (
    ResultInput,
    ResultSubmissionInput,
)
from ai_service.capabilities.assistant.react.submissions import (
    ResultSelection,
    SubmissionContractError,
    SubmitResults,
    derive_final_action,
)
from ai_service.infrastructure.providers.react_model import (
    _compact_submission,
    _submission_error_hint,
)


def _monitors(count: int):
    rows = [snapshot_product(name) for name in ("ViewSonic VA2708-2K-MHD", "SAMSUNG Odyssey G5 G50F")]
    return rows[:count]


def test_a_listing_with_one_key_per_cited_product_exceeds_no_contract_limit() -> None:
    """S8-11: 9 products x 3 keys = 27 pairs was rejected by a flat 16-entry cap."""
    specs = [f"{n}:refresh_hz" for n in range(1, 10)] * 3  # duplicates are not the point here
    specs = [f"{n}:{key}" for n in range(1, 10) for key in ("refresh_hz", "panel", "size")]
    ResultSubmissionInput.model_validate(
        {"results": [{"explanation": "Danh sách màn hình.", "refs": ["r"] * 9, "specs": specs}]}
    )
    assert len(specs) > MAX_CATALOG_FIELDS_PER_PRODUCT


def test_the_binding_cap_is_derived_from_products_and_keys_per_product() -> None:
    assert MAX_CATALOG_BINDINGS == 20 * MAX_CATALOG_FIELDS_PER_PRODUCT
    too_many = [f"1:k{n}" for n in range(MAX_CATALOG_BINDINGS + 1)]
    with pytest.raises(ValidationError) as caught:
        ResultSubmissionInput.model_validate(
            {"results": [{"explanation": "x", "refs": ["r"], "specs": too_many}]}
        )
    hint = _submission_error_hint(caught.value)
    assert str(MAX_CATALOG_BINDINGS) in hint and str(len(too_many)) in hint


def test_more_keys_than_a_product_card_shows_is_refused_with_the_limit() -> None:
    monitor = _monitors(1)[0]
    ctx = make_context("Cho xem thông số màn hình.")
    record = catalog_record(ctx, [monitor])
    specs = [f"1:key{n}" for n in range(MAX_CATALOG_FIELDS_PER_PRODUCT + 1)]
    submission = SubmitResults(
        results=[
            ResultSelection(
                text="x", evidence_refs=[monitor.evidence_ref],
                supporting_tool_call_ids=[record.call.call_id], specs=specs,
            )
        ]
    )
    with pytest.raises(SubmissionContractError, match=str(MAX_CATALOG_FIELDS_PER_PRODUCT)):
        derive_final_action(submission, [record], context=ctx)


def test_an_unknown_key_feedback_lists_the_keys_the_product_really_has() -> None:
    """S3-06: `2:gear_connection` is not on product 2; the model saw only a generic message."""
    products = _monitors(2)
    ctx = make_context("So sánh hai màn hình.")
    record = catalog_record(ctx, products, compare=True)
    submission = SubmitResults(
        results=[
            ResultSelection(
                text="x", evidence_refs=[p.evidence_ref for p in products],
                supporting_tool_call_ids=[record.call.call_id],
                specs=["2:not_a_real_key"],
            )
        ]
    )
    with pytest.raises(SubmissionContractError) as caught:
        derive_final_action(submission, [record], context=ctx)
    hint = _submission_error_hint(caught.value)
    assert "not_a_real_key" in hint and "refresh_hz" in hint


def test_scoped_keys_stay_bound_to_the_product_at_their_position() -> None:
    """Task isolation: a key valid on product 1 is not valid on a product that lacks it."""
    products = _monitors(2)
    only_first = next(k for k in products[0].specifications if k not in products[1].specifications)
    ctx = make_context("So sánh hai màn hình.")
    record = catalog_record(ctx, products, compare=True)
    submission = SubmitResults(
        results=[
            ResultSelection(
                text="x", evidence_refs=[p.evidence_ref for p in products],
                supporting_tool_call_ids=[record.call.call_id],
                specs=[f"2:{only_first}"],
            )
        ]
    )
    with pytest.raises(SubmissionContractError, match=only_first):
        derive_final_action(submission, [record], context=ctx)


def test_the_specs_description_is_required_when_the_route_read_attributes() -> None:
    schema = ResultSubmissionInput.model_json_schema()
    schema = {"properties": {"results": schema["properties"]["results"]}, }
    item = ResultInput.model_json_schema()
    wire = {"properties": {"results": {"items": item}}}
    ctx = make_context("Vỏ case hỗ trợ ATX không?").model_copy(
        update={"route": RouteProjection(attributes=["ATX"])}
    )
    _compact_submission(wire, [], ctx)
    assert wire["properties"]["results"]["items"]["properties"]["specs"]["description"].startswith(
        "Required"
    )
    plain = {"properties": {"results": {"items": ResultInput.model_json_schema()}}}
    _compact_submission(plain, [], make_context("Tư vấn tai nghe."))
    assert plain["properties"]["results"]["items"]["properties"]["specs"]["description"].startswith(
        "Optional"
    )


def test_catalog_bindings_share_the_derived_cap() -> None:
    bindings = [CatalogBinding(ref=f"r{n}", key="k") for n in range(MAX_CATALOG_BINDINGS)]
    AnswerCandidate(text="x", catalog_bindings=bindings)
    with pytest.raises(ValidationError):
        AnswerCandidate(
            text="x", catalog_bindings=[*bindings, CatalogBinding(ref="extra", key="k")]
        )
