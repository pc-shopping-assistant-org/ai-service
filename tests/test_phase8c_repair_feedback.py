"""Phase 8C R2: a refused evidence ref comes back with the refs the runtime knows are valid.

The repair message stays bounded (a few refs, never the ledger) and the repair budget and the
prompt are untouched: only the existing `missing_fields` of the typed feedback carry the detail.
"""

from __future__ import annotations

import pytest
from phase6h_support import _ROWS, make_context, snapshot_product
from test_phase8c_ref_resolution import MONITORS, _outcome, _record

from ai_service.capabilities.assistant.react.actions import ActionKind, RepairFeedback
from ai_service.capabilities.assistant.react.outcomes import AnswerValidationError
from ai_service.capabilities.assistant.react.tools import (
    EVIDENCE_REF_HINT_ITEMS,
    EVIDENCE_REF_HINT_VALID_REFS,
)


def _pool(count: int):
    """`count` products with distinct refs from the frozen catalog snapshot."""
    seen = {}
    for row in _ROWS:
        product = snapshot_product(row["product_name"])
        seen.setdefault(product.evidence_ref, product)
        if len(seen) == count:
            break
    return list(seen.values())


def _refused(records, ctx, refs) -> AnswerValidationError:
    with pytest.raises(AnswerValidationError) as raised:
        _outcome(records, ctx, refs)
    return raised.value


def test_a_wrong_digest_is_answered_with_the_valid_ref_of_the_same_item() -> None:
    products = [snapshot_product(name) for name in MONITORS]
    ctx = make_context("Cho tôi danh sách màn hình gaming.")
    record = _record(ctx, products)
    good = products[0].evidence_ref
    wrong = good.rsplit(":", 1)[0] + ":" + "0" * 8
    error = _refused([record], ctx, [wrong])
    assert error.repair_code == "MISSING_EVIDENCE"
    assert error.missing_fields[0] == "submit_result.refs"
    assert any(wrong in hint and good in hint for hint in error.missing_fields[1:])


def test_a_ref_for_an_item_the_ledger_lacks_gets_a_bounded_sample_not_the_ledger() -> None:
    pool = _pool(13)
    products, outsider = pool[:12], pool[12].evidence_ref
    ctx = make_context("Cho tôi danh sách màn hình gaming.")
    record = _record(ctx, products)
    error = _refused([record], ctx, [outsider])
    hint = " ".join(error.missing_fields[1:])
    assert outsider in hint
    shown = [product.evidence_ref for product in products if product.evidence_ref in hint]
    assert 0 < len(shown) <= EVIDENCE_REF_HINT_VALID_REFS < len(products)
    assert f"of {len(products)}" in hint


def test_the_hint_names_at_most_a_few_refused_refs() -> None:
    pool = _pool(11)
    products, outsiders = pool[:2], [p.evidence_ref for p in pool[2:]]
    ctx = make_context("Cho tôi danh sách màn hình gaming.")
    record = _record(ctx, products)
    error = _refused([record], ctx, outsiders)
    named = [ref for ref in outsiders if ref in " ".join(error.missing_fields)]
    assert len(named) == EVIDENCE_REF_HINT_ITEMS


def test_a_mixed_submission_flags_only_the_refused_ref() -> None:
    products = [snapshot_product(name) for name in MONITORS]
    ctx = make_context("Cho tôi danh sách màn hình gaming.")
    record = _record(ctx, products)
    good = products[0].evidence_ref
    outsider = _pool(3)[2].evidence_ref
    error = _refused([record], ctx, [good, outsider])
    hints = error.missing_fields[1:]
    assert any(outsider in hint for hint in hints)
    assert not any(hint.startswith(f"Not current evidence: {good}") for hint in hints)


def test_the_feedback_fits_the_typed_repair_contract() -> None:
    pool = _pool(11)
    products, outsiders = pool[:2], [p.evidence_ref for p in pool[2:]]
    ctx = make_context("Cho tôi danh sách màn hình gaming.")
    record = _record(ctx, products)
    error = _refused([record], ctx, outsiders)
    feedback = RepairFeedback(
        code=error.repair_code,
        missing_fields=error.missing_fields,
        allowed_next_actions=list(ActionKind),
    )
    assert len(feedback.missing_fields) <= 20
    assert sum(len(item) for item in feedback.missing_fields) < 1500


def test_without_any_current_evidence_the_hint_says_so_instead_of_listing_nothing() -> None:
    ctx = make_context("Cho tôi danh sách màn hình gaming.")
    record = _record(ctx, [])
    outsider = _pool(1)[0].evidence_ref
    error = _refused([record], ctx, [outsider])
    assert any("call a tool before citing refs" in hint for hint in error.missing_fields)
    assert not any("0 of 0" in hint for hint in error.missing_fields)
