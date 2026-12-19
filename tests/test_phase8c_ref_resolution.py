"""Phase 8C R1: a catalog ref named without its digest resolves only to the single stored snapshot.

Production (Phase 8B): 35 runs cited `catalog:product:<uuid>` while the ledger stores
`catalog:product:<uuid>:<sha256>`; 25 of them ended in REACT_VALIDATION_EXHAUSTED. The runtime
already holds the digest, so it supplies it. Every guard stays: a wrong digest, an ambiguous
snapshot, stale or out-of-ledger evidence and malformed refs are rejected exactly as before.
"""

from __future__ import annotations

from uuid import uuid4

import pytest
from phase6h_support import catalog_record, make_context, snapshot_product

from ai_service.capabilities.assistant.react.contracts import ToolRecord
from ai_service.capabilities.assistant.react.outcomes import (
    AnswerValidationError,
    validate_final_answer,
)
from ai_service.capabilities.assistant.react.submissions import (
    ResultSelection,
    SubmissionContractError,
    SubmitResults,
    catalog_item_identity,
    derive_final_action,
    resolve_result_selection,
)
from ai_service.capabilities.assistant.react.tools import project_current_tools
from ai_service.capabilities.pc_builder.application.service import (
    PCBuildApplicationService,
)

MONITORS = ("ViewSonic VA2708-2K-MHD", "SAMSUNG Odyssey G5 G50F")
MESSAGE = "Cho tôi danh sách màn hình gaming."
TEXT = "Hai màn hình gaming trong shop."


def _identity(ref: str) -> str:
    identity = catalog_item_identity(ref)
    assert identity is not None
    return identity


def _outcome(records: list[ToolRecord], ctx, refs: list[str], *, calls: list[str] | None = None):
    """The validated answer for a submission, or the validator's refusal."""
    submission = SubmitResults(
        results=[
            ResultSelection(
                text=TEXT,
                explanation=TEXT,
                evidence_refs=refs,
                supporting_tool_call_ids=calls if calls is not None else [],
            )
        ]
    )
    transcript = project_current_tools(records, ctx)
    action = derive_final_action(submission, transcript, context=ctx)
    return validate_final_answer(
        action,
        [r.result for r in transcript if r.result],
        ctx,
        ctx.completion_requirements,
        PCBuildApplicationService(),
        user_message=MESSAGE,
        records=transcript,
    )


def _record(ctx, products, **kwargs) -> ToolRecord:
    """A ledger record of the current run, as the graph stores it."""
    return catalog_record(ctx, products, **kwargs).model_copy(update={"origin_run_id": ctx.run_id})


def _setup():
    products = [snapshot_product(name) for name in MONITORS]
    ctx = make_context(MESSAGE)
    return products, ctx, _record(ctx, products)


def test_identity_reads_the_typed_fields_of_a_digest_qualified_catalog_ref() -> None:
    assert catalog_item_identity("catalog:product:abc:123") == "catalog:product:abc"
    assert catalog_item_identity("catalog:variant:abc:123") == "catalog:variant:abc"


@pytest.mark.parametrize(
    "ref",
    [
        "catalog:product:abc",  # no digest: the thing being resolved, not an identity
        "catalog:product:abc:123:extra",
        "catalog:product::123",
        "catalog:product:abc:",
        "catalog::abc:123",
        "web:abc:def:123",
        "build:abc:def:123",
        "",
    ],
)
def test_malformed_or_foreign_refs_have_no_catalog_identity(ref: str) -> None:
    assert catalog_item_identity(ref) is None


def test_digest_less_refs_validate_to_the_same_answer_as_canonical_refs() -> None:
    """The whole answer is validated and identical, not just the ref resolution."""
    products, ctx, record = _setup()
    canonical = [p.evidence_ref for p in products]
    stripped = [_identity(ref) for ref in canonical]
    assert stripped != canonical
    expected = _outcome([record], ctx, canonical)
    actual = _outcome([record], ctx, stripped)
    assert actual.status == "COMPLETED"
    assert actual.model_dump() == expected.model_dump()
    assert actual.evidence_refs == canonical


def test_a_mixed_submission_resolves_only_the_missing_digests() -> None:
    products, ctx, record = _setup()
    first, second = (p.evidence_ref for p in products)
    answer = _outcome([record], ctx, [first, _identity(second)])
    assert answer.evidence_refs == [first, second]


def test_resolution_never_rewrites_the_persisted_ledger_record() -> None:
    products, ctx, record = _setup()
    before = record.model_dump()
    selection = ResultSelection(
        text=TEXT, evidence_refs=[_identity(p.evidence_ref) for p in products]
    )
    resolved, selected = resolve_result_selection(selection, [record], context=ctx)
    assert resolved.evidence_refs == [p.evidence_ref for p in products]
    assert selected == [record]
    assert record.model_dump() == before


def test_a_wrong_digest_is_never_corrected() -> None:
    products, ctx, record = _setup()
    wrong = [f"{_identity(p.evidence_ref)}:ffffffff" for p in products]
    assert all(w not in {p.evidence_ref for p in products} for w in wrong)
    selection = ResultSelection(text=TEXT, evidence_refs=wrong)
    resolved, _ = resolve_result_selection(selection, [record], context=ctx)
    assert resolved.evidence_refs == wrong
    with pytest.raises(AnswerValidationError, match="Unknown or duplicate evidence reference"):
        _outcome([record], ctx, wrong)


def test_two_snapshots_of_one_item_are_ambiguous_and_not_resolved() -> None:
    """The same product re-read with changed data has two digests: no candidate is chosen."""
    products, ctx, first = _setup()
    changed = products[0].model_copy(
        update={"evidence_ref": f"{_identity(products[0].evidence_ref)}:00000000"}
    )
    second = _record(ctx, [changed], call_id="search_2")
    stripped = _identity(products[0].evidence_ref)
    selection = ResultSelection(text=TEXT, evidence_refs=[stripped])
    resolved, _ = resolve_result_selection(selection, [first, second], context=ctx)
    assert resolved.evidence_refs == [stripped]
    with pytest.raises(AnswerValidationError, match="Unknown or duplicate evidence reference"):
        _outcome([first, second], ctx, [stripped])


def test_the_same_snapshot_returned_by_two_calls_is_one_valid_evidence() -> None:
    products, ctx, first = _setup()
    again = _record(ctx, [products[0]], call_id="search_2")
    stripped = _identity(products[0].evidence_ref)
    selection = ResultSelection(text=TEXT, evidence_refs=[stripped])
    resolved, _ = resolve_result_selection(selection, [first, again], context=ctx)
    assert resolved.evidence_refs == [products[0].evidence_ref]


def test_an_item_absent_from_the_ledger_is_not_resolved() -> None:
    _products, ctx, record = _setup()
    outsider = snapshot_product("Razer Basilisk V3 X")
    stripped = _identity(outsider.evidence_ref)
    resolved, _ = resolve_result_selection(
        ResultSelection(text=TEXT, evidence_refs=[stripped]), [record], context=ctx
    )
    assert resolved.evidence_refs == [stripped]
    with pytest.raises(AnswerValidationError, match="Unknown or duplicate evidence reference"):
        _outcome([record], ctx, [stripped])


def test_stale_evidence_from_another_run_is_not_resolved() -> None:
    """Only the current run's ledger counts; a stale snapshot cannot supply a digest."""
    products, ctx, record = _setup()
    stale = record.model_copy(update={"origin_run_id": uuid4()})
    stripped = [_identity(p.evidence_ref) for p in products]
    assert project_current_tools([stale], ctx) == []
    with pytest.raises((SubmissionContractError, AnswerValidationError)):
        _outcome([stale], ctx, stripped)


def test_a_kind_mismatch_is_not_resolved() -> None:
    """`catalog:variant:<id>` does not borrow the digest of `catalog:product:<id>`."""
    products, ctx, record = _setup()
    product_id = _identity(products[0].evidence_ref).rsplit(":", 1)[1]
    variant = f"catalog:variant:{product_id}"
    resolved, _ = resolve_result_selection(
        ResultSelection(text=TEXT, evidence_refs=[variant]), [record], context=ctx
    )
    assert resolved.evidence_refs == [variant]


def test_a_cross_call_ref_behaves_exactly_like_its_canonical_form() -> None:
    """Citing call 1 while naming an item that only call 2 returned: same verdict either way."""
    products, ctx, first = _setup()
    other = snapshot_product("Razer Basilisk V3 X")
    second = _record(ctx, [other], call_id="search_2")
    for build in (lambda ref: ref, _identity):
        refs = [products[0].evidence_ref, build(other.evidence_ref)]
        canonical = [products[0].evidence_ref, other.evidence_ref]
        verdicts = []
        for candidate in (refs, canonical):
            try:
                verdicts.append(
                    _outcome([first, second], ctx, candidate, calls=[first.call.call_id]).model_dump()
                )
            except (AnswerValidationError, SubmissionContractError) as error:
                verdicts.append(type(error))
        assert verdicts[0] == verdicts[1]


def test_a_repeated_digest_less_ref_collapses_like_a_repeated_canonical_ref() -> None:
    products, ctx, record = _setup()
    canonical = products[0].evidence_ref
    stripped = _identity(canonical)
    twice_canonical = resolve_result_selection(
        ResultSelection(text=TEXT, evidence_refs=[canonical, canonical]), [record], context=ctx
    )[0].evidence_refs
    twice_stripped = resolve_result_selection(
        ResultSelection(text=TEXT, evidence_refs=[stripped, stripped]), [record], context=ctx
    )[0].evidence_refs
    both_forms = resolve_result_selection(
        ResultSelection(text=TEXT, evidence_refs=[canonical, stripped]), [record], context=ctx
    )[0].evidence_refs
    assert twice_canonical == twice_stripped == both_forms == [canonical]


def test_a_malformed_ref_stays_malformed_and_is_rejected() -> None:
    products, ctx, record = _setup()
    bad = [f"{_identity(products[0].evidence_ref)}:", "catalog:product:", "not-a-ref"]
    resolved, _ = resolve_result_selection(
        ResultSelection(text=TEXT, evidence_refs=bad), [record], context=ctx
    )
    assert resolved.evidence_refs == bad
    with pytest.raises(AnswerValidationError):
        _outcome([record], ctx, bad)
