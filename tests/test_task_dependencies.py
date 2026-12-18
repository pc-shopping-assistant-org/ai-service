"""uses edges are checked against the evidence each task selected, never scheduled."""

from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import uuid4

from ai_service.capabilities.assistant.react.actions import SubmissionReason
from ai_service.capabilities.assistant.react.contracts import (
    CatalogResult,
    CompletionRequirement,
    ComparisonResult,
    ProductEvidence,
    ToolResult,
)
from ai_service.capabilities.assistant.react.task_dependencies import (
    check_task_dependencies,
)


def product(name: str) -> ProductEvidence:
    identifier = uuid4()
    return ProductEvidence(
        product_id=identifier,
        name=name,
        evidence_ref=f"catalog:product:{identifier}:{name}",
        retrieved_at=datetime(2026, 12, 18, tzinfo=UTC),
    )


def completed(call_id: str, tool: str, payload, refs: list[str]) -> ToolResult:
    return ToolResult(
        tool_call_id=call_id,
        tool=tool,
        status="COMPLETED",
        input_hash="0" * 64,
        constraints_revision=0,
        result=payload,
        evidence_refs=refs,
    )


def answer(status: str = "COMPLETED", refs: list[str] | None = None, build_ref=None):
    return SimpleNamespace(status=status, evidence_refs=refs or [], build_ref=build_ref)


TASKS = [CompletionRequirement(kind="ANSWER"), CompletionRequirement(kind="ANSWER")]


def test_compare_of_the_selected_products_satisfies_the_edge():
    candidates = [product("A"), product("B"), product("C"), product("D")]
    search = completed(
        "search",
        "search_catalog",
        CatalogResult(products=candidates),
        [p.evidence_ref for p in candidates],
    )
    chosen = candidates[:3]
    comparison = completed(
        "compare",
        "compare_products",
        ComparisonResult(products=chosen[:2]),
        [p.evidence_ref for p in chosen[:2]],
    )
    findings = check_task_dependencies(
        [(1, 0)],
        TASKS[:1] + [CompletionRequirement(kind="COMPARE")],
        [
            answer(refs=[p.evidence_ref for p in chosen]),
            answer(refs=[p.evidence_ref for p in chosen[:2]]),
        ],
        [search, comparison],
    )
    assert findings == []


def test_compare_outside_the_selected_products_is_contradictory():
    candidates = [product("A"), product("B"), product("C"), product("D")]
    search = completed(
        "search",
        "search_catalog",
        CatalogResult(products=candidates),
        [p.evidence_ref for p in candidates],
    )
    # D was retrieved but the search task selected only A..C; the comparison used D.
    compared = [candidates[0], candidates[3]]
    comparison = completed(
        "compare",
        "compare_products",
        ComparisonResult(products=compared),
        [p.evidence_ref for p in compared],
    )
    findings = check_task_dependencies(
        [(1, 0)],
        [CompletionRequirement(kind="ANSWER"), CompletionRequirement(kind="COMPARE")],
        [
            answer(refs=[p.evidence_ref for p in candidates[:3]]),
            answer(refs=[p.evidence_ref for p in compared]),
        ],
        [search, comparison],
    )
    assert [(f.task_index, f.kind, f.reason) for f in findings] == [
        (1, "CONTRADICTORY", SubmissionReason.COMPARISON)
    ]


def test_unresolved_source_downgrades_a_completed_dependent_instead_of_ignoring_it():
    findings = check_task_dependencies(
        [(1, 0)],
        TASKS,
        [answer(status="UNRESOLVED"), answer(status="COMPLETED")],
        [],
    )
    assert [(f.task_index, f.kind) for f in findings] == [(1, "MISSING_EVIDENCE")]


def test_unresolved_dependent_needs_no_downgrade():
    findings = check_task_dependencies(
        [(1, 0)],
        TASKS,
        [answer(status="UNRESOLVED"), answer(status="UNRESOLVED")],
        [],
    )
    assert findings == []


def test_relation_without_a_typed_check_is_skipped_not_guessed():
    # An ANSWER depending on an ANSWER without build output has no typed relation.
    findings = check_task_dependencies(
        [(1, 0)], TASKS, [answer(refs=["x"]), answer(refs=["y"])], []
    )
    assert findings == []


def test_edges_that_do_not_point_backwards_are_ignored():
    findings = check_task_dependencies(
        [(0, 1), (1, 1), (5, 0)],
        TASKS,
        [answer(status="UNRESOLVED"), answer(status="COMPLETED")],
        [],
    )
    assert findings == []
