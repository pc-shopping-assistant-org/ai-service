"""Check ``uses`` edges between registered tasks against the answers' selected evidence.

An edge (dependent, source) comes from route metadata. This module never schedules or
gates execution; it only inspects the outputs the model selected for each task, after
the per-task validators have accepted them. Four outcomes are kept apart:

* invalid metadata: dropped earlier by ``resolve_route``; the edge never reaches here.
* missing evidence: the source task is unresolved. A dependent task must not stay
  COMPLETED on top of it, so it is reported for downgrade rather than ignored.
* contradictory evidence: the source has a usable output and the dependent task's
  selected output conflicts with it. This is rejected so the model repairs it.
* unsupported relation: no typed relation exists for the pair of outputs (for
  example a web review of a catalog product, which carries no product id). The edge
  is skipped, never guessed from names.

Known limits: the product relation is a subset test against the union of the completed
sources, not equality or a count, and it is skipped when either side names no product; an
edge only has evidence to compare inside one constraints revision (a revision change
already drops the source results from the ledger).
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol
from uuid import UUID

from .actions import SubmissionReason
from .contracts import (
    CatalogResult,
    CompletionRequirement,
    ComparisonResult,
    DetailsResult,
    ResearchResult,
    ToolName,
    ToolResult,
)


class _Answer(Protocol):
    status: str
    evidence_refs: list[str]
    build_ref: UUID | None


@dataclass(frozen=True)
class DependencyFinding:
    task_index: int
    kind: Literal["CONTRADICTORY", "MISSING_EVIDENCE"]
    reason: SubmissionReason | None = None


def _selected(answer: _Answer, ledger: Sequence[ToolResult]) -> list[object]:
    """Outputs of the calls the task cited; retrieval candidates it did not cite are out."""
    refs = set(answer.evidence_refs)
    return [
        item.result
        for item in ledger
        if item.status == "COMPLETED" and refs.intersection(item.evidence_refs)
    ]


def _product_ids(payloads: Sequence[object], refs: set[str]) -> set[UUID]:
    found: set[UUID] = set()
    for payload in payloads:
        if isinstance(payload, (CatalogResult, ComparisonResult)):
            found.update(
                product.product_id
                for product in payload.products
                if product.evidence_ref in refs
            )
        elif isinstance(payload, DetailsResult) and payload.product.evidence_ref in refs:
            found.add(payload.product.product_id)
    return found


def check_task_dependencies(
    edges: Sequence[tuple[int, int]],
    tasks: Sequence[CompletionRequirement],  # bounds only: relations follow the evidence
    answers: Sequence[_Answer],
    ledger: Sequence[ToolResult],
) -> list[DependencyFinding]:
    findings: list[DependencyFinding] = []
    for dependent, source in edges:
        if not (0 <= source < dependent < len(tasks) == len(answers)):
            continue
        if answers[source].status != "COMPLETED":
            if answers[dependent].status == "COMPLETED":
                findings.append(DependencyFinding(dependent, "MISSING_EVIDENCE"))
            continue
        dependent_outputs = _selected(answers[dependent], ledger)
        compared_outputs = [
            payload for payload in dependent_outputs if isinstance(payload, ComparisonResult)
        ]
        if compared_outputs:
            compared = {
                product.product_id
                for payload in compared_outputs
                for product in payload.products
            }
            # Several lookups can feed one comparison, so its products only have to lie in
            # the union of the products its completed sources selected.
            available = set().union(
                *(
                    _product_ids(_selected(answers[other], ledger), set(answers[other].evidence_refs))
                    for later, other in edges
                    if later == dependent
                    and 0 <= other < dependent
                    and answers[other].status == "COMPLETED"
                )
            )
            if available and compared and not compared <= available:
                findings.append(
                    DependencyFinding(
                        dependent, "CONTRADICTORY", SubmissionReason.COMPARISON
                    )
                )
        if answers[source].build_ref:
            expected = f"build:{answers[source].build_ref}"
            if any(
                isinstance(payload, ResearchResult)
                and payload.tool == ToolName.RESEARCH_PC_BUILD
                and payload.build_source_ref != expected
                for payload in dependent_outputs
            ):
                findings.append(
                    DependencyFinding(
                        dependent, "CONTRADICTORY", SubmissionReason.BUILD_REF
                    )
                )
    return findings
