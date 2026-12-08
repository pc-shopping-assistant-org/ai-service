"""Model-facing quotes; source offsets belong to application code only."""

import re
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BeforeValidator, Field

from ai_service.capabilities.assistant.react.task_amendment import TaskAmendment
from ai_service.capabilities.assistant.react.task_resolution import TaskChoiceDraft
from ai_service.capabilities.assistant.requirements.amendment import (
    PendingAmendment,
)
from ai_service.capabilities.assistant.requirements.contracts import (
    QuantityValue,
    Subject,
    TextValue,
)
from ai_service.capabilities.assistant.requirements.quantity_clarification import (
    UnitChoiceDraft,
)
from ai_service.capabilities.assistant.requirements.resolver import (
    ChoiceDraft,
    RequirementDraft,
)
from ai_service.capabilities.assistant.requirements.tasks import TaskDraftBatch
from ai_service.capabilities.assistant.requirements.units import UnresolvedQuantityValue
from ai_service.capabilities.assistant.stateful_contracts import (
    Contract,
    NonNegativeInt,
    QuantityUnit,
)


def _find_quote_matches(
    source: str, candidate: str, start: int, bound: int
) -> list[tuple[int, int]]:
    position = source.find(candidate, start, bound)
    if position >= 0:
        second = source.find(candidate, position + 1, bound)
        if second >= 0:
            return [(position, position + len(candidate)), (second, second + len(candidate))]
        return [(position, position + len(candidate))]
    tokens = candidate.strip().split()
    if not tokens:
        return []
    pattern = re.compile(r"\s+".join(re.escape(token) for token in tokens), re.IGNORECASE)
    return [(m.start(), m.end()) for m in pattern.finditer(source, start, bound)]


def quote_span(
    source: str,
    quote: str,
    *,
    start: int = 0,
    end: int | None = None,
    allow_repeated: bool = False,
) -> dict[str, int]:
    """Bind one exact occurrence, using Python character offsets like source slicing."""
    if not quote or not quote.strip():
        raise ValueError("Empty source quote")
    bound = len(source) if end is None else end
    matches = _find_quote_matches(source, quote, start, bound)
    if not matches:
        stripped = quote.strip().strip(".,;:!?\"'()[]`’“”")
        if stripped and stripped != quote:
            matches = _find_quote_matches(source, stripped, start, bound)
    if not matches:
        word_tokens = re.findall(r"\w+", quote, re.UNICODE)
        if len(word_tokens) >= 2:
            sep = r"[\s\-_/+.,:;()\"'’“”–—]+"
            pattern = re.compile(
                sep.join(re.escape(token) for token in word_tokens), re.IGNORECASE
            )
            matches = [(m.start(), m.end()) for m in pattern.finditer(source, start, bound)]
    if not matches:
        raise ValueError("Source quote not found")
    if not allow_repeated and len(matches) > 1:
        raise ValueError("Ambiguous source quote")
    return {"start": matches[0][0], "end": matches[0][1]}


class QuotedEvidence(Contract):
    quote: str = Field(min_length=1, max_length=4000)

    def bound(
        self, source: str, *, start: int = 0, end: int | None = None
    ) -> dict[str, str | int]:
        span = quote_span(source, self.quote, start=start, end=end)
        return {
            "quote": source[span["start"] : span["end"]],
            **span,
        }


class QuotedTask(QuotedEvidence):
    kind: Literal["BUILD", "COMPARE", "ANSWER", "EXPLAIN_SAVED_BUILD"]
    subjects: list[QuotedEvidence] = Field(default_factory=list, max_length=5)


class QuotedTaskBatch(Contract):
    tasks: list[QuotedTask] = Field(max_length=8)

    def bind(self, source: str) -> TaskDraftBatch:
        tasks = []
        for task in self.tasks:
            task_span = quote_span(source, task.quote)
            tasks.append(
                {
                    "kind": task.kind,
                    "quote": source[task_span["start"] : task_span["end"]],
                    **task_span,
                    "subjects": [
                        subject.bound(source, **task_span) for subject in task.subjects
                    ],
                }
            )
        batch = TaskDraftBatch.model_validate({"tasks": tasks})
        batch.validate_source(source)
        return batch


def _empty_uuid_to_none(value: object) -> object:
    if isinstance(value, str) and value.strip().lower() in {"", "null", "none"}:
        return None
    return value


class QuotedDraftItem(Contract):
    target: Literal["REQUIREMENT", "GOAL", "RESOURCE"] = "REQUIREMENT"
    operation: Literal["SET", "CLEAR"] = "SET"
    target_id: Annotated[UUID | None, BeforeValidator(_empty_uuid_to_none)] = None
    subject: Subject
    predicate: Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")]
    operator: Literal["EQ", "GTE", "LTE", "NEQ"] = "EQ"
    strength: Literal["HARD", "SOFT"] = "HARD"
    value: (
        Annotated[
            QuantityValue | UnresolvedQuantityValue | TextValue,
            Field(discriminator="kind"),
        ]
        | None
    ) = None
    quote: str = Field(min_length=1, max_length=4000)

    def bound(self, source: str, *, allow_repeated: bool = False) -> dict[str, object]:
        return {
            **self.model_dump(exclude={"quote"}),
            **quote_span(source, self.quote, allow_repeated=allow_repeated),
        }


class QuotedRequirementDraft(Contract):
    schema_version: Literal[2] = 2
    items: list[QuotedDraftItem] = Field(max_length=100)

    def bind(self, source: str, *, allow_repeated: bool = False) -> RequirementDraft:
        return RequirementDraft.model_validate(
            {
                "items": [
                    item.bound(source, allow_repeated=allow_repeated)
                    for item in self.items
                ]
            }
        )


class QuotedReplacement(Contract):
    item_index: NonNegativeInt
    item: QuotedDraftItem


class QuotedDiscard(QuotedEvidence):
    item_index: NonNegativeInt


class QuotedPendingAmendment(Contract):
    replacements: list[QuotedReplacement] = Field(default_factory=list, max_length=100)
    discards: list[QuotedDiscard] = Field(default_factory=list, max_length=100)

    def bind(self, source: str) -> PendingAmendment:
        return PendingAmendment.model_validate(
            {
                "replacements": [
                    {"item_index": item.item_index, "item": item.item.bound(source)}
                    for item in self.replacements
                ],
                "discards": [
                    {"item_index": item.item_index, **item.bound(source)}
                    for item in self.discards
                ],
            }
        )


class QuotedUnitSelection(QuotedEvidence):
    item_index: NonNegativeInt
    unit: QuantityUnit


class QuotedUnitChoice(Contract):
    selections: list[QuotedUnitSelection] = Field(default_factory=list, max_length=100)

    def bind(self, source: str) -> UnitChoiceDraft:
        return UnitChoiceDraft.model_validate(
            {
                "selections": [
                    {
                        "item_index": item.item_index,
                        "unit": item.unit,
                        **item.bound(source),
                    }
                    for item in self.selections
                ]
            }
        )


class QuotedChoiceSelection(QuotedEvidence):
    item_index: NonNegativeInt
    variant_id: UUID


class QuotedChoice(Contract):
    selections: list[QuotedChoiceSelection] = Field(
        default_factory=list, max_length=100
    )

    def bind(self, source: str) -> ChoiceDraft:
        return ChoiceDraft.model_validate(
            {
                "selections": [
                    {
                        "item_index": item.item_index,
                        "variant_id": item.variant_id,
                        **item.bound(source),
                    }
                    for item in self.selections
                ]
            }
        )


class QuotedTaskChoiceSelection(Contract):
    task_index: NonNegativeInt
    subject_index: NonNegativeInt
    product_id: UUID
    evidence: QuotedEvidence


class QuotedTaskChoice(Contract):
    selections: list[QuotedTaskChoiceSelection] = Field(
        default_factory=list, max_length=40
    )

    def bind(self, source: str) -> TaskChoiceDraft:
        return TaskChoiceDraft.model_validate(
            {
                "selections": [
                    {
                        "task_index": item.task_index,
                        "subject_index": item.subject_index,
                        "product_id": item.product_id,
                        "evidence": item.evidence.bound(source),
                    }
                    for item in self.selections
                ]
            }
        )


class QuotedTaskMentionEdit(Contract):
    task_index: NonNegativeInt
    subject_index: NonNegativeInt
    evidence: QuotedEvidence


class QuotedTaskAmendment(Contract):
    edits: list[QuotedTaskMentionEdit] = Field(default_factory=list, max_length=40)

    def bind(self, source: str) -> TaskAmendment:
        return TaskAmendment.model_validate(
            {
                "edits": [
                    {
                        "task_index": item.task_index,
                        "subject_index": item.subject_index,
                        "evidence": item.evidence.bound(source),
                    }
                    for item in self.edits
                ]
            }
        )


def project_requirement_draft(
    draft: RequirementDraft, source: str
) -> QuotedRequirementDraft:
    """Project reviewed internal labels into the serving model contract."""
    return QuotedRequirementDraft.model_validate(
        {
            "items": [
                {
                    **item.model_dump(exclude={"start", "end"}),
                    "quote": source[item.start : item.end],
                }
                for item in draft.items
            ]
        }
    )


def project_task_batch(batch: TaskDraftBatch, source: str) -> QuotedTaskBatch:
    batch.validate_source(source)
    return QuotedTaskBatch.model_validate(
        {
            "tasks": [
                {
                    "kind": task.kind,
                    "quote": task.quote,
                    "subjects": [{"quote": subject.quote} for subject in task.subjects],
                }
                for task in batch.tasks
            ]
        }
    )
