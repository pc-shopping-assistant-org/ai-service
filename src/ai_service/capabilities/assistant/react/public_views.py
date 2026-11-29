"""Owned public V2 projections, not serialized framework/application state."""

import re
from typing import Any, Literal
from uuid import UUID

from pydantic import Field

from ai_service.capabilities.assistant.conversation_core import Digest
from ai_service.capabilities.assistant.limits import MAX_PUBLIC_PRODUCTS
from ai_service.capabilities.assistant.provenance import CatalogRowV1
from ai_service.capabilities.assistant.public_contracts import (
    ClarificationItemV1,
    ClarificationOptionV1,
    ConversationViewV1,
    PublicClarificationV1,
    PublicTaskClarificationV1,
    RunCompletedV1,
    TurnResultV1,
)
from ai_service.capabilities.assistant.requirements.contracts import (
    CanonicalRequirementState,
    Subject,
    Value,
)
from ai_service.capabilities.assistant.requirements.resolver import (
    DraftItem,
    PendingDraft,
)
from ai_service.capabilities.assistant.requirements.units import UnresolvedQuantityValue
from ai_service.capabilities.assistant.schemas import ProductCard
from ai_service.capabilities.assistant.stateful_contracts import (
    Contract,
    NonNegativeInt,
    QuantityUnit,
    Text,
)

from .actions import FinalOutcome
from .contracts import (
    CatalogResult,
    ComparisonResult,
    CompatibilityCheckResult,
    DetailsResult,
    ToolRecord,
)
from .outcomes import AnswerReason
from .published_state import FlexiblePublishedState
from .task_resolution import public_task_options


class PublicTaskOutcomeV2(Contract):
    kind: Literal["BUILD", "COMPARE", "ANSWER", "EXPLAIN_SAVED_BUILD"]
    status: Literal["COMPLETED", "UNRESOLVED"]
    outcome: FinalOutcome | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    reason: AnswerReason | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class PublicProposalChangeV2(Contract):
    target: Literal["REQUIREMENT", "GOAL", "RESOURCE"]
    operation: Literal["SET", "CLEAR"]
    item_id: UUID
    subject: Subject | None = None
    predicate: Text | None = None
    operator: Literal["EQ", "GTE", "LTE", "NEQ"] | None = None
    strength: Literal["HARD", "SOFT"] | None = None
    value: Value | None = None
    variant_id: UUID | None = None


class PublicProposalV2(Contract):
    proposal_id: UUID
    proposal_hash: Digest
    target_revision: NonNegativeInt
    base_requirements_hash: Digest
    changes: list[PublicProposalChangeV2] = Field(min_length=1, max_length=180)


class PublicFlexibleStateV2(Contract):
    status: Literal["COMPLETED", "UNRESOLVED", "WAITING_INPUT", "DISCARDED"]
    task_message: Text
    task_message_id: UUID
    constraints_revision: NonNegativeInt
    answer: Text
    task_outcomes: list[PublicTaskOutcomeV2] = Field(max_length=8)
    proposal: PublicProposalV2 | None = None
    clarification: PublicClarificationV1 | None = None
    task_clarification: PublicTaskClarificationV1 | None = None
    missing_fields: list[Text] = Field(default_factory=list, max_length=20)


class ConversationViewV2(ConversationViewV1):
    schema_version: Literal[2] = 2
    flexible: PublicFlexibleStateV2 | None = None


class TurnResultV2(TurnResultV1):
    schema_version: Literal[2] = 2
    flexible: PublicFlexibleStateV2 | None = None
    products: list[ProductCard] = Field(
        default_factory=list, max_length=MAX_PUBLIC_PRODUCTS
    )


def _normalize_match_text(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))


def _is_product_mentioned(product_name: str, answer_text: str) -> bool:
    norm_answer = _normalize_match_text(answer_text)
    norm_name = _normalize_match_text(product_name)
    if not norm_answer or not norm_name:
        return False
    if norm_name in norm_answer:
        return True
    tokens = [
        tok
        for tok in dict.fromkeys(norm_name.split())
        if len(tok) >= 3 or any(ch.isdigit() for ch in tok)
    ]
    if len(tokens) < 2:
        return False
    answer_tokens = set(norm_answer.split())
    matched = sum(1 for tok in tokens if tok in answer_tokens)
    return matched >= 2 and (matched >= 3 or matched * 2 >= len(tokens))


def public_tool_products(
    records: list[ToolRecord],
    evidence_refs: list[str] | None,
    *,
    answer_text: str | None = None,
    run_id: UUID | None = None,
) -> list[ProductCard]:
    """Cards are canonical read evidence, never IDs inferred from model prose."""
    selected = set(evidence_refs) if evidence_refs is not None else None
    products: dict[UUID, ProductCard] = {}

    def _to_card(item: Any) -> ProductCard:
        return ProductCard(
            id=item.product_id,
            name=item.name,
            seo_name=item.seo_name,
            image_url=item.image_url,
            list_price=item.price_vnd,
            specifications=item.specifications,
            status="ACTIVE",
        )

    for record in records:
        result = record.result
        if result is None or result.status != "COMPLETED":
            continue
        payload = result.result
        items = (
            [payload.product]
            if isinstance(payload, DetailsResult)
            else payload.products
            if isinstance(
                payload, (CatalogResult, ComparisonResult, CompatibilityCheckResult)
            )
            else []
        )
        same_run = run_id is None or record.origin_run_id == run_id
        for item in items:
            explicit = selected is None or item.evidence_ref in selected
            inferred = (
                same_run
                and item.product_id not in products
                and (
                    isinstance(
                        payload,
                        (DetailsResult, ComparisonResult, CompatibilityCheckResult),
                    )
                    or (
                        isinstance(payload, CatalogResult)
                        and bool(answer_text)
                        and _is_product_mentioned(item.name, answer_text or "")
                    )
                )
            )
            if explicit or inferred:
                products[item.product_id] = _to_card(item)
    return list(products.values())[:MAX_PUBLIC_PRODUCTS]


class RunCompletedV2(RunCompletedV1):
    result: TurnResultV2


_ALL_QUANTITY_UNITS: list[QuantityUnit] = [
    "VND",
    "GB",
    "TB",
    "GiB",
    "TiB",
    "W",
    "FPS",
]


def _unit_options_for_item(item: DraftItem) -> list[QuantityUnit]:
    if item.predicate in {"capacity", "vram", "vram_gb"}:
        return ["GB", "TB"]
    if item.predicate in {"budget", "accessory_budget"}:
        return ["VND"]
    if item.predicate == "wattage":
        return ["W"]
    if item.predicate == "fps":
        return ["FPS"]
    return list(_ALL_QUANTITY_UNITS)


def public_resolution_options(
    pending: PendingDraft, catalog: list[CatalogRowV1]
) -> PublicClarificationV1:
    by_id = {row.variant_id: row for row in catalog}
    if any(
        identity not in by_id
        for item in pending.resolution.pending
        for identity in item.candidate_ids
    ):
        raise ValueError("Clarification labels require canonical catalog candidates")
    return PublicClarificationV1(
        pending_message_id=pending.message_id,
        constraints_revision=pending.constraints_revision,
        items=[
            ClarificationItemV1(
                item_index=item.item_index,
                reason=item.reason,
                quantity_amount=value.amount
                if isinstance(
                    value := (
                        draft_item := pending.resolution.draft.items[item.item_index]
                    ).value,
                    UnresolvedQuantityValue,
                )
                else None,
                unit_options=_unit_options_for_item(draft_item)
                if item.reason == "QUANTITY_UNIT_REQUIRED"
                else [],
                options=[
                    ClarificationOptionV1(
                        variant_id=identity,
                        sku=by_id[identity].sku,
                        name=by_id[identity].component.name,
                    )
                    for identity in item.candidate_ids
                ],
            )
            for item in pending.resolution.pending
        ],
    )


def to_public_flexible(
    state: FlexiblePublishedState, requirements: CanonicalRequirementState
) -> PublicFlexibleStateV2:
    state = FlexiblePublishedState.model_validate(state.model_dump())
    proposal = None
    if state.pending_proposal:
        pending = state.pending_proposal
        changes = []
        for target, setting, clearing, current in (
            (
                "REQUIREMENT",
                pending.patch.set_requirements,
                pending.patch.clear_requirements,
                requirements.requirements,
            ),
            (
                "GOAL",
                pending.patch.set_goals,
                pending.patch.clear_goals,
                requirements.goals,
            ),
        ):
            for operation, items in (
                ("SET", setting),
                ("CLEAR", [current[identity] for identity in clearing]),
            ):
                for item in items:
                    changes.append(
                        PublicProposalChangeV2.model_validate(
                            {
                                "target": target,
                                "operation": operation,
                                "item_id": item.id,
                                "subject": item.subject,
                                "predicate": item.predicate,
                                "operator": item.operator,
                                "strength": item.strength,
                                "value": item.value,
                            }
                        )
                    )
        for operation, resources in (
            ("SET", pending.patch.set_resources),
            (
                "CLEAR",
                [
                    requirements.available_resources[identity]
                    for identity in pending.patch.clear_resources
                ],
            ),
        ):
            changes.extend(
                PublicProposalChangeV2.model_validate(
                    {
                        "target": "RESOURCE",
                        "operation": operation,
                        "item_id": item.id,
                        "variant_id": item.variant_id,
                    }
                )
                for item in resources
            )
        proposal = PublicProposalV2(
            proposal_id=pending.proposal_id,
            proposal_hash=pending.proposal_hash,
            target_revision=pending.target_revision,
            base_requirements_hash=pending.base_requirements_hash,
            changes=changes,
        )
    task_outcomes = [
        PublicTaskOutcomeV2(
            kind=item.task.kind,
            status=item.status,
            outcome=item.outcome,
            reason=item.reason,
        )
        for item in state.task_outcomes
    ]
    if state.pending_task_resolution:
        task_outcomes = [
            PublicTaskOutcomeV2(kind=item.kind, status="UNRESOLVED")
            for item in state.pending_task_resolution.tasks
        ]
    return PublicFlexibleStateV2(
        status=state.status,
        task_message=state.task_message,
        task_message_id=state.task_message_id,
        constraints_revision=requirements.revision,
        answer=state.assistant_message,
        task_outcomes=task_outcomes,
        proposal=proposal,
        clarification=state.resolution_options
        or public_resolution_options(state.pending_resolution.draft, [])
        if state.pending_resolution
        else None,
        task_clarification=public_task_options(state.pending_task_resolution)
        if state.pending_task_resolution
        else None,
        missing_fields=state.clarification.missing_fields
        if state.clarification
        else [],
    )
