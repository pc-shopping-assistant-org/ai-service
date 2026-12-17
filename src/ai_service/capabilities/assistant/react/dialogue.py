"""Conversation response policy; business completion stays in outcomes/tools."""

from typing import TYPE_CHECKING
from uuid import UUID

from ai_service.capabilities.assistant.requirements.diagnostics import CompilationReason

from .actions import LookupField, RespondAction
from .contracts import (
    AnswerCandidate,
    CatalogResult,
    ComparisonResult,
    CompletionRequirement,
    ConsultationExplanation,
    ConversationResponse,
    DetailsResult,
    PendingConversationContext,
    ReadWebPageResult,
    ResearchResult,
    SearchWebResult,
    ToolContext,
    ToolName,
    ToolRecord,
)
from .evidence_requirements import (
    _os,
    evidence_needs,
    non_claim,
    require_evidence,
)
from .published_state import FlexiblePublishedState
from .submissions import is_negative_lookup_result, is_unavailable_tool_result
from .task_resolution import public_task_options
from .tools import project_current_tools, validate_answer

if TYPE_CHECKING:
    from ai_service.application.ports.stateful_conversation import (
        AcceptedConversationSnapshot,
    )


def pending_context(
    pending: FlexiblePublishedState | None,
) -> PendingConversationContext | None:
    if pending is None or pending.status != "WAITING_INPUT":
        return None
    proposal = pending.pending_proposal
    missing = pending.clarification.missing_fields if pending.clarification else ()
    return PendingConversationContext(
        task_message_id=pending.task_message_id,
        task_message=pending.task_message,
        question=pending.waiting_message or pending.task_message,
        missing_fields=[
            CompilationReason(code) for code in missing if code in CompilationReason
        ],
        proposal=proposal.patch if proposal else None,
        proposal_sources=list(proposal.source_messages.values()) if proposal else [],
        resolution=pending.resolution_options,
        task_selection=public_task_options(pending.pending_task_resolution)
        if pending.pending_task_resolution
        else None,
    )


def lookup_clarification(message: str, context: ToolContext) -> RespondAction | None:
    """Only the server supplies the question. This cannot complete a business task."""
    if context.completion_requirements or not context.execution_allowed or not context.read_catalog_allowed:
        return None
    needs = evidence_needs(message, context)
    if len(needs) != 1 or needs[0].tool != ToolName.RESEARCH_DRIVER or _os(needs[0].clause):
        return None
    if context.history and _os(context.history[-1].user_text.casefold()):
        return None
    return RespondAction(
        text="Bạn đang dùng hệ điều hành nào và phiên bản nào?",
        clarification_fields=[LookupField.OPERATING_SYSTEM.value],
    )


def validate_response(
    action: RespondAction,
    context: ToolContext,
    required: list[CompletionRequirement],
    records: list[ToolRecord],
    *,
    continuing_pending: bool = False,
    user_message: str | None = None,
) -> ConversationResponse:
    action = RespondAction.model_validate(action.model_dump())
    if required and not continuing_pending:
        raise ValueError("A response cannot replace a requested business result")
    if not context.execution_allowed or not context.read_catalog_allowed:
        raise ValueError("Conversation execution is not authorized")
    current = project_current_tools(records, context)
    if user_message:
        context = context.model_copy(update={"task_message": user_message})
    if (action.specs or action.catalog_bindings) and not action.evidence_refs:
        raise ValueError("Specification fields require catalog evidence")
    # Older models can ask about the missing input in plain text. Only the
    # trusted question is published, so candidate phrasing and numbers are irrelevant.
    if action.clarification_fields or (
        not current and action == RespondAction(text=action.text) and action.text.endswith("?")
        and _os(action.text.casefold())
    ):
        expected = lookup_clarification(user_message or context.task_message or "", context)
        if expected and not current and (not action.clarification_fields or action == expected):
            return ConversationResponse(text=expected.text)
        if action.clarification_fields:
            raise ValueError("Invalid lookup clarification")
    if action.evidence_refs or not non_claim(action.text):
        require_evidence(
            user_message or context.task_message or "", context,
            [row.result for row in current if row.result], [action],
        )
    has_structured_lookup_evidence = any(
        row.result is not None
        and row.result.status == "COMPLETED"
        and row.result.evidence_refs
        and isinstance(
            row.result.result,
            (
                CatalogResult,
                DetailsResult,
                ResearchResult,
                ReadWebPageResult,
                ComparisonResult,
            ),
        )
        for row in current
    )
    has_negative_or_unavailable_lookup = any(
        row.result is not None
        and (
            (
                is_negative_lookup_result(row.result)
                and (
                    isinstance(
                        row.result.result,
                        (
                            CatalogResult,
                            ResearchResult,
                            ReadWebPageResult,
                            SearchWebResult,
                        ),
                    )
                    or row.result.result is None
                )
            )
            or is_unavailable_tool_result(row.result)
        )
        for row in current
    )
    if (
        action.evidence_refs
        or action.build_ref is not None
        or action.web_excerpts
        or action.review is not None
        or action.explanation is not None
    ):
        # Reuse canonical renderers without claiming the pending task completed.
        candidate = AnswerCandidate.model_validate(action.model_dump(exclude={"kind"}))
        if (
            candidate.explanation is None
            and not candidate.web_excerpts
            and candidate.review is None
        ):
            candidate.explanation = ConsultationExplanation(
                text=action.text, evidence_refs=action.evidence_refs
            )
        rendered = validate_answer(
            candidate,
            [row.result for row in current if row.result],
            context,
            [CompletionRequirement(kind="ANSWER")],
        )
        return ConversationResponse(
            text=rendered.text, evidence_refs=rendered.evidence_refs
        )
    if (
        (has_structured_lookup_evidence or has_negative_or_unavailable_lookup)
        and not continuing_pending
        and not non_claim(action.text)
    ):
        raise ValueError(
            "Verified catalog, research, or comparison evidence must be submitted via submit_result"
        )
    return ConversationResponse(text=action.text)


def response_snapshot(
    accepted: "AcceptedConversationSnapshot",
    response: ConversationResponse,
    *,
    conversation_id: UUID,
    message_id: UUID,
    message: str,
) -> "AcceptedConversationSnapshot":
    from ai_service.application.ports.stateful_conversation import (
        AcceptedConversationSnapshot,
    )

    previous = accepted.flexible
    if previous and previous.status == "WAITING_INPUT":
        published = previous.model_copy(update={"response": response}, deep=True)
    else:
        published = FlexiblePublishedState(
            conversation_id=conversation_id,
            task_message_id=message_id,
            task_message=message,
            status="COMPLETED",
            response=response,
        )
    return AcceptedConversationSnapshot.model_validate(
        accepted.model_dump() | {"flexible": published.model_dump()}
    )
