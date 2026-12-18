"""Native control contracts; application transitions are not business tool results."""

import re
from enum import StrEnum

from ai_service.application.ports.web_search import WebPageReadStatus
from ai_service.capabilities.assistant.requirements.contracts import QuantityValue
from ai_service.capabilities.assistant.requirements.resolver import RequirementDraft
from ai_service.capabilities.assistant.requirements.units import (
    UnresolvedQuantityValue,
    unresolved_amount,
)
from ai_service.capabilities.assistant.source_quotes import (
    QuotedRequirementDraft,
    quote_span,
)
from ai_service.capabilities.assistant.stateful_contracts import Contract
from ai_service.capabilities.pc_builder.schemas import UseCaseProfile

from .actions import (
    ActionKind,
    FinalAnswerAction,
    FlexibleDecision,
    LookupField,
    ProposeRequirementsAction,
    RepairFeedback,
    RespondAction,
)
from .contracts import (
    AnswerCandidate,
    ToolCall,
    ToolContext,
    ToolName,
    ToolRecord,
    result_web_pages,
)
from .model_contracts import (
    EvidenceSubmissionInput,
    RequirementProposalInput,
    ResultSubmissionInput,
)
from .submissions import (
    catalog_choices,
    derive_final_action,
    matches_lookup,
    resolve_result_selection,
    selected_answer,
)
from .tools import matches_source_content, project_current_tools


class ControlName(StrEnum):
    PROPOSE_REQUIREMENTS = "propose_requirements"
    ASK_CLARIFICATION = "ask_clarification"
    SUBMIT_RESULT = "submit_result"


class ClarificationRequestInput(Contract):
    """Request a missing field. The application renders the question."""

    field: LookupField


CONTROL_SCHEMAS: dict[ControlName, type[Contract]] = {
    ControlName.PROPOSE_REQUIREMENTS: RequirementProposalInput,
    ControlName.ASK_CLARIFICATION: ClarificationRequestInput,
    ControlName.SUBMIT_RESULT: ResultSubmissionInput,
}
CONTROL_ACTIONS = {
    ControlName.PROPOSE_REQUIREMENTS: ActionKind.PROPOSE_REQUIREMENTS,
    ControlName.ASK_CLARIFICATION: ActionKind.RESPOND,
    ControlName.SUBMIT_RESULT: ActionKind.FINAL_ANSWER,
}


def control_input(name: ControlName, records: list[ToolRecord]) -> type[Contract]:
    if name == ControlName.SUBMIT_RESULT and not any(
        row.result
        and any(
            page.status == WebPageReadStatus.READABLE
            for page in result_web_pages(row.result.result)
        )
        for row in records
    ):
        return EvidenceSubmissionInput
    return CONTROL_SCHEMAS[name]


CONTROL_DESCRIPTIONS = {
    ControlName.PROPOSE_REQUIREMENTS: (
        "Extract ONLY whole-PC build/modification requirements (never standalone shopping) with verbatim `quote`. "
        "Call ALONE. Set `continuation_task_id=pending.task_message_id` only when answering a pending build. "
        'Goals (target="GOAL"): '
        'SETUP.budget (LTE, VND); '
        'WORKLOAD.use_case in ['
        + ", ".join(profile.value for profile in UseCaseProfile)
        + "] (never guess); "
        'SETUP.objective in [PERFORMANCE, BALANCED, UPGRADE_FRIENDLY]. '
        'Parts/accessories (target="REQUIREMENT"; owned="RESOURCE"): numeric+unit (GB/TB/W); '
        'operator="NEQ" excludes or swaps saved_build slot (predicate="identity", value="CURRENT"). '
        "Call first to edit saved_build; copy existing `target_id` when updating/clearing."
    ),
    ControlName.ASK_CLARIFICATION: (
        "Ask for a missing OS and version (driver lookup) or the full device model (a lookup about "
        "one component) before searching. The application renders the question. Never guess either."
    ),
    ControlName.SUBMIT_RESULT: (
        "For an unresolved lookup, select its call ID in calls without citing unrelated products. "
        "Submit final verified answers with supporting evidence citations (refs/build_ref/calls) "
        "for the products/sources actually relevant to your answer after research or catalog lookup. "
        "One comparison is one result covering all selected products. "
        "ALWAYS provide a clear, helpful user-facing consultation in clean Markdown in `explanation` "
        "(directly answer the user, explain why recommended items fit, compare verified differences/tradeoffs "
        "only across compatible units, state data limits instead of speculating features from price, "
        "quote each product's exact catalog price directly, and mention products naturally by exact catalog name so the UI "
        "links them; never emit HTML tags, raw internal field names, bare price lists, or raw URLs). "
        "For web/research sources, prefer passing returned passage refs like 'web:...#p1' directly in `refs` "
        "(the server attaches the exact source excerpt automatically); `quotes` is only needed for custom verbatim substrings."
    ),
}


def _single_lookup_scope(context: ToolContext) -> bool:
    """No task, or exactly one answer task: a missing input blocks one lookup, never several."""
    tasks = context.completion_requirements
    return not tasks or (len(tasks) == 1 and tasks[0].kind == "ANSWER")


def allowed_controls(
    records: list[ToolRecord],
    context: ToolContext | None,
    repair: RepairFeedback | None,
    message: str = "",
) -> tuple[ControlName, ...]:
    controls = []
    # A missing lookup field is a typed request the model makes itself; offering it needs no
    # reading of the user wording. It is only offered before any tool ran, for at most one task.
    if (
        context
        and not records
        and context.execution_allowed
        and context.read_catalog_allowed
        and not context.read_only_turn
        and _single_lookup_scope(context)
    ):
        controls.append(ControlName.ASK_CLARIFICATION)
    # Eligibility to propose is not authority: a proposal is staged for confirmation unless
    # the turn also holds direct authority (see FlexiblePublicationInput.build_mutation_allowed).
    # The flag is set from the route by the graph (never from wording).
    can_propose_build = (
        context is not None
        and (
            context.execution_allowed
            and context.read_catalog_allowed
            and not context.read_only_turn
            and (
                context.build_mutation_allowed
                or context.pending_build_continuation_available
                or context.build_proposal_allowed
            )
            and (
                context.pending is None
                or (
                    context.pending.proposal is None
                    and context.pending.resolution is None
                    and context.pending.task_selection is None
                )
            )
        )
    )
    if can_propose_build:
        controls.append(ControlName.PROPOSE_REQUIREMENTS)
    if records or (context and context.saved_build):
        controls.append(ControlName.SUBMIT_RESULT)
    if repair:
        controls = [
            name
            for name in controls
            if CONTROL_ACTIONS[name] in repair.allowed_next_actions
        ]
    if context is not None and context.offered_controls is not None:
        controls = [name for name in controls if name in context.offered_controls]
    return tuple(controls)


def _quote_exists_in(text: str, quote: str) -> bool:
    try:
        quote_span(text, quote, allow_repeated=True)
    except ValueError:
        return False
    return True


def _bind_proposal_draft(
    quoted_draft: QuotedRequirementDraft,
    message: str,
    source_text: str | None,
    context: ToolContext | None,
) -> tuple[RequirementDraft, str | None]:
    # Echoing the latest message carries the same authority as omitting source_text.
    if source_text is not None and source_text != message:
        return quoted_draft.bind(source_text, allow_repeated=True), source_text
    try:
        return quoted_draft.bind(message, allow_repeated=True), None
    except ValueError as exc:
        if (
            str(exc) != "Source quote not found"
            or context is None
            or not context.history
        ):
            raise
        remaining_missing: list[str] = []
        for item in quoted_draft.items:
            try:
                quote_span(message, item.quote, allow_repeated=True)
            except ValueError as item_exc:
                if str(item_exc) == "Source quote not found":
                    remaining_missing.append(item.quote)
        if not remaining_missing:
            raise
        matched_reversed: list[str] = []
        unresolved = list(remaining_missing)
        for turn in reversed(context.history):
            prior_text = turn.user_text.strip()
            if (
                not prior_text
                or prior_text == message.strip()
                or prior_text in matched_reversed
            ):
                continue
            still_unresolved = [
                quote for quote in unresolved if not _quote_exists_in(prior_text, quote)
            ]
            if len(still_unresolved) < len(unresolved):
                matched_reversed.append(prior_text)
                unresolved = still_unresolved
                if not unresolved:
                    break
        if unresolved or not matched_reversed:
            raise
        combined = "\n".join([*reversed(matched_reversed), message])
        if len(combined) > 4000:
            raise
        return quoted_draft.bind(combined, allow_repeated=True), combined


def normalize_control(
    call: ToolCall,
    records: list[ToolRecord],
    message: str,
    context: ToolContext | None = None,
) -> FlexibleDecision:
    name = ControlName(call.name)
    if name == ControlName.PROPOSE_REQUIREMENTS:
        quoted = RequirementProposalInput.model_validate(call.arguments)
        draft, bound_source_text = _bind_proposal_draft(
            quoted.quoted(), message, quoted.source_text, context
        )
        effective_source = bound_source_text or message
        # If the model guessed a unit on a unitless quote (e.g. "RAM 32" -> 32 GB),
        # keep it unresolved so the user gets an interactive unit prompt instead of
        # a QUANTITY_EVIDENCE_MISMATCH failure.
        for item in draft.items:
            if (
                isinstance(item.value, QuantityValue)
                and unresolved_amount(effective_source[item.start : item.end])
                == item.value.amount
            ):
                item.value = UnresolvedQuantityValue(amount=item.value.amount)
        # Existing IDs are globally unique; their trusted collection determines
        # scope, even when the provider repeats the default REQUIREMENT target.
        if context is not None:
            for item in draft.items:
                if item.target_id in context.requirements.goals:
                    item.target = "GOAL"
                elif item.target_id in context.requirements.requirements:
                    item.target = "REQUIREMENT"
                elif (
                    item.operation == "SET"
                    and item.target_id is not None
                    and item.target_id not in context.requirements.available_resources
                    and context.saved_build is not None
                    and any(
                        part.variant_id == item.target_id
                        for part in context.saved_build.snapshot.parts
                    )
                ):
                    item.target_id = None
        action = ProposeRequirementsAction(
            draft=draft,
            source_text=bound_source_text,
            continuation_task_id=quoted.continuation_task_id,
        )
        return FlexibleDecision(action=action, control_call=call)
    if name == ControlName.ASK_CLARIFICATION:
        from .dialogue import lookup_clarification

        request = ClarificationRequestInput.model_validate(call.arguments)
        if not context or records or not _single_lookup_scope(context):
            raise ValueError("No such missing lookup field")
        return FlexibleDecision(action=lookup_clarification(request.field), control_call=call)
    return submission_decision(call.arguments, records, context, call)


def submission_decision(
    arguments: object, records: list[ToolRecord], context: ToolContext | None,
    call: ToolCall | None = None,
) -> FlexibleDecision:
    """Both native and constrained responses enter the same validation path."""
    validated = control_input(ControlName.SUBMIT_RESULT, records).model_validate(arguments)
    submitted = ResultSubmissionInput.model_validate(
        validated.model_dump(exclude_unset=True)
    ).submission()
    if (context and context.task_message and len(submitted.results) == 1
            and all(task.kind == "ANSWER" for task in context.completion_requirements)):
        for selection in submitted.results:
            _, selected = resolve_result_selection(selection, records, context=context)
            for row in selected:
                if row.call.name != ToolName.SEARCH_CATALOG or not row.result:
                    continue
                if not row.result.evidence_refs and not matches_lookup(context.task_message, row):
                    raise ValueError("Search does not identify the requested product")
            # A lookup ID need not endorse every approximate catalog match.
            # Only an explicit selection may take this path. Discard model prose.
            if (
                selection.task_index == 0 and len(selected) == 1
                and selection.supporting_tool_call_ids == [selected[0].call.call_id]
                and selected[0].result and selected[0].result.evidence_refs
                and not (selection.evidence_refs or selection.explanation_evidence_refs
                         or selection.build_ref or selection.web_excerpts or selection.review)
                and any(
                    choice.call_id == selected[0].call.call_id and choice.ref is None
                    for choice in catalog_choices(records, context, context.task_message)
                )
            ):
                return FlexibleDecision(
                    action=FinalAnswerAction(
                        outcome="INSUFFICIENT_EVIDENCE",
                        answer=AnswerCandidate(text="INSUFFICIENT_EVIDENCE"),
                        supporting_tool_call_ids=selection.supporting_tool_call_ids,
                    ),
                    control_call=call,
                )
    if (
        context
        and context.execution_allowed
        and context.read_catalog_allowed
        and any(
            item.web_excerpts for item in submitted.results
        )
    ):
        current = project_current_tools(records, context)
        for selection in submitted.results:
            if not selection.web_excerpts:
                continue
            pages = {
                page.evidence_ref: page
                for row in current
                if row.result
                and row.result.status == "COMPLETED"
                and row.result.constraints_revision == context.requirements.revision
                and (
                    not selection.supporting_tool_call_ids
                    or row.call.call_id in selection.supporting_tool_call_ids
                )
                for page in result_web_pages(row.result.result)
                if page.status == WebPageReadStatus.READABLE
                and page.evidence_ref in row.result.evidence_refs
            }
            if all(
                excerpt.evidence_ref in pages
                and matches_source_content(
                    excerpt.quote, pages[excerpt.evidence_ref].content or ""
                )
                for excerpt in selection.web_excerpts
            ):
                quoted_refs = {excerpt.evidence_ref for excerpt in selection.web_excerpts}
                if not selection.evidence_refs:
                    selection.evidence_refs = list(dict.fromkeys(
                        excerpt.evidence_ref for excerpt in selection.web_excerpts
                    ))
                if quoted_refs <= set(selection.evidence_refs):
                    # The server renders canonical citations. Unknown URLs still
                    # reach the existing rejection path.
                    for ref in quoted_refs:
                        url = pages[ref].final_url
                        if url:
                            link = re.compile(r"\[([^\]\n]+)\]\(" + re.escape(url) + r"\)")
                            selection.text = link.sub(r"\1", selection.text)
                            if selection.explanation:
                                selection.explanation = link.sub(r"\1", selection.explanation)
    if len(submitted.results) == 1 and submitted.results[0].task_index is None:
        selection, rows = resolve_result_selection(
            submitted.results[0], records, context=context
        )
        response = RespondAction.model_validate(selected_answer(selection, rows).model_dump())
        return FlexibleDecision(action=response, control_call=call)
    return FlexibleDecision(
        action=derive_final_action(submitted, records, context=context), control_call=call
    )
