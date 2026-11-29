"""Native control contracts; application transitions are not business tool results."""

from enum import StrEnum

from ai_service.application.ports.web_search import WebPageReadStatus
from ai_service.capabilities.assistant.requirements.contracts import QuantityValue
from ai_service.capabilities.assistant.requirements.diagnostics import CompilationReason
from ai_service.capabilities.assistant.requirements.units import (
    UnresolvedQuantityValue,
    is_standalone_money_amount,
    unresolved_amount,
)
from ai_service.capabilities.assistant.stateful_contracts import Contract
from ai_service.capabilities.pc_builder.schemas import UseCaseProfile

from .actions import (
    ActionKind,
    AskClarificationAction,
    FlexibleDecision,
    ProposeRequirementsAction,
    RepairFeedback,
    RespondAction,
)
from .contracts import ToolCall, ToolContext, ToolRecord, result_web_pages
from .model_contracts import (
    EvidenceSubmissionInput,
    RequirementProposalInput,
    ResultSubmissionInput,
)
from .submissions import derive_final_action, resolve_result_selection, selected_answer

PENDING_SPENDING_CAPS = {
    "budget": CompilationReason.BUDGET_REQUIRED,
    "accessory_budget": CompilationReason.ACCESSORY_BUDGET_REQUIRED,
}


class ControlName(StrEnum):
    PROPOSE_REQUIREMENTS = "propose_requirements"
    ASK_CLARIFICATION = "ask_clarification"
    SUBMIT_RESULT = "submit_result"


class ClarificationRequestInput(Contract):
    """Ask the application to determine which build requirements need input."""


CONTROL_SCHEMAS: dict[ControlName, type[Contract]] = {
    ControlName.PROPOSE_REQUIREMENTS: RequirementProposalInput,
    ControlName.ASK_CLARIFICATION: ClarificationRequestInput,
    ControlName.SUBMIT_RESULT: ResultSubmissionInput,
}
CONTROL_ACTIONS = {
    ControlName.PROPOSE_REQUIREMENTS: ActionKind.PROPOSE_REQUIREMENTS,
    ControlName.ASK_CLARIFICATION: ActionKind.ASK_CLARIFICATION,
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
        "Extract stated requirements once with exact quotes. Numeric value + unit; missing unit stays unresolved. "
        'Budget: subject="SETUP", predicate="budget", target="GOAL", operator="LTE", numeric value in VND. '
        'Workload: subject="WORKLOAD", predicate="use_case", target="GOAL", operator="EQ", value one of '
        + ", ".join(profile.value for profile in UseCaseProfile)
        + '; never guess a profile. RAM/storage: subject="RAM"/"STORAGE", predicate="capacity", numeric value with GB/TB; '
        'SSD/HDD: subject="STORAGE", predicate="media", text value; '
        'PSU wattage: subject="PSU", predicate="wattage", unit="W"; GPU VRAM: subject="GPU", predicate="vram_gb", unit="GB"; '
        "also supports brand, model, socket, ram_type, form_factor, cooler_type, efficiency_rating, modular, chipset, wifi, color, interface. "
        'Use operator="NEQ" to exclude/avoid a brand, model, spec, or use predicate="identity", operator="NEQ", value="CURRENT" '
        "to swap/exclude the current part of that slot in saved_build. "
        "To modify, swap, upgrade, exclude, or add constraints to an existing saved_build, ALWAYS call propose_requirements first; "
        "search_catalog only inspects products and never updates saved_build. "
        "Capacity/hard constraints are HARD; preferences SOFT. Exact identity text resolves through catalog. "
        "Owned uses RESOURCE; paid pins use identity requirements. "
        "If subject/predicate already exists, SET/CLEAR must copy its target_id from context; do not add a second budget. "
        "source_text is only your own suggestion (requires consent)."
    ),
    ControlName.ASK_CLARIFICATION: (
        "Request a server-rendered clarification for the current PC build. "
        "Admit any new requirements from the latest message using propose_requirements first. "
        "Use plain text for ordinary clarifying questions about other topics."
    ),
    ControlName.SUBMIT_RESULT: (
        "Submit final verified answers with supporting evidence citations (refs/build_ref/calls) "
        "after research or catalog lookup. One comparison is one result covering all selected products. "
        "ALWAYS provide a clear, helpful user-facing consultation in `explanation` (directly answer the user, "
        "explain why recommended items fit, compare key differences/tradeoffs, and mention products naturally "
        "by exact catalog name so the UI links them; do not dump a bare product/price list because the UI "
        "renders verified product cards and build tables automatically; never invent URLs, prices, or specs). "
        "Use `quotes` for exact web excerpts."
    ),
}


def allowed_controls(
    records: list[ToolRecord],
    context: ToolContext | None,
    repair: RepairFeedback | None,
) -> tuple[ControlName, ...]:
    controls = []
    if (context is None or not context.read_only_turn) and (
        context is None or context.pending is None or context.pending.proposal is None
    ):
        controls.append(ControlName.PROPOSE_REQUIREMENTS)
    if records or (context and context.saved_build):
        controls.append(ControlName.SUBMIT_RESULT)
    if repair:
        controls = [
            name
            for name in controls
            if CONTROL_ACTIONS[name] in repair.allowed_next_actions
        ]
    return tuple(controls)


def normalize_control(
    call: ToolCall,
    records: list[ToolRecord],
    message: str,
    context: ToolContext | None = None,
) -> FlexibleDecision:
    name = ControlName(call.name)
    if name == ControlName.PROPOSE_REQUIREMENTS:
        quoted = RequirementProposalInput.model_validate(call.arguments)
        source_text = quoted.source_text or message
        draft = quoted.quoted().bind(source_text)
        # If the model guessed a unit on a unitless quote (e.g. "RAM 32" -> 32 GB),
        # keep it unresolved so the user gets an interactive unit prompt instead of
        # a QUANTITY_EVIDENCE_MISMATCH failure.
        for item in draft.items:
            if (
                isinstance(item.value, QuantityValue)
                and unresolved_amount(source_text[item.start : item.end])
                == item.value.amount
            ):
                item.value = UnresolvedQuantityValue(amount=item.value.amount)
        # Existing IDs are globally unique; their trusted collection determines
        # scope, even when the provider repeats the default REQUIREMENT target.
        if context is not None:
            standalone_money = (
                quoted.source_text is None and is_standalone_money_amount(message)
            )
            # A bare amount answers either the server's pending spending-cap question
            # or a plain-text budget question when no budget has been admitted yet.
            pending_cap = (
                set(context.pending.missing_fields)
                if context.pending and standalone_money
                else set()
            )
            has_budget = any(
                row.subject == "SETUP" and row.predicate == "budget"
                for row in (
                    *context.requirements.goals.values(),
                    *context.requirements.requirements.values(),
                )
            )
            for item in draft.items:
                if (
                    item.subject == "SETUP"
                    and item.operation == "SET"
                    and item.operator == "EQ"
                    and (
                        PENDING_SPENDING_CAPS.get(item.predicate) in pending_cap
                        or (
                            standalone_money
                            and context.pending is None
                            and item.predicate == "budget"
                            and not has_budget
                        )
                    )
                ):
                    item.operator = "LTE"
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
            source_text=quoted.source_text,
        )
        return FlexibleDecision(action=action, control_call=call)
    if name == ControlName.ASK_CLARIFICATION:
        question = AskClarificationAction.model_validate(call.arguments)
        return FlexibleDecision(action=question, control_call=call)
    validated = control_input(name, records).model_validate(call.arguments)
    submitted = ResultSubmissionInput.model_validate(
        validated.model_dump()
    ).submission()
    if len(submitted.results) == 1 and submitted.results[0].task_index is None:
        selection, _ = resolve_result_selection(submitted.results[0], records)
        response = RespondAction.model_validate(selected_answer(selection).model_dump())
        return FlexibleDecision(action=response, control_call=call)
    return FlexibleDecision(
        action=derive_final_action(submitted, records), control_call=call
    )
