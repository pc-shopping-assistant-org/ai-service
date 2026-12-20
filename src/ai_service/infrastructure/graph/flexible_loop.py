"""Core ReAct loop nodes (prepare, agent, validate, execute, resolve) for the flexible graph."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Collection
from dataclasses import dataclass
from typing import Any

from pydantic import JsonValue, ValidationError

from ai_service.application.activity import ActivitySink
from ai_service.application.call_attempts import AttemptBoundary, AttemptKind
from ai_service.application.ports.web_search import WebPageReadStatus
from ai_service.capabilities.assistant.provenance import canonical_hash
from ai_service.capabilities.assistant.public_contracts import AgentActivityStage
from ai_service.capabilities.assistant.react.action_policy import (
    ActionOffer,
    RequestIntent,
    TurnRoute,
    can_stage_requirements,
    catalog_feedback,
    relevant_offer,
    required_read,
)
from ai_service.capabilities.assistant.react.actions import (
    ActionKind,
    AskClarificationAction,
    CallToolAction,
    CallToolsAction,
    FinalAnswerAction,
    FlexibleDecision,
    ProposeRequirementsAction,
    RepairFeedback,
    RespondAction,
    SubmissionReason,
    action_calls,
    decode_flexible_decision,
)
from ai_service.capabilities.assistant.react.build_clarification import (
    build_clarification,
    unsupported_in,
    unsupported_limitation,
    unsupported_repair_hints,
    unsupported_requirements,
)
from ai_service.capabilities.assistant.react.contracts import (
    TOOL_SCHEMAS,
    AnswerCandidate,
    BuildResult,
    CatalogResult,
    ComparisonResult,
    DetailsResult,
    ReadWebPageResult,
    ResearchResult,
    SearchCatalogArgs,
    ToolCall,
    ToolContext,
    ToolError,
    ToolName,
    ToolRecord,
    ToolResult,
    result_web_pages,
)
from ai_service.capabilities.assistant.react.control_actions import (
    ControlName,
    allowed_controls,
)
from ai_service.capabilities.assistant.react.dialogue import validate_response
from ai_service.capabilities.assistant.react.evidence_requirements import (
    catalog_lookup_verifies_nothing,
    evidence_needs,
    ledger_supports_evidence_needs,
    needs_catalog,
    non_claim,
    recovery_read_tools,
    rejected_claim_hint,
)
from ai_service.capabilities.assistant.react.outcomes import (
    AnswerValidationError,
    InvalidTaskAnswer,
    validate_final_answer,
)
from ai_service.capabilities.assistant.react.phases import ReActPhase
from ai_service.capabilities.assistant.react.proposal_resolution import (
    resolve_requirement_proposal,
)
from ai_service.capabilities.assistant.react.route_tasks import (
    continues_pending,
    items_outside_build,
)
from ai_service.capabilities.assistant.react.submission_normalization import (
    grounded_submission_candidate,
)
from ai_service.capabilities.assistant.react.submissions import (
    ResultSelection,
    SubmitResults,
    catalog_choices,
    derive_final_action,
    evidence_requirements,
    is_negative_lookup_result,
    is_unavailable_tool_result,
    is_unresolved_lookup_result,
)
from ai_service.capabilities.assistant.react.task_resolution import TaskResolution
from ai_service.capabilities.assistant.react.tools import (
    ToolDispatcher,
    allowed_tools,
    call_hash,
    project_current_tools,
)
from ai_service.capabilities.assistant.requirements.catalog_policy import (
    build_needs_catalog,
    draft_needs_catalog,
)
from ai_service.capabilities.assistant.requirements.compiler import (
    BUDGET_OPERATORS,
    compile_requirements,
)
from ai_service.capabilities.assistant.requirements.contracts import (
    QuantityValue,
    TextValue,
)
from ai_service.capabilities.assistant.requirements.pending_resolution import (
    PendingResolution,
)
from ai_service.capabilities.assistant.requirements.resolver import DraftItem
from ai_service.capabilities.assistant.requirements.tasks import (
    TaskDraftBatch,
    validate_requirement_build_spans,
)
from ai_service.capabilities.assistant.requirements.units import verify_quantity
from ai_service.capabilities.assistant.requirements.user_admission import (
    UserRequirementReceipt,
    apply_user_receipt,
)
from ai_service.capabilities.pc_builder.schemas import UseCaseProfile
from ai_service.config.enums import RoutingMode
from ai_service.infrastructure.action_observability import observe_action
from ai_service.infrastructure.graph.flexible_state import (
    FLEXIBLE_GRAPH_VERSION,
    AsyncNode,
    FlexibleModel,
    FlexibleRuntime,
    FlexibleState,
)
from ai_service.infrastructure.graph.tool_batches import execute_tool_batch

_CORE_BUILD_SUBJECTS = frozenset({"SETUP", "WORKLOAD"})
_VALID_USE_CASE_PROFILES = frozenset(profile.value for profile in UseCaseProfile)
_MODEL_DRAFTING_PENDING_REASONS = frozenset(
    {
        "IDENTITY_SEMANTICS_REQUIRED",
        "QUANTITY_EVIDENCE_AMBIGUOUS",
        "QUANTITY_EVIDENCE_MISMATCH",
        "REPLACEMENT_TARGET_REQUIRED",
    }
)
logger = logging.getLogger(__name__)


def _budget_repair_hint(
    index: int, item: DraftItem, source: str, quantity_reason: str
) -> str:
    value = item.value
    assert isinstance(value, QuantityValue)
    quote = source[item.start : item.end]
    hint = (
        f"propose_requirements.item[{index}] SETUP.budget {item.operator} "
        f"{value.amount} {value.unit}, quote={quote[:160]!r}, "
        f"quantity evidence={quantity_reason}. "
        f"Supported operators: {', '.join(BUDGET_OPERATORS)}."
    )
    if item.operator not in BUDGET_OPERATORS:
        return (
            f"{hint} Keep the user's lower bound when stated. Ask whether a spending "
            "cap is sufficient if the requested bound is unsupported."
        )
    return f"{hint} Copy the exact quote that supports the proposed amount and unit."


def lookup_recovery(
    transcript: list[ToolRecord],
    context: ToolContext,
    message: str,
) -> frozenset[ToolName] | None:
    """What an offered lookup that answered with nothing may open next.

    Typed signals only: a completed lookup with no result, or an adapter that was unavailable
    (a rejected or malformed call is a submission problem, not a missing source). Nothing opens
    (an empty set) when evidence already supports every request of the turn (for instance from a
    sibling call of the same batch) or when the validator would not accept store evidence for
    what is still open, as with an official-source request: a tool the validator rejects is not
    a way out. None means the selective set is spent (see `recovery_read_tools`).
    """
    results = [row.result for row in transcript if row.result is not None]
    if not any(is_unresolved_lookup_result(result) for result in results):
        return frozenset()
    return recovery_read_tools(message, context, transcript)


def recovery_tools(
    eligible: tuple[ToolName, ...],
    relevant: Collection[ToolName],
    opened: frozenset[ToolName] | None,
) -> tuple[tuple[ToolName, ...], str]:
    """The recovery offer: the routed lane plus the tools that can settle the open evidence.

    Every eligible read opens instead when the open set is undetermined (spent) or adds nothing
    the route had not already offered, so recovery can never be narrower than the model needs.
    """
    if opened is not None:
        selective = tuple(name for name in eligible if name in relevant or name in opened)
        if set(selective) - set(relevant):
            return selective, "unresolved_lookup"
    return tuple(eligible), "unresolved_lookup_broad"


@dataclass(frozen=True, slots=True)
class LoopNodes:
    prepare_agent: AsyncNode
    agent: AsyncNode
    validate: AsyncNode
    execute: AsyncNode
    resolve: AsyncNode


def build_loop_nodes(
    runtime: FlexibleRuntime,
    *,
    model: FlexibleModel,
    dispatcher: ToolDispatcher,
    attempts: AttemptBoundary,
    activity_sink: ActivitySink | None = None,
    resolve_eagerly: Callable[[FlexibleState], Awaitable[TaskResolution]] | None = None,
) -> LoopNodes:
    def emit_activity(
        stage: AgentActivityStage,
        tool: str | None = None,
        detail: str | None = None,
    ) -> None:
        if activity_sink is not None:
            activity_sink(stage, tool, detail)

    def evidence_message(state: FlexibleState) -> str:
        if runtime.publication:
            return runtime.publication.evidence_message(side_read=state.get("side_read", False))
        return state["message"]

    def _canonical_build_fallback(state: FlexibleState) -> FlexibleState | None:
        if state.get("requirement_admission_pending") or runtime.unresolved_tasks(
            state
        ):
            return None
        ctx = runtime.current(state)
        if not ctx.completion_requirements or not all(
            task.kind == "BUILD" for task in ctx.completion_requirements
        ):
            return None
        entries = runtime.records(state)
        transcript = project_current_tools(entries, ctx)
        build_entry: ToolRecord | None = None
        build_result: ToolResult | None = None
        build_payload: BuildResult | None = None
        for entry in reversed(transcript):
            res = entry.result
            if (
                res is not None
                and res.status == "COMPLETED"
                and res.constraints_revision == ctx.requirements.revision
                and isinstance(res.result, BuildResult)
                and res.result.receipt.outcome == "BUILT"
                and res.result.receipt.build is not None
            ):
                build_entry = entry
                build_result = res
                build_payload = res.result
                break
        if build_entry is None or build_result is None or build_payload is None:
            return None
        fallback_action = FinalAnswerAction(
            outcome="BUILT",
            answer=AnswerCandidate(
                text="BUILT",
                evidence_refs=list(build_result.evidence_refs),
                build_ref=build_payload.build_ref,
                explanation=None,
            ),
            supporting_tool_call_ids=[build_entry.call.call_id],
        )
        try:
            answer = validate_final_answer(
                fallback_action,
                [entry.result for entry in transcript if entry.result],
                ctx,
                ctx.completion_requirements,
                dispatcher.service,
                user_message=evidence_message(state),
                records=transcript,
            )
        except (ValueError, InvalidTaskAnswer):
            return None
        logger.warning(
            "[%s] react.repair_exhausted_canonical_build_fallback build_ref=%s repairs=%s/%s",
            str(ctx.run_id)[:8],
            build_payload.build_ref,
            state.get("repairs", 0),
            runtime.limits.max_repairs,
        )
        return runtime.bounded(
            state,
            {
                "decision": FlexibleDecision(action=fallback_action).model_dump(
                    mode="json"
                ),
                "answer": answer.model_dump(mode="json"),
                "repair_feedback": None,
                "phase": ReActPhase.READY_TO_PUBLISH.code,
            },
        )

    def _unresolved_lookup_fallback(state: FlexibleState) -> FlexibleState | None:
        """Publish what the lookups already prove when a refused answer cannot improve.

        The honest outcome is the one the model could have submitted itself: the calls whose
        typed result is empty or unavailable, cited for a single requested task and checked by
        the same validator. Anything else (several tasks, partial research, no such call)
        publishes nothing here.
        """
        if (
            state.get("requirement_admission_pending")
            or runtime.unresolved_tasks(state)
            or len(runtime.current(state).completion_requirements) > 1
        ):
            return None
        ctx = runtime.current(state)
        transcript = project_current_tools(runtime.records(state), ctx)
        calls = [
            entry.call.call_id
            for entry in transcript
            if entry.result is not None
            and entry.result.constraints_revision == ctx.requirements.revision
            and (
                is_negative_lookup_result(entry.result)
                or is_unavailable_tool_result(entry.result)
            )
        ] or [
            # Only when no lookup is empty or unavailable: products came back but the server
            # finds that none of them verifies the request (the validator's own check).
            entry.call.call_id
            for entry in transcript
            if entry.result is not None
            and catalog_lookup_verifies_nothing(entry.result, ctx, evidence_message(state))
        ]
        if not calls:
            return None
        try:
            action = derive_final_action(
                SubmitResults(
                    results=[
                        # Placeholder only: an unresolved answer's text is the validator's own.
                        ResultSelection(
                            text="INSUFFICIENT_EVIDENCE",
                            supporting_tool_call_ids=calls[:20],
                        )
                    ]
                ),
                transcript,
                context=ctx,
            )
            answer = validate_final_answer(
                action,
                [entry.result for entry in transcript if entry.result],
                ctx,
                ctx.completion_requirements,
                dispatcher.service,
                user_message=evidence_message(state),
                records=transcript,
            )
        except (ValueError, InvalidTaskAnswer) as exc:
            logger.info(
                "[%s] react.unresolved_lookup_fallback_declined calls=%s reason=%s",
                str(ctx.run_id)[:8],
                calls[:8],
                str(exc)[:160],
            )
            return None
        logger.warning(
            "[%s] react.repair_stalled_unresolved_lookup_fallback calls=%s repairs=%s/%s",
            str(ctx.run_id)[:8],
            calls[:8],
            state.get("repairs", 0),
            runtime.limits.max_repairs,
        )
        return runtime.bounded(
            state,
            {
                "decision": FlexibleDecision(action=action).model_dump(mode="json"),
                "answer": answer.model_dump(mode="json"),
                "repair_feedback": None,
                "phase": ReActPhase.READY_TO_PUBLISH.code,
            },
        )

    def repair_or_fallback(
        state: FlexibleState,
        code: Any,
        missing: list[str] | None = None,
        *,
        task_indices: list[int] | None = None,
        reason: SubmissionReason | None = None,
        next_actions: list[ActionKind] | None = None,
        cause: str | None = None,
    ) -> FlexibleState:
        stalled = runtime.stalled(
            state, code, missing,
            task_indices=task_indices, reason=reason, next_actions=next_actions,
        )
        if stalled or state.get("repairs", 0) >= runtime.limits.max_repairs:
            fallback = (
                _canonical_build_fallback(state)
                or _unresolved_lookup_fallback(state)
            )
            if fallback is not None:
                return fallback
        return runtime.repair(
            state,
            code,
            missing,
            task_indices=task_indices,
            reason=reason,
            next_actions=next_actions,
            cause=cause,
        )

    def ask_unsupported(state: FlexibleState) -> FlexibleState:
        """Reply to the unsupported-requirement repair was not a faithful re-proposal.

        Only that specific failure ends here; every other validation error keeps
        its own repair feedback. The user's original requirements stay accepted.
        """
        pending = state["unsupported_repair"]
        assert pending is not None
        question = AskClarificationAction.model_validate(pending["question"])
        update = wait_for_build_input(state, question)
        update.update({
                "unsupported_repair": None,
                "working_requirements": pending["requirements"],
                "user_receipts": [*state.get("user_receipts", []), pending["receipt"]],
                "requirement_admission_pending": False,
        })
        return runtime.acknowledge_control(state, update)

    def promote_plain_text(
        state: FlexibleState,
        text: str,
        transcript: list[ToolRecord],
        ctx: ToolContext,
        offer: ActionOffer | None,
        *,
        missing_lookup: bool = False,
    ) -> FlexibleState | None:
        """Single plain-text path: eligibility first, then grounded derivation."""
        feedback = (
            RepairFeedback.model_validate(state["repair_feedback"])
            if state.get("repair_feedback")
            else None
        )
        if ControlName.SUBMIT_RESULT not in allowed_controls(
            transcript, ctx, feedback
        ) or (offer and ControlName.SUBMIT_RESULT not in offer.controls):
            return None
        final = grounded_submission_candidate(
            text, transcript, ctx, missing_lookup=missing_lookup
        )
        if final is None:
            return None
        observe_action("plain_text_normalized", missing_lookup=missing_lookup)
        return {"decision": FlexibleDecision(action=final).model_dump(mode="json")}

    def wait_for_build_input(
        state: FlexibleState,
        question: AskClarificationAction,
        decision: FlexibleDecision | None = None,
    ) -> FlexibleState:
        resolved = (
            decision.model_copy(update={"action": question})
            if decision is not None
            else FlexibleDecision(action=question)
        )
        return runtime.bounded(
            state,
            {
                "decision": resolved.model_dump(mode="json"),
                "clarification": question.model_dump(mode="json"),
                "repair_feedback": None,
                "phase": ReActPhase.WAITING_INPUT.code,
            },
        )

    async def unresolved_for_asking(
        state: FlexibleState, ctx: ToolContext
    ) -> tuple[FlexibleState, list[str]]:
        """Open task items. A comparison named in words is looked up only now, because the
        agent needs the user to choose; the lookup is the complete, backend-grounded set."""
        fields = runtime.unresolved_tasks(state)
        if (
            fields
            or resolve_eagerly is None
            or not any(task.subjects for task in ctx.completion_requirements)
        ):
            return {}, fields
        looked_up = await resolve_eagerly(state)
        update: FlexibleState = {"task_resolution": looked_up.model_dump(mode="json")}
        return update, sorted({item.reason for item in looked_up.pending})

    async def prepare_agent(state: FlexibleState) -> FlexibleState:
        if (
            runtime.publication
            and runtime.publication.dialogue_continuation
            and state.get("phase") != ReActPhase.REQUIREMENTS_UNCHANGED.code
            and (runtime.current(state).requirements == runtime.trusted.requirements)
        ):
            return {}
        if state.get("phase") == ReActPhase.DECIDED.code:
            return {}
        ctx = runtime.current(state)
        tasks_for_turn = runtime.registered_tasks(state)
        entries = runtime.records(state)
        run_entries = [entry for entry in entries if entry.origin_run_id == ctx.run_id]
        decision_action = (
            decode_flexible_decision(state["decision"]).action
            if state.get("decision")
            else None
        )
        proposed_core_build = (
            not tasks_for_turn
            and not run_entries
            and state.get("phase") == ReActPhase.REQUIREMENTS_ACCEPTED.code
            and isinstance(decision_action, ProposeRequirementsAction)
            and any(
                item.subject in _CORE_BUILD_SUBJECTS
                for item in decision_action.draft.items
            )
        )
        confirmed_core_build = (
            not tasks_for_turn
            and not run_entries
            and runtime.publication is not None
            and runtime.publication.confirmation is not None
            and any(
                row.subject in _CORE_BUILD_SUBJECTS
                for row in (
                    *ctx.requirements.goals.values(),
                    *ctx.requirements.requirements.values(),
                )
            )
        )
        build_only_tasks = bool(tasks_for_turn) and all(
            task.kind == "BUILD" for task in tasks_for_turn
        )
        may_build = runtime.may_start_build(state, ctx)
        can_clarify = (
            runtime.has_build_request(state, ctx)
            and ctx.execution_allowed
            and ctx.read_catalog_allowed
            and not state.get("pending_proposal")
            and not state.get("pending_draft")
            and not runtime.unresolved_tasks(state)
            and (
                proposed_core_build
                or confirmed_core_build
                or (
                    build_only_tasks
                    and (
                        state.get("phase")
                        in {
                            ReActPhase.REQUIREMENTS_ACCEPTED.code,
                            ReActPhase.REQUIREMENTS_UNCHANGED.code,
                        }
                        or (
                            runtime.publication is not None
                            and runtime.publication.confirmation is not None
                        )
                    )
                )
            )
        )
        should_build = (
            may_build
            and ctx.execution_allowed
            and ctx.read_catalog_allowed
            and not state.get("pending_proposal")
            and not state.get("pending_draft")
            and not state.get("requirement_admission_pending")
            and build_needs_catalog(ctx.requirements)
            and (
                any(task.kind == "BUILD" for task in tasks_for_turn)
                if tasks_for_turn
                else (
                    ctx.requirements != runtime.trusted.requirements
                    or ctx.saved_build is None
                )
            )
            and not any(
                entry.call.name == ToolName.BUILD_PC
                and entry.origin_run_id == ctx.run_id
                and entry.result is not None
                and entry.result.constraints_revision == ctx.requirements.revision
                for entry in entries
            )
        )
        loaded: FlexibleState = (
            await runtime.load_catalog(state)
            if should_build and not ctx.catalog_ready
            else {}
        )
        merged = state | loaded if loaded else state
        ctx = runtime.current(merged) if loaded else ctx
        compilation = (
            compile_requirements(ctx.requirements, ctx.catalog)
            if should_build and ctx.catalog_ready
            else None
        )
        if not should_build or compilation is None or not compilation.ready:
            if (
                compilation is not None
                and not state.get("unsupported_repair")
                and ctx.execution_allowed
                and ctx.read_catalog_allowed
                and (unsupported := unsupported_in(compilation.mapping))
                and runtime.has_build_request(state, ctx)
                and not runtime.unresolved_tasks(state)
            ):
                return loaded | wait_for_build_input(
                    merged, unsupported_limitation(unsupported)
                )
            if ctx.requirements != runtime.trusted.requirements:
                preflight = (
                    compilation
                    if compilation is not None
                    else compile_requirements(ctx.requirements, ctx.catalog)
                )
                blocked = [
                    f"{m.subject}.{m.predicate}:{m.status.value}:{m.reason.value}"
                    for m in preflight.mapping
                    if m.status != "APPLIED"
                ]
                logger.warning(
                    "[%s] prepare_agent.build_skipped should_build=%s catalog_ready=%s blocked=%s",
                    str(ctx.run_id)[:8],
                    should_build,
                    ctx.catalog_ready,
                    blocked,
                )
            if (
                can_clarify
                and (
                    question := build_clarification(
                        ctx.requirements, ctx.catalog, catalog_ready=ctx.catalog_ready
                    )
                )
                is not None
            ):
                return loaded | wait_for_build_input(merged, question)
            return loaded
        if merged.get("tool_calls", 0) >= runtime.limits.max_tool_calls:
            return loaded
        used = {
            entry.call.call_id for entry in entries if entry.origin_run_id == ctx.run_id
        } | {entry.call.call_id for entry in ctx.control_history}
        call_id = (
            "build" if "build" not in used else f"build_{ctx.requirements.revision}"
        )
        entries.append(
            ToolRecord(
                call=ToolCall(call_id=call_id, name=ToolName.BUILD_PC, arguments={}),
                result=None,
                origin_run_id=ctx.run_id,
                model_step=merged.get("model_calls", 0),
            )
        )
        await execute_tool_batch(
            entries,
            ctx,
            merged.get("model_calls", 0),
            dispatcher,
            attempts,
            runtime.limits,
            activity_sink=activity_sink,
        )
        update: FlexibleState = loaded | {
            "ledger": [item.model_dump(mode="json") for item in entries],
            "tool_calls": merged.get("tool_calls", 0) + 1,
        }
        latest_result = entries[-1].result
        if (
            runtime.publication is not None
            and (not tasks_for_turn or build_only_tasks)
            and latest_result is not None
            and latest_result.status == "COMPLETED"
            and isinstance(latest_result.result, BuildResult)
            and latest_result.result.search_evidence is not None
            and latest_result.result.search_evidence.outcome
            in {"INFEASIBLE", "SEARCH_INCOMPLETE"}
        ):
            search_outcome = latest_result.result.search_evidence.outcome
            update |= {
                "model_offer": None,
                "decision": FlexibleDecision(
                    action=FinalAnswerAction(
                        outcome=search_outcome,
                        answer=AnswerCandidate(
                            text=search_outcome,
                            evidence_refs=list(latest_result.evidence_refs),
                        ),
                        supporting_tool_call_ids=[call_id],
                    )
                ).model_dump(mode="json"),
                "repair_feedback": None,
                "phase": ReActPhase.DECIDED.code,
            }
        return runtime.bounded(merged, update)

    async def agent(state: FlexibleState) -> FlexibleState:
        ctx = runtime.current(state)
        entries = runtime.records(state)
        transcript = project_current_tools(entries, ctx)
        count = state.get("model_calls", 0)
        if count >= runtime.limits.max_model_calls:
            raise ValueError("REACT_MODEL_LIMIT")
        feedback = (
            RepairFeedback.model_validate(state["repair_feedback"])
            if state.get("repair_feedback")
            else None
        )
        policy = runtime.policy(state)
        intents: frozenset[RequestIntent] = frozenset()
        # Why a routed offer became broad, for the trace only (None: not widened here).
        widened: str | None = None
        if policy.mode == RoutingMode.LLM and state.get("turn_route"):
            intents = TurnRoute.model_validate(state["turn_route"]).relevant()
            if continues_pending(state["turn_route"]):
                # The reply answers the open question; what the router called its topic must
                # not hide the control that continues it (authority is decided elsewhere).
                intents = frozenset()
            if feedback and feedback.code == "MISSING_EVIDENCE" and policy.routing_recovery:
                # Independent validation can contradict even a well-formed route.
                # Only widen within this step's hard offer.
                widened = "missing_evidence_recovery" if intents else None
                intents = frozenset()
        # Proactively stop exposing tools once the tool call budget is exhausted, or
        # lock post-build synthesis to build inspection ONLY when explicit turn tasks
        # prove the turn is strictly BUILD-only. Never assume unproven/multi-intent
        # turns are BUILD-only or depend on regex RULE_BASED routing to unlock read tools.
        tasks_for_turn = runtime.registered_tasks(state)
        explicit_build_only = (
            runtime.has_explicit_tasks(state)
            and bool(tasks_for_turn)
            and all(task.kind == "BUILD" for task in tasks_for_turn)
        )
        has_completed_build = any(
            entry.call.name == ToolName.BUILD_PC
            and entry.origin_run_id == ctx.run_id
            and entry.result is not None
            and entry.result.status == "COMPLETED"
            and entry.result.constraints_revision == ctx.requirements.revision
            and isinstance(entry.result.result, BuildResult)
            and entry.result.result.receipt.outcome == "BUILT"
            for entry in entries
        )
        eligible_controls = allowed_controls(transcript, ctx, feedback, state["message"])
        if (
            state.get("unsupported_repair")
            or state.get("tool_calls", 0) >= runtime.limits.max_tool_calls
            or (
                feedback is not None
                and feedback.code == "MIXED_CONTROL_TOOL_BATCH"
                and bool(eligible_controls)
            )
        ):
            exposed: tuple[ToolName, ...] = ()
        elif has_completed_build and explicit_build_only:
            exposed = (
                (ToolName.RESEARCH_PC_BUILD,)
                if ToolName.RESEARCH_PC_BUILD in allowed_tools(ctx, transcript)
                else ()
            )
        else:
            exposed = allowed_tools(ctx, transcript)
        eligible = ActionOffer(
            step=count + 1,
            tools=exposed,
            controls=eligible_controls,
        )
        relevant = relevant_offer(eligible, intents)
        if (policy.mode == RoutingMode.LLM and eligible.tools and not relevant.tools
                and intents != {RequestIntent.GENERAL}):
            relevant = eligible
            widened = "empty_lane" if intents else widened
            intents = frozenset()
        elif (
            policy.mode == RoutingMode.LLM
            and policy.routing_recovery
            and intents
            and set(eligible.tools) - set(relevant.tools)
            and (
                opened := lookup_recovery(
                    transcript,
                    ctx,
                    runtime.publication.request_message
                    if runtime.publication
                    else state["message"],
                )
            )
            != frozenset()
        ):
            # Progressive disclosure: the routed lane found nothing, so this step's offer adds
            # the reads that can settle the evidence still open (every eligible read once that
            # set is spent). Only tools widen; controls keep the route's own gating, so no
            # proposal or mutation path opens here. Derived from the ledger each step, it needs
            # no state and cannot add a model, tool or repair call by itself.
            tools, widened = recovery_tools(eligible.tools, relevant.tools, opened)
            relevant = ActionOffer(step=eligible.step, tools=tools, controls=relevant.controls)
        offered_tools = tuple(
            name
            for name in eligible.tools
            if name in relevant.tools or name == state.get("routing_recovery_tool")
        )
        offer = ActionOffer(
            step=eligible.step,
            tools=offered_tools,
            controls=relevant.controls,
            filtered_tools=tuple(
                name for name in eligible.tools if name not in offered_tools
            ),
        )
        observe_action(
            "action_offer",
            step=offer.step,
            policy_version=policy.version,
            eligible_tools=eligible.tools,
            eligible_controls=eligible.controls,
            tools=offer.tools,
            controls=offer.controls,
            intents=sorted(intents),
            routing_mode=policy.mode.value,
            broad_fallback=policy.mode != RoutingMode.OFF and not intents,
            widened=widened,
        )
        ctx.offered_controls = tuple(name.value for name in offer.controls)
        payload: dict[str, JsonValue] = {
            "message": state["message"],
            "transcript": [r.model_dump(mode="json") for r in transcript],
            "allowed": list(offer.tools),
            "offer": offer.model_dump(mode="json"),
            "policy": policy.model_dump(mode="json"),
            "feedback": feedback.model_dump(mode="json") if feedback else None,
            "context": runtime.context_digest_payload(ctx),
            "graph_version": FLEXIBLE_GRAPH_VERSION,
        }
        emit_activity(AgentActivityStage.THINKING)
        decision = await attempts.invoke(
            AttemptKind.MODEL,
            f"flexible:agent:{count}",
            canonical_hash(payload),
            lambda: model.decide(
                state["message"], transcript, offer.tools, feedback, ctx
            ),
        )
        return runtime.bounded(
            state,
            {
                "model_calls": count + 1,
                "model_offer": offer.model_dump(mode="json"),
                "decision": FlexibleDecision.model_validate(
                    decision.model_dump()
                ).model_dump(mode="json")
                if decision
                else None,
                "last_rejection_reason": getattr(model, "last_rejection_reason", None)
                if decision is None
                else None,
                "last_rejection_code": getattr(model, "last_rejection_code", None)
                if decision is None
                else None,
                "phase": ReActPhase.REGISTER_REQUEST.code
                if decision and decision.registration is not None
                else ReActPhase.DECIDED.code,
            },
        )

    def _propose_authorized(
        state: FlexibleState, ctx: ToolContext, action: ProposeRequirementsAction
    ) -> bool:
        expected_id = runtime.pending_build_continuation_task_id(state, ctx)
        # Staging needs no direct authority; the route only decides whether a build was
        # asked for at all. A bound continuation answers its own pending question.
        return (
            expected_id is not None or ctx.build_proposal_allowed
        ) and can_stage_requirements(
            read_only_turn=ctx.read_only_turn,
            continuation_task_id=action.continuation_task_id,
            expected_continuation_task_id=expected_id,
        )

    def _reject_unauthorized_propose(
        state: FlexibleState, ctx: ToolContext
    ) -> FlexibleState:
        observe_action("action_rejected", reason="BUILD_MUTATION_NOT_AUTHORIZED")
        expected_id = runtime.pending_build_continuation_task_id(state, ctx)
        if expected_id is not None:
            return repair_or_fallback(
                state,
                "INVALID_ACTION",
                [
                    (
                        f"propose_requirements requires continuation_task_id='{expected_id}' "
                        "ONLY when the user is answering the pending PC build clarification; "
                        "for standalone product shopping or another topic, use catalog/research tools or respond directly."
                    )
                ],
                next_actions=[
                    a for a in ActionKind if a != ActionKind.ASK_CLARIFICATION
                ],
            )
        return repair_or_fallback(
            state,
            "INVALID_ACTION",
            [
                (
                    "Use catalog/research for standalone shopping. If a whole PC or saved-build "
                    "change is intended, ask for an explicit build request in a plain reply. "
                    "Do not claim requirements were applied."
                )
            ],
            next_actions=[
                a
                for a in ActionKind
                if a not in {ActionKind.PROPOSE_REQUIREMENTS, ActionKind.ASK_CLARIFICATION}
            ],
        )

    async def validate(state: FlexibleState) -> FlexibleState:
        if state.get("decision") is None:
            if pending := state.get("unsupported_repair"):
                ctx_check = runtime.current(state)
                original_prop = ProposeRequirementsAction.model_validate(
                    pending["receipt"]["proposed"]
                )
                if _propose_authorized(state, ctx_check, original_prop):
                    return ask_unsupported(state)
            reason = state.get("last_rejection_reason")
            rejection_code = state.get("last_rejection_code") or "INVALID_ACTION"
            prev_feedback = (
                RepairFeedback.model_validate(state["repair_feedback"])
                if state.get("repair_feedback")
                else None
            )
            missing_items: list[str] = (
                [reason] if isinstance(reason, str) and reason else []
            )
            if rejection_code == "PLAIN_TEXT_NOT_ALLOWED":
                if prev_feedback and prev_feedback.code in {
                    "MISSING_EVIDENCE",
                    "TASK_INCOMPLETE",
                }:
                    rejection_code = prev_feedback.code
                    for prior_item in prev_feedback.missing_fields:
                        if prior_item not in missing_items:
                            missing_items.append(prior_item)
                else:
                    rejection_code = "INVALID_ACTION"
            return repair_or_fallback(
                state,
                rejection_code,
                missing_items[:6] or None,
                reason=prev_feedback.reason
                if prev_feedback and rejection_code == prev_feedback.code
                else None,
                next_actions=prev_feedback.allowed_next_actions
                if prev_feedback
                and prev_feedback.allowed_next_actions != list(ActionKind)
                else None,
            )
        decision = decode_flexible_decision(state["decision"])
        action = decision.action
        ctx = runtime.current(state)
        if pending := state.get("unsupported_repair"):
            original = ProposeRequirementsAction.model_validate(pending["receipt"]["proposed"])
            if not _propose_authorized(state, ctx, original):
                return _reject_unauthorized_propose(state, ctx)
            if not isinstance(action, ProposeRequirementsAction) or action.source_text:
                return ask_unsupported(state)
            if not _propose_authorized(state, ctx, action):
                return ask_unsupported(state)
            remaining = list(action.draft.items)
            for item in original.draft.items:
                if item in remaining:
                    remaining.remove(item)
                    continue
                if [item.subject, item.predicate] not in pending["unsupported"]:
                    return ask_unsupported(state)
                replacement = next(
                    (
                        candidate
                        for candidate in remaining
                        if candidate.model_copy(
                            update={"subject": item.subject, "predicate": item.predicate}
                        )
                        == item
                    ),
                    None,
                )
                if replacement is None:
                    return ask_unsupported(state)
                remaining.remove(replacement)
            if remaining:
                return ask_unsupported(state)
        entries = runtime.records(state)
        offer = runtime.offer(state)
        control_name = decision.control_call.name if decision.control_call else None
        if decision.structured_submission:
            if control_name or not isinstance(action, FinalAnswerAction):
                return repair_or_fallback(state, "INVALID_ACTION")
            control_name = ControlName.SUBMIT_RESULT
        if control_name:
            controls = allowed_controls(
                project_current_tools(entries, ctx),
                ctx,
                RepairFeedback.model_validate(state["repair_feedback"])
                if state.get("repair_feedback")
                else None,
                message=state["message"],
            )
            if control_name not in controls or (
                offer and control_name not in offer.controls
            ):
                observe_action("action_rejected", reason="CONTROL_NOT_ELIGIBLE")
                return repair_or_fallback(state, "INVALID_ACTION")
        if isinstance(action, ProposeRequirementsAction) and not _propose_authorized(
            state, ctx, action
        ):
            return _reject_unauthorized_propose(state, ctx)
        if decision.control_call and decision.control_call.call_id in {
            entry.call.call_id for entry in entries
        } | {entry.call.call_id for entry in ctx.control_history}:
            return repair_or_fallback(state, "INVALID_ACTION")
        if isinstance(action, (CallToolAction, CallToolsAction)):
            calls = action_calls(action)
            if len(calls) > runtime.limits.max_tool_calls_per_batch:
                return repair_or_fallback(
                    state, "BAD_TOOL_ARGUMENTS", ["max_tool_calls_per_batch"]
                )
            used_tool_calls = state.get("tool_calls", 0)
            if used_tool_calls + len(calls) > runtime.limits.max_tool_calls:
                has_completed_evidence = any(
                    entry.result is not None
                    and entry.result.status == "COMPLETED"
                    and entry.result.evidence_refs
                    for entry in project_current_tools(entries, ctx)
                )
                if (
                    used_tool_calls < runtime.limits.max_tool_calls
                    and has_completed_evidence
                ):
                    return repair_or_fallback(
                        state,
                        "BAD_TOOL_ARGUMENTS",
                        ["tool_call_budget_exceeded"],
                        next_actions=[ActionKind.FINAL_ANSWER, ActionKind.RESPOND],
                    )
                raise ValueError("REACT_TOOL_LIMIT")
            used = {
                entry.call.call_id
                for entry in entries
                if entry.origin_run_id == ctx.run_id
            } | {entry.call.call_id for entry in ctx.control_history}
            if len({call.call_id for call in calls}) != len(calls) or any(
                call.call_id in used for call in calls
            ):
                return repair_or_fallback(state, "INVALID_ACTION")
            transcript = project_current_tools(entries, ctx)
            current_allowed = allowed_tools(ctx, transcript)
            policy = runtime.policy(state)
            routing_tool: ToolName | None = None
            for call in calls:
                error = None
                rejection_reason = None
                try:
                    name = ToolName(call.name)
                except ValueError:
                    error = ToolError.UNKNOWN_TOOL
                else:
                    if name not in current_allowed:
                        error = ToolError.PREREQUISITE_MISSING
                    else:
                        try:
                            TOOL_SCHEMAS[name].model_validate(call.arguments)
                        except ValidationError as exc:
                            error = ToolError.BAD_ARGUMENTS
                            bad_fields = [
                                ".".join(str(part) for part in (e.get("loc") or ()))
                                or str(e.get("type") or "schema")
                                for e in exc.errors(include_url=False, include_input=False)[:6]
                            ]
                            logger.warning(
                                "[%s] tool.bad_arguments tool=%s fields=%s",
                                str(ctx.run_id)[:8],
                                name.value,
                                bad_fields,
                            )
                        else:
                            if offer and name not in offer.tools:
                                error = ToolError.PREREQUISITE_MISSING
                                rejection_reason = "NOT_OFFERED"
                                if (
                                    policy.routing_recovery
                                    and routing_tool is None
                                    and not state.get("routing_recovery_tool")
                                    and name in offer.filtered_tools
                                    and required_read(name, ctx, transcript)
                                ):
                                    routing_tool = name
                rejected = (
                    ToolResult(
                        tool_call_id=call.call_id,
                        tool=call.name,
                        input_hash=call_hash(call, ctx),
                        constraints_revision=ctx.requirements.revision,
                        status="REJECTED",
                        error=error,
                    )
                    if error
                    else None
                )
                if error is not None:
                    observe_action("action_rejected", reason=rejection_reason or error)
                entries.append(
                    ToolRecord(
                        call=call,
                        result=rejected,
                        origin_run_id=ctx.run_id,
                        model_step=state.get("model_calls", 0),
                    )
                )
            repair_update: FlexibleState = {"repair_feedback": None}
            if (
                routing_tool
                and state.get("repairs", 0) < runtime.limits.max_repairs
                and state.get("model_calls", 0) < runtime.limits.max_model_calls
                and used_tool_calls + len(calls) < runtime.limits.max_tool_calls
            ):
                hints = [f"Use {routing_tool.value} for the unresolved lookup."]
                observe_action("routing_recovery", action=routing_tool)
                repair_update = runtime.repair(state, "INVALID_ACTION", hints)
                repair_update["routing_recovery_tool"] = routing_tool.value
            return runtime.bounded(
                state,
                repair_update
                | {
                    "ledger": [entry.model_dump(mode="json") for entry in entries],
                    "tool_calls": state.get("tool_calls", 0) + len(calls),
                    "phase": ReActPhase.TOOL_PENDING.code,
                },
            )
        if isinstance(action, ProposeRequirementsAction):
            return {
                "phase": ReActPhase.RESOLVE_PROPOSAL.code,
                "requirement_admission_pending": (
                    action.source_text is None
                    or state.get("requirement_admission_pending", False)
                ),
            }
        # Registered or BUILD-scoped tasks are validated one by one against their own task, so the
        # whole-message check below would only repeat that work with the other tasks' wording.
        registered_tasks = bool((state.get("task_draft") or {}).get("tasks")) or any(
            task.kind == "BUILD" for task in ctx.completion_requirements
        )
        if (isinstance(action, (RespondAction, FinalAnswerAction)) and not registered_tasks
                and needs_catalog(state["message"], ctx)
                and not (
                    isinstance(action, RespondAction)
                    and (action.clarification_fields or non_claim(action.text))
                )):
            transcript = project_current_tools(entries, ctx)
            refs = (
                action.evidence_refs if isinstance(action, RespondAction)
                else action.answer.evidence_refs
                + [ref for task in action.task_answers for ref in task.answer.evidence_refs]
            )
            if isinstance(action, FinalAnswerAction):
                neg_list: list[str] = []
                if action.outcome in {"INSUFFICIENT_EVIDENCE", "DEPENDENCY_UNAVAILABLE"}:
                    neg_list.extend(action.supporting_tool_call_ids)
                for part in action.task_answers:
                    if part.outcome in {"INSUFFICIENT_EVIDENCE", "DEPENDENCY_UNAVAILABLE"}:
                        neg_list.extend(part.supporting_tool_call_ids)
                negative_calls = tuple(dict.fromkeys(neg_list))
            else:
                negative_calls = ()
            hint = catalog_feedback(
                state["message"], transcript, refs, negative_calls,
                required=True,
            )
            if hint:
                if (
                    isinstance(action, RespondAction)
                    and {n.tool for n in evidence_needs(state["message"], ctx)} == {ToolName.SEARCH_CATALOG}
                    and not any(t.kind != "ANSWER" for t in ctx.completion_requirements)
                    and (
                        not state.get("turn_route")
                        or TurnRoute.model_validate(state["turn_route"]).relevant() == {RequestIntent.SEARCH}
                    )
                    and (choices := catalog_choices(transcript, ctx, state["message"]))
                ):
                    return repair_or_fallback(
                        state, "MISSING_EVIDENCE",
                        [hint if choices[0].ref else "submit_result.calls"],
                        next_actions=[ActionKind.FINAL_ANSWER],
                    )
                return repair_or_fallback(
                    state, "MISSING_EVIDENCE", [hint],
                    next_actions=[ActionKind.CALL_TOOL, ActionKind.CALL_TOOLS, ActionKind.FINAL_ANSWER],
                )
        if isinstance(action, RespondAction):
            continuing = bool(
                runtime.publication
                and runtime.publication.dialogue_continuation
                and ctx.requirements == runtime.trusted.requirements
                and not state.get("user_receipts")
            )
            looked_up, unresolved = await unresolved_for_asking(state, ctx)
            state = state | looked_up
            if unresolved and not continuing:
                if (
                    not runtime.trusted.read_only_turn
                    and not state.get("side_read")
                    and ctx.execution_allowed
                    and ctx.read_catalog_allowed
                    and not state.get("pending_proposal")
                    and not state.get("pending_draft")
                ):
                    return looked_up | wait_for_build_input(
                        state,
                        AskClarificationAction(
                            question="Bạn chọn giúp mình đúng sản phẩm hoặc cấu hình muốn hỏi ở bên dưới để mình tư vấn chính xác nhất nhé!",
                            missing_fields=unresolved,
                        ),
                        decision,
                    )
                return looked_up | repair_or_fallback(
                    state,
                    "TASK_INCOMPLETE",
                    unresolved,
                    next_actions=[a for a in ActionKind if a != ActionKind.RESPOND],
                )
            if (
                runtime.has_build_request(state, ctx)
                and ctx.execution_allowed
                and ctx.read_catalog_allowed
                and not state.get("pending_proposal")
                and not state.get("pending_draft")
                and not ctx.completion_requirements
                and (
                    question := build_clarification(
                        ctx.requirements, ctx.catalog, catalog_ready=ctx.catalog_ready
                    )
                )
                is not None
            ):
                return wait_for_build_input(state, question, decision)
            try:
                response = validate_response(
                    action,
                    ctx,
                    ctx.completion_requirements,
                    entries,
                    continuing_pending=continuing and not state.get("side_read"),
                    user_message=runtime.publication.request_message if runtime.publication else state["message"],
                )
            except AnswerValidationError as exc:
                transcript = project_current_tools(entries, ctx)
                user_msg = (
                    runtime.publication.request_message
                    if runtime.publication
                    else state["message"]
                )
                completed_results = [
                    entry.result
                    for entry in transcript
                    if entry.result and entry.result.status == "COMPLETED"
                ]
                can_finalize = (
                    len(ctx.completion_requirements) <= 1
                    and ledger_supports_evidence_needs(user_msg, ctx, completed_results)
                )
                missing_hints = list(exc.missing_fields or [])
                if can_finalize:
                    passage_refs = [
                        page.passages[0].evidence_ref
                        for item in completed_results
                        for page in result_web_pages(item.result)
                        if page.status == WebPageReadStatus.READABLE
                        and page.evidence_ref
                        and page.passages
                    ]
                    if passage_refs:
                        missing_hints.append(
                            f"submit_result.refs: pass {passage_refs[0]} in refs"
                        )
                return repair_or_fallback(
                    state,
                    exc.repair_code,
                    missing_hints or None,
                    next_actions=[ActionKind.FINAL_ANSWER]
                    if can_finalize
                    else [
                        ActionKind.CALL_TOOL,
                        ActionKind.CALL_TOOLS,
                        ActionKind.FINAL_ANSWER,
                    ],
                )
            except ValueError:
                transcript = project_current_tools(entries, ctx)
                if any(
                    entry.result
                    and entry.result.status == "COMPLETED"
                    and entry.result.evidence_refs
                    and (
                        ctx.completion_requirements
                        or isinstance(
                            entry.result.result,
                            (
                                CatalogResult,
                                DetailsResult,
                                ResearchResult,
                                ReadWebPageResult,
                                ComparisonResult,
                            ),
                        )
                    )
                    for entry in transcript
                ):
                    if (
                        promoted := promote_plain_text(
                            state, action.text, transcript, ctx, offer
                        )
                    ) is not None:
                        outcome = await validate(state | promoted)
                        return (
                            promoted | outcome
                            if outcome.get("phase") == ReActPhase.READY_TO_PUBLISH.code
                            else outcome
                        )
                    return repair_or_fallback(
                        state,
                        "TASK_INCOMPLETE",
                        ["submit_result.results"],
                        next_actions=[ActionKind.FINAL_ANSWER],
                    )
                if not any(
                    task.kind == "BUILD" for task in ctx.completion_requirements
                ) and any(
                    entry.result
                    and (
                        is_negative_lookup_result(entry.result)
                        or is_unavailable_tool_result(entry.result)
                    )
                    for entry in transcript
                ):
                    prior = state.get("repair_feedback") or {}
                    if (
                        prior.get("code") == "MISSING_EVIDENCE"
                        and prior.get("missing_fields") == ["submit_result.calls"]
                        and (
                            promoted := promote_plain_text(
                                state,
                                action.text,
                                transcript,
                                ctx,
                                offer,
                                missing_lookup=True,
                            )
                        )
                        is not None
                    ):
                        outcome = await validate(state | promoted)
                        return (
                            promoted | outcome
                            if outcome.get("phase") == ReActPhase.READY_TO_PUBLISH.code
                            else outcome
                        )
                    return repair_or_fallback(
                        state,
                        "MISSING_EVIDENCE",
                        ["submit_result.calls"],
                        next_actions=[ActionKind.FINAL_ANSWER],
                    )
                if (
                    runtime.has_build_request(state, ctx)
                    and ctx.execution_allowed
                    and ctx.read_catalog_allowed
                    and not state.get("pending_proposal")
                    and not state.get("pending_draft")
                    and any(
                        task.kind == "BUILD" for task in ctx.completion_requirements
                    )
                ):
                    loaded = (
                        await runtime.load_catalog(state)
                        if not ctx.catalog_ready
                        and build_needs_catalog(ctx.requirements)
                        else {}
                    )
                    merged = state | loaded if loaded else state
                    ctx = runtime.current(merged) if loaded else ctx
                    question = build_clarification(
                        ctx.requirements, ctx.catalog, catalog_ready=ctx.catalog_ready
                    )
                    if question is not None:
                        return loaded | wait_for_build_input(merged, question, decision)
                return repair_or_fallback(
                    state,
                    "TASK_INCOMPLETE",
                    next_actions=[a for a in ActionKind if a != ActionKind.RESPOND],
                )
            return runtime.bounded(
                state,
                {
                    "response": response.model_dump(mode="json"),
                    "repair_feedback": None,
                    "phase": ReActPhase.READY_TO_PUBLISH.code,
                },
            )
        if isinstance(action, AskClarificationAction):
            if (
                runtime.trusted.read_only_turn
                or state.get("side_read")
                or not ctx.execution_allowed
                or not ctx.read_catalog_allowed
                or state.get("pending_proposal")
                or state.get("pending_draft")
            ):
                return repair_or_fallback(state, "INVALID_ACTION")
            looked_up, pending_fields = await unresolved_for_asking(state, ctx)
            state = state | looked_up
            if pending_fields:
                return looked_up | wait_for_build_input(
                    state,
                    AskClarificationAction(
                        question="Bạn chọn giúp mình đúng sản phẩm hoặc cấu hình muốn hỏi ở bên dưới để mình tư vấn chính xác nhất nhé!",
                        missing_fields=pending_fields,
                    ),
                    decision,
                )
            if looked_up:
                # Every mention names one product: nothing to ask, the agent reads them.
                return looked_up | repair_or_fallback(
                    state,
                    "TASK_INCOMPLETE",
                    ["Every compared product is identified; read them instead of asking"],
                    next_actions=[a for a in ActionKind if a != ActionKind.ASK_CLARIFICATION],
                )
            if (
                not (
                    ctx.build_mutation_allowed
                    or runtime.has_admitted_build_continuation(state, ctx)
                )
                or not runtime.has_build_request(state, ctx)
                or not any(task.kind == "BUILD" for task in ctx.completion_requirements)
            ):
                return repair_or_fallback(state, "INVALID_ACTION")
            loaded = (
                await runtime.load_catalog(state)
                if not ctx.catalog_ready and build_needs_catalog(ctx.requirements)
                else {}
            )
            merged = state | loaded
            ctx = runtime.current(merged)
            question = build_clarification(
                ctx.requirements, ctx.catalog, catalog_ready=ctx.catalog_ready
            )
            if question is None:
                return loaded | repair_or_fallback(merged, "INVALID_ACTION")
            return loaded | wait_for_build_input(merged, question, decision)
        assert isinstance(action, FinalAnswerAction)
        emit_activity(AgentActivityStage.VERIFYING)
        if state.get("requirement_admission_pending") and (
            action.outcome == "BUILT"
            or any(task.kind == "BUILD" for task in ctx.completion_requirements)
        ):
            return repair_or_fallback(
                state,
                "TASK_INCOMPLETE",
                [
                    "Resolve the requirements from the latest user message before submitting a build"
                ],
                next_actions=[
                    ActionKind.PROPOSE_REQUIREMENTS,
                    ActionKind.ASK_CLARIFICATION,
                ],
            )
        unresolved = runtime.unresolved_tasks(state)
        if unresolved:
            return repair_or_fallback(
                state,
                "TASK_INCOMPLETE",
                unresolved,
                next_actions=[a for a in ActionKind if a != ActionKind.RESPOND],
            )
        if (
            runtime.has_build_request(state, ctx)
            and ctx.execution_allowed
            and ctx.read_catalog_allowed
            and not state.get("side_read")
            and not state.get("pending_proposal")
            and not state.get("pending_draft")
            and not state.get("user_receipts")
            and action.outcome
            not in {"BUILT", "INFEASIBLE", "SEARCH_INCOMPLETE", "DEPENDENCY_UNAVAILABLE"}
            and not any(task.kind == "BUILD" for task in ctx.completion_requirements)
            and not any(
                entry.call.name == ToolName.BUILD_PC
                and entry.origin_run_id == ctx.run_id
                and entry.result is not None
                and entry.result.status == "COMPLETED"
                for entry in entries
            )
        ):
            return repair_or_fallback(
                state,
                "TASK_INCOMPLETE",
                [
                    "propose_requirements: user requested a PC build; call propose_requirements before submitting final answer"
                ],
                next_actions=[
                    ActionKind.PROPOSE_REQUIREMENTS,
                    ActionKind.ASK_CLARIFICATION,
                ],
            )
        transcript = project_current_tools(entries, ctx)
        validation_ctx = ctx
        validation_tasks = ctx.completion_requirements
        validation_message = evidence_message(state)
        if runtime.publication is not None and runtime.publication.is_side_answer(
            state,
            ctx,
            side_read=bool(state.get("side_read", False)),
            require_ready=False,
        ):
            side_ctx = ctx.model_copy(
                update={"read_only_turn": True, "build_mutation_allowed": False}
            )
            side_tasks = evidence_requirements(state.get("decision"), entries, side_ctx)
            if side_tasks and not any(task.kind == "BUILD" for task in side_tasks):
                validation_ctx = side_ctx
                validation_tasks = side_tasks
                validation_message = state["message"]
        try:
            answer = validate_final_answer(
                action,
                [entry.result for entry in transcript if entry.result],
                validation_ctx,
                validation_tasks,
                dispatcher.service,
                user_message=validation_message,
                records=transcript,
            )
        except InvalidTaskAnswer as exc:
            detail = exc.detail
            return repair_or_fallback(
                state,
                detail.repair_code if detail else "TASK_INCOMPLETE",
                detail.missing_fields if detail else ["task_answers"],
                reason=detail.reason if detail else None,
                task_indices=exc.task_indices,
                next_actions=[a for a in ActionKind if a != ActionKind.RESPOND],
                cause=str(detail) if detail else "Invalid registered task answer",
            )
        except AnswerValidationError as exc:
            logger.warning(
                "validate.final_answer_rejected outcome=%s repair_code=%s reason=%s build_ref=%s refs=%s calls=%s",
                action.outcome,
                exc.repair_code,
                str(exc)[:160],
                action.answer.build_ref,
                action.answer.evidence_refs[:8],
                action.supporting_tool_call_ids[:8],
            )
            non_respond: list[ActionKind] = [
                a for a in ActionKind if a != ActionKind.RESPOND
            ]
            return repair_or_fallback(
                state,
                exc.repair_code,
                exc.missing_fields or None,
                reason=exc.reason,
                next_actions=non_respond,
                cause=str(exc),
            )
        except ValueError as exc:
            logger.warning(
                "validate.final_answer_rejected outcome=%s reason=%s build_ref=%s refs=%s calls=%s",
                action.outcome,
                str(exc)[:160],
                action.answer.build_ref,
                action.answer.evidence_refs[:8],
                action.supporting_tool_call_ids[:8],
            )
            non_respond = [a for a in ActionKind if a != ActionKind.RESPOND]
            if action.outcome in {"INFEASIBLE", "SEARCH_INCOMPLETE"}:
                return repair_or_fallback(
                    state,
                    "SEARCH_PROOF_REQUIRED",
                    ["supporting_tool_call_ids", "search_evidence"],
                    next_actions=non_respond,
                    cause=str(exc),
                )
            if action.outcome in {"INSUFFICIENT_EVIDENCE", "DEPENDENCY_UNAVAILABLE"}:
                return repair_or_fallback(
                    state,
                    "MISSING_EVIDENCE",
                    [
                        rejected_claim_hint(
                            str(exc),
                            validation_message,
                            validation_ctx,
                            [entry.result for entry in transcript if entry.result],
                        )
                    ],
                    next_actions=non_respond,
                    cause=str(exc),
                )
            return repair_or_fallback(
                state, "TASK_INCOMPLETE", None, next_actions=non_respond, cause=str(exc)
            )
        return runtime.bounded(
            state,
            {
                "answer": answer.model_dump(mode="json"),
                "repair_feedback": None,
                "phase": ReActPhase.READY_TO_PUBLISH.code,
            },
        )

    async def execute(state: FlexibleState) -> FlexibleState:
        ctx, entries = runtime.current(state), runtime.records(state)
        model_step = state.get("model_calls", 0)
        await execute_tool_batch(
            entries,
            ctx,
            model_step,
            dispatcher,
            attempts,
            runtime.limits,
            activity_sink=activity_sink,
        )
        update: FlexibleState = {
            "ledger": [item.model_dump(mode="json") for item in entries],
            "phase": ReActPhase.TOOL_COMMITTED.code,
        }
        if not state.get("repair_feedback"):
            previous: dict[str, set[str]] = {}
            for entry in project_current_tools(entries, ctx):
                if (
                    entry.call.name != ToolName.SEARCH_CATALOG
                    or not entry.result
                    or entry.result.status != "COMPLETED"
                    or not isinstance(entry.result.result, CatalogResult)
                ):
                    continue
                signature = SearchCatalogArgs.model_validate(
                    entry.call.arguments
                ).model_dump_json()
                refs = set(entry.result.evidence_refs)
                if entry.model_step is None:
                    continue
                if entry.model_step < model_step:
                    previous.setdefault(signature, set()).update(refs)
                elif signature in previous and refs <= previous[signature]:
                    observe_action("lookup_no_progress", action=ToolName.SEARCH_CATALOG)
                    update["repair_feedback"] = RepairFeedback(
                        code="TASK_INCOMPLETE",
                        missing_fields=[
                            (
                                "Repeated catalog search did not find new products. "
                                "Refine the query, or cite the missing lookup by call ID "
                                "if there is insufficient data to complete the request."
                            )
                        ],
                        allowed_next_actions=list(ActionKind),
                    ).model_dump(mode="json")
                    break
        return runtime.bounded(
            state,
            update,
        )

    async def resolve(state: FlexibleState) -> FlexibleState:
        action = decode_flexible_decision(state["decision"]).action
        assert isinstance(action, ProposeRequirementsAction)
        ctx = runtime.current(state)
        if (
            not _propose_authorized(state, ctx, action)
            or not ctx.execution_allowed
            or not ctx.read_catalog_allowed
        ):
            return _reject_unauthorized_propose(state, ctx)
        raw_task_draft = state.get("task_draft")
        if (
            action.source_text is None
            and raw_task_draft is not None
            and (raw_task_draft.get("tasks") or [])
        ):
            try:
                validate_requirement_build_spans(
                    TaskDraftBatch.model_validate(raw_task_draft),
                    list(action.draft.items),
                )
            except ValueError as exc:
                observe_action("action_rejected", reason="REQUIREMENT_OUTSIDE_BUILD_SPAN")
                return repair_or_fallback(
                    state,
                    "INVALID_ACTION",
                    [
                        (
                            f"propose_requirements: {exc}. "
                            "Only quote requirements from the PC build part of the message, "
                            "not from standalone product shopping clauses."
                        )
                    ],
                )
        if (
            action.source_text is None
            and ctx.build_mutation_allowed
            and not (raw_task_draft or {}).get("tasks")
            and (
                outside := items_outside_build(
                    state.get("turn_route"), state["message"], list(action.draft.items)
                )
            )
        ):
            observe_action("action_rejected", reason="REQUIREMENT_OUTSIDE_BUILD_SPAN")
            return repair_or_fallback(
                state,
                "INVALID_ACTION",
                [
                    (
                        f"propose_requirements: item(s) {outside} quote text outside the PC build "
                        "part of the message. Only quote requirements from the PC build part."
                    )
                ],
            )
        if state.get("pending_proposal"):
            return repair_or_fallback(state, "PROPOSAL_CONFIRMATION_REQUIRED")
        if state.get("pending_draft"):
            return repair_or_fallback(state, "INVALID_ACTION", ["pending_draft"])
        loaded: FlexibleState = {}
        if draft_needs_catalog(action.draft):
            loaded = await runtime.load_catalog(state)
            if loaded:
                state = state | loaded
        ctx = runtime.current(state)
        source = action.source_text or state["message"]
        budget_hints = []
        for index, item in enumerate(action.draft.items):
            if (
                item.operation != "SET"
                or item.subject != "SETUP"
                or item.predicate != "budget"
                or not isinstance(item.value, QuantityValue)
                or item.operator in BUDGET_OPERATORS
            ):
                continue
            quote = source[item.start : item.end]
            _, quantity_reason = verify_quantity(quote, item.value)
            budget_hints.append(
                _budget_repair_hint(index, item, source, quantity_reason)
            )
        if budget_hints:
            return loaded | repair_or_fallback(
                state, "INVALID_ACTION", budget_hints[:6]
            )
        invalid_use_cases = [
            f"{idx}:{item.value.text}"
            for idx, item in enumerate(action.draft.items)
            if item.operation == "SET"
            and item.subject == "WORKLOAD"
            and item.predicate == "use_case"
            and isinstance(item.value, TextValue)
            and item.value.text not in _VALID_USE_CASE_PROFILES
        ]
        if invalid_use_cases:
            valid_list = ", ".join(sorted(_VALID_USE_CASE_PROFILES))
            return runtime.bounded(
                state,
                loaded
                | repair_or_fallback(
                    state,
                    "INVALID_ACTION",
                    [
                        (
                            f"propose_requirements: invalid WORKLOAD.use_case ({', '.join(invalid_use_cases)}); "
                            f"choose one of: {valid_list} (use GAMING_1440P for 2K gaming)"
                        )
                    ],
                ),
            )
        try:
            result = await resolve_requirement_proposal(
                action,
                ctx,
                state["message"],
                runtime.conversation_revision,
                direct=ctx.build_mutation_allowed
                or action.continuation_task_id is not None,
            )
            update: FlexibleState = {
                "repair_feedback": None,
            }
            if isinstance(result, PendingResolution):
                model_errors = [
                    item
                    for item in result.draft.resolution.pending
                    if item.reason in _MODEL_DRAFTING_PENDING_REASONS
                ]
                if model_errors:
                    logger.warning(
                        "[%s] resolve_proposal.model_draft_repair reasons=%s items=%s",
                        str(ctx.run_id)[:8],
                        [f"{p.item_index}:{p.reason}" for p in model_errors[:6]],
                        [
                            f"{i.subject}.{i.predicate}:{i.operator}"
                            for i in action.draft.items[:6]
                        ],
                    )
                    repair_hints = []
                    for pending in model_errors[:6]:
                        index = pending.item_index
                        item = action.draft.items[index]
                        if (
                            item.subject == "SETUP"
                            and item.predicate == "budget"
                            and isinstance(item.value, QuantityValue)
                        ):
                            hint = _budget_repair_hint(
                                index, item, source, pending.reason
                            )
                        elif pending.reason == "IDENTITY_SEMANTICS_REQUIRED":
                            hint = "propose_requirements: identity requires HARD + EQ/NEQ with a real catalog part name; omit non-catalog negations or use a supported predicate"
                        elif pending.reason == "QUANTITY_EVIDENCE_AMBIGUOUS":
                            hint = (
                                f"propose_requirements.item[{index}]: quote contains multiple quantities; "
                                "pass only the shortest exact span for that single item (e.g. '1TB' or '16GB')"
                            )
                        else:
                            hint = f"propose_requirements.item[{index}]:{pending.reason}"
                        repair_hints.append(hint)
                    return runtime.bounded(
                        state,
                        loaded
                        | repair_or_fallback(state, "INVALID_ACTION", repair_hints),
                    )
                update.update(
                    {
                        "pending_draft": result.model_dump(mode="json"),
                        "phase": ReActPhase.WAITING_INPUT.code,
                    }
                )
            elif isinstance(result, UserRequirementReceipt):
                changed = apply_user_receipt(
                    ctx.requirements,
                    result,
                    run_id=ctx.run_id,
                    message=state["message"],
                    catalog=ctx.catalog,
                    saved_build=ctx.saved_build.snapshot if ctx.saved_build else None,
                )
                unsupported = unsupported_requirements(changed, ctx.catalog)
                if unsupported:
                    logger.warning(
                        "[%s] resolve_proposal.unsupported_requirements items=%s",
                        str(ctx.run_id)[:8],
                        [
                            f"{m.subject}.{m.predicate}:{m.reason.value}"
                            for m in unsupported
                        ],
                    )
                    if (
                        not state.get("unsupported_repair")
                        and state.get("repairs", 0) < runtime.limits.max_repairs
                        and state.get("model_calls", 0) < runtime.limits.max_model_calls
                    ):
                        return runtime.bounded(
                            state,
                            loaded
                            | repair_or_fallback(
                                state,
                                "INVALID_ACTION",
                                unsupported_repair_hints(unsupported),
                                next_actions=[ActionKind.PROPOSE_REQUIREMENTS],
                            )
                            | {
                                "unsupported_repair": {
                                    "requirements": changed.model_dump(mode="json"),
                                    "receipt": result.model_dump(mode="json"),
                                    "unsupported": [
                                        [m.subject, m.predicate] for m in unsupported
                                    ],
                                    "question": unsupported_limitation(
                                        unsupported
                                    ).model_dump(mode="json"),
                                }
                            },
                        )
                    return runtime.bounded(
                        state,
                        loaded
                        | runtime.acknowledge_control(
                            state,
                            wait_for_build_input(
                                state, unsupported_limitation(unsupported)
                            )
                            | {
                                "unsupported_repair": None,
                                "working_requirements": changed.model_dump(mode="json"),
                                "requirement_admission_pending": False,
                                "user_receipts": [
                                    *state.get("user_receipts", []),
                                    result.model_dump(mode="json"),
                                ],
                            },
                        ),
                    )
                update.update(
                    {
                        "working_requirements": changed.model_dump(mode="json"),
                        "unsupported_repair": None,
                        "requirement_admission_pending": False,
                        "user_receipts": [
                            *state.get("user_receipts", []),
                            result.model_dump(mode="json"),
                        ],
                        "phase": ReActPhase.REQUIREMENTS_ACCEPTED.code,
                    }
                )
            else:
                update.update(
                    {
                        "working_requirements": result.requirements.model_dump(
                            mode="json"
                        ),
                        "pending_proposal": result.pending.model_dump(mode="json")
                        if result.pending
                        else None,
                        "requirement_admission_pending": False,
                        "phase": ReActPhase.WAITING_INPUT.code
                        if result.disposition == "NEEDS_CONFIRMATION"
                        else ReActPhase.REQUIREMENTS_UNCHANGED.code,
                    }
                )
        except ValueError as exc:
            logger.warning(
                "[%s] resolve_proposal.rejected error=%s items=%s",
                str(ctx.run_id)[:8],
                str(exc)[:160],
                [
                    f"{i.subject}.{i.predicate}:{i.operator}"
                    for i in action.draft.items[:6]
                ],
            )
            return runtime.bounded(
                state,
                loaded | repair_or_fallback(
                    state, "INVALID_ACTION", ["propose_requirements.items: check the proposal against the current request."]
                ),
            )
        return runtime.bounded(
            state, loaded | runtime.acknowledge_control(state, update)
        )

    return LoopNodes(
        prepare_agent=prepare_agent,
        agent=agent,
        validate=validate,
        execute=execute,
        resolve=resolve,
    )
