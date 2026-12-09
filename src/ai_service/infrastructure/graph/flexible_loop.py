"""Core ReAct loop nodes (prepare, agent, validate, execute, resolve) for the flexible graph."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from pydantic import JsonValue, ValidationError

from ai_service.application.activity import ActivitySink
from ai_service.application.call_attempts import AttemptBoundary, AttemptKind
from ai_service.capabilities.assistant.provenance import canonical_hash
from ai_service.capabilities.assistant.public_contracts import AgentActivityStage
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
    action_calls,
    decode_flexible_decision,
)
from ai_service.capabilities.assistant.react.build_clarification import (
    build_clarification,
)
from ai_service.capabilities.assistant.react.contracts import (
    TOOL_SCHEMAS,
    AnswerCandidate,
    BuildResult,
    ComparisonResult,
    ReadWebPageResult,
    ResearchResult,
    ToolCall,
    ToolError,
    ToolName,
    ToolRecord,
    ToolResult,
)
from ai_service.capabilities.assistant.react.dialogue import validate_response
from ai_service.capabilities.assistant.react.outcomes import (
    InvalidTaskAnswer,
    validate_final_answer,
)
from ai_service.capabilities.assistant.react.phases import ReActPhase
from ai_service.capabilities.assistant.react.proposal_resolution import (
    resolve_requirement_proposal,
)
from ai_service.capabilities.assistant.react.submissions import (
    is_negative_completed_result,
    is_unavailable_tool_result,
)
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
from ai_service.capabilities.assistant.requirements.compiler import compile_requirements
from ai_service.capabilities.assistant.requirements.pending_resolution import (
    PendingResolution,
)
from ai_service.capabilities.assistant.requirements.user_admission import (
    UserRequirementReceipt,
    apply_user_receipt,
)
from ai_service.infrastructure.graph.flexible_state import (
    FLEXIBLE_GRAPH_VERSION,
    AsyncNode,
    FlexibleModel,
    FlexibleRuntime,
    FlexibleState,
)
from ai_service.infrastructure.graph.tool_batches import execute_tool_batch

_CORE_BUILD_SUBJECTS = frozenset({"SETUP", "WORKLOAD"})
logger = logging.getLogger(__name__)

_FINAL_ANSWER_REPAIR_MAP: dict[str, tuple[str, list[str]]] = {
    "Web excerpt must match selected source content": (
        "MISSING_EVIDENCE",
        ["submit_result.quotes_must_be_verbatim"],
    ),
    "Research answer requires selected source excerpts or typed facts": (
        "MISSING_EVIDENCE",
        ["submit_result.quotes"],
    ),
    "Web answer requires source excerpts": (
        "MISSING_EVIDENCE",
        ["submit_result.quotes"],
    ),
    "Product review requires source excerpts": (
        "MISSING_EVIDENCE",
        ["submit_result.quotes"],
    ),
    "Product review requires read web page evidence": (
        "MISSING_EVIDENCE",
        ["submit_result.refs", "submit_result.quotes"],
    ),
    "Server owns web citation links": (
        "INVALID_ACTION",
        ["remove_urls_from_text"],
    ),
    "Build explanation references hardware not present in verified build": (
        "INVALID_ACTION",
        ["submit_result.explanation_must_match_build_parts"],
    ),
    "Unknown or duplicate evidence reference": (
        "MISSING_EVIDENCE",
        ["submit_result.refs"],
    ),
    "Explanation must cite selected canonical evidence": (
        "MISSING_EVIDENCE",
        ["submit_result.refs"],
    ),
    "Answer completion requires typed evidence": (
        "MISSING_EVIDENCE",
        ["submit_result.refs"],
    ),
    "Unknown build evidence reference": (
        "MISSING_EVIDENCE",
        ["submit_result.build_ref"],
    ),
    "Built answer requires an optimizer build reference": (
        "MISSING_EVIDENCE",
        ["submit_result.build_ref"],
    ),
    "Build completion requires a verified optimizer outcome": (
        "MISSING_EVIDENCE",
        ["submit_result.build_ref"],
    ),
    "Comparison completion requires all requested canonical products": (
        "TASK_INCOMPLETE",
        ["submit_result.refs"],
    ),
    "Answer must cover the selected canonical products": (
        "TASK_INCOMPLETE",
        ["submit_result.refs"],
    ),
    "Web answer candidate must provide synthesized text": (
        "TASK_INCOMPLETE",
        ["submit_result.explanation"],
    ),
    "Unknown/conflicting fact requires unresolved insufficient evidence": (
        "MISSING_EVIDENCE",
        ["submit_result.calls"],
    ),
    "No-solution receipt requires scoped search validation": (
        "SEARCH_PROOF_REQUIRED",
        ["supporting_tool_call_ids", "search_evidence"],
    ),
}


def _final_answer_repair(reason: str) -> tuple[str, list[str]]:
    return _FINAL_ANSWER_REPAIR_MAP.get(reason, ("TASK_INCOMPLETE", []))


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
) -> LoopNodes:
    def emit_activity(
        stage: AgentActivityStage,
        tool: str | None = None,
        detail: str | None = None,
    ) -> None:
        if activity_sink is not None:
            activity_sink(stage, tool, detail)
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
        can_clarify = (
            not ctx.read_only_turn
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
            not ctx.read_only_turn
            and ctx.execution_allowed
            and ctx.read_catalog_allowed
            and not state.get("pending_proposal")
            and not state.get("pending_draft")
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
        # Proactively stop exposing tools once the tool call budget is exhausted, or
        # lock post-build synthesis to build inspection on pure-build turns so the
        # model grounds its prose on the rendered Build Card instead of shopping
        # for an unrelated PC or overflowing max_tool_calls.
        tasks_for_turn = runtime.registered_tasks(state)
        build_only_tasks = bool(tasks_for_turn) and all(
            task.kind == "BUILD" for task in tasks_for_turn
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
        if state.get("tool_calls", 0) >= runtime.limits.max_tool_calls:
            exposed: tuple[ToolName, ...] = ()
        elif has_completed_build and (not tasks_for_turn or build_only_tasks):
            exposed = (
                (ToolName.RESEARCH_PC_BUILD,)
                if ToolName.RESEARCH_PC_BUILD in allowed_tools(ctx, transcript)
                else ()
            )
        else:
            exposed = allowed_tools(ctx, transcript)
        payload: dict[str, JsonValue] = {
            "message": state["message"],
            "transcript": [r.model_dump(mode="json") for r in transcript],
            "allowed": list(exposed),
            "feedback": feedback.model_dump(mode="json") if feedback else None,
            "context": runtime.context_digest_payload(ctx),
            "graph_version": FLEXIBLE_GRAPH_VERSION,
        }
        emit_activity(AgentActivityStage.THINKING)
        decision = await attempts.invoke(
            AttemptKind.MODEL,
            f"flexible:agent:{count}",
            canonical_hash(payload),
            lambda: model.decide(state["message"], transcript, exposed, feedback, ctx),
        )
        return runtime.bounded(
            state,
            {
                "model_calls": count + 1,
                "decision": FlexibleDecision.model_validate(
                    decision.model_dump()
                ).model_dump(mode="json")
                if decision
                else None,
                "last_rejection_reason": getattr(model, "last_rejection_reason", None)
                if decision is None
                else None,
                "phase": ReActPhase.REGISTER_REQUEST.code
                if decision and decision.registration is not None
                else ReActPhase.DECIDED.code,
            },
        )

    async def validate(state: FlexibleState) -> FlexibleState:
        if state.get("decision") is None:
            reason = state.get("last_rejection_reason")
            prev_feedback = (
                RepairFeedback.model_validate(state["repair_feedback"])
                if state.get("repair_feedback")
                else None
            )
            return runtime.repair(
                state,
                "INVALID_ACTION",
                [reason] if isinstance(reason, str) and reason else None,
                next_actions=prev_feedback.allowed_next_actions
                if prev_feedback
                and prev_feedback.allowed_next_actions != list(ActionKind)
                else None,
            )
        decision = decode_flexible_decision(state["decision"])
        action = decision.action
        ctx = runtime.current(state)
        entries = runtime.records(state)
        if decision.control_call and decision.control_call.call_id in {
            entry.call.call_id for entry in entries
        } | {entry.call.call_id for entry in ctx.control_history}:
            return runtime.repair(state, "INVALID_ACTION")
        if isinstance(action, (CallToolAction, CallToolsAction)):
            calls = action_calls(action)
            if len(calls) > runtime.limits.max_tool_calls_per_batch:
                return runtime.repair(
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
                    return runtime.repair(
                        state,
                        "BAD_TOOL_ARGUMENTS",
                        ["tool_call_budget_exceeded"],
                        next_actions=[ActionKind.FINAL_ANSWER, ActionKind.RESPOND],
                    )
                raise ValueError("REACT_TOOL_LIMIT")
            loaded: FlexibleState = {}
            if (
                not ctx.catalog_ready
                and runtime.catalog_loader is not None
                and any(call.name == ToolName.BUILD_PC for call in calls)
            ):
                loaded = await runtime.load_catalog(state)
                if loaded:
                    state = state | loaded
                    ctx = runtime.current(state)
            used = {
                entry.call.call_id
                for entry in entries
                if entry.origin_run_id == ctx.run_id
            } | {entry.call.call_id for entry in ctx.control_history}
            if len({call.call_id for call in calls}) != len(calls) or any(
                call.call_id in used for call in calls
            ):
                return runtime.repair(state, "INVALID_ACTION")
            transcript = project_current_tools(entries, ctx)
            current_allowed = allowed_tools(ctx, transcript)
            for call in calls:
                error = None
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
                        except ValidationError:
                            error = ToolError.BAD_ARGUMENTS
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
                entries.append(
                    ToolRecord(
                        call=call,
                        result=rejected,
                        origin_run_id=ctx.run_id,
                        model_step=state.get("model_calls", 0),
                    )
                )
            return runtime.bounded(
                state,
                loaded
                | {
                    "ledger": [entry.model_dump(mode="json") for entry in entries],
                    "tool_calls": state.get("tool_calls", 0) + len(calls),
                    "repair_feedback": None,
                    "phase": ReActPhase.TOOL_PENDING.code,
                },
            )
        if isinstance(action, ProposeRequirementsAction):
            return {"phase": ReActPhase.RESOLVE_PROPOSAL.code}
        if isinstance(action, RespondAction):
            continuing = bool(
                runtime.publication
                and runtime.publication.dialogue_continuation
                and ctx.requirements == runtime.trusted.requirements
                and not state.get("user_receipts")
            )
            unresolved = runtime.unresolved_tasks(state)
            if unresolved and not continuing:
                if (
                    not ctx.read_only_turn
                    and ctx.execution_allowed
                    and ctx.read_catalog_allowed
                    and not state.get("pending_proposal")
                    and not state.get("pending_draft")
                ):
                    return wait_for_build_input(
                        state,
                        AskClarificationAction(
                            question="Bạn chọn giúp mình đúng sản phẩm hoặc cấu hình muốn hỏi ở bên dưới để mình tư vấn chính xác nhất nhé!",
                            missing_fields=unresolved,
                        ),
                        decision,
                    )
                return runtime.repair(
                    state,
                    "TASK_INCOMPLETE",
                    unresolved,
                    next_actions=[a for a in ActionKind if a != ActionKind.RESPOND],
                )
            try:
                response = validate_response(
                    action,
                    ctx,
                    ctx.completion_requirements,
                    entries,
                    continuing_pending=continuing,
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
                            (ResearchResult, ReadWebPageResult, ComparisonResult),
                        )
                    )
                    for entry in transcript
                ):
                    return runtime.repair(
                        state,
                        "TASK_INCOMPLETE",
                        ["submit_result.results"],
                        next_actions=[ActionKind.FINAL_ANSWER],
                    )
                if (
                    ctx.completion_requirements
                    and not any(
                        task.kind == "BUILD" for task in ctx.completion_requirements
                    )
                    and any(
                        entry.result
                        and (
                            is_negative_completed_result(entry.result)
                            or is_unavailable_tool_result(entry.result)
                        )
                        for entry in transcript
                    )
                ):
                    return runtime.repair(
                        state,
                        "MISSING_EVIDENCE",
                        ["submit_result.calls"],
                        next_actions=[ActionKind.FINAL_ANSWER],
                    )
                if (
                    not ctx.read_only_turn
                    and ctx.execution_allowed
                    and ctx.read_catalog_allowed
                    and not state.get("pending_proposal")
                    and not state.get("pending_draft")
                    and any(task.kind == "BUILD" for task in ctx.completion_requirements)
                ):
                    loaded = (
                        await runtime.load_catalog(state)
                        if not ctx.catalog_ready and build_needs_catalog(ctx.requirements)
                        else {}
                    )
                    merged = state | loaded if loaded else state
                    ctx = runtime.current(merged) if loaded else ctx
                    question = build_clarification(
                        ctx.requirements, ctx.catalog, catalog_ready=ctx.catalog_ready
                    )
                    if question is not None:
                        return loaded | wait_for_build_input(merged, question, decision)
                return runtime.repair(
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
                ctx.read_only_turn
                or not ctx.execution_allowed
                or not ctx.read_catalog_allowed
                or state.get("pending_proposal")
                or state.get("pending_draft")
            ):
                return runtime.repair(state, "INVALID_ACTION")
            pending_fields = runtime.unresolved_tasks(state)
            if pending_fields:
                return wait_for_build_input(
                    state,
                    AskClarificationAction(
                        question="Bạn chọn giúp mình đúng sản phẩm hoặc cấu hình muốn hỏi ở bên dưới để mình tư vấn chính xác nhất nhé!",
                        missing_fields=pending_fields,
                    ),
                    decision,
                )
            if not any(task.kind == "BUILD" for task in ctx.completion_requirements):
                return runtime.repair(state, "INVALID_ACTION")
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
                return loaded | runtime.repair(merged, "INVALID_ACTION")
            return loaded | wait_for_build_input(merged, question, decision)
        assert isinstance(action, FinalAnswerAction)
        emit_activity(AgentActivityStage.VERIFYING)
        unresolved = runtime.unresolved_tasks(state)
        if unresolved:
            return runtime.repair(
                state,
                "TASK_INCOMPLETE",
                unresolved,
                next_actions=[a for a in ActionKind if a != ActionKind.RESPOND],
            )
        transcript = project_current_tools(entries, ctx)
        try:
            answer = validate_final_answer(
                action,
                [entry.result for entry in transcript if entry.result],
                ctx,
                ctx.completion_requirements,
                dispatcher.service,
            )
        except InvalidTaskAnswer as exc:
            return runtime.repair(
                state,
                "TASK_INCOMPLETE",
                ["task_answers"],
                task_indices=exc.task_indices,
                next_actions=[a for a in ActionKind if a != ActionKind.RESPOND],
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
            non_respond: list[ActionKind] = [
                a for a in ActionKind if a != ActionKind.RESPOND
            ]
            if action.outcome in {"INFEASIBLE", "SEARCH_INCOMPLETE"}:
                return runtime.repair(
                    state,
                    "SEARCH_PROOF_REQUIRED",
                    ["supporting_tool_call_ids", "search_evidence"],
                    next_actions=non_respond,
                )
            if action.outcome in {"INSUFFICIENT_EVIDENCE", "DEPENDENCY_UNAVAILABLE"}:
                return runtime.repair(
                    state,
                    "MISSING_EVIDENCE",
                    ["supporting_tool_call_ids"],
                    next_actions=non_respond,
                )
            code, missing = _final_answer_repair(str(exc))
            return runtime.repair(
                state, code, missing or None, next_actions=non_respond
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
        await execute_tool_batch(
            entries,
            ctx,
            state.get("model_calls", 0),
            dispatcher,
            attempts,
            runtime.limits,
            activity_sink=activity_sink,
        )
        return runtime.bounded(
            state,
            {
                "ledger": [item.model_dump(mode="json") for item in entries],
                "phase": ReActPhase.TOOL_COMMITTED.code,
            },
        )

    async def resolve(state: FlexibleState) -> FlexibleState:
        action = decode_flexible_decision(state["decision"]).action
        assert isinstance(action, ProposeRequirementsAction)
        loaded: FlexibleState = {}
        if draft_needs_catalog(action.draft):
            loaded = await runtime.load_catalog(state)
            if loaded:
                state = state | loaded
        ctx = runtime.current(state)
        if state.get("pending_proposal"):
            return runtime.repair(state, "PROPOSAL_CONFIRMATION_REQUIRED")
        if state.get("pending_draft"):
            return runtime.repair(state, "INVALID_ACTION", ["pending_draft"])
        try:
            result = await resolve_requirement_proposal(
                action,
                ctx,
                state["message"],
                runtime.conversation_revision,
            )
            update: FlexibleState = {
                "repair_feedback": None,
            }
            if isinstance(result, PendingResolution):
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
                update.update(
                    {
                        "working_requirements": changed.model_dump(mode="json"),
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
                loaded | runtime.repair(state, "INVALID_ACTION", [str(exc)[:160]]),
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
