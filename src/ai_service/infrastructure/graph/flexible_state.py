"""State types and runtime helpers for the flexible ReAct graph."""

from __future__ import annotations

import json
import logging
from collections.abc import Coroutine
from typing import Any, Protocol, TypedDict, cast
from uuid import UUID

logger = logging.getLogger(__name__)

from ai_service.capabilities.assistant.limits import MAX_HARDWARE_CATALOG_ROWS
from ai_service.capabilities.assistant.provenance import CatalogRowV1, canonical_hash
from ai_service.capabilities.assistant.react.action_policy import (
    ActionOffer,
    ActionPolicyConfig,
    RequestIntent,
    TurnRoute,
    derive_build_mutation_authority,
    has_pending_build_continuation_authority,
)
from ai_service.capabilities.assistant.react.actions import (
    ActionKind,
    FlexibleDecision,
    RepairFeedback,
    SubmissionReason,
    decode_flexible_decision,
)
from ai_service.capabilities.assistant.react.contracts import (
    CompletionRequirement,
    ControlRecord,
    ReactLimits,
    ToolContext,
    ToolName,
    ToolRecord,
    require_tool_results,
)
from ai_service.capabilities.assistant.react.dialogue import pending_context
from ai_service.capabilities.assistant.react.evidence_requirements import (
    current_catalog_products,
)
from ai_service.capabilities.assistant.react.phases import ReActPhase, ReActPhaseCode
from ai_service.capabilities.assistant.react.resolution_reply import (
    apply_resolution_command,
)
from ai_service.capabilities.assistant.react.route_tasks import (
    resolve_route,
    route_projection,
)
from ai_service.capabilities.assistant.react.snapshot_publication import (
    FlexibleExecutionContext,
    FlexiblePublicationInput,
)
from ai_service.capabilities.assistant.react.submissions import (
    evidence_requirements,
    reconcile_registered_tasks,
)
from ai_service.capabilities.assistant.react.task_resolution import (
    TaskResolution,
    named_product,
    settle_resolution,
)
from ai_service.capabilities.assistant.react.tools import project_current_tools
from ai_service.capabilities.assistant.requirements.admission import (
    confirm_agent_patch,
)
from ai_service.capabilities.assistant.requirements.build import (
    ClarificationExtractor,
    RequirementCatalog,
)
from ai_service.capabilities.assistant.requirements.contracts import (
    CanonicalRequirementState,
)
from ai_service.capabilities.assistant.requirements.pending_resolution import (
    PendingResolution,
    ResolutionContinuation,
)
from ai_service.capabilities.assistant.requirements.proposals import (
    PendingRequirementProposal,
    ProposalConfirmation,
)
from ai_service.capabilities.assistant.requirements.quantity_clarification import (
    UnitClarificationExtractor,
)
from ai_service.capabilities.assistant.requirements.resolver import RequirementDraft
from ai_service.capabilities.assistant.requirements.tasks import TaskDraftBatch
from ai_service.capabilities.assistant.requirements.user_admission import (
    decode_user_requirement_receipt,
)
from ai_service.capabilities.assistant.stateful_contracts import (
    ClarificationReplyV1,
    UnitClarificationReplyV1,
)
from ai_service.infrastructure.action_observability import observe_action

FLEXIBLE_GRAPH_VERSION = "native-flexible-react-v2-managed"
# Repair guidance is static contract text; bound it so a trace stays compact.
REPAIR_TRACE_MAX_FIELDS = 6
REPAIR_TRACE_FIELD_CHARS = 160
# Names of the products an open task item could be, enough to ask the user which one.
UNRESOLVED_HINT_CANDIDATES = 3


class FlexibleModel(Protocol):
    async def decide(
        self,
        message: str,
        transcript: list[ToolRecord],
        allowed: tuple[ToolName, ...],
        repair: RepairFeedback | None,
        context: ToolContext | None = None,
    ) -> FlexibleDecision | None: ...


class AsyncNode(Protocol):
    def __call__(self, state: FlexibleState) -> Coroutine[Any, Any, FlexibleState]: ...


class FlexibleState(TypedDict, total=False):
    catalog_context: dict[str, Any] | None
    message: str
    working_requirements: dict[str, Any]
    requirement_admission_pending: bool
    pending_proposal: dict[str, Any] | None
    pending_draft: dict[str, Any] | None
    confirmation: dict[str, Any] | None
    reference_reply: dict[str, Any] | None
    unit_reply: dict[str, Any] | None
    ledger: list[dict[str, Any]]
    decision: dict[str, Any] | None
    model_offer: dict[str, Any] | None
    action_policy: dict[str, Any]
    turn_route: dict[str, Any] | None
    routing_recovery_tool: str | None
    side_read: bool
    last_rejection_reason: str | None
    last_rejection_code: str | None
    model_calls: int
    tool_calls: int
    repairs: int
    unsupported_repair: dict[str, Any] | None
    repair_feedback: dict[str, Any] | None
    repair_signature: str | None
    phase: ReActPhaseCode
    answer: dict[str, Any]
    response: dict[str, Any] | None
    control_history: list[dict[str, Any]]
    clarification: dict[str, Any] | None
    accepted_snapshot: dict[str, Any] | None
    task_draft: dict[str, Any] | None
    task_resolution: dict[str, Any] | None
    publication_context: dict[str, Any]
    free_resolution_reply: dict[str, Any] | None
    free_task_reply: dict[str, Any] | None
    free_amendment: dict[str, Any] | None
    free_task_amendment: dict[str, Any] | None
    user_receipts: list[dict[str, Any]]


class FlexibleRuntime:
    """Shared state access, bounded persistence, and cached catalog access for one graph run."""

    def __init__(
        self,
        *,
        trusted: ToolContext,
        tasks: list[CompletionRequirement],
        registering: bool,
        limits: ReactLimits,
        publication: FlexiblePublicationInput | None,
        conversation_revision: int,
        turn_input: dict[str, Any],
        catalog_loader: RequirementCatalog | None,
        clarifier: ClarificationExtractor | None,
        unit_clarifier: UnitClarificationExtractor | None,
        action_policy: ActionPolicyConfig,
    ) -> None:
        self.trusted = trusted
        self.tasks = tasks
        self.registering = registering
        self.limits = limits
        self.publication = publication
        self.conversation_revision = conversation_revision
        self.turn_input = turn_input
        self.catalog_loader = catalog_loader
        self.clarifier = clarifier
        self.unit_clarifier = unit_clarifier
        self.action_policy = action_policy
        self._cached_catalog: list[CatalogRowV1] | None = (
            list(trusted.catalog) if trusted.catalog_ready else None
        )
        self._cached_catalog_hash: str | None = None

    def catalog_hash(self, ctx: ToolContext) -> str | None:
        if not ctx.catalog_ready:
            return None
        if self._cached_catalog_hash is None:
            rows = (
                self._cached_catalog
                if self._cached_catalog is not None
                else ctx.catalog
            )
            self._cached_catalog_hash = canonical_hash(
                [row.model_dump(mode="json") for row in rows]
            )
        return self._cached_catalog_hash

    def _catalog_ref(self, rows: list[CatalogRowV1]) -> dict[str, Any]:
        self._cached_catalog = rows
        self._cached_catalog_hash = canonical_hash(
            [row.model_dump(mode="json") for row in rows]
        )
        return {
            "ready": True,
            "hash": self._cached_catalog_hash,
            "count": len(rows),
        }

    def context_digest_payload(self, ctx: ToolContext) -> dict[str, Any]:
        """Compact context representation for model-call idempotency hashing without dumping raw catalog rows."""
        # The route changes what the model is asked (tool schema, obligations), so it is part of
        # the request identity. The attempt ledger records this hash for audit and never rejects a
        # reservation on a different one, so a call reserved before the field existed still resumes.
        payload = ctx.model_dump(mode="json", exclude={"catalog"})
        payload["catalog_hash"] = self.catalog_hash(ctx)
        return payload

    def has_explicit_tasks(self, state: FlexibleState) -> bool:
        """True only when tasks were explicitly fixed or resolved, not inferred from partial ledger."""
        if state.get("side_read"):
            return False
        if self.registering:
            return bool((state.get("task_draft") or {}).get("tasks")) and bool(
                state.get("task_resolution")
            )
        return bool(self.tasks)

    def _working_context(self, state: FlexibleState) -> ToolContext:
        value = self.base_context(state)
        # A side read is decided from the stored route (independent_of_pending), never from
        # the wording of the message.
        value.read_only_turn |= bool(state.get("side_read", False))
        value.route = route_projection(
            state.get("turn_route"), state.get("message", ""), state.get("task_draft")
        )
        value.requirements = CanonicalRequirementState.model_validate(
            state.get("working_requirements", self.trusted.requirements.model_dump())
        )
        return value

    def _registered_tasks(
        self, state: FlexibleState, working: ToolContext | None = None
    ) -> list[CompletionRequirement]:
        if state.get("side_read"):
            return evidence_requirements(
                state.get("decision"), self.records(state), self.base_context(state)
            )
        if self.registering:
            ctx = working if working is not None else self._working_context(state)
            if working is None:
                ctx.build_mutation_allowed = self.build_mutation_allowed(state, ctx)
            if (state.get("task_draft") or {}).get("tasks"):
                routed = (
                    TaskResolution.model_validate(state["task_resolution"]).requirements
                    if state.get("task_resolution")
                    else []
                )
                return reconcile_registered_tasks(
                    routed,
                    state.get("decision"),
                    self.records(state),
                    ctx,
                    build_authorized=(
                        self.publication.authorizes_build(
                            admitted_continuation=False,
                            resolution_reply=False,
                            side_read=bool(state.get("side_read")),
                            route=state.get("turn_route"),
                        )
                        if self.publication is not None
                        else False
                    ),
                )
            return evidence_requirements(
                state.get("decision"),
                self.records(state),
                ctx,
                build_authorized=(
                    self.publication.authorizes_build(
                        admitted_continuation=False,
                        resolution_reply=False,
                        side_read=bool(state.get("side_read")),
                        route=state.get("turn_route"),
                    )
                    if self.publication is not None
                    else False
                ),
            )
        return self.tasks

    def registered_tasks(self, state: FlexibleState) -> list[CompletionRequirement]:
        return self._registered_tasks(state)

    def unresolved_tasks(self, state: FlexibleState) -> list[str]:
        if not state.get("side_read") and self.registering and state.get("task_resolution"):
            return sorted(
                {
                    item.reason
                    for item in TaskResolution.model_validate(
                        state["task_resolution"]
                    ).pending
                }
            )
        return []

    def unresolved_task_hints(self, state: FlexibleState) -> list[str]:
        """Each open item with the subject the user named and the products it could be."""
        if not self.unresolved_tasks(state):
            return []
        tasks = TaskDraftBatch.model_validate(state.get("task_draft") or {}).tasks
        read = current_catalog_products(
            [entry.result for entry in self.projection(state) if entry.result],
            self.current(state),
        )
        hints: list[str] = []
        for item in TaskResolution.model_validate(state["task_resolution"]).pending:
            hint: str = item.reason
            if item.subject_index is not None and item.task_index < len(tasks):
                subjects = tasks[item.task_index].subjects
                if item.subject_index < len(subjects):
                    quote = subjects[item.subject_index].quote
                    # A subject the shop already returned needs nothing more from the user.
                    if item.reason == "NOT_FOUND" and named_product(quote, read):
                        continue
                    hint += f": {quote}"
            names = [p.name for p in item.candidates[:UNRESOLVED_HINT_CANDIDATES]]
            hints.append(f"{hint} = {' | '.join(names)}" if names else hint)
        return hints

    def settled_resolution(self, state: FlexibleState) -> FlexibleState | None:
        """The registered tasks once ReAct's own reads closed what the eager lookup missed."""
        if (
            state.get("side_read")
            or not self.registering
            or not state.get("task_resolution")
            or not (state.get("task_draft") or {}).get("tasks")
        ):
            return None
        previous = TaskResolution.model_validate(state["task_resolution"])
        if not previous.pending:
            return None
        ctx = self.current(state)
        flexible = self.publication.accepted.flexible if self.publication else None
        accepted = flexible.pending_task_resolution if flexible else None
        settled = settle_resolution(
            TaskDraftBatch.model_validate(state["task_draft"]).tasks,
            ctx.requirements,
            previous,
            current_catalog_products(
                [entry.result for entry in self.projection(state) if entry.result],
                ctx,
            ),
            saved_build_ref=ctx.saved_build.evidence_ref if ctx.saved_build else None,
            mention_overrides=accepted.mention_overrides if accepted else (),
        )
        return None if settled is None else {"task_resolution": settled.model_dump(mode="json")}

    def bounded(self, state: FlexibleState, update: FlexibleState) -> FlexibleState:
        if (
            len(
                json.dumps(state | update, ensure_ascii=False, allow_nan=False).encode()
            )
            > self.limits.max_state_bytes
        ):
            raise ValueError("REACT_STATE_TOO_LARGE")
        return update

    def base_context(self, state: FlexibleState) -> ToolContext:
        value = self.trusted.model_copy(deep=True)
        catalog_context = state.get("catalog_context")
        if catalog_context is not None:
            if "rows" in catalog_context:
                rows = [
                    CatalogRowV1.model_validate(row) for row in catalog_context["rows"]
                ]
                self._cached_catalog = rows
                self._cached_catalog_hash = None
                value.catalog = rows
            elif self._cached_catalog is not None:
                value.catalog = list(self._cached_catalog)
            else:
                # Cold recovery fallback: hydrate catalog from durable publication_context if present
                pub_ctx = state.get("publication_context")
                raw_rows = (
                    (pub_ctx.get("context") or {}).get("catalog")
                    if isinstance(pub_ctx, dict)
                    else None
                )
                if raw_rows is not None:
                    rows = [CatalogRowV1.model_validate(row) for row in raw_rows]
                    self._cached_catalog = rows
                    self._cached_catalog_hash = None
                    value.catalog = rows
            value.catalog_ready = True
        value.task_dependencies = self._task_dependencies(state)
        return value

    def _task_dependencies(self, state: FlexibleState) -> list[tuple[int, int]]:
        """``uses`` edges of the stored route, valid only for the draft derived from it."""
        draft = state.get("task_draft") or {}
        if not draft.get("tasks") or not state.get("turn_route") or not self.publication:
            return []
        graph = resolve_route(
            TurnRoute.model_validate(state["turn_route"]),
            self.publication.task_message,
            allow_build=self.publication.build_mutation_allowed(
                side_read=bool(state.get("side_read")),
                route=state.get("turn_route"),
            ),
        )
        if graph.draft != TaskDraftBatch.model_validate(draft):
            return []
        return list(graph.edges)

    def current(self, state: FlexibleState) -> ToolContext:
        value = self._working_context(state)
        value.build_mutation_allowed = self.build_mutation_allowed(state, value)
        value.build_proposal_allowed = (
            not value.read_only_turn and self.proposal_eligible(state)
        )
        value.pending_build_continuation_available = (
            self.pending_build_continuation_task_id(state, value) is not None
        )
        value.control_history = [
            ControlRecord.model_validate(record)
            for record in state.get("control_history", [])
        ]
        # Trusted BUILD task remains BUILD; only its legacy adapter revision follows
        # application-approved working content. No model action can replace tasks.
        value.completion_requirements = [
            task.model_copy(
                update={"constraints_revision": value.requirements.revision}
            )
            if task.kind == "BUILD"
            else task.model_copy(deep=True)
            for task in self._registered_tasks(state, value)
        ]
        if self.publication:
            value.task_message = self.publication.task_message
            value.pending = (
                pending_context(self.publication.accepted.flexible)
                if not self.publication.confirmation
                and value.requirements == self.trusted.requirements
                else None
            )
        if state.get("task_draft"):
            value.requested_tasks = TaskDraftBatch.model_validate(state["task_draft"])
        value.task_registration_open = (
            self.registering
            and not (state.get("task_draft") or {}).get("tasks")
            and not (
                self.publication
                and self.publication.accepted.flexible
                and self.publication.accepted.flexible.pending_task_resolution
            )
        )
        if (
            len(value.control_history) > 100
            or len(value.completion_requirements) > 8
            or len(value.catalog) > MAX_HARDWARE_CATALOG_ROWS
        ):
            raise ValueError("ToolContext field bounds exceeded")
        return value

    def pending_build_continuation_task_id(
        self, state: FlexibleState, context: ToolContext
    ) -> UUID | None:
        if context.read_only_turn or state.get("side_read") or self.publication is None:
            return None
        return self.publication.pending_build_continuation_task_id(
            side_read=bool(state.get("side_read")), route=state.get("turn_route")
        )

    def has_admitted_build_continuation(
        self, state: FlexibleState, context: ToolContext
    ) -> bool:
        expected = self.pending_build_continuation_task_id(state, context)
        if expected is None:
            return False
        message = state.get("message", "")
        for raw in state.get("user_receipts", []):
            receipt = decode_user_requirement_receipt(raw, message=message)
            if has_pending_build_continuation_authority(
                receipt.proposed.continuation_task_id, expected
            ):
                return True
        if state.get("phase") == ReActPhase.REQUIREMENTS_UNCHANGED.code and state.get(
            "decision"
        ):
            action = decode_flexible_decision(state["decision"]).action
            if has_pending_build_continuation_authority(
                getattr(action, "continuation_task_id", None), expected
            ):
                return True
        return False

    def build_mutation_allowed(self, state: FlexibleState, context: ToolContext) -> bool:
        if context.read_only_turn or state.get("side_read"):
            return False
        if self.publication is not None:
            return self.publication.build_mutation_allowed(
                side_read=bool(state.get("side_read")),
                route=state.get("turn_route"),
            )
        return derive_build_mutation_authority(
            state.get("message", ""),
            route=state.get("turn_route"),
            read_only_turn=context.read_only_turn,
            confirmation=bool(state.get("confirmation")),
            explicit_build_task=any(task.kind == "BUILD" for task in self.tasks),
        )

    def proposal_eligible(self, state: FlexibleState) -> bool:
        """The route did not rule a build out. No route (off, failed, broad) leaves the model free
        to propose; that is safe because a proposal without direct authority is only staged."""
        if self.publication is not None and self.publication.discard_pending:
            # A discard turn only drops the pending work; it never proposes anything.
            return False
        raw = state.get("turn_route")
        if not raw:
            return True
        relevant = TurnRoute.model_validate(raw).relevant()
        return not relevant or RequestIntent.BUILD in relevant

    def has_build_request(self, state: FlexibleState, context: ToolContext) -> bool:
        if context.read_only_turn or state.get("side_read"):
            return False
        if self.publication is None:
            return self.build_mutation_allowed(state, context)
        return self.publication.authorizes_build(
            admitted_continuation=self.has_admitted_build_continuation(state, context),
            resolution_reply=bool(state.get("free_resolution_reply")),
            side_read=bool(state.get("side_read")),
            route=state.get("turn_route"),
        )

    def may_start_build(self, state: FlexibleState, context: ToolContext) -> bool:
        if not self.has_build_request(state, context):
            return False
        return (
            any(task.kind == "BUILD" for task in self.tasks)
            or bool(state.get("user_receipts"))
            or bool(self.publication and self.publication.confirmation)
            or context.requirements != self.trusted.requirements
        )

    def offer(self, state: FlexibleState) -> ActionOffer | None:
        if (raw := state.get("model_offer")) is None:
            return None
        offer = ActionOffer.model_validate(raw)
        if offer.step != state.get("model_calls", 0):
            raise ValueError("REACT_ACTION_OFFER_STEP_MISMATCH")
        return offer

    def policy(self, state: FlexibleState) -> ActionPolicyConfig:
        # Runs created before policy fields existed resume with all optimization off.
        return ActionPolicyConfig.model_validate(state.get("action_policy", {}))

    def records(self, state: FlexibleState) -> list[ToolRecord]:
        entries = [ToolRecord.model_validate(row) for row in state.get("ledger", [])]
        if len({(entry.origin_run_id, entry.call.call_id) for entry in entries}) != len(
            entries
        ):
            raise ValueError("REACT_DUPLICATE_CALL_ID")
        return entries

    def projection(self, state: FlexibleState) -> list[ToolRecord]:
        return project_current_tools(self.records(state), self.current(state))

    def acknowledge_control(
        self, state: FlexibleState, update: FlexibleState
    ) -> FlexibleState:
        decision = (
            decode_flexible_decision(state["decision"])
            if state.get("decision")
            else None
        )
        call = decision.control_call if decision else None
        if call is not None:
            history = [
                ControlRecord.model_validate(row)
                for row in state.get("control_history", [])
            ]
            if call.call_id not in {entry.call.call_id for entry in history}:
                history.append(
                    ControlRecord(
                        call=call,
                        code=update.get("phase", ReActPhase.REPAIR.code),
                        model_step=state.get("model_calls", 0),
                    )
                )
            update["control_history"] = [
                entry.model_dump(mode="json") for entry in history
            ]
        return update

    def repair_signature(
        self,
        state: FlexibleState,
        code: Any,
        missing: list[str] | None,
        task_indices: list[int] | None,
        reason: SubmissionReason | None,
        next_actions: list[ActionKind] | None,
    ) -> str:
        """What a refused submission and its way forward amount to, call ids aside.

        Two refusals with the same signature changed nothing the model could use: the same
        normalized decision, the same error and open obligation, the same tool results, the same
        requirements revision and the same offered actions.
        """

        def plain(value: Any) -> Any:
            if isinstance(value, dict):
                return {
                    key: plain(item)
                    for key, item in value.items()
                    if key not in {"call_id", "provider_signature"}
                }
            if isinstance(value, list):
                return [plain(item) for item in value]
            return value

        offer = state.get("model_offer") or {}
        return canonical_hash(
            cast(Any, {
                "decision": plain(state.get("decision") or {}),
                "code": str(code),
                "missing": missing or [],
                "tasks": task_indices or [],
                "reason": reason.name if reason is not None else None,
                "next": [a.value for a in next_actions] if next_actions is not None else None,
                "offer": [offer.get("tools") or [], offer.get("controls") or []],
                "revision": self.current(state).requirements.revision,
                "results": [
                    [entry.call.call_id, entry.result.status, entry.result.evidence_refs]
                    for entry in self.projection(state)
                    if entry.result is not None
                ],
            })
        )

    def stalled(
        self,
        state: FlexibleState,
        code: Any,
        missing: list[str] | None = None,
        *,
        task_indices: list[int] | None = None,
        reason: SubmissionReason | None = None,
        next_actions: list[ActionKind] | None = None,
    ) -> bool:
        # A refused submission is compared with the last one; an invalid or empty model reply has
        # nothing to compare (a fresh sample may well be valid).
        return bool(state.get("decision")) and state.get(
            "repair_signature"
        ) == self.repair_signature(state, code, missing, task_indices, reason, next_actions)

    def repair(
        self,
        state: FlexibleState,
        code: Any,
        missing: list[str] | None = None,
        *,
        task_indices: list[int] | None = None,
        reason: SubmissionReason | None = None,
        next_actions: list[ActionKind] | None = None,
    ) -> FlexibleState:
        count = state.get("repairs", 0) + 1
        signature = self.repair_signature(
            state, code, missing, task_indices, reason, next_actions
        )
        stalled = bool(state.get("decision")) and state.get("repair_signature") == signature
        logger.warning(
            "[%s] react.repair count=%s/%s code=%s missing=%s next_actions=%s phase=%s",
            str(self.trusted.run_id)[:8],
            count,
            self.limits.max_repairs,
            code,
            (missing or [])[:6],
            [a.value for a in next_actions] if next_actions is not None else "ALL",
            state.get("phase"),
        )
        observe_action(
            "react_repair",
            count=count,
            max_repairs=self.limits.max_repairs,
            code=str(code),
            phase=state.get("phase"),
            exhausted=count > self.limits.max_repairs,
            stalled=stalled,
            missing_fields=[
                str(item)[:REPAIR_TRACE_FIELD_CHARS]
                for item in (missing or [])[:REPAIR_TRACE_MAX_FIELDS]
            ],
            reason=reason.name if reason is not None else None,
        )
        # The same refusal for the same reason with nothing new is not a retry that can succeed.
        if count > self.limits.max_repairs or stalled:
            raise ValueError("REACT_VALIDATION_EXHAUSTED")
        feedback = RepairFeedback(
            code=code,
            reason=reason,
            missing_fields=missing or [],
            task_indices=task_indices or [],
            allowed_next_actions=next_actions
            if next_actions is not None
            else list(ActionKind),
        )
        return self.bounded(
            state,
            self.acknowledge_control(
                state,
                {
                    "repairs": count,
                    "repair_signature": signature,
                    "repair_feedback": feedback.model_dump(mode="json"),
                    "phase": ReActPhase.REPAIR.code,
                    "answer": {},
                },
            ),
        )

    def resolution_update(self, continued: ResolutionContinuation) -> FlexibleState:
        update: FlexibleState = {
            "reference_reply": None,
            "unit_reply": None,
            "pending_draft": continued.pending.model_dump(mode="json")
            if continued.pending
            else None,
            "phase": ReActPhase.WAITING_INPUT.code
            if continued.pending
            or (continued.admission and continued.admission.pending)
            else ReActPhase.STARTED.code,
        }
        if continued.admission:
            update.update(
                {
                    "working_requirements": continued.admission.requirements.model_dump(
                        mode="json"
                    ),
                    "pending_proposal": continued.admission.pending.model_dump(
                        mode="json"
                    )
                    if continued.admission.pending
                    else None,
                }
            )
        return update

    async def load_catalog(self, state: FlexibleState) -> FlexibleState:
        ctx = self.base_context(state)
        if ctx.catalog_ready and (ctx.catalog or self._cached_catalog is not None):
            return {}
        if self.catalog_loader is None:
            return {}
        rows = await self.catalog_loader.load(
            RequirementDraft(items=[]), self.current(state).requirements
        )
        validated = [CatalogRowV1.model_validate(row.model_dump()) for row in rows]
        ctx.catalog = validated
        ctx.catalog_ready = True
        update: FlexibleState = {
            "catalog_context": self._catalog_ref(validated),
        }
        if self.publication:
            update["publication_context"] = FlexibleExecutionContext(
                context=ctx,
                required=self.tasks,
                registered=bool((state.get("task_draft") or {}).get("tasks")),
                tool_driven=self.registering
                and not bool((state.get("task_draft") or {}).get("tasks")),
                discard_only=self.publication.discard_pending,
            ).model_dump(mode="json")
        return self.bounded(state, update)

    def initialize(
        self, state: FlexibleState, bound_input: dict[str, Any]
    ) -> FlexibleState:
        if self.publication:
            if state.get("message") != self.publication.request_message:
                raise ValueError("Graph request differs from the stored request")
            state = state | cast(FlexibleState, bound_input)
        # New turns do not inherit the prior run's optimizer snapshot. Native
        # resume skips initialization and keeps its own committed snapshot.
        initial_catalog_ref = (
            self._catalog_ref(list(self.trusted.catalog))
            if self.trusted.catalog_ready
            else None
        )
        state = state | {"catalog_context": initial_catalog_ref}
        ctx = self.current(state)
        if not ctx.execution_allowed or not ctx.read_catalog_allowed:
            raise ValueError("REACT_EXECUTION_NOT_AUTHORIZED")
        if not state.get("message", "").strip() or len(state["message"]) > 4000:
            raise ValueError("REACT_MESSAGE_INVALID")
        update: FlexibleState = {
            **cast(FlexibleState, bound_input),
            "task_draft": {"tasks": []} if self.registering else None,
            "task_resolution": TaskResolution().model_dump(mode="json")
            if self.registering
            else None,
            "working_requirements": ctx.requirements.model_dump(mode="json"),
            "requirement_admission_pending": False,
            "model_calls": 0,
            "tool_calls": 0,
            "repairs": 0,
            "unsupported_repair": None,
            "repair_feedback": None,
            "decision": None,
            "model_offer": None,
            "action_policy": self.action_policy.model_dump(mode="json"),
            "turn_route": None,
            "routing_recovery_tool": None,
            # Decided after the route (register_from_route / route_pending), not from wording.
            "side_read": False,
            "answer": {},
            "response": None,
            "control_history": [],
            "clarification": None,
            "phase": ReActPhase.STARTED.code,
            "catalog_context": initial_catalog_ref,
            "free_resolution_reply": None,
            "user_receipts": [],
            "free_task_reply": None,
            "free_amendment": None,
            "free_task_amendment": None,
        }
        if self.publication:
            # Previous-run evidence remains in immutable native ancestors. Window
            # only this new checkpoint; resume(None) never runs begin_turn again.
            previous = self.records(state)
            require_tool_results(previous)
            update["ledger"] = [
                entry.model_dump(mode="json")
                for entry in previous
                if entry.origin_run_id == ctx.run_id
            ]
            update["publication_context"] = FlexibleExecutionContext(
                context=self.trusted,
                required=self.tasks,
                registered=False,
                tool_driven=self.registering,
                discard_only=self.publication.discard_pending,
            ).model_dump(mode="json")
        if self.publication and self.publication.discard_pending:
            update.update(
                {
                    "pending_draft": None,
                    "pending_proposal": None,
                    "phase": ReActPhase.READY_TO_PUBLISH.code,
                }
            )
            return self.bounded(state, update)
        if (
            state.get("pending_draft")
            and not any(
                state.get(key)
                for key in ("reference_reply", "unit_reply", "confirmation")
            )
            and self.publication
            and (self.clarifier or self.unit_clarifier)
        ):
            update["phase"] = ReActPhase.INTERPRET_REPLY.code
            return self.bounded(state, update)
        if state.get("reference_reply") or state.get("unit_reply"):
            if (
                state.get("confirmation")
                or state.get("pending_proposal")
                or not state.get("pending_draft")
                or bool(state.get("reference_reply")) == bool(state.get("unit_reply"))
            ):
                raise ValueError(
                    "Continuation requires one reply kind and one pending resolution"
                )
            pending_resolution = PendingResolution.model_validate(
                state["pending_draft"]
            )
            continued = apply_resolution_command(
                ctx,
                pending_resolution,
                state["message"],
                self.conversation_revision,
                ClarificationReplyV1.model_validate(state["reference_reply"])
                if state.get("reference_reply")
                else None,
                UnitClarificationReplyV1.model_validate(state["unit_reply"])
                if state.get("unit_reply")
                else None,
            )
            update.update(self.resolution_update(continued))
            return self.bounded(state, update)
        if state.get("confirmation"):
            pending = (
                PendingRequirementProposal.model_validate(state["pending_proposal"])
                if state.get("pending_proposal")
                else None
            )
            admission = confirm_agent_patch(
                ctx.requirements,
                pending,
                ProposalConfirmation.model_validate(state["confirmation"]),
                owner=ctx.account_id,
                conversation_id=ctx.conversation_id,
                conversation_revision=self.conversation_revision,
            )
            update.update(
                {
                    "working_requirements": admission.requirements.model_dump(
                        mode="json"
                    ),
                    "pending_proposal": None,
                    "confirmation": None,
                }
            )
        return self.bounded(state, update)
