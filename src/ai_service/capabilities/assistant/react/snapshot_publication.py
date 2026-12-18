"""Encode validated preparation with original task source; does not publish/CAS."""

from collections.abc import Mapping
from typing import Any
from uuid import UUID

from pydantic import Field, StrictBool, model_validator

from ai_service.application.ports.stateful_conversation import (
    AcceptedConversationSnapshot,
)
from ai_service.capabilities.assistant.provenance import CatalogRowV1
from ai_service.capabilities.assistant.requirements.pending_action import (
    DISCARDED_ANSWER,
)
from ai_service.capabilities.assistant.requirements.proposals import (
    ProposalConfirmation,
)
from ai_service.capabilities.assistant.requirements.tasks import (
    TaskDraftBatch,
    validate_multi_task_spans,
    validate_requirement_build_spans,
)
from ai_service.capabilities.assistant.requirements.user_admission import (
    decode_user_requirement_receipt,
)
from ai_service.capabilities.assistant.stateful_contracts import (
    CheckpointRefV1,
    ClarificationReplyV1,
    Contract,
    TaskClarificationReplyV1,
    Text,
    UnitClarificationReplyV1,
)
from ai_service.capabilities.pc_builder.application.service import (
    PCBuildApplicationService,
)

from .action_policy import (
    derive_build_mutation_authority,
)
from .actions import (
    AskClarificationAction,
    FinalAnswerAction,
    ProposeRequirementsAction,
    RespondAction,
    decode_flexible_decision,
)
from .contracts import (
    CompletionRequirement,
    ConversationResponse,
    ToolContext,
    ToolName,
    ToolRecord,
)
from .dialogue import response_snapshot, validate_response
from .pending_commands import validate_pending_command
from .phases import ReActPhase
from .public_views import public_resolution_options
from .publication import (
    PreparedAnswerPublication,
    bind_publication_context,
    prepare_answer_publication,
    snapshot_for_requirements,
)
from .published_state import FlexiblePublishedState, build_authority_digest
from .resolution_reply import (
    FreeAmendmentV2,
    FreeResolutionReplyV2,
    FreeTaskAmendmentV2,
    FreeTaskReplyV2,
    apply_amendment_receipt,
    apply_resolution_command,
    apply_task_amendment_receipt,
    derive_resolution_reply,
    derive_task_reply,
)
from .route_tasks import (
    continues_pending,
    independent_of_pending,
    route_projection,
)
from .submissions import evidence_requirements, reconcile_registered_tasks
from .task_resolution import (
    PendingTaskDraft,
    TaskResolution,
    selections_for_pending_task,
)
from .turn_contracts import TurnRequestV2
from .waiting_publication import PreparedWaitingPublication, prepare_waiting_publication


def has_deferred_pending_work(pending: FlexiblePublishedState | None) -> bool:
    """True whenever a WAITING_INPUT turn owns deferred pending work to preserve."""
    return (
        pending is not None
        and pending.status == "WAITING_INPUT"
        and (
            pending.pending_proposal is not None
            or pending.pending_resolution is not None
            or pending.pending_task_resolution is not None
            or pending.clarification is not None
            or any(item.task.kind == "BUILD" for item in pending.task_outcomes)
        )
    )


def _is_read_only_side_action(action: object) -> bool:
    if not isinstance(action, FinalAnswerAction):
        return False
    allowed_outcomes = {"ANSWERED", "INSUFFICIENT_EVIDENCE", "DEPENDENCY_UNAVAILABLE"}
    if action.outcome == "MULTI_TASK":
        return bool(action.task_answers) and all(
            part.outcome in allowed_outcomes and part.answer.build_ref is None
            for part in action.task_answers
        )
    return action.outcome in allowed_outcomes and action.answer.build_ref is None


class FlexiblePublicationInput(Contract):
    """Trusted application records, not a model action or HTTP payload."""

    accepted: AcceptedConversationSnapshot
    task_message_id: UUID
    task_message: Text = Field(max_length=4000)
    request_message: Text = Field(max_length=4000)
    confirmation: ProposalConfirmation | None = None
    reference_reply: ClarificationReplyV1 | None = None
    unit_reply: UnitClarificationReplyV1 | None = None
    task_reply: TaskClarificationReplyV1 | None = None
    discard_pending: StrictBool = False
    read_only_turn: StrictBool = Field(
        default=False, exclude_if=lambda value: not value
    )

    @property
    def dialogue_continuation(self) -> bool:
        return bool(
            self.accepted.flexible
            and self.accepted.flexible.status == "WAITING_INPUT"
            and not self.discard_pending
            and not self.read_only_turn
            and not any(
                value is not None
                for value in (
                    self.confirmation,
                    self.reference_reply,
                    self.unit_reply,
                    self.task_reply,
                )
            )
        )

    @classmethod
    def for_request(
        cls,
        accepted: AcceptedConversationSnapshot,
        request: TurnRequestV2,
        *,
        owner: UUID | None = None,
    ) -> "FlexiblePublicationInput":
        accepted = AcceptedConversationSnapshot.model_validate(accepted.model_dump())
        request = TurnRequestV2.model_validate(request.model_dump())
        discard = False
        if request.pending_action is not None:
            if owner is None or accepted.requirement_state is None:
                raise ValueError("Replacement requires authorized snapshot context")
            validate_pending_command(
                request.pending_action,
                accepted.flexible,
                accepted.requirement_state,
                owner=owner,
                conversation_id=request.conversation_id,
                conversation_revision=request.expected_revision,
            )
            discard = request.pending_action.action == "DISCARD"
            if not discard:
                accepted = accepted.model_copy(update={"flexible": None})
        if (
            accepted.flexible
            and accepted.flexible.conversation_id != request.conversation_id
        ):
            raise ValueError(
                "Request and accepted snapshot belong to different conversations"
            )
        read_only = bool(request.selected_product_ids)
        pending = (
            accepted.flexible
            if not read_only
            and accepted.flexible
            and accepted.flexible.status == "WAITING_INPUT"
            else None
        )
        return cls(
            read_only_turn=read_only,
            discard_pending=discard,
            accepted=accepted,
            task_message_id=pending.task_message_id if pending else request.request_id,
            task_message=pending.task_message if pending else request.message,
            request_message=request.message,
            confirmation=request.confirmation,
            reference_reply=request.reference_reply,
            unit_reply=request.unit_reply,
            task_reply=request.task_reply,
        )

    def turn_input(
        self, context: ToolContext, tasks: list[CompletionRequirement]
    ) -> dict:
        if self.accepted.requirement_state != context.requirements:
            raise ValueError("Publication input differs from accepted requirements")
        pending = None if self.read_only_turn else self.accepted.flexible
        if pending:
            if pending.conversation_id != context.conversation_id:
                raise ValueError("Accepted conversation identity mismatch")
            if (
                pending.status == "WAITING_INPUT"
                and not self.discard_pending
                and (
                    self.task_message_id != pending.task_message_id
                    or self.task_message != pending.task_message
                    or tasks != [item.task for item in pending.task_outcomes]
                )
            ):
                raise ValueError("Continuation cannot replace the original task")
        if (
            sum(
                value is not None
                for value in (
                    self.confirmation,
                    self.reference_reply,
                    self.unit_reply,
                    self.task_reply,
                )
            )
            > 1
        ):
            raise ValueError("Cannot mix continuation commands")
        if self.task_reply:
            if pending is None or pending.pending_task_resolution is None:
                raise ValueError("Task selection requires an accepted pending task")
            selections_for_pending_task(
                pending.pending_task_resolution,
                self.task_reply,
                context.requirements,
            )
        return {
            "working_requirements": context.requirements.model_dump(mode="json"),
            "pending_proposal": pending.pending_proposal.model_dump(mode="json")
            if pending and pending.pending_proposal
            else None,
            "pending_draft": pending.pending_resolution.model_dump(mode="json")
            if pending and pending.pending_resolution
            else None,
            "confirmation": self.confirmation.model_dump(mode="json")
            if self.confirmation
            else None,
            "reference_reply": self.reference_reply.model_dump(mode="json")
            if self.reference_reply
            else None,
            "unit_reply": self.unit_reply.model_dump(mode="json")
            if self.unit_reply
            else None,
            "accepted_snapshot": None,
        }

    def _pending_build_task_requested(self) -> bool:
        """A waiting BUILD task whose publication recorded that BUILD authority held.

        The digest binds the pending task, conversation and requirement revision and is
        written only by accepted_snapshot_for after authorization was revalidated. A
        legacy or altered snapshot lacks a matching digest and is never continued directly.
        """
        pending = self.accepted.flexible
        return bool(
            pending is not None
            and pending.status == "WAITING_INPUT"
            and any(item.task.kind == "BUILD" for item in pending.task_outcomes)
            and self.accepted.requirement_state is not None
            and pending.build_authority
            == build_authority_digest(
                pending.conversation_id,
                pending.task_message_id,
                pending.task_message,
                self.accepted.requirement_state.revision,
            )
        )

    def pending_build_continuation_task_id(
        self, *, side_read: bool = False, route: Mapping[str, Any] | None = None
    ) -> UUID | None:
        pending = self.accepted.flexible
        if (
            self.dialogue_continuation
            and not side_read
            and not self.read_only_turn
            and not self.discard_pending
            and continues_pending(route)
            and pending is not None
            and pending.clarification is not None
            and pending.pending_proposal is None
            and pending.pending_resolution is None
            and pending.pending_task_resolution is None
            and self._pending_build_task_requested()
        ):
            return pending.task_message_id
        return None

    def pending_build_continuation_available(
        self, *, side_read: bool = False, route: Mapping[str, Any] | None = None
    ) -> bool:
        return (
            self.pending_build_continuation_task_id(side_read=side_read, route=route)
            is not None
        )

    def build_mutation_allowed(
        self, *, side_read: bool = False, route: Mapping[str, Any] | None = None
    ) -> bool:
        """Direct requirement-mutation authority: the one rule shared by runtime and revalidation.

        ``route`` is the turn route stored by the run; revalidation passes the same stored value.
        """
        if self.dialogue_continuation:
            return False
        return derive_build_mutation_authority(
            self.request_message,
            route=route,
            read_only_turn=self.read_only_turn or side_read,
            discard_pending=self.discard_pending,
            confirmation=False,
        )

    def authorizes_build(
        self, *, admitted_continuation: bool, resolution_reply: bool, side_read: bool,
        route: Mapping[str, Any] | None = None,
    ) -> bool:
        """Builder authority, independent of compiler readiness and model task drafts."""
        if self.read_only_turn or side_read or self.discard_pending:
            return False
        if self.confirmation is not None or self.build_mutation_allowed(route=route):
            return True
        if admitted_continuation and self.pending_build_continuation_available(route=route):
            return True
        return bool(
            (self.reference_reply or self.unit_reply or self.task_reply or resolution_reply)
            and self._pending_build_task_requested()
        )

    def is_side_answer(
        self,
        values: Mapping[str, Any],
        context: ToolContext,
        *,
        side_read: bool = False,
        require_ready: bool = True,
    ) -> bool:
        pending = self.accepted.flexible
        if (
            not self.dialogue_continuation
            or side_read
            or self.read_only_turn
            or self.discard_pending
            or any(
                command is not None
                for command in (
                    self.confirmation,
                    self.reference_reply,
                    self.unit_reply,
                    self.task_reply,
                )
            )
            or not has_deferred_pending_work(pending)
            or (
                pending is not None
                and pending.pending_task_resolution is not None
                and values.get("task_resolution") is not None
            )
            or any(
                values.get(key) is not None
                for key in (
                    "free_resolution_reply",
                    "free_amendment",
                    "free_task_reply",
                    "free_task_amendment",
                )
            )
            or (require_ready and values.get("phase") != ReActPhase.READY_TO_PUBLISH.code)
            or values.get("response") is not None
            or values.get("user_receipts")
            or context.requirements != self.accepted.requirement_state
            or (
                values.get("working_requirements") is not None
                and values.get("working_requirements")
                != context.requirements.model_dump(mode="json")
            )
            or values.get("decision") is None
        ):
            return False
        action = decode_flexible_decision(values["decision"]).action
        if not _is_read_only_side_action(action):
            return False
        records = [ToolRecord.model_validate(row) for row in values.get("ledger", [])]
        return not any(
            row.call.name == ToolName.BUILD_PC and row.origin_run_id == context.run_id
            for row in records
        )

    def evidence_message(self, *, side_read: bool) -> str:
        """A reply resolving a pending task cannot erase its original obligations."""
        if side_read or self.read_only_turn or self.discard_pending or self.request_message == self.task_message:
            return self.request_message
        return self.task_message + "\n" + self.request_message

    def prepare(
        self,
        values: Mapping[str, Any],
        context: ToolContext,
        tasks: list[CompletionRequirement],
        service: PCBuildApplicationService,
        conversation_revision: int,
    ) -> AcceptedConversationSnapshot:
        if values.get("message") != self.request_message:
            raise ValueError("Graph request differs from the stored request")
        pending = self.accepted.flexible
        side_read = values.get("side_read", False)
        if side_read and not (
            self.dialogue_continuation and independent_of_pending(values.get("turn_route"))
        ):
            raise ValueError("Side read must be bound to the stored independent route")
        if side_read and values.get("response") is not None:
            return self.prepare_response(values, context, [], conversation_revision)
        side_answer = self.is_side_answer(values, context, side_read=side_read)
        if self.read_only_turn or side_read or side_answer:
            if (
                values.get("user_receipts")
                or context.requirements != self.accepted.requirement_state
            ):
                raise ValueError("Product reads cannot mutate accepted requirements")
            if side_read or side_answer:
                context = context.model_copy(
                    update={"read_only_turn": True, "build_mutation_allowed": False}
                )
                records = [ToolRecord.model_validate(row) for row in values.get("ledger", [])]
                tasks = evidence_requirements(values.get("decision"), records, context)
                if any(task.kind == "BUILD" for task in tasks):
                    raise ValueError("A side read cannot publish a build")
                values = dict(values) | {"pending_proposal": None, "pending_draft": None}
            prepared_read = prepare_answer_publication(
                values,
                self.accepted,
                context,
                tasks,
                service,
                user_message=self.request_message,
                build_mutation_allowed=False,
            )
            if pending and pending.status == "WAITING_INPUT":
                return AcceptedConversationSnapshot.model_validate(
                    self.accepted.model_dump()
                    | {
                        "flexible": pending.model_copy(
                            update={
                                "response": ConversationResponse(
                                    text=prepared_read.answer.text,
                                    evidence_refs=prepared_read.answer.evidence_refs,
                                )
                            }
                        ).model_dump(),
                    }
                )
            return accepted_snapshot_for(
                prepared_read,
                conversation_id=context.conversation_id,
                task_message_id=self.task_message_id,
                task_message=self.task_message,
                catalog=context.catalog,
            )
        if values.get("response") is not None:
            return self.prepare_response(values, context, tasks, conversation_revision)
        if self.discard_pending:
            if (
                pending is None
                or values.get("phase") != ReActPhase.READY_TO_PUBLISH.code
                or values.get("working_requirements")
                != context.requirements.model_dump(mode="json")
                or context.requirements != self.accepted.requirement_state
                or any(
                    values.get(key) is not None
                    for key in ("pending_draft", "pending_proposal", "clarification")
                )
                or values.get("answer")
                or tasks
            ):
                raise ValueError(
                    "Discard must preserve accepted state without answering tasks"
                )
            discarded = FlexiblePublishedState(
                conversation_id=context.conversation_id,
                task_message_id=pending.task_message_id,
                task_message=pending.task_message,
                status="DISCARDED",
                administrative_message=DISCARDED_ANSWER,
                waiting_tasks=pending.task_outcomes,
            )
            return AcceptedConversationSnapshot.model_validate(
                self.accepted.model_dump() | {"flexible": discarded.model_dump()}
            )
        if values.get("free_task_amendment") is not None:
            if (
                pending is None
                or pending.pending_task_resolution is None
                or any(
                    command is not None
                    for command in (
                        self.task_reply,
                        self.reference_reply,
                        self.unit_reply,
                        self.confirmation,
                    )
                )
            ):
                raise ValueError(
                    "Task amendment requires accepted source and no stored command"
                )
            if (
                values.get("free_task_reply") is not None
                and derive_task_reply(
                    FreeTaskReplyV2.model_validate(values["free_task_reply"]),
                    self.request_message,
                    pending.pending_task_resolution,
                    context.run_id,
                )
                is not None
            ):
                raise ValueError("Cannot combine task choice and amendment")
            amended = apply_task_amendment_receipt(
                FreeTaskAmendmentV2.model_validate(values["free_task_amendment"]),
                context,
                pending.pending_task_resolution,
                self.request_message,
            )
            working_base = self.accepted.model_copy(
                update={
                    "flexible": pending.model_copy(
                        update={"pending_task_resolution": amended}
                    )
                }
            )
            return self.model_copy(update={"accepted": working_base}).prepare(
                dict(values) | {"free_task_amendment": None, "free_task_reply": None},
                context,
                tasks,
                service,
                conversation_revision,
            )
        if values.get("free_amendment") is not None:
            if (
                pending is None
                or pending.pending_resolution is None
                or any(
                    command is not None
                    for command in (
                        self.confirmation,
                        self.reference_reply,
                        self.unit_reply,
                        self.task_reply,
                    )
                )
            ):
                raise ValueError(
                    "Amendment requires accepted source and no stored command"
                )
            if values.get("free_resolution_reply") is not None:
                reference, unit = derive_resolution_reply(
                    FreeResolutionReplyV2.model_validate(
                        values["free_resolution_reply"]
                    ),
                    self.request_message,
                    pending.pending_resolution,
                    context.run_id,
                )
                if reference or unit:
                    raise ValueError("Cannot combine choice and amendment")
            amendment_receipt = FreeAmendmentV2.model_validate(values["free_amendment"])
            continued = apply_amendment_receipt(
                amendment_receipt,
                context,
                pending.pending_resolution,
                self.request_message,
                conversation_revision,
            )
            if (
                continued.pending is None
                and continued.admission
                and continued.admission.pending is None
            ):
                if (
                    continued.admission.disposition != "ACCEPT"
                    or continued.admission.content_changed
                    or continued.admission.requirements != context.requirements
                ):
                    raise ValueError(
                        "No-op amendment cannot change accepted requirements"
                    )
                return self.prepare(
                    dict(values)
                    | {"free_amendment": None, "free_resolution_reply": None},
                    context,
                    tasks,
                    service,
                    conversation_revision,
                )
            amended_publication = prepare_waiting_publication(
                values,
                self.accepted,
                context,
                tasks,
                source_message=self.request_message,
                conversation_revision=conversation_revision,
                accepted_resolution=pending.pending_resolution,
                amendment=amendment_receipt.amendment,
            )
            return accepted_snapshot_for(
                amended_publication,
                conversation_id=context.conversation_id,
                task_message_id=self.task_message_id,
                task_message=self.task_message,
                catalog=context.catalog,
                build_authorized=self._pending_build_task_requested(),
            )
        if values.get("free_task_reply") is not None:
            if (
                pending is None
                or pending.pending_task_resolution is None
                or any(
                    command is not None
                    for command in (
                        self.task_reply,
                        self.reference_reply,
                        self.unit_reply,
                        self.confirmation,
                    )
                )
            ):
                raise ValueError(
                    "Free task choice requires accepted source and no stored command"
                )
            reply = derive_task_reply(
                FreeTaskReplyV2.model_validate(values["free_task_reply"]),
                self.request_message,
                pending.pending_task_resolution,
                context.run_id,
            )
            if reply:
                selections_for_pending_task(
                    pending.pending_task_resolution, reply, context.requirements
                )
            return self.model_copy(update={"task_reply": reply}).prepare(
                dict(values) | {"free_task_reply": None},
                context,
                tasks,
                service,
                conversation_revision,
            )
        if values.get("free_resolution_reply") is not None:
            if (
                pending is None
                or pending.pending_resolution is None
                or any(
                    command is not None
                    for command in (
                        self.confirmation,
                        self.reference_reply,
                        self.unit_reply,
                        self.task_reply,
                    )
                )
            ):
                raise ValueError(
                    "Free choice requires accepted resolution and no stored command"
                )
            receipt = FreeResolutionReplyV2.model_validate(
                values["free_resolution_reply"]
            )
            reference, unit = derive_resolution_reply(
                receipt,
                self.request_message,
                pending.pending_resolution,
                context.run_id,
            )
            if reference is not None or unit is not None:
                return self.model_copy(
                    update={"reference_reply": reference, "unit_reply": unit}
                ).prepare(
                    dict(values) | {"free_resolution_reply": None},
                    context,
                    tasks,
                    service,
                    conversation_revision,
                )
            if (
                values.get("phase") != ReActPhase.WAITING_INPUT.code
                or values.get("pending_draft")
                != pending.pending_resolution.model_dump(mode="json")
                or values.get("pending_proposal") is not None
                or values.get("answer")
                or values.get("working_requirements")
                != context.requirements.model_dump(mode="json")
            ):
                raise ValueError("Unresolved free choice cannot change accepted state")
            waiting = pending.model_copy(
                update={
                    "waiting_message": "Mình chưa nhận ra lựa chọn bạn muốn — bạn bấm vào một gợi ý bên dưới hoặc nhắn rõ hơn giúp mình nhé!",
                    "response": None,
                }
            )
            return AcceptedConversationSnapshot.model_validate(
                self.accepted.model_dump() | {"flexible": waiting.model_dump()}
            )
        task_resolution = (
            TaskResolution.model_validate(values["task_resolution"])
            if values.get("task_resolution")
            else None
        )
        if task_resolution and task_resolution.pending:
            if (
                values.get("phase") != ReActPhase.WAITING_INPUT.code
                or any(
                    values.get(key)
                    for key in ("pending_proposal", "pending_draft", "answer")
                )
                or values.get("working_requirements")
                != context.requirements.model_dump(mode="json")
                or self.accepted.requirement_state != context.requirements
                or self.confirmation
                or self.reference_reply
                or self.unit_reply
            ):
                raise ValueError(
                    "Unresolved tasks require a source-bound clarification"
                )
            draft = TaskDraftBatch.model_validate(values["task_draft"])
            draft.validate_source(self.task_message)
            question = AskClarificationAction.model_validate(
                values.get("clarification")
            )
            reasons = {item.reason for item in task_resolution.pending}
            if question.question is None or not set(question.missing_fields) <= reasons:
                raise ValueError("Question is not bound to unresolved task subjects")
            unresolved = PendingTaskDraft(
                message_id=self.task_message_id,
                message=self.task_message,
                constraints_revision=context.requirements.revision,
                tasks=draft.tasks,
                resolution=task_resolution,
                mention_overrides=pending.pending_task_resolution.mention_overrides
                if pending and pending.pending_task_resolution
                else [],
            )
            return AcceptedConversationSnapshot.model_validate(
                self.accepted.model_dump()
                | {
                    "flexible": FlexiblePublishedState(
                        conversation_id=context.conversation_id,
                        task_message_id=self.task_message_id,
                        task_message=self.task_message,
                        status="WAITING_INPUT",
                        waiting_message="Bạn chọn giúp mình đúng sản phẩm hoặc cấu hình muốn hỏi ở bên dưới để mình tư vấn chính xác nhất nhé!",
                        pending_task_resolution=unresolved,
                    ).model_dump()
                }
            )
        proposal = pending.pending_proposal if pending else None
        resolution = pending.pending_resolution if pending else None
        # Artifact without command is not evidence of an approved transition.
        proposal = proposal if self.confirmation else None
        prepared: PreparedWaitingPublication | PreparedAnswerPublication
        user_receipts = [
            decode_user_requirement_receipt(row, message=self.request_message)
            for row in values.get("user_receipts", [])
        ]
        mutation_allowed = self.build_mutation_allowed(
            side_read=side_read, route=values.get("turn_route")
        )
        expected_continuation_task_id = self.pending_build_continuation_task_id(
            side_read=side_read, route=values.get("turn_route")
        )
        if values.get("task_draft") and (values["task_draft"].get("tasks") or []):
            registered_draft = TaskDraftBatch.model_validate(values["task_draft"])
            validate_multi_task_spans(registered_draft)
            for user_receipt in user_receipts:
                if user_receipt.proposed.source_text is None:
                    validate_requirement_build_spans(
                        registered_draft, list(user_receipt.proposed.draft.items)
                    )
            if values.get("decision"):
                decided_action = decode_flexible_decision(values["decision"]).action
                if (
                    isinstance(decided_action, ProposeRequirementsAction)
                    and decided_action.source_text is None
                ):
                    validate_requirement_build_spans(
                        registered_draft, list(decided_action.draft.items)
                    )
        if values.get("phase") == ReActPhase.WAITING_INPUT.code:
            prepared = prepare_waiting_publication(
                values,
                self.accepted,
                context,
                tasks,
                source_message=self.request_message,
                conversation_revision=conversation_revision,
                accepted_proposal=proposal,
                confirmation=self.confirmation,
                accepted_resolution=resolution
                if self.reference_reply or self.unit_reply
                else None,
                reference_reply=self.reference_reply,
                unit_reply=self.unit_reply,
                user_receipts=user_receipts,
                build_mutation_allowed=mutation_allowed,
                expected_continuation_task_id=expected_continuation_task_id,
            )
        else:
            if self.reference_reply or self.unit_reply:
                if resolution is None:
                    raise ValueError(
                        "No-op resolution requires exact accepted artifact"
                    )
                continued = apply_resolution_command(
                    context,
                    resolution,
                    self.request_message,
                    conversation_revision,
                    self.reference_reply,
                    self.unit_reply,
                )
                if (
                    continued.pending is not None
                    or continued.admission is None
                    or continued.admission.disposition != "ACCEPT"
                    or continued.admission.pending is not None
                    or continued.admission.content_changed
                    or continued.admission.requirements != context.requirements
                ):
                    raise ValueError(
                        "Resolution continuation must retain pending consent"
                    )
            prepared = prepare_answer_publication(
                values,
                self.accepted,
                context.model_copy(
                    update={
                        "task_message": self.task_message,
                        "route": route_projection(
                            values.get("turn_route"),
                            self.request_message,
                            values.get("task_draft"),
                        ),
                    }
                ),
                tasks,
                service,
                accepted_proposal=proposal,
                confirmation=self.confirmation,
                conversation_revision=conversation_revision,
                user_receipts=user_receipts,
                user_message=self.request_message,
                evidence_message=self.evidence_message(side_read=False),
                build_mutation_allowed=mutation_allowed,
                expected_continuation_task_id=expected_continuation_task_id,
            )
            # Receipt replay above proves source, revision and continuation ID.
            # A valid optimizer result by itself cannot authorize publication.
            if prepared.answer.build_ref is not None and not self.authorizes_build(
                admitted_continuation=bool(user_receipts),
                resolution_reply=bool(values.get("free_resolution_reply")),
                side_read=side_read,
                route=values.get("turn_route"),
            ):
                raise ValueError("Build publication is not authorized for this turn")
        return accepted_snapshot_for(
            prepared,
            conversation_id=context.conversation_id,
            task_message_id=self.task_message_id,
            task_message=self.task_message,
            catalog=context.catalog,
            build_authorized=self.authorizes_build(
                admitted_continuation=bool(user_receipts),
                resolution_reply=bool(values.get("free_resolution_reply")),
                side_read=side_read,
                route=values.get("turn_route"),
            ),
        )

    def prepare_response(
        self,
        values: Mapping[str, Any],
        context: ToolContext,
        tasks: list[CompletionRequirement],
        conversation_revision: int,
    ) -> AcceptedConversationSnapshot:
        """Preserve pending work or replay an authorized requirements-only transition."""
        pending = self.accepted.flexible
        receipts = [
            decode_user_requirement_receipt(row, message=self.request_message)
            for row in values.get("user_receipts", [])
        ]
        continuing = self.dialogue_continuation and not receipts
        mutation_allowed = self.build_mutation_allowed(
            side_read=bool(values.get("side_read", False))
            ,
            route=values.get("turn_route"),
        )
        expected_continuation_task_id = self.pending_build_continuation_task_id(
            side_read=bool(values.get("side_read", False)),
            route=values.get("turn_route"),
        )
        context, tasks = bind_publication_context(
            self.accepted,
            context,
            tasks,
            accepted_proposal=pending.pending_proposal
            if pending and self.confirmation
            else None,
            confirmation=self.confirmation,
            conversation_revision=conversation_revision,
            user_receipts=receipts,
            user_message=self.request_message,
            build_mutation_allowed=mutation_allowed,
            expected_continuation_task_id=expected_continuation_task_id,
        )
        if (
            values.get("phase") != ReActPhase.READY_TO_PUBLISH.code
            or self.discard_pending
            or values.get("answer")
            or values.get("working_requirements")
            != context.requirements.model_dump(mode="json")
            or any(
                command is not None
                for command in (
                    self.reference_reply,
                    self.unit_reply,
                    self.task_reply,
                )
            )
            or values.get("pending_proposal")
            != (
                pending.pending_proposal.model_dump(mode="json")
                if continuing and pending and pending.pending_proposal
                else None
            )
            or values.get("pending_draft")
            != (
                pending.pending_resolution.model_dump(mode="json")
                if continuing and pending and pending.pending_resolution
                else None
            )
            or values.get("clarification") is not None
        ):
            raise ValueError(
                "A conversational response requires preserved or authorized business state"
            )
        # Empty interpreted replies may precede a side question, but never bypass
        # an actual selection/amendment that must use its own publication lane.
        if values.get("free_resolution_reply") is not None:
            if not pending or not pending.pending_resolution:
                raise ValueError("No accepted resolution for interpreted reply")
            choices = derive_resolution_reply(
                FreeResolutionReplyV2.model_validate(values["free_resolution_reply"]),
                self.request_message,
                pending.pending_resolution,
                context.run_id,
            )
            if any(choice is not None for choice in choices):
                raise ValueError("A selected resolution is not a side question")
        if values.get("free_amendment") is not None:
            receipt = FreeAmendmentV2.model_validate(values["free_amendment"])
            if receipt.amendment.replacements or receipt.amendment.discards:
                raise ValueError("A requirement amendment is not a side question")
        if values.get("free_task_reply") is not None:
            if not pending or not pending.pending_task_resolution:
                raise ValueError("No accepted task selection for interpreted reply")
            if (
                derive_task_reply(
                    FreeTaskReplyV2.model_validate(values["free_task_reply"]),
                    self.request_message,
                    pending.pending_task_resolution,
                    context.run_id,
                )
                is not None
            ):
                raise ValueError("A selected task is not a side question")
        if values.get("free_task_amendment") is not None:
            task_amendment = FreeTaskAmendmentV2.model_validate(
                values["free_task_amendment"]
            )
            if task_amendment.amendment.edits:
                raise ValueError("A task amendment is not a side question")
        action = RespondAction.model_validate(
            decode_flexible_decision(values.get("decision")).action.model_dump()
        )
        response = validate_response(
            action,
            context,
            tasks,
            [ToolRecord.model_validate(row) for row in values.get("ledger", [])],
            continuing_pending=continuing and not values.get("side_read"),
            user_message=self.request_message,
        )
        if response != ConversationResponse.model_validate(values["response"]):
            raise ValueError("Response differs from revalidated candidate")
        base = (
            self.accepted
            if continuing
            else snapshot_for_requirements(self.accepted, context).model_copy(
                update={"flexible": None}
            )
        )
        return response_snapshot(
            base,
            response,
            conversation_id=context.conversation_id,
            message_id=self.task_message_id,
            message=self.task_message,
        )


class FlexibleExecutionContext(Contract):
    """Application-written begin-turn channel; model actions cannot update it."""

    context: ToolContext
    required: list[CompletionRequirement] = Field(max_length=8)
    registered: StrictBool
    tool_driven: StrictBool = False
    discard_only: StrictBool = Field(default=False, exclude_if=lambda value: not value)

    @model_validator(mode="after")
    def task_mode(self) -> "FlexibleExecutionContext":
        if self.tool_driven and (self.required or self.registered):
            raise ValueError("Tool-driven completion cannot replace fixed tasks")
        if self.discard_only:
            if self.registered or self.required:
                raise ValueError("Discard is not a requested-task execution")
        elif self.required and self.registered:
            raise ValueError("Dynamic registration cannot also supply fixed tasks")
        return self


def revalidate_flexible_publication(
    values: Mapping[str, Any],
    accepted: AcceptedConversationSnapshot,
    request: TurnRequestV2,
    *,
    owner: UUID,
    run_id: UUID,
    base_ref: CheckpointRefV1,
    service: PCBuildApplicationService,
) -> AcceptedConversationSnapshot:
    execution = FlexibleExecutionContext.model_validate(
        values.get("publication_context")
    )
    ctx = execution.context
    if ctx.read_only_turn != bool(request.selected_product_ids):
        raise ValueError("Read-only execution differs from stored product selection")
    if request.selected_product_ids:
        selected_task = CompletionRequirement(
            kind="COMPARE" if len(request.selected_product_ids) > 1 else "ANSWER",
            product_ids=request.selected_product_ids,
        )
        if execution.registered or execution.required != [selected_task]:
            raise ValueError("Selected-product task differs from stored request")
    if (
        ctx.account_id != owner
        or ctx.run_id != run_id
        or ctx.conversation_id != request.conversation_id
        or base_ref.thread_id != request.conversation_id
        or not ctx.read_catalog_allowed
        or not ctx.execution_allowed
        or ctx.requirements != accepted.requirement_state
    ):
        raise ValueError("Publication context does not match authorized accepted run")
    if ctx.saved_build and (
        ctx.saved_build.source_ref != base_ref
        or ctx.saved_build.snapshot != accepted.public_build
    ):
        raise ValueError("Saved build must come from the exact accepted checkpoint")
    binding = FlexiblePublicationInput.for_request(accepted, request, owner=owner)
    bootstrap_tasks = execution.required
    if execution.registered and binding.accepted.flexible:
        bootstrap_tasks = [row.task for row in binding.accepted.flexible.task_outcomes]
    binding.turn_input(ctx, bootstrap_tasks)
    tasks = execution.required
    if execution.discard_only:
        if not binding.discard_pending:
            raise ValueError("Discard context does not match stored command")
    elif binding.discard_pending:
        raise ValueError("Discard command requires a dedicated application context")
    elif execution.registered:
        draft = TaskDraftBatch.model_validate(values.get("task_draft"))
        draft.validate_source(binding.task_message)
        validate_multi_task_spans(draft)
        mutation_allowed = binding.build_mutation_allowed(
            side_read=bool(values.get("side_read", False)),
            route=values.get("turn_route"),
        )
        previous_task = (
            binding.accepted.flexible.pending_task_resolution
            if binding.accepted.flexible
            else None
        )
        if (
            any(task.kind == "BUILD" for task in draft.tasks)
            and not mutation_allowed
            and previous_task is None
        ):
            raise ValueError("Unauthorized BUILD task registration")
        resolution = TaskResolution.model_validate(values.get("task_resolution"))
        if not resolution.pending and (
            len(resolution.requirements) != len(draft.tasks)
            or [task.kind for task in resolution.requirements]
            != [task.kind for task in draft.tasks]
        ):
            raise ValueError("Registration cannot change requested outcomes")
        previous = (
            binding.accepted.flexible.pending_task_resolution
            if binding.accepted.flexible
            else None
        )
        if values.get("free_task_amendment") is not None:
            if previous is None or any(
                command is not None
                for command in (
                    request.task_reply,
                    request.reference_reply,
                    request.unit_reply,
                    request.confirmation,
                )
            ):
                raise ValueError("Task amendment conflicts with stored request")
            previous = apply_task_amendment_receipt(
                FreeTaskAmendmentV2.model_validate(values["free_task_amendment"]),
                ctx,
                previous,
                request.message,
            )
        if previous and draft.tasks != previous.tasks:
            raise ValueError("Continuation cannot replace accepted task draft")
        task_reply = request.task_reply
        if values.get("free_task_reply") is not None:
            if previous is None or any(
                command is not None
                for command in (
                    request.task_reply,
                    request.reference_reply,
                    request.unit_reply,
                    request.confirmation,
                )
            ):
                raise ValueError("Free task choice conflicts with stored request")
            task_reply = derive_task_reply(
                FreeTaskReplyV2.model_validate(values["free_task_reply"]),
                request.message,
                previous,
                ctx.run_id,
            )
        if previous:
            selected = (
                selections_for_pending_task(previous, task_reply, ctx.requirements)
                if task_reply
                else previous.resolution.bindings
            )
            expected = {
                (item.task_index, item.subject_index): item.product_id
                for item in selected
            }
            actual = {
                (item.task_index, item.subject_index): item.product_id
                for item in resolution.bindings
            }
            if any(actual.get(key) != identity for key, identity in expected.items()):
                raise ValueError("Registration dropped an accepted product selection")
        tasks = resolution.requirements
        if (
            binding.accepted.flexible
            and binding.accepted.flexible.status == "WAITING_INPUT"
            and binding.accepted.flexible.pending_task_resolution is None
            and not binding.discard_pending
            and [row.model_dump(exclude={"constraints_revision"}) for row in tasks]
            != [
                row.model_dump(exclude={"constraints_revision"})
                for row in bootstrap_tasks
            ]
        ):
            raise ValueError("Registration cannot replace accepted continuation tasks")
        # Same reconciliation as the runtime: routed tasks stay obligations and extra
        # submitted parts are validated as the model's own supporting tasks.
        tasks = reconcile_registered_tasks(
            tasks,
            values.get("decision"),
            [ToolRecord.model_validate(row) for row in values.get("ledger", [])],
            ctx.model_copy(
                update={
                    "requirements": type(ctx.requirements).model_validate(
                        values.get("working_requirements")
                    ),
                    "build_mutation_allowed": mutation_allowed,
                }
            ),
            build_authorized=binding.authorizes_build(
                admitted_continuation=False,
                resolution_reply=False,
                side_read=bool(values.get("side_read", False)),
                route=values.get("turn_route"),
            ),
        )
    elif execution.tool_driven:
        working = ctx.model_copy(
            update={
                "requirements": type(ctx.requirements).model_validate(
                    values.get("working_requirements")
                ),
                "build_mutation_allowed": binding.build_mutation_allowed(
                    side_read=bool(values.get("side_read", False)),
                    route=values.get("turn_route"),
                ),
            }
        )
        tasks = evidence_requirements(
            values.get("decision"),
            [ToolRecord.model_validate(row) for row in values.get("ledger", [])],
            working,
            build_authorized=binding.authorizes_build(
                admitted_continuation=False,
                resolution_reply=False,
                side_read=bool(values.get("side_read", False)),
                route=values.get("turn_route"),
            ),
        )
    elif not request.selected_product_ids and (
        binding.accepted.flexible is None
        or binding.accepted.flexible.status != "WAITING_INPUT"
    ):
        raise ValueError("Fresh tasks require source-bound registration")
    prepared = binding.prepare(values, ctx, tasks, service, request.expected_revision)
    persisted = AcceptedConversationSnapshot.model_validate(
        values.get("accepted_snapshot")
    )
    if prepared != persisted:
        raise ValueError("Terminal snapshot differs from application revalidation")
    return prepared


def accepted_snapshot_for(
    prepared: PreparedAnswerPublication | PreparedWaitingPublication,
    *,
    conversation_id: UUID,
    task_message_id: UUID,
    task_message: str,
    catalog: list[CatalogRowV1] | None = None,
    build_authorized: bool = False,
) -> AcceptedConversationSnapshot:
    if isinstance(prepared, PreparedAnswerPublication):
        published = FlexiblePublishedState(
            conversation_id=conversation_id,
            task_message_id=task_message_id,
            task_message=task_message,
            status=prepared.answer.status,
            answer=prepared.answer,
        )
    else:
        published = FlexiblePublishedState(
            conversation_id=conversation_id,
            task_message_id=task_message_id,
            task_message=task_message,
            status="WAITING_INPUT",
            waiting_message=prepared.assistant_message,
            waiting_tasks=prepared.task_outcomes,
            pending_proposal=prepared.pending_proposal,
            pending_resolution=prepared.pending_resolution,
            clarification=prepared.clarification,
            build_authority=build_authority_digest(
                conversation_id,
                task_message_id,
                task_message,
                prepared.snapshot.requirement_state.revision,
            )
            if build_authorized
            and prepared.snapshot.requirement_state is not None
            and any(item.task.kind == "BUILD" for item in prepared.task_outcomes)
            else None,
            resolution_options=public_resolution_options(
                prepared.pending_resolution.draft, catalog or []
            )
            if prepared.pending_resolution
            else None,
        )
    return AcceptedConversationSnapshot.model_validate(
        prepared.snapshot.model_dump() | {"flexible": published.model_dump()}
    )
