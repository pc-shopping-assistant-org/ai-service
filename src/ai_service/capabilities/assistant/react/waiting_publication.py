"""Prepare new waiting artifacts; no merge, checkpoint writes or CAS authority.

Existing pending commands/continuations need a separate accepted-artifact lane.
The coordinator supplies exact accepted state, stored request text and base revision.
"""

from collections.abc import Mapping
from typing import Any, Literal
from uuid import UUID, uuid5

from pydantic import Field, StrictInt, model_validator

from ai_service.application.ports.stateful_conversation import (
    AcceptedConversationSnapshot,
)
from ai_service.capabilities.assistant.provenance import canonical_hash
from ai_service.capabilities.assistant.requirements.amendment import PendingAmendment
from ai_service.capabilities.assistant.requirements.contracts import (
    CanonicalRequirementState,
    requirements_hash,
)
from ai_service.capabilities.assistant.requirements.merge import merge_requirements
from ai_service.capabilities.assistant.requirements.pending_resolution import (
    PendingResolution,
    amendment_source_id,
    continue_amendment,
    continue_reference,
    continue_unit,
    unit_reply_source_id,
)
from ai_service.capabilities.assistant.requirements.proposals import (
    PendingRequirementProposal,
    ProposalConfirmation,
)
from ai_service.capabilities.assistant.requirements.resolver import (
    DraftItem,
    PendingDraft,
    Resolution,
    resolve_draft,
)
from ai_service.capabilities.assistant.requirements.units import UnresolvedQuantityValue
from ai_service.capabilities.assistant.requirements.user_admission import (
    UserRequirementReceipt,
)
from ai_service.capabilities.assistant.stateful_contracts import (
    ClarificationReplyV1,
    Contract,
    Text,
    UnitClarificationReplyV1,
)

from .action_policy import (
    derive_build_mutation_authority,
    has_pending_build_continuation_authority,
    has_proposal_mutation_authority,
)
from .actions import (
    AskClarificationAction,
    ProposeRequirementsAction,
    decode_flexible_decision,
)
from .build_clarification import (
    build_clarification,
    unsupported_limitation,
    unsupported_requirements,
)
from .contracts import CompletionRequirement, ToolContext
from .outcomes import TaskOutcome
from .phases import ReActPhase
from .publication import bind_publication_context, snapshot_for_requirements

_SUBJECT_LABELS: dict[str, str] = {
    "SETUP": "cấu hình",
    "WORKLOAD": "nhu cầu",
    "CPU": "CPU",
    "MAINBOARD": "mainboard",
    "RAM": "RAM",
    "GPU": "GPU",
    "STORAGE": "ổ cứng",
    "PSU": "nguồn",
    "CASE": "vỏ máy",
    "COOLER": "tản nhiệt",
    "MONITOR": "màn hình",
    "KEYBOARD": "bàn phím",
    "MOUSE": "chuột",
    "HEADSET": "tai nghe",
}
_PENDING_REASON_MESSAGES: dict[str, str] = {
    "QUANTITY_UNIT_REQUIRED": "Mình thấy có thông số chưa kèm đơn vị — bạn chọn nhanh đơn vị bên dưới (ví dụ GB, TB, VND...) giúp mình nhé!",
    "QUANTITY_EVIDENCE_MISMATCH": "Thông số bạn vừa nêu chưa khớp rõ đơn vị. Bạn nhắn lại kèm đơn vị giúp mình nhé (ví dụ: 32 GB RAM, 25 triệu VND).",
    "QUANTITY_EVIDENCE_AMBIGUOUS": "Thông số số lượng này có thể hiểu theo vài cách khác nhau — bạn chốt giúp mình một mức cụ thể hơn nhé!",
    "AMBIGUOUS_REFERENCE": "Mình tìm thấy vài mẫu linh kiện khớp với tên bạn nêu. Bạn chọn đúng mẫu mình ưng ở bên dưới nhé!",
    "AMBIGUOUS_VARIANT": "Mình tìm thấy vài mẫu linh kiện khớp với tên bạn nêu. Bạn chọn đúng mẫu mình ưng ở bên dưới nhé!",
    "AMBIGUOUS_PART": "Mình tìm thấy vài mẫu linh kiện khớp với tên bạn nêu. Bạn chọn đúng mẫu mình ưng ở bên dưới nhé!",
    "PART_NOT_FOUND": "Mình chưa tìm thấy mẫu linh kiện khớp chính xác trong kho hiện tại. Bạn có muốn đổi sang mẫu khác không?",
    "VARIANT_NOT_FOUND": "Mình chưa tìm thấy mẫu linh kiện khớp chính xác trong kho hiện tại. Bạn có muốn đổi sang mẫu khác không?",
    "REPLACEMENT_TARGET_REQUIRED": "Bạn muốn thay đổi yêu cầu nào đã đặt trước đó? Nhắn rõ giúp mình để mình cập nhật ngay nhé!",
}
_DEFAULT_PENDING_MESSAGE = "Mình cần bạn làm rõ thêm một chút trước khi tiếp tục nhé!"


def _unresolved_quantity_hint(item: DraftItem) -> tuple[str, str | None, int | None]:
    amount = (
        item.value.amount
        if isinstance(item.value, UnresolvedQuantityValue)
        else None
    )
    subject = _SUBJECT_LABELS.get(item.subject, item.subject)
    if item.predicate == "budget":
        base, example = "ngân sách", "triệu"
    elif item.predicate == "accessory_budget":
        base, example = "ngân sách phụ kiện", "triệu"
    elif item.predicate == "capacity":
        base = subject
        example = (
            "TB"
            if item.subject == "STORAGE" and amount is not None and amount <= 8
            else "GB"
        )
    elif item.predicate in {"vram", "vram_gb"}:
        base, example = "VRAM", "GB"
    elif item.predicate == "wattage":
        base = "công suất nguồn" if item.subject == "PSU" else f"công suất {subject}"
        example = "W"
    elif item.predicate == "fps":
        base, example = "mức FPS", "FPS"
    else:
        base, example = subject, None
    label = f"{base} {amount}" if amount is not None else base
    return label, example, amount


def _format_unit_required_message(resolution: Resolution) -> str:
    hints: list[tuple[str, str | None, int | None]] = []
    for pending_item in resolution.pending:
        if pending_item.reason != "QUANTITY_UNIT_REQUIRED":
            continue
        if 0 <= pending_item.item_index < len(resolution.draft.items):
            hints.append(
                _unresolved_quantity_hint(resolution.draft.items[pending_item.item_index])
            )
    if not hints:
        return _PENDING_REASON_MESSAGES["QUANTITY_UNIT_REQUIRED"]
    if len(hints) == 1:
        label, example, amount = hints[0]
        if example == "triệu" and amount is not None:
            return (
                f"Mình thấy bạn ghi **{label}** nhưng chưa rõ đơn vị — "
                f"bạn nhắn rõ hơn (ví dụ **{amount} triệu**) hoặc chọn đơn vị bên dưới giúp mình nhé!"
            )
        if example is not None and amount is not None:
            return (
                f"Mình thấy bạn ghi **{label}** nhưng chưa kèm đơn vị — "
                f"bạn chọn nhanh đơn vị bên dưới (ví dụ **{amount} {example}**) để mình tiếp tục nhé!"
            )
        return (
            f"Mình thấy bạn ghi **{label}** nhưng chưa kèm đơn vị — "
            "bạn chọn nhanh đơn vị bên dưới để mình tiếp tục nhé!"
        )
    joined = ", ".join(f"**{label}**" for label, _, _ in hints)
    return (
        f"Mình thấy các thông số {joined} chưa kèm đơn vị — "
        "bạn chọn nhanh đơn vị bên dưới giúp mình nhé!"
    )


def _format_pending_resolution_message(
    resolution_or_reasons: Resolution | list[str],
    *,
    state: CanonicalRequirementState | None = None,
) -> str:
    if isinstance(resolution_or_reasons, Resolution):
        resolution: Resolution | None = resolution_or_reasons
        reasons = list(
            dict.fromkeys(item.reason for item in resolution_or_reasons.pending)
        )
    else:
        resolution = None
        reasons = list(dict.fromkeys(resolution_or_reasons))
    messages: list[str] = []
    for reason in reasons:
        if reason == "QUANTITY_UNIT_REQUIRED" and resolution is not None:
            messages.append(_format_unit_required_message(resolution))
        else:
            messages.append(
                _PENDING_REASON_MESSAGES.get(reason, _DEFAULT_PENDING_MESSAGE)
            )
    if (
        resolution is not None
        and "QUANTITY_UNIT_REQUIRED" in reasons
        and state is not None
        and not any(
            req.subject == "SETUP" and req.predicate == "budget"
            for req in (*state.goals.values(), *state.requirements.values())
        )
        and not any(
            item.subject == "SETUP" and item.predicate == "budget"
            for item in resolution.draft.items
        )
    ):
        messages.append(
            "Ngoài ra, bạn dự kiến ngân sách khoảng bao nhiêu cho bộ PC này nhé?"
        )
    deduped = list(dict.fromkeys(messages))
    return " ".join(deduped) if deduped else _DEFAULT_PENDING_MESSAGE


class PreparedWaitingPublication(Contract):
    schema_version: StrictInt = Field(default=2, ge=2, le=2)
    status: Literal["WAITING_INPUT"] = "WAITING_INPUT"
    snapshot: AcceptedConversationSnapshot
    assistant_message: Text
    pending_proposal: PendingRequirementProposal | None = None
    pending_resolution: PendingResolution | None = None
    clarification: AskClarificationAction | None = None
    task_outcomes: list[TaskOutcome] = Field(max_length=8)

    @model_validator(mode="after")
    def waiting_only(self) -> "PreparedWaitingPublication":
        if (
            sum(
                item is not None
                for item in (
                    self.pending_proposal,
                    self.pending_resolution,
                    self.clarification,
                )
            )
            != 1
        ):
            raise ValueError("Waiting publication requires exactly one pending kind")
        if any(task.status != "UNRESOLVED" for task in self.task_outcomes):
            raise ValueError("Waiting publication cannot complete requested tasks")
        if self.clarification is not None and self.clarification.question is None:
            raise ValueError("Waiting publication requires a resolved question")
        return self


def prepare_waiting_publication(
    values: Mapping[str, Any],
    accepted: AcceptedConversationSnapshot,
    context: ToolContext,
    required: list[CompletionRequirement],
    *,
    source_message: str,
    conversation_revision: int,
    accepted_resolution: PendingResolution | None = None,
    reference_reply: ClarificationReplyV1 | None = None,
    unit_reply: UnitClarificationReplyV1 | None = None,
    amendment: PendingAmendment | None = None,
    accepted_proposal: PendingRequirementProposal | None = None,
    confirmation: ProposalConfirmation | None = None,
    user_receipts: list[UserRequirementReceipt] | None = None,
    build_mutation_allowed: bool | None = None,
    expected_continuation_task_id: UUID | None = None,
) -> PreparedWaitingPublication:
    accepted = AcceptedConversationSnapshot.model_validate(accepted.model_dump())
    context = ToolContext.model_validate(context.model_dump())
    mutation_allowed = (not context.read_only_turn) and (
        (
            context.build_mutation_allowed
            or derive_build_mutation_authority(
                source_message,
                read_only_turn=context.read_only_turn,
                confirmation=confirmation is not None,
            )
        )
        if build_mutation_allowed is None
        else build_mutation_allowed
    )
    tasks = [
        CompletionRequirement.model_validate(task.model_dump()) for task in required
    ]
    if (
        values.get("phase") != ReActPhase.WAITING_INPUT.code
        or values.get("message") != source_message
        or not source_message.strip()
        or len(source_message) > 4000
        or conversation_revision < 0
        or values.get("answer")
        or not context.execution_allowed
        or not context.read_catalog_allowed
        or accepted.requirement_state is None
        or accepted.public_clarification is not None
        or accepted.pending_tasks is not None
    ):
        raise ValueError(
            "New waiting publication requires stored request and non-pending accepted base"
        )
    if (accepted_proposal is not None or confirmation is not None) and any(
        value is not None
        for value in (accepted_resolution, reference_reply, unit_reply, amendment)
    ):
        raise ValueError("Cannot mix confirmation and resolution commands")
    context, tasks = bind_publication_context(
        accepted,
        context,
        tasks,
        accepted_proposal=accepted_proposal,
        confirmation=confirmation,
        conversation_revision=conversation_revision,
        user_receipts=user_receipts,
        user_message=source_message,
        build_mutation_allowed=mutation_allowed,
        expected_continuation_task_id=expected_continuation_task_id,
    )
    state = CanonicalRequirementState.model_validate(values.get("working_requirements"))
    if state != context.requirements:
        raise ValueError(
            "Waiting artifact differs from the accepted command transition"
        )
    keys = ("pending_proposal", "pending_draft", "clarification")
    if sum(values.get(key) is not None for key in keys) != 1:
        raise ValueError("Conflicting or missing waiting artifact")
    task_outcomes = [TaskOutcome(task=task, status="UNRESOLVED") for task in tasks]
    snapshot = snapshot_for_requirements(accepted, context)
    if any(
        value is not None
        for value in (accepted_resolution, reference_reply, unit_reply, amendment)
    ):
        if (
            accepted_resolution is None
            or sum(
                item is not None for item in (reference_reply, unit_reply, amendment)
            )
            != 1
        ):
            raise ValueError(
                "Waiting continuation requires exact accepted artifact and one stored reply"
            )
        if amendment is not None:
            continued = continue_amendment(
                state,
                accepted_resolution,
                amendment,
                context.catalog,
                message_id=amendment_source_id(
                    context.run_id, source_message, amendment
                ),
                message=source_message,
                owner=context.account_id,
                conversation_id=context.conversation_id,
                conversation_revision=conversation_revision,
            )
        elif reference_reply is not None:
            continued = continue_reference(
                state,
                accepted_resolution,
                reference_reply,
                context.catalog,
                owner=context.account_id,
                conversation_id=context.conversation_id,
                conversation_revision=conversation_revision,
            )
        else:
            assert unit_reply is not None
            continued = continue_unit(
                state,
                accepted_resolution,
                unit_reply,
                context.catalog,
                message_id=unit_reply_source_id(
                    context.run_id, source_message, unit_reply
                ),
                message=source_message,
                owner=context.account_id,
                conversation_id=context.conversation_id,
                conversation_revision=conversation_revision,
            )
        if continued.pending is not None:
            actual_resolution = PendingResolution.model_validate(
                values.get("pending_draft")
            )
            if actual_resolution != continued.pending:
                raise ValueError(
                    "Continuation pending result differs from accepted command"
                )
            return PreparedWaitingPublication(
                snapshot=snapshot,
                task_outcomes=task_outcomes,
                pending_resolution=actual_resolution,
                assistant_message=_format_pending_resolution_message(
                    actual_resolution.draft.resolution, state=state
                ),
            )
        expected_proposal = continued.admission.pending if continued.admission else None
        actual_proposal = PendingRequirementProposal.model_validate(
            values.get("pending_proposal")
        )
        if expected_proposal is None or actual_proposal.model_dump(
            exclude={"proposal_id", "proposal_hash"}
        ) != expected_proposal.model_dump(exclude={"proposal_id", "proposal_hash"}):
            raise ValueError(
                "Continuation proposal does not match accepted command/source"
            )
        # Newly issued IDs may differ when independently re-deriving the payload;
        # actual proposal's immutable hash was validated above. No accepted ID is replaced.
        return PreparedWaitingPublication(
            snapshot=snapshot,
            task_outcomes=task_outcomes,
            pending_proposal=actual_proposal,
            assistant_message="Mình đã ghi nhận đủ thông tin rồi! Bạn xem nhanh tóm tắt bên dưới rồi bấm xác nhận để mình lên cấu hình nhé.",
        )
    action = decode_flexible_decision(values.get("decision")).action
    if isinstance(action, AskClarificationAction):
        checked = AskClarificationAction.model_validate(values.get("clarification"))
        canonical = build_clarification(
            state,
            context.catalog,
            catalog_ready=context.catalog_ready,
            selected_reasons=set(checked.missing_fields),
        )
        if canonical is None:
            unsupported = unsupported_requirements(state, context.catalog)
            if unsupported and checked == unsupported_limitation(unsupported):
                canonical = checked
        unchanged_continuation_control = (
            expected_continuation_task_id is not None
            and any(
                isinstance(entry, Mapping)
                and entry.get("code") == ReActPhase.REQUIREMENTS_UNCHANGED.code
                and isinstance(entry.get("call"), Mapping)
                and entry["call"].get("name") == "propose_requirements"
                and isinstance(entry["call"].get("arguments"), Mapping)
                and entry["call"]["arguments"].get("continuation_task_id")
                == str(expected_continuation_task_id)
                for entry in (values.get("control_history") or ())
            )
        )
        continuation_admitted = (
            not context.read_only_turn
            and expected_continuation_task_id is not None
            and (
                (
                    bool(user_receipts)
                    and all(
                        has_pending_build_continuation_authority(
                            receipt.proposed.continuation_task_id,
                            expected_continuation_task_id,
                        )
                        for receipt in (user_receipts or ())
                    )
                )
                or unchanged_continuation_control
            )
        )
        if (
            not (mutation_allowed or confirmation is not None or continuation_admitted)
            or checked != action
            or not any(task.kind == "BUILD" for task in tasks)
            or canonical is None
            or canonical.missing_fields != sorted(set(checked.missing_fields))
            or canonical.question is None
        ):
            raise ValueError("Question is not bound to actual missing prerequisites")
        return PreparedWaitingPublication(
            snapshot=snapshot,
            task_outcomes=task_outcomes,
            clarification=canonical,
            assistant_message=canonical.question,
        )
    if action.kind != "PROPOSE_REQUIREMENTS":
        raise ValueError("Waiting artifact requires a proposal or validated question")
    action = ProposeRequirementsAction.model_validate(action.model_dump())
    if not has_proposal_mutation_authority(
        read_only_turn=context.read_only_turn,
        build_mutation_allowed=mutation_allowed,
        continuation_task_id=action.continuation_task_id,
        expected_continuation_task_id=expected_continuation_task_id,
        confirmation=confirmation is not None,
    ):
        raise ValueError("Requirement proposal is not authorized for this turn")
    text = action.source_text if action.source_text is not None else source_message
    source_id = uuid5(context.run_id, canonical_hash(action))
    resolution = resolve_draft(
        action.draft,
        message_id=source_id,
        message=text,
        state=state,
        catalog=context.catalog,
        saved_build=context.saved_build.snapshot if context.saved_build else None,
    )
    if resolution.patch is None:
        expected = PendingResolution(
            owner=context.account_id,
            conversation_id=context.conversation_id,
            target_revision=conversation_revision + 1,
            base_requirements_hash=requirements_hash(state),
            draft=PendingDraft(
                message_id=source_id,
                message=text,
                constraints_revision=state.revision,
                resolution=resolution,
            ),
        )
        actual = PendingResolution.model_validate(values.get("pending_draft"))
        if actual != expected:
            raise ValueError("Unresolved artifact differs from canonical resolution")
        return PreparedWaitingPublication(
            snapshot=snapshot,
            task_outcomes=task_outcomes,
            pending_resolution=actual,
            assistant_message=_format_pending_resolution_message(
                resolution, state=state
            ),
        )
    proposal = PendingRequirementProposal.model_validate(values.get("pending_proposal"))
    if (
        proposal.owner != context.account_id
        or proposal.conversation_id != context.conversation_id
        or proposal.target_revision != conversation_revision + 1
        or proposal.base_requirements_hash != requirements_hash(state)
        or proposal.patch != resolution.patch
        or proposal.source_messages != {source_id: text}
        or requirements_hash(
            merge_requirements(state, proposal.patch, proposal.source_messages)
        )
        == requirements_hash(state)
    ):
        raise ValueError(
            "Proposal does not match current action/source/publication target"
        )
    return PreparedWaitingPublication(
        snapshot=snapshot,
        task_outcomes=task_outcomes,
        pending_proposal=proposal,
        assistant_message="Mình đã tổng hợp yêu cầu của bạn ở bên dưới. Bạn kiểm tra nhanh rồi bấm xác nhận để mình tiến hành nhé!",
    )
