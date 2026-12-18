"""Phase 4 regression tests: proposal staging and canonical mutation authority."""

from __future__ import annotations

from uuid import UUID, uuid4, uuid5

import pytest

from ai_service.application.ports.stateful_conversation import (
    AcceptedConversationSnapshot,
)
from ai_service.capabilities.assistant.conversation_core import ConsultationStateV1
from ai_service.capabilities.assistant.provenance import canonical_hash
from ai_service.capabilities.assistant.react.action_policy import (
    ActionPolicyConfig,
    has_proposal_mutation_authority,
)
from ai_service.capabilities.assistant.react.actions import (
    ActionKind,
    FlexibleDecision,
    ProposeRequirementsAction,
    RespondAction,
)
from ai_service.capabilities.assistant.react.contracts import (
    CompletionRequirement,
    ReactLimits,
    ToolContext,
)
from ai_service.capabilities.assistant.react.control_actions import (
    ControlName,
    allowed_controls,
)
from ai_service.capabilities.assistant.react.phases import ReActPhase
from ai_service.capabilities.assistant.react.proposal_resolution import (
    resolve_requirement_proposal,
)
from ai_service.capabilities.assistant.react.publication import (
    bind_publication_context,
)
from ai_service.capabilities.assistant.react.published_state import (
    FlexiblePublishedState,
)
from ai_service.capabilities.assistant.react.snapshot_publication import (
    FlexiblePublicationInput,
)
from ai_service.capabilities.assistant.react.turn_contracts import TurnRequestV2
from ai_service.capabilities.assistant.react.waiting_publication import (
    prepare_waiting_publication,
)
from ai_service.capabilities.assistant.requirements.admission import (
    propose_agent_patch,
)
from ai_service.capabilities.assistant.requirements.contracts import (
    CanonicalRequirementState,
)
from ai_service.capabilities.assistant.requirements.proposals import (
    ProposalConfirmation,
)
from ai_service.capabilities.assistant.requirements.resolver import (
    DraftItem,
    RequirementDraft,
    resolve_draft,
)
from ai_service.capabilities.assistant.requirements.units import QuantityValue
from ai_service.capabilities.assistant.requirements.user_admission import (
    admit_source_draft,
)
from ai_service.capabilities.pc_builder.application.service import (
    PCBuildApplicationService,
)
from ai_service.infrastructure.graph.flexible_loop import build_loop_nodes
from ai_service.infrastructure.graph.flexible_state import FlexibleRuntime


def _accepted(
    *,
    conversation_id: UUID,
    state: CanonicalRequirementState | None = None,
    flexible: FlexiblePublishedState | None = None,
) -> AcceptedConversationSnapshot:
    req = state or CanonicalRequirementState()
    return AcceptedConversationSnapshot(
        consultation=ConsultationStateV1(),
        public_build=None,
        requirement_state=req,
        flexible=flexible,
    )


def _ctx(
    *,
    owner: UUID,
    conversation_id: UUID,
    run_id: UUID,
    state: CanonicalRequirementState | None = None,
    build_mutation_allowed: bool = False,
    pending_build_continuation_available: bool = False,
    read_only_turn: bool = False,
) -> ToolContext:
    return ToolContext(
        account_id=owner,
        conversation_id=conversation_id,
        run_id=run_id,
        requirements=state or CanonicalRequirementState(),
        read_catalog_allowed=True,
        execution_allowed=True,
        read_only_turn=read_only_turn,
        build_mutation_allowed=build_mutation_allowed,
        pending_build_continuation_available=pending_build_continuation_available,
    )


def _budget_action(
    *,
    source_text: str | None = "Ngân sách 30 triệu",
    continuation_task_id: UUID | None = None,
) -> ProposeRequirementsAction:
    return ProposeRequirementsAction(
        draft=RequirementDraft(
            items=[
                DraftItem(
                    target="GOAL",
                    subject="SETUP",
                    predicate="budget",
                    operator="LTE",
                    start=0,
                    end=len(source_text or "30 triệu"),
                    value=QuantityValue(amount=30_000_000, unit="VND"),
                )
            ]
        ),
        source_text=source_text,
        continuation_task_id=continuation_task_id,
    )


def test_has_proposal_mutation_authority_matrix() -> None:
    # A fresh build grant cannot validate an unrelated or missing continuation.
    pending_id = uuid4()
    for supplied, expected in [(uuid4(), pending_id), (uuid4(), None), (None, pending_id)]:
        assert not has_proposal_mutation_authority(
            read_only_turn=False,
            build_mutation_allowed=True,
            continuation_task_id=supplied,
            expected_continuation_task_id=expected,
        )
    task_id = uuid4()
    other_id = uuid4()
    # Read-only always denies, regardless of flags or IDs.
    assert not has_proposal_mutation_authority(
        read_only_turn=True,
        build_mutation_allowed=True,
        continuation_task_id=task_id,
        expected_continuation_task_id=task_id,
        confirmation=True,
    )
    # Without authority, confirmation, or matching continuation -> False.
    assert not has_proposal_mutation_authority(
        read_only_turn=False,
        build_mutation_allowed=False,
        continuation_task_id=None,
        expected_continuation_task_id=task_id,
    )
    assert not has_proposal_mutation_authority(
        read_only_turn=False,
        build_mutation_allowed=False,
        continuation_task_id=other_id,
        expected_continuation_task_id=task_id,
    )
    assert not has_proposal_mutation_authority(
        read_only_turn=False,
        build_mutation_allowed=False,
        continuation_task_id=task_id,
        expected_continuation_task_id=None,
    )
    # Valid authority paths -> True.
    assert has_proposal_mutation_authority(
        read_only_turn=False,
        build_mutation_allowed=True,
    )
    assert has_proposal_mutation_authority(
        read_only_turn=False,
        build_mutation_allowed=False,
        confirmation=True,
    )
    assert has_proposal_mutation_authority(
        read_only_turn=False,
        build_mutation_allowed=False,
        continuation_task_id=task_id,
        expected_continuation_task_id=task_id,
    )


@pytest.mark.asyncio
async def test_waiting_publication_proposal_staging_enforces_continuation_authority() -> None:
    """Staging an agent PendingRequirementProposal must fail closed without mutation
    authority or exact continuation_task_id, and succeed when bound to the pending task."""
    owner, conv_id, run_id, task_id = uuid4(), uuid4(), uuid4(), uuid4()
    state = CanonicalRequirementState()
    accepted = _accepted(conversation_id=conv_id, state=state)
    ctx = _ctx(owner=owner, conversation_id=conv_id, run_id=run_id, state=state)
    msg = "Đề xuất giảm ngân sách xuống 30 triệu"
    action = _budget_action(source_text="Ngân sách 30 triệu", continuation_task_id=task_id)
    admission = await resolve_requirement_proposal(action, ctx, msg, conversation_revision=1)
    assert hasattr(admission, "pending") and admission.pending is not None

    values = {
        "phase": ReActPhase.WAITING_INPUT.code,
        "message": msg,
        "working_requirements": state.model_dump(mode="json"),
        "decision": FlexibleDecision(action=action).model_dump(mode="json"),
        "pending_proposal": admission.pending.model_dump(mode="json"),
    }
    required = [CompletionRequirement(kind="BUILD", constraints_revision=0)]

    # 1. No mutation authority and no expected continuation -> REJECT
    with pytest.raises(ValueError, match="not authorized"):
        prepare_waiting_publication(
            values,
            accepted,
            ctx,
            required,
            source_message=msg,
            conversation_revision=1,
            build_mutation_allowed=False,
            expected_continuation_task_id=None,
        )

    # 2. Mismatched continuation_task_id -> REJECT
    with pytest.raises(ValueError, match="not authorized"):
        prepare_waiting_publication(
            values,
            accepted,
            ctx,
            required,
            source_message=msg,
            conversation_revision=1,
            build_mutation_allowed=False,
            expected_continuation_task_id=uuid4(),
        )

    # 3. Exact matching continuation_task_id -> ACCEPT staged PendingRequirementProposal
    prepared = prepare_waiting_publication(
        values,
        accepted,
        ctx,
        required,
        source_message=msg,
        conversation_revision=1,
        build_mutation_allowed=False,
        expected_continuation_task_id=task_id,
    )
    assert prepared.pending_proposal == admission.pending
    assert prepared.snapshot.requirement_state == state


def test_confirmed_proposal_grants_build_request_without_regex_dependency() -> None:
    """An explicitly confirmed PendingRequirementProposal (ProposalConfirmation) must
    authorize has_build_request() and may_start_build() even when the original task
    message is an implicit phrasing outside requests_build(); forged confirmations still fail."""
    owner, conv_id, run_id, task_id = uuid4(), uuid4(), uuid4(), uuid4()
    state = CanonicalRequirementState()
    implicit_message = "30 triệu chơi game"
    source_id = uuid5(run_id, "proposal-source")
    draft = RequirementDraft(
        items=[
            DraftItem(
                target="GOAL",
                subject="SETUP",
                predicate="budget",
                operator="LTE",
                start=0,
                end=len("30 triệu"),
                value=QuantityValue(amount=30_000_000, unit="VND"),
            )
        ]
    )
    resolved = resolve_draft(
        draft,
        message_id=source_id,
        message=implicit_message,
        state=state,
        catalog=[],
    )
    assert resolved.patch is not None
    admission = propose_agent_patch(
        state,
        resolved.patch,
        {source_id: implicit_message},
        owner=owner,
        conversation_id=conv_id,
        target_revision=1,
    )
    assert admission.pending is not None
    pending_pub = FlexiblePublishedState(
        conversation_id=conv_id,
        task_message_id=task_id,
        task_message=implicit_message,
        status="WAITING_INPUT",
        waiting_message="Xác nhận đề xuất?",
        pending_proposal=admission.pending,
    )
    accepted = _accepted(conversation_id=conv_id, state=state, flexible=pending_pub)
    confirmation = ProposalConfirmation(
        proposal_id=admission.pending.proposal_id,
        proposal_hash=admission.pending.proposal_hash,
        target_revision=admission.pending.target_revision,
        base_requirements_hash=admission.pending.base_requirements_hash,
    )
    pub_input = FlexiblePublicationInput.for_request(
        accepted, TurnRequestV2(
            conversation_id=conv_id, request_id=uuid4(), expected_revision=1,
            message="OK", confirmation=confirmation,
        ), owner=owner,
    )
    ctx = _ctx(
        owner=owner,
        conversation_id=conv_id,
        run_id=run_id,
        state=state,
    )
    runtime = FlexibleRuntime(
        trusted=ctx,
        tasks=[],
        registering=False,
        limits=ReactLimits(),
        publication=pub_input,
        conversation_revision=1,
        turn_input={},
        catalog_loader=None,
        clarifier=None,
        unit_clarifier=None,
        action_policy=ActionPolicyConfig(),
    )
    graph_state = {"message": "OK", "working_requirements": state.model_dump(mode="json")}
    assert runtime.has_build_request(graph_state, ctx) is True
    assert runtime.may_start_build(graph_state, ctx) is True
    current = runtime.current(graph_state)
    # Confirming grants the build request, never direct mutation authority: with no route a
    # further proposal is only offered for staging and has to be confirmed in turn.
    assert current.build_mutation_allowed is False
    assert ControlName.PROPOSE_REQUIREMENTS in allowed_controls([], current, None, "OK")

    # Valid confirmation merges through bind_publication_context
    bound_ctx, _ = bind_publication_context(
        accepted,
        ctx,
        [CompletionRequirement(kind="BUILD", constraints_revision=0)],
        accepted_proposal=admission.pending,
        confirmation=confirmation,
        conversation_revision=1,
    )
    assert bound_ctx.requirements.revision == 1

    # Replaying a second, source-valid edit alongside confirmation is forbidden.
    edit = _budget_action(source_text=None)
    edit.draft.items[0].target_id = next(iter(bound_ctx.requirements.goals))
    extra = admit_source_draft(
        bound_ctx.requirements, edit, run_id=ctx.run_id,
        message="30 triệu", catalog=[],
    )
    assert extra is not None
    with pytest.raises(ValueError, match="Confirmation publication"):
        bind_publication_context(
            accepted, ctx, [], accepted_proposal=admission.pending,
            confirmation=confirmation, conversation_revision=1,
            user_message="30 triệu", user_receipts=[extra],
        )

    # Forged / mismatched confirmation fails closed
    bad_confirmation = confirmation.model_copy(
        update={"proposal_hash": canonical_hash({"forged": True})}
    )
    with pytest.raises(ValueError):
        bind_publication_context(
            accepted,
            ctx,
            [CompletionRequirement(kind="BUILD", constraints_revision=0)],
            accepted_proposal=admission.pending,
            confirmation=bad_confirmation,
            conversation_revision=1,
        )


@pytest.mark.asyncio
async def test_existing_pending_proposal_fails_fast_before_catalog_load() -> None:
    """When pending_proposal is already staged in state, resolve() must reject with
    PROPOSAL_CONFIRMATION_REQUIRED without calling catalog_loader."""
    owner, conv_id, run_id = uuid4(), uuid4(), uuid4()
    state = CanonicalRequirementState()
    ctx = _ctx(
        owner=owner,
        conversation_id=conv_id,
        run_id=run_id,
        state=state,
        build_mutation_allowed=True,
    )
    loader_calls = 0

    class CountingCatalogLoader:
        async def load(self):
            nonlocal loader_calls
            loader_calls += 1
            return []

    class DummyModel:
        async def decide(self, *args, **kwargs):
            return FlexibleDecision(action=RespondAction(text="ok"))

    class DummyDispatcher:
        service = PCBuildApplicationService()

    class DummyAttempts:
        async def invoke(self, *args, **kwargs):
            return await args[-1]()

    runtime = FlexibleRuntime(
        trusted=ctx,
        tasks=[],
        registering=False,
        limits=ReactLimits(),
        publication=None,
        conversation_revision=1,
        turn_input={},
        catalog_loader=CountingCatalogLoader(),  # type: ignore[arg-type]
        clarifier=None,
        unit_clarifier=None,
        action_policy=ActionPolicyConfig(),
    )
    nodes = build_loop_nodes(
        runtime=runtime,
        model=DummyModel(),  # type: ignore[arg-type]
        dispatcher=DummyDispatcher(),  # type: ignore[arg-type]
        attempts=DummyAttempts(),  # type: ignore[arg-type]
    )
    build_msg = "Build PC RAM 32GB"
    action = ProposeRequirementsAction(
        draft=RequirementDraft(
            items=[
                DraftItem(
                    target="REQUIREMENT",
                    subject="RAM",
                    predicate="capacity",
                    operator="GTE",
                    start=build_msg.index("RAM 32GB"),
                    end=len(build_msg),
                    value=QuantityValue(amount=32, unit="GB"),
                )
            ]
        )
    )
    result = await nodes.resolve(
        {
            "message": build_msg,
            "working_requirements": state.model_dump(mode="json"),
            "pending_proposal": {"proposal_id": str(uuid4())},
            "decision": FlexibleDecision(action=action).model_dump(mode="json"),
            "repairs": 0,
            "model_calls": 1,
        }
    )
    assert loader_calls == 0
    assert result["phase"] == ReActPhase.REPAIR.code
    assert result["repair_feedback"]["code"] == "PROPOSAL_CONFIRMATION_REQUIRED"


@pytest.mark.asyncio
async def test_graph_omits_propose_requirements_when_discard_pending_denies_authority() -> None:
    """Inside the runtime loop, when discard_pending=True denies both build_mutation_allowed
    and pending_build_continuation_available, offer.controls must omit propose_requirements
    even if the user message text matches requests_build()."""
    owner, conv_id, run_id, task_id = uuid4(), uuid4(), uuid4(), uuid4()
    state = CanonicalRequirementState()
    pending_pub = FlexiblePublishedState(
        conversation_id=conv_id,
        task_message_id=task_id,
        task_message="Build PC",
        status="WAITING_INPUT",
        waiting_message="Ngân sách bao nhiêu?",
        clarification={
            "kind": ActionKind.ASK_CLARIFICATION,
            "question": "Ngân sách bao nhiêu?",
            "missing_fields": ["MISSING_BUDGET"],
        },
        waiting_tasks=[
            {
                "task": {"kind": "BUILD", "constraints_revision": 0},
                "status": "UNRESOLVED",
            }
        ],
    )
    accepted = _accepted(conversation_id=conv_id, state=state, flexible=pending_pub)
    pub_input = FlexiblePublicationInput(
        accepted=accepted,
        request_message="Bỏ build PC này",
        task_message_id=task_id,
        task_message="Build PC",
        discard_pending=True,
    )
    ctx = _ctx(owner=owner, conversation_id=conv_id, run_id=run_id, state=state)
    seen_controls: list[tuple[str, ...] | None] = []

    class CaptureModel:
        async def decide(self, message, transcript, allowed, repair, context=None):
            seen_controls.append(context.offered_controls if context else None)
            return FlexibleDecision(action=RespondAction(text="Đã hủy."))

    class DummyDispatcher:
        service = PCBuildApplicationService()

    class DummyAttempts:
        async def invoke(self, *args, **kwargs):
            return await args[-1]()

    runtime = FlexibleRuntime(
        trusted=ctx,
        tasks=[],
        registering=False,
        limits=ReactLimits(),
        publication=pub_input,
        conversation_revision=1,
        turn_input={},
        catalog_loader=None,
        clarifier=None,
        unit_clarifier=None,
        action_policy=ActionPolicyConfig(),
    )
    nodes = build_loop_nodes(
        runtime=runtime,
        model=CaptureModel(),  # type: ignore[arg-type]
        dispatcher=DummyDispatcher(),  # type: ignore[arg-type]
        attempts=DummyAttempts(),  # type: ignore[arg-type]
    )
    out = await nodes.agent(
        {
            "message": "Build PC 30 triệu",
            "working_requirements": state.model_dump(mode="json"),
            "ledger": [],
            "model_calls": 0,
            "tool_calls": 0,
            "repairs": 0,
        }
    )
    # No BUILD control survives a discard turn. ask_clarification is the typed lookup
    # control (65e57b6): it carries no requirement authority, so it is the only one allowed.
    assert set(out["model_offer"]["controls"]) <= {ControlName.ASK_CLARIFICATION.value}
    assert [set(row or ()) <= {ControlName.ASK_CLARIFICATION.value} for row in seen_controls] == [True]
    assert ControlName.PROPOSE_REQUIREMENTS.value not in out["model_offer"]["controls"]
