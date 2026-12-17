"""Phase 5 regression tests: multi-intent coverage, deferred work preservation,
and selective consolidation of side-answer & multi-task submission paths."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID, uuid4, uuid5

import pytest
from test_requirement_pipeline import rows

from ai_service.application.ports.stateful_conversation import (
    AcceptedConversationSnapshot,
)
from ai_service.application.ports.web_search import WebPageReadStatus
from ai_service.capabilities.assistant.conversation_core import ConsultationStateV1
from ai_service.capabilities.assistant.provenance import canonical_hash
from ai_service.capabilities.assistant.react.actions import (
    FinalAnswerAction,
)
from ai_service.capabilities.assistant.react.contracts import (
    WEB_PASSAGE_SEGMENTATION_VERSION,
    BuildResult,
    CatalogResult,
    CompletionRequirement,
    ProductEvidence,
    ReadWebPageResult,
    ResearchResult,
    ResearchSearchStep,
    ResearchSection,
    SearchWebItem,
    ToolCall,
    ToolContext,
    ToolName,
    ToolRecord,
    ToolResult,
    WebPassageRecord,
)
from ai_service.capabilities.assistant.react.control_actions import submission_decision
from ai_service.capabilities.assistant.react.outcomes import (
    InvalidTaskAnswer,
    validate_final_answer,
)
from ai_service.capabilities.assistant.react.phases import ReActPhase
from ai_service.capabilities.assistant.react.published_state import (
    FlexiblePublishedState,
)
from ai_service.capabilities.assistant.react.snapshot_publication import (
    FlexiblePublicationInput,
    has_deferred_pending_work,
)
from ai_service.capabilities.assistant.react.tools import call_hash
from ai_service.capabilities.assistant.requirements.admission import propose_agent_patch
from ai_service.capabilities.assistant.requirements.build import (
    optimize_requirements,
    verify_receipt,
)
from ai_service.capabilities.assistant.requirements.contracts import (
    CanonicalRequirementState,
    Evidence,
    Requirement,
    TextValue,
    requirements_hash,
)
from ai_service.capabilities.assistant.requirements.pending_resolution import (
    PendingResolution,
)
from ai_service.capabilities.assistant.requirements.resolver import (
    DraftItem,
    PendingDraft,
    RequirementDraft,
    resolve_draft,
)
from ai_service.capabilities.assistant.requirements.units import (
    QuantityValue,
    UnresolvedQuantityValue,
)
from ai_service.capabilities.pc_builder.application.service import (
    PCBuildApplicationService,
)
from ai_service.capabilities.web_search.research_contracts import ResearchSourceStatus
from ai_service.capabilities.web_search.source_policy import (
    OfficialSourceStatus,
    SourceTier,
)


def _headset(name: str = "Tai Nghe Gaming Logitech G Pro X", price: int = 2_399_000) -> ProductEvidence:
    pid = uuid4()
    return ProductEvidence(
        product_id=pid,
        name=name,
        price_vnd=price,
        in_stock=True,
        specifications={"gear_connection": "Có dây 3.5mm / USB"},
        evidence_ref=f"catalog:product:{pid}:aaaa1111",
        retrieved_at=datetime(2026, 12, 16, tzinfo=UTC),
    )


def _ctx(
    *,
    owner: UUID,
    conversation_id: UUID,
    run_id: UUID,
    state: CanonicalRequirementState | None = None,
    task_message: str | None = None,
    completion_requirements: list[CompletionRequirement] | None = None,
) -> ToolContext:
    return ToolContext(
        account_id=owner,
        conversation_id=conversation_id,
        run_id=run_id,
        requirements=state or CanonicalRequirementState(),
        read_catalog_allowed=True,
        execution_allowed=True,
        task_message=task_message,
        completion_requirements=completion_requirements or [],
    )


def _staged_proposal_state(owner: UUID, conv_id: UUID, run_id: UUID, state: CanonicalRequirementState):
    source_id = uuid5(run_id, "staged-proposal")
    draft = RequirementDraft(
        items=[
            DraftItem(
                target="GOAL",
                subject="SETUP",
                predicate="budget",
                operator="LTE",
                start=0,
                end=8,
                value=QuantityValue(amount=30_000_000, unit="VND"),
            )
        ]
    )
    resolved = resolve_draft(
        draft, message_id=source_id, message="30 triệu", state=state, catalog=[]
    )
    assert resolved.patch is not None
    admission = propose_agent_patch(
        state,
        resolved.patch,
        {source_id: "30 triệu"},
        owner=owner,
        conversation_id=conv_id,
        target_revision=1,
    )
    assert admission.pending is not None
    return admission.pending


def _staged_resolution_state(owner: UUID, conv_id: UUID, run_id: UUID, state: CanonicalRequirementState):
    source_id = uuid5(run_id, "staged-resolution")
    draft = RequirementDraft(
        items=[
            DraftItem(
                target="REQUIREMENT",
                subject="RAM",
                predicate="capacity",
                operator="GTE",
                start=0,
                end=6,
                value=UnresolvedQuantityValue(amount=32),
            )
        ]
    )
    resolved = resolve_draft(
        draft, message_id=source_id, message="RAM 32", state=state, catalog=[]
    )
    assert resolved.patch is None
    return PendingResolution(
        owner=owner,
        conversation_id=conv_id,
        target_revision=1,
        base_requirements_hash=requirements_hash(state),
        draft=PendingDraft(
            message_id=source_id,
            message="RAM 32",
            constraints_revision=state.revision,
            resolution=resolved,
        ),
    )


def _ready_build_state() -> CanonicalRequirementState:
    budget_id, uc_id = uuid4(), uuid4()
    return CanonicalRequirementState(
        revision=1,
        goals={
            budget_id: Requirement(
                id=budget_id,
                subject="SETUP",
                predicate="budget",
                operator="LTE",
                value=QuantityValue(amount=50_000_000, unit="VND"),
                evidence=Evidence(
                    message_id=uuid4(), start=0, end=8, quote="50 triệu"
                ),
            ),
            uc_id: Requirement(
                id=uc_id,
                subject="WORKLOAD",
                predicate="use_case",
                operator="EQ",
                value=TextValue(text="GAMING_1080P"),
                evidence=Evidence(
                    message_id=uuid4(), start=0, end=12, quote="gaming 1080p"
                ),
            ),
        },
    )


def _built_record(run_id: UUID, ctx: ToolContext) -> tuple[ToolRecord, BuildResult]:
    service = PCBuildApplicationService()
    receipt = optimize_requirements(ctx.requirements, ctx.catalog, service)
    assert receipt.outcome == "BUILT"
    report = verify_receipt(ctx.requirements, receipt, ctx.catalog)
    build_ref = uuid4()
    build_result = BuildResult(
        build_ref=build_ref,
        receipt=receipt,
        satisfaction=report,
    )
    call = ToolCall(call_id="build_1", name=ToolName.BUILD_PC, arguments={})
    res = ToolResult(
        tool_call_id="build_1",
        tool=ToolName.BUILD_PC,
        status="COMPLETED",
        input_hash=call_hash(call, ctx),
        constraints_revision=ctx.requirements.revision,
        result=build_result,
        evidence_refs=[f"build:{build_ref}"],
    )
    return ToolRecord(call=call, result=res, origin_run_id=run_id), build_result


def test_side_catalog_answer_preserves_pending_proposal_with_empty_waiting_tasks() -> None:
    """In default tool-driven mode, a staged pending_proposal has waiting_tasks=[].
    A grounded side catalog answer must publish cleanly into pending.response while
    preserving pending_proposal, task_message_id, and requirement_state untouched."""
    owner, conv_id, run_id, task_id = uuid4(), uuid4(), uuid4(), uuid4()
    state = CanonicalRequirementState()
    proposal = _staged_proposal_state(owner, conv_id, run_id, state)
    pending_pub = FlexiblePublishedState(
        conversation_id=conv_id,
        task_message_id=task_id,
        task_message="Build PC 30 triệu",
        status="WAITING_INPUT",
        waiting_message="Bạn xác nhận đề xuất nhé!",
        pending_proposal=proposal,
        waiting_tasks=[],
    )
    assert has_deferred_pending_work(pending_pub) is True
    accepted = AcceptedConversationSnapshot(
        consultation=ConsultationStateV1(),
        public_build=None,
        requirement_state=state,
        flexible=pending_pub,
    )
    side_msg = "Cho mình hỏi Tai Nghe Gaming Logitech G Pro X có hàng không?"
    ctx = _ctx(
        owner=owner,
        conversation_id=conv_id,
        run_id=run_id,
        state=state,
        task_message=side_msg,
        completion_requirements=[CompletionRequirement(kind="ANSWER")],
    )
    hs = _headset()
    cat_call = ToolCall(
        call_id="cat_1", name=ToolName.SEARCH_CATALOG, arguments={"query": "Logitech G Pro X"}
    )
    cat_res = ToolResult(
        tool_call_id="cat_1",
        tool=ToolName.SEARCH_CATALOG,
        status="COMPLETED",
        input_hash=call_hash(cat_call, ctx),
        constraints_revision=0,
        result=CatalogResult(products=[hs]),
        evidence_refs=[hs.evidence_ref],
    )
    records = [ToolRecord(call=cat_call, result=cat_res, origin_run_id=run_id)]
    decision = submission_decision(
        {
            "results": [
                {
                    "explanation": "Tai Nghe Gaming Logitech G Pro X hiện còn hàng với giá 2.399.000 VND.",
                    "refs": [hs.evidence_ref],
                }
            ]
        },
        records,
        ctx,
    )
    assert isinstance(decision.action, FinalAnswerAction)
    service = PCBuildApplicationService()
    validated = validate_final_answer(
        decision.action,
        [cat_res],
        ctx.model_copy(update={"read_only_turn": True, "build_mutation_allowed": False}),
        [CompletionRequirement(kind="ANSWER")],
        service,
        user_message=side_msg,
    )
    values = {
        "message": side_msg,
        "phase": ReActPhase.READY_TO_PUBLISH.code,
        "working_requirements": state.model_dump(mode="json"),
        "pending_proposal": proposal.model_dump(mode="json"),
        "decision": decision.model_dump(mode="json"),
        "ledger": [r.model_dump(mode="json") for r in records],
        "answer": validated.model_dump(mode="json"),
        "user_receipts": [],
    }
    pub_input = FlexiblePublicationInput(
        accepted=accepted,
        request_message=side_msg,
        task_message_id=task_id,
        task_message=pending_pub.task_message,
    )
    assert pub_input.is_side_answer(values, ctx) is True
    published = pub_input.prepare(values, ctx, [], service, conversation_revision=1)
    assert published.flexible is not None
    assert published.flexible.status == "WAITING_INPUT"
    assert published.flexible.pending_proposal == proposal
    assert published.flexible.task_message_id == task_id
    assert published.flexible.response is not None
    assert "Logitech G Pro X" in published.flexible.response.text
    assert hs.evidence_ref in published.flexible.response.evidence_refs
    assert published.requirement_state == state


def test_side_catalog_answer_preserves_pending_resolution_with_empty_waiting_tasks() -> None:
    """Grounded side catalog answer while pending_resolution (missing unit) has
    waiting_tasks=[] must succeed and preserve pending_resolution untouched."""
    owner, conv_id, run_id, task_id = uuid4(), uuid4(), uuid4(), uuid4()
    state = CanonicalRequirementState()
    resolution = _staged_resolution_state(owner, conv_id, run_id, state)
    pending_pub = FlexiblePublishedState(
        conversation_id=conv_id,
        task_message_id=task_id,
        task_message="Build PC RAM 32",
        status="WAITING_INPUT",
        waiting_message="Bạn chọn đơn vị cho RAM 32 nhé!",
        pending_resolution=resolution,
        waiting_tasks=[],
    )
    accepted = AcceptedConversationSnapshot(
        consultation=ConsultationStateV1(),
        public_build=None,
        requirement_state=state,
        flexible=pending_pub,
    )
    side_msg = "Tai Nghe Gaming Logitech G Pro X hiện bao nhiêu?"
    ctx = _ctx(
        owner=owner,
        conversation_id=conv_id,
        run_id=run_id,
        state=state,
        task_message=side_msg,
    )
    hs = _headset()
    cat_call = ToolCall(
        call_id="cat_r", name=ToolName.SEARCH_CATALOG, arguments={"query": "Logitech G Pro X"}
    )
    cat_res = ToolResult(
        tool_call_id="cat_r",
        tool=ToolName.SEARCH_CATALOG,
        status="COMPLETED",
        input_hash=call_hash(cat_call, ctx),
        constraints_revision=0,
        result=CatalogResult(products=[hs]),
        evidence_refs=[hs.evidence_ref],
    )
    records = [ToolRecord(call=cat_call, result=cat_res, origin_run_id=run_id)]
    decision = submission_decision(
        {
            "results": [
                {
                    "explanation": "Tai Nghe Gaming Logitech G Pro X hiện có giá 2.399.000 VND.",
                    "refs": [hs.evidence_ref],
                }
            ]
        },
        records,
        ctx,
    )
    assert isinstance(decision.action, FinalAnswerAction)
    service = PCBuildApplicationService()
    validated = validate_final_answer(
        decision.action,
        [cat_res],
        ctx.model_copy(update={"read_only_turn": True, "build_mutation_allowed": False}),
        [CompletionRequirement(kind="ANSWER")],
        service,
        user_message=side_msg,
    )
    values = {
        "message": side_msg,
        "phase": ReActPhase.READY_TO_PUBLISH.code,
        "working_requirements": state.model_dump(mode="json"),
        "pending_draft": resolution.model_dump(mode="json"),
        "decision": decision.model_dump(mode="json"),
        "ledger": [r.model_dump(mode="json") for r in records],
        "answer": validated.model_dump(mode="json"),
        "user_receipts": [],
    }
    pub_input = FlexiblePublicationInput(
        accepted=accepted,
        request_message=side_msg,
        task_message_id=task_id,
        task_message=pending_pub.task_message,
    )
    published = pub_input.prepare(values, ctx, [], service, conversation_revision=1)
    assert published.flexible is not None
    assert published.flexible.pending_resolution == resolution
    assert published.flexible.response is not None
    assert "2.399.000" in published.flexible.response.text


def test_multitask_auto_indexes_omitted_task_index_but_rejects_explicit_duplicates(
    realistic_catalog,
) -> None:
    """When submit_result carries multiple results and omits task_index, submission()
    assigns sequential indices [0, 1, ...]. Explicit duplicate task_index=0 MUST still
    raise InvalidTaskAnswer."""
    owner, conv_id, run_id = uuid4(), uuid4(), uuid4()
    state = _ready_build_state()
    msg = "Build PC 50 triệu gaming 1080p và tìm tai nghe Logitech G Pro X"
    ctx = _ctx(
        owner=owner,
        conversation_id=conv_id,
        run_id=run_id,
        state=state,
        task_message=msg,
        completion_requirements=[
            CompletionRequirement(kind="BUILD", constraints_revision=1),
            CompletionRequirement(kind="ANSWER"),
        ],
    ).model_copy(update={"catalog": rows(realistic_catalog)})
    build_rec, build_res = _built_record(run_id, ctx)
    hs = _headset()
    cat_call = ToolCall(
        call_id="cat_hs", name=ToolName.SEARCH_CATALOG, arguments={"query": "Logitech G Pro X"}
    )
    cat_res = ToolResult(
        tool_call_id="cat_hs",
        tool=ToolName.SEARCH_CATALOG,
        status="COMPLETED",
        input_hash=call_hash(cat_call, ctx),
        constraints_revision=1,
        result=CatalogResult(products=[hs]),
        evidence_refs=[hs.evidence_ref],
    )
    records = [build_rec, ToolRecord(call=cat_call, result=cat_res, origin_run_id=run_id)]

    # 1. Omitted task_index on multi-task submission -> auto-indexed [0, 1], COMPLETED
    decision = submission_decision(
        {
            "results": [
                {
                    "build_ref": str(build_res.build_ref),
                    "explanation": "Cấu hình đề xuất đáp ứng ngân sách 50 triệu và nhu cầu chơi game 1080p.",
                },
                {
                    "refs": [hs.evidence_ref],
                    "explanation": "Tai Nghe Gaming Logitech G Pro X hiện có giá 2.399.000 VND và còn hàng.",
                },
            ]
        },
        records,
        ctx,
    )
    assert isinstance(decision.action, FinalAnswerAction)
    assert [p.task_index for p in decision.action.task_answers] == [0, 1]
    ans = validate_final_answer(
        decision.action,
        [build_rec.result, cat_res],
        ctx,
        ctx.completion_requirements,
        PCBuildApplicationService(),
        user_message=msg,
    )
    assert ans.status == "COMPLETED"
    assert ans.outcome == "MULTI_TASK"
    assert [to.status for to in ans.task_outcomes] == ["COMPLETED", "COMPLETED"]

    # 2. Explicit duplicate task_index=0 -> MUST still reject with InvalidTaskAnswer
    dup_decision = submission_decision(
        {
            "results": [
                {
                    "task_index": 0,
                    "build_ref": str(build_res.build_ref),
                    "explanation": "Cấu hình đề xuất đáp ứng ngân sách 50 triệu.",
                },
                {
                    "task_index": 0,
                    "refs": [hs.evidence_ref],
                    "explanation": "Tai Nghe Gaming Logitech G Pro X hiện có giá 2.399.000 VND.",
                },
            ]
        },
        records,
        ctx,
    )
    assert isinstance(dup_decision.action, FinalAnswerAction)
    with pytest.raises(InvalidTaskAnswer):
        validate_final_answer(
            dup_decision.action,
            [build_rec.result, cat_res],
            ctx,
            ctx.completion_requirements,
            PCBuildApplicationService(),
            user_message=msg,
        )


def test_multitask_build_plus_partial_research_marks_consistent_task_outcome(
    realistic_catalog,
) -> None:
    """In MULTI_TASK (BUILD + RESEARCH), when BUILD succeeds and RESEARCH has partial
    evidence (official-only / SOURCE_UNAVAILABLE), Task 0 stays COMPLETED/BUILT while
    Task 1 records UNRESOLVED / INSUFFICIENT_EVIDENCE / SOURCE_UNAVAILABLE."""
    owner, conv_id, run_id = uuid4(), uuid4(), uuid4()
    state = _ready_build_state()
    msg = "Build PC 50 triệu gaming 1080p và review thực tế RTX 4070 Super"
    ctx = _ctx(
        owner=owner,
        conversation_id=conv_id,
        run_id=run_id,
        state=state,
        task_message=msg,
        completion_requirements=[
            CompletionRequirement(kind="BUILD", constraints_revision=1),
            CompletionRequirement(kind="ANSWER"),
        ],
    ).model_copy(update={"catalog": rows(realistic_catalog)})
    build_rec, build_res = _built_record(run_id, ctx)
    passage_text = "NVIDIA official specifications state RTX 4070 Super features 12GB GDDR6X memory and 220W TGP."
    page_ref = "web:official:rtx4070s"
    passage_ref = f"{page_ref}#p1"
    page = ReadWebPageResult(
        url="https://www.nvidia.com/rtx-4070-super",
        final_url="https://www.nvidia.com/rtx-4070-super",
        title="NVIDIA RTX 4070 Super Official Specs",
        status=WebPageReadStatus.READABLE,
        content=passage_text,
        content_hash=canonical_hash(passage_text),
        segmentation_version=WEB_PASSAGE_SEGMENTATION_VERSION,
        passages=[
            WebPassageRecord(
                passage_id="p1",
                evidence_ref=passage_ref,
                source_url="https://www.nvidia.com/rtx-4070-super",
                text=passage_text,
                heading="Specs",
            )
        ],
        evidence_ref=page_ref,
    )
    research = ResearchResult(
        tool=ToolName.RESEARCH_HARDWARE,
        source_policy_version="v1",
        source_policy_hash="b" * 64,
        sections=[
            ResearchSection(
                subjects=["RTX 4070 Super"],
                focus="GENERAL",
                query="RTX 4070 Super review",
                status=ResearchSourceStatus.READABLE,
                official_source_status=OfficialSourceStatus.RESOLVED,
                search_steps=[
                    ResearchSearchStep(
                        tier=SourceTier.OFFICIAL,
                        query="RTX 4070 Super specs",
                        target_domains=["nvidia.com"],
                        status=ResearchSourceStatus.READABLE,
                    ),
                    ResearchSearchStep(
                        tier=SourceTier.INDEPENDENT_REVIEW,
                        query="RTX 4070 Super review",
                        target_domains=["techpowerup.com"],
                        status=ResearchSourceStatus.NO_RESULTS,
                    ),
                ],
                results=[
                    SearchWebItem(
                        title="NVIDIA RTX 4070 Super Official Specs",
                        url="https://www.nvidia.com/rtx-4070-super",
                        snippet=passage_text,
                    )
                ],
                pages=[page],
                covered_subjects=["RTX 4070 Super"],
                missing_subjects=[],
                page_subjects={page_ref: ["RTX 4070 Super"]},
                page_tiers={page_ref: SourceTier.OFFICIAL.value},
            )
        ],
    )
    web_call = ToolCall(
        call_id="web_1",
        name=ToolName.RESEARCH_HARDWARE,
        arguments={"subjects": ["RTX 4070 Super"], "query": "review"},
    )
    web_res = ToolResult(
        tool_call_id="web_1",
        tool=ToolName.RESEARCH_HARDWARE,
        status="COMPLETED",
        input_hash=call_hash(web_call, ctx),
        constraints_revision=1,
        result=research,
        evidence_refs=[page_ref],
    )
    records = [build_rec, ToolRecord(call=web_call, result=web_res, origin_run_id=run_id)]
    decision = submission_decision(
        {
            "results": [
                {
                    "build_ref": str(build_res.build_ref),
                    "explanation": "Cấu hình đề xuất đáp ứng ngân sách 50 triệu và nhu cầu chơi game 1080p.",
                },
                {
                    "refs": [passage_ref],
                    "explanation": (
                        "Theo thông số chính hãng NVIDIA, RTX 4070 Super có 12GB GDDR6X và TGP 220W; "
                        "hiện chưa truy xuất được bài đánh giá độc lập."
                    ),
                },
            ]
        },
        records,
        ctx,
    )
    assert isinstance(decision.action, FinalAnswerAction)
    ans = validate_final_answer(
        decision.action,
        [build_rec.result, web_res],
        ctx,
        ctx.completion_requirements,
        PCBuildApplicationService(),
        user_message=msg,
    )
    assert ans.outcome == "MULTI_TASK"
    assert ans.status == "UNRESOLVED"
    assert ans.build_ref == build_res.build_ref
    assert ans.task_outcomes[0].status == "COMPLETED"
    assert ans.task_outcomes[0].outcome == "BUILT"
    assert ans.task_outcomes[1].status == "UNRESOLVED"
    assert ans.task_outcomes[1].outcome == "INSUFFICIENT_EVIDENCE"
    assert ans.task_outcomes[1].reason == "SOURCE_UNAVAILABLE"


def test_side_answer_allows_readonly_multitask_and_rejects_build_ref(
    realistic_catalog,
) -> None:
    """is_side_answer allows a read-only MULTI_TASK side answer while preserving
    pending_proposal, and MUST return False if any task carries a build_ref/BUILT."""
    owner, conv_id, run_id, task_id = uuid4(), uuid4(), uuid4(), uuid4()
    state = CanonicalRequirementState()
    proposal = _staged_proposal_state(owner, conv_id, run_id, state)
    pending_pub = FlexiblePublishedState(
        conversation_id=conv_id,
        task_message_id=task_id,
        task_message="Build PC 50 triệu",
        status="WAITING_INPUT",
        waiting_message="Xác nhận đề xuất?",
        pending_proposal=proposal,
        waiting_tasks=[],
    )
    accepted = AcceptedConversationSnapshot(
        consultation=ConsultationStateV1(),
        public_build=None,
        requirement_state=state,
        flexible=pending_pub,
    )
    hs1 = _headset("Tai Nghe Gaming Logitech G Pro X", 2_399_000)
    hs2 = _headset("Tai nghe Logitech G733 LIGHTSPEED Wireless Lilac", 2_390_000)
    side_msg = "Cho mình xem giá G Pro X và G733"
    ctx = _ctx(
        owner=owner,
        conversation_id=conv_id,
        run_id=run_id,
        state=state,
        task_message=side_msg,
    ).model_copy(update={"catalog": rows(realistic_catalog)})
    c1 = ToolCall(call_id="c1", name=ToolName.SEARCH_CATALOG, arguments={"query": "G Pro X"})
    c2 = ToolCall(call_id="c2", name=ToolName.SEARCH_CATALOG, arguments={"query": "G733"})
    r1 = ToolResult(
        tool_call_id="c1",
        tool=ToolName.SEARCH_CATALOG,
        status="COMPLETED",
        input_hash=call_hash(c1, ctx),
        constraints_revision=0,
        result=CatalogResult(products=[hs1]),
        evidence_refs=[hs1.evidence_ref],
    )
    r2 = ToolResult(
        tool_call_id="c2",
        tool=ToolName.SEARCH_CATALOG,
        status="COMPLETED",
        input_hash=call_hash(c2, ctx),
        constraints_revision=0,
        result=CatalogResult(products=[hs2]),
        evidence_refs=[hs2.evidence_ref],
    )
    records = [
        ToolRecord(call=c1, result=r1, origin_run_id=run_id),
        ToolRecord(call=c2, result=r2, origin_run_id=run_id),
    ]
    ro_decision = submission_decision(
        {
            "results": [
                {"refs": [hs1.evidence_ref], "explanation": "Logitech G Pro X có giá 2.399.000 VND."},
                {"refs": [hs2.evidence_ref], "explanation": "Logitech G733 có giá 2.390.000 VND."},
            ]
        },
        records,
        ctx,
    )
    pub_input = FlexiblePublicationInput(
        accepted=accepted,
        request_message=side_msg,
        task_message_id=task_id,
        task_message=pending_pub.task_message,
    )
    values = {
        "message": side_msg,
        "phase": ReActPhase.READY_TO_PUBLISH.code,
        "working_requirements": state.model_dump(mode="json"),
        "pending_proposal": proposal.model_dump(mode="json"),
        "decision": ro_decision.model_dump(mode="json"),
        "ledger": [r.model_dump(mode="json") for r in records],
        "user_receipts": [],
    }
    assert pub_input.is_side_answer(values, ctx) is True

    # Negative: if any task in MULTI_TASK submits a build_ref / BUILT, is_side_answer MUST be False
    build_ctx = ctx.model_copy(update={"requirements": _ready_build_state()})
    build_rec, build_res = _built_record(run_id, build_ctx)
    mixed_records = [build_rec, records[0]]
    build_decision = submission_decision(
        {
            "results": [
                {"build_ref": str(build_res.build_ref), "explanation": "Build PC 50 triệu."},
                {"refs": [hs1.evidence_ref], "explanation": "Logitech G Pro X có giá 2.399.000 VND."},
            ]
        },
        mixed_records,
        build_ctx,
    )
    bad_values = values | {
        "decision": build_decision.model_dump(mode="json"),
        "ledger": [r.model_dump(mode="json") for r in mixed_records],
    }
    assert pub_input.is_side_answer(bad_values, ctx) is False

