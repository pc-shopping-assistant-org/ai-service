"""Phase 5A targeted regressions: scoped unresolved exemptions, partial BUILD+web outcomes,
and COMPACT/CONSTRAINED maxItems on tool-driven multi-intent turns."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from uuid import uuid4

import pytest
from test_react_tools import Catalog
from test_requirement_pipeline import rows as build_rows
from test_requirement_pipeline import state as build_state

from ai_service.application.ports.stateful_conversation import (
    AcceptedConversationSnapshot,
)
from ai_service.application.ports.web_search import WebPageReadStatus
from ai_service.capabilities.assistant.react.actions import (
    ActionKind,
    FinalAnswerAction,
    RepairFeedback,
)
from ai_service.capabilities.assistant.react.contracts import (
    AnswerCandidate,
    CatalogResult,
    ComparisonResult,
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
    WebExcerpt,
)
from ai_service.capabilities.assistant.react.control_actions import submission_decision
from ai_service.capabilities.assistant.react.outcomes import (
    AnswerValidationError,
    validate_final_answer,
)
from ai_service.capabilities.assistant.react.public_views import public_tool_products
from ai_service.capabilities.assistant.react.publication import (
    prepare_answer_publication,
)
from ai_service.capabilities.assistant.react.submissions import (
    catalog_choices,
    evidence_requirements,
)
from ai_service.capabilities.assistant.react.tools import ToolDispatcher, call_hash
from ai_service.capabilities.assistant.requirements.contracts import (
    CanonicalRequirementState,
)
from ai_service.capabilities.assistant.requirements.publication import public_projection
from ai_service.capabilities.pc_builder.application.service import (
    PCBuildApplicationService,
)
from ai_service.capabilities.web_search.research_contracts import ResearchSourceStatus
from ai_service.capabilities.web_search.source_policy import (
    OfficialSourceStatus,
    SourceTier,
)
from ai_service.config.qwen import SubmissionMode
from ai_service.infrastructure.providers.react_model import (
    _build_react_request_internal,
)


def _failed_research(subjects: list[str], query: str) -> ResearchResult:
    return ResearchResult(
        tool=ToolName.RESEARCH_HARDWARE,
        source_policy_version="v1",
        source_policy_hash="c" * 64,
        sections=[
            ResearchSection(
                subjects=subjects,
                focus="GENERAL",
                query=query,
                official_source_status=OfficialSourceStatus.UNKNOWN,
                status=ResearchSourceStatus.UNAVAILABLE,
                search_steps=[
                    ResearchSearchStep(
                        tier=SourceTier.INDEPENDENT_REVIEW,
                        query=query,
                        target_domains=["rtings.com"],
                        status=ResearchSourceStatus.UNAVAILABLE,
                    )
                ],
                results=[],
                pages=[],
                covered_subjects=[],
                missing_subjects=subjects,
            )
        ],
    )


def test_unresolved_catalog_call_does_not_exempt_other_catalog_obligation(
    realistic_catalog,
) -> None:
    """Fix 5A-1: One empty search_catalog (XYZ-9999) must NOT exempt another
    catalog obligation (AOC 24G4E) of the same ToolName."""
    req = build_state()
    run_id = uuid4()
    msg = (
        "Build PC chơi game Full HD 20 triệu và báo giá màn hình AOC 24G4E ở shop "
        "và tìm chuột XYZ-9999 ở shop."
    )
    ctx = ToolContext(
        account_id=uuid4(),
        conversation_id=uuid4(),
        run_id=run_id,
        requirements=req,
        catalog=build_rows(realistic_catalog),
        read_catalog_allowed=True,
        execution_allowed=True,
        build_mutation_allowed=True,
        task_message=msg,
    )
    service = PCBuildApplicationService()
    build_call = ToolCall(call_id="build_1", name=ToolName.BUILD_PC, arguments={})
    build_res = asyncio.run(
        ToolDispatcher(Catalog(), service).execute(build_call, ctx)
    )
    aoc = ProductEvidence(
        product_id=uuid4(),
        name="MÀN HÌNH AOC 24G4E (23.8 INCH/FHD/FAST IPS/180HZ)",
        price_vnd=4_690_000,
        in_stock=True,
        specifications={"refresh_hz": 180},
        evidence_ref=f"catalog:product:{uuid4()}:aaaa1111",
        retrieved_at=datetime(2026, 12, 17, tzinfo=UTC),
    )
    aoc_call = ToolCall(
        call_id="cat_aoc", name=ToolName.SEARCH_CATALOG, arguments={"query": "AOC 24G4E"}
    )
    aoc_res = ToolResult(
        tool_call_id="cat_aoc",
        tool=ToolName.SEARCH_CATALOG,
        status="COMPLETED",
        input_hash=call_hash(aoc_call, ctx),
        constraints_revision=req.revision,
        result=CatalogResult(products=[aoc]),
        evidence_refs=[aoc.evidence_ref],
    )
    xyz_call = ToolCall(
        call_id="cat_xyz", name=ToolName.SEARCH_CATALOG, arguments={"query": "XYZ-9999"}
    )
    xyz_res = ToolResult(
        tool_call_id="cat_xyz",
        tool=ToolName.SEARCH_CATALOG,
        status="COMPLETED",
        input_hash=call_hash(xyz_call, ctx),
        constraints_revision=req.revision,
        result=CatalogResult(products=[]),
        evidence_refs=[],
    )
    records = [
        ToolRecord(call=build_call, result=build_res, origin_run_id=run_id, model_step=1),
        ToolRecord(call=aoc_call, result=aoc_res, origin_run_id=run_id, model_step=2),
        ToolRecord(call=xyz_call, result=xyz_res, origin_run_id=run_id, model_step=2),
    ]
    ledger = [r.result for r in records if r.result]

    # Omitting AOC 24G4E while citing empty XYZ-9999 must FAIL (not exempted by ToolName.SEARCH_CATALOG)
    omitting_aoc = submission_decision(
        {
            "results": [
                {
                    "build_ref": str(build_res.result.build_ref),
                    "refs": list(build_res.evidence_refs),
                    "explanation": "Đã dựng cấu hình PC 20 triệu.",
                },
                {
                    "calls": ["cat_xyz"],
                    "explanation": "Shop hiện không có chuột XYZ-9999.",
                },
            ]
        },
        records,
        ctx,
    )
    assert isinstance(omitting_aoc.action, FinalAnswerAction)
    inferred_2 = evidence_requirements(omitting_aoc.model_dump(mode="json"), records, ctx)
    with pytest.raises(AnswerValidationError) as exc:
        validate_final_answer(
            omitting_aoc.action,
            ledger,
            ctx,
            inferred_2,
            service,
            user_message=msg,
            records=records,
        )
    assert exc.value.repair_code == "MISSING_EVIDENCE"

    # Submitting build + AOC 24G4E + unresolved XYZ-9999 passes with exact partial outcomes & cards
    complete_partial = submission_decision(
        {
            "results": [
                {
                    "build_ref": str(build_res.result.build_ref),
                    "refs": list(build_res.evidence_refs),
                    "explanation": "Đã dựng cấu hình PC 20 triệu.",
                },
                {
                    "refs": [aoc.evidence_ref],
                    "explanation": "MÀN HÌNH AOC 24G4E (23.8 INCH/FHD/FAST IPS/180HZ) có giá 4.690.000 VND tại shop.",
                },
                {
                    "calls": ["cat_xyz"],
                    "explanation": "Shop hiện không có chuột XYZ-9999.",
                },
            ]
        },
        records,
        ctx,
    )
    assert isinstance(complete_partial.action, FinalAnswerAction)
    inferred_3 = evidence_requirements(complete_partial.model_dump(mode="json"), records, ctx)
    answer = validate_final_answer(
        complete_partial.action,
        ledger,
        ctx,
        inferred_3,
        service,
        user_message=msg,
        records=records,
    )
    assert answer.outcome == "MULTI_TASK"
    assert answer.status == "UNRESOLVED"
    assert answer.build_ref == build_res.result.build_ref
    assert [t.status for t in answer.task_outcomes] == ["COMPLETED", "COMPLETED", "UNRESOLVED"]
    assert [c.id for c in public_tool_products(records, answer.evidence_refs)] == [aoc.product_id]


def test_unresolved_research_subject_does_not_exempt_other_research_subject() -> None:
    """Fix 5A-1: Failed research_hardware for RTX 5070 must NOT exempt RX 9070."""
    run_id = uuid4()
    msg = (
        "Kiểm tra thông số chính thức của RTX 5070 theo ASUS "
        "và kiểm tra thông số chính thức của RX 9070 theo ASUS."
    )
    ctx = ToolContext(
        account_id=uuid4(),
        conversation_id=uuid4(),
        run_id=run_id,
        requirements=CanonicalRequirementState(),
        read_catalog_allowed=True,
        execution_allowed=True,
        task_message=msg,
    )
    cat_prod = ProductEvidence(
        product_id=uuid4(),
        name="ASUS TUF Gaming RTX 5070",
        price_vnd=18_990_000,
        in_stock=True,
        specifications={},
        evidence_ref=f"catalog:product:{uuid4()}:bbbb2222",
        retrieved_at=datetime(2026, 12, 17, tzinfo=UTC),
    )
    cat_call = ToolCall(
        call_id="cat_1", name=ToolName.SEARCH_CATALOG, arguments={"query": "RTX 5070"}
    )
    cat_res = ToolResult(
        tool_call_id="cat_1",
        tool=ToolName.SEARCH_CATALOG,
        status="COMPLETED",
        input_hash=call_hash(cat_call, ctx),
        constraints_revision=0,
        result=CatalogResult(products=[cat_prod]),
        evidence_refs=[cat_prod.evidence_ref],
    )
    web_call = ToolCall(
        call_id="web_5070",
        name=ToolName.RESEARCH_HARDWARE,
        arguments={"subjects": ["RTX 5070"], "query": "official specifications"},
    )
    web_res = ToolResult(
        tool_call_id="web_5070",
        tool=ToolName.RESEARCH_HARDWARE,
        status="COMPLETED",
        input_hash=call_hash(web_call, ctx),
        constraints_revision=0,
        result=_failed_research(["RTX 5070"], "RTX 5070 official specifications"),
        evidence_refs=[],
    )
    records = [
        ToolRecord(call=cat_call, result=cat_res, origin_run_id=run_id, model_step=1),
        ToolRecord(call=web_call, result=web_res, origin_run_id=run_id, model_step=1),
    ]
    decision = submission_decision(
        {
            "results": [
                {
                    "refs": [cat_prod.evidence_ref],
                    "calls": ["web_5070"],
                    "explanation": "ASUS TUF Gaming RTX 5070 có giá 18.990.000 VND; chưa đọc được trang hãng cho RTX 5070.",
                }
            ]
        },
        records,
        ctx,
    )
    assert isinstance(decision.action, FinalAnswerAction)
    with pytest.raises(AnswerValidationError) as exc:
        validate_final_answer(
            decision.action,
            [cat_res, web_res],
            ctx,
            [CompletionRequirement(kind="ANSWER")],
            PCBuildApplicationService(),
            user_message=msg,
            records=records,
        )
    assert exc.value.repair_code == "MISSING_EVIDENCE"
    assert "rx 9070" in str(exc.value).casefold()


def test_built_plus_failed_web_research_requires_separate_partial_results_and_publishes_honestly(
    realistic_catalog,
) -> None:
    """Fix 5A-2: Single-result BUILT + failed web call cannot silently publish COMPLETED;
    submitting separate build + unresolved research results preserves build_ref and UNRESOLVED status."""
    req = build_state()
    run_id = uuid4()
    msg = "Build PC chơi game 30 triệu và kiểm tra thông số chính thức RTX 5070 theo ASUS."
    ctx = ToolContext(
        account_id=uuid4(),
        conversation_id=uuid4(),
        run_id=run_id,
        requirements=req,
        catalog=build_rows(realistic_catalog),
        read_catalog_allowed=True,
        execution_allowed=True,
        build_mutation_allowed=True,
        task_message=msg,
    )
    service = PCBuildApplicationService()
    build_call = ToolCall(call_id="build_1", name=ToolName.BUILD_PC, arguments={})
    build_res = asyncio.run(
        ToolDispatcher(Catalog(), service).execute(build_call, ctx)
    )
    web_call = ToolCall(
        call_id="web_1",
        name=ToolName.RESEARCH_HARDWARE,
        arguments={"subjects": ["RTX 5070"], "query": "official specifications"},
    )
    web_res = ToolResult(
        tool_call_id="web_1",
        tool=ToolName.RESEARCH_HARDWARE,
        status="COMPLETED",
        input_hash=call_hash(web_call, ctx),
        constraints_revision=req.revision,
        result=_failed_research(["RTX 5070"], "RTX 5070 official specifications"),
        evidence_refs=[],
    )
    records = [
        ToolRecord(call=build_call, result=build_res, origin_run_id=run_id, model_step=1),
        ToolRecord(call=web_call, result=web_res, origin_run_id=run_id, model_step=2),
    ]
    ledger = [build_res, web_res]

    # Collapsed single result with build_ref + failed web_1 must be REJECTED (not falsely COMPLETED)
    collapsed = FinalAnswerAction(
        outcome="BUILT",
        answer=AnswerCandidate(
            text="Đã build PC.",
            evidence_refs=list(build_res.evidence_refs),
            build_ref=build_res.result.build_ref,
        ),
        supporting_tool_call_ids=["web_1"],
    )
    with pytest.raises(AnswerValidationError) as collapsed_exc:
        validate_final_answer(
            collapsed,
            ledger,
            ctx,
            [CompletionRequirement(kind="BUILD", constraints_revision=req.revision)],
            service,
            user_message=msg,
            records=records,
        )
    assert collapsed_exc.value.repair_code == "TASK_INCOMPLETE"

    # Separate results preserve both the verified build and the unresolved research outcome through publication
    split_decision = submission_decision(
        {
            "results": [
                {
                    "build_ref": str(build_res.result.build_ref),
                    "refs": list(build_res.evidence_refs),
                    "explanation": "Đã hoàn thành cấu hình PC chơi game 30 triệu.",
                },
                {
                    "calls": ["web_1"],
                    "explanation": "Hiện chưa truy xuất được nguồn chính thức cho RTX 5070.",
                },
            ]
        },
        records,
        ctx,
    )
    assert isinstance(split_decision.action, FinalAnswerAction)
    tasks = evidence_requirements(split_decision.model_dump(mode="json"), records, ctx)
    answer = validate_final_answer(
        split_decision.action,
        ledger,
        ctx,
        tasks,
        service,
        user_message=msg,
        records=records,
    )
    assert answer.outcome == "MULTI_TASK"
    assert answer.status == "UNRESOLVED"
    assert answer.build_ref == build_res.result.build_ref
    assert answer.supporting_tool_call_ids == ["web_1"]
    assert [(t.task.kind, t.status, t.outcome) for t in answer.task_outcomes] == [
        ("BUILD", "COMPLETED", "BUILT"),
        ("ANSWER", "UNRESOLVED", "INSUFFICIENT_EVIDENCE"),
    ]

    # Publication revalidation must accept the exact same partial MULTI_TASK outcome
    consultation, _ = public_projection(req, None, None)
    accepted = AcceptedConversationSnapshot(
        consultation=consultation, requirement_state=req
    )
    prepared = prepare_answer_publication(
        {
            "phase": "READY_TO_PUBLISH",
            "working_requirements": req.model_dump(mode="json"),
            "decision": split_decision.model_dump(mode="json"),
            "ledger": [r.model_dump(mode="json") for r in records],
            "answer": answer.model_dump(mode="json"),
        },
        accepted,
        ctx,
        tasks,
        service,
        user_message=msg,
        evidence_message=msg,
    )
    assert prepared.answer == answer
    assert prepared.snapshot.public_build is not None


@pytest.mark.parametrize("mode", [SubmissionMode.COMPACT, SubmissionMode.CONSTRAINED])
def test_compact_and_constrained_unlock_multi_results_when_build_coexists_with_secondary_work(
    realistic_catalog, mode: SubmissionMode
) -> None:
    """Fix 5A-3: When completion_requirements=[BUILD] (inferred from started_build) on a
    BUILD + LOOKUP/RESEARCH turn, COMPACT/CONSTRAINED must allow maxItems >= 2;
    pure single-task BUILD keeps maxItems == 1."""
    req = build_state()
    run_id = uuid4()
    service = PCBuildApplicationService()

    # Pure single-task BUILD keeps maxItems == 1
    pure_ctx = ToolContext(
        account_id=uuid4(),
        conversation_id=uuid4(),
        run_id=run_id,
        requirements=req,
        catalog=build_rows(realistic_catalog),
        read_catalog_allowed=True,
        execution_allowed=True,
        build_mutation_allowed=True,
        completion_requirements=[
            CompletionRequirement(kind="BUILD", constraints_revision=req.revision)
        ],
        task_message="Build PC chơi game 30 triệu",
    )
    build_call = ToolCall(call_id="build_1", name=ToolName.BUILD_PC, arguments={})
    build_res = asyncio.run(
        ToolDispatcher(Catalog(), service).execute(build_call, pure_ctx)
    )
    build_rec = ToolRecord(call=build_call, result=build_res, origin_run_id=run_id, model_step=1)
    _, pure_schemas, _ = _build_react_request_internal(
        pure_ctx.task_message,
        [build_rec],
        (),
        RepairFeedback(code="TASK_INCOMPLETE", allowed_next_actions=[ActionKind.FINAL_ANSWER]),
        pure_ctx,
        submission_mode=mode,
    )
    pure_submit = next(s for s in pure_schemas if s["name"] == "submit_result")
    assert pure_submit["parameters"]["properties"]["results"]["maxItems"] == 1

    # BUILD + failed web research unlocks maxItems >= 2 even when completion_requirements == [BUILD]
    multi_ctx = pure_ctx.model_copy(
        update={
            "task_message": "Build PC chơi game 30 triệu và kiểm tra thông số chính thức RTX 5070 theo ASUS."
        }
    )
    web_call = ToolCall(
        call_id="web_1",
        name=ToolName.RESEARCH_HARDWARE,
        arguments={"subjects": ["RTX 5070"], "query": "official specs"},
    )
    web_res = ToolResult(
        tool_call_id="web_1",
        tool=ToolName.RESEARCH_HARDWARE,
        status="COMPLETED",
        input_hash=call_hash(web_call, multi_ctx),
        constraints_revision=req.revision,
        result=_failed_research(["RTX 5070"], "RTX 5070 official specs"),
        evidence_refs=[],
    )
    web_rec = ToolRecord(call=web_call, result=web_res, origin_run_id=run_id, model_step=2)
    _, multi_schemas, _ = _build_react_request_internal(
        multi_ctx.task_message,
        [build_rec, web_rec],
        (),
        RepairFeedback(code="TASK_INCOMPLETE", allowed_next_actions=[ActionKind.FINAL_ANSWER]),
        multi_ctx,
        submission_mode=mode,
    )
    multi_submit = next(s for s in multi_schemas if s["name"] == "submit_result")
    assert multi_submit["parameters"]["properties"]["results"]["maxItems"] >= 2


def test_exploratory_empty_search_does_not_create_mandatory_task_on_single_shopping() -> None:
    """An exploratory empty search_catalog followed by a successful search must NOT
    spawn an extra mandatory task or downgrade single-task shopping to UNRESOLVED."""
    run_id = uuid4()
    msg = "Tìm chuột Logitech G102 ở shop"
    ctx = ToolContext(
        account_id=uuid4(),
        conversation_id=uuid4(),
        run_id=run_id,
        requirements=CanonicalRequirementState(),
        read_catalog_allowed=True,
        execution_allowed=True,
        task_message=msg,
    )
    g102 = ProductEvidence(
        product_id=uuid4(),
        name="Chuột Logitech G102 Lightsync",
        price_vnd=420_000,
        in_stock=True,
        specifications={"dpi": 8000},
        evidence_ref=f"catalog:product:{uuid4()}:dddd4444",
        retrieved_at=datetime(2026, 12, 17, tzinfo=UTC),
    )
    bad_call = ToolCall(
        call_id="cat_bad",
        name=ToolName.SEARCH_CATALOG,
        arguments={"query": "chuột gaming logitech g102 rgb 8000dpi"},
    )
    bad_res = ToolResult(
        tool_call_id="cat_bad",
        tool=ToolName.SEARCH_CATALOG,
        status="COMPLETED",
        input_hash=call_hash(bad_call, ctx),
        constraints_revision=0,
        result=CatalogResult(products=[]),
        evidence_refs=[],
    )
    ok_call = ToolCall(
        call_id="cat_ok",
        name=ToolName.SEARCH_CATALOG,
        arguments={"query": "Logitech G102"},
    )
    ok_res = ToolResult(
        tool_call_id="cat_ok",
        tool=ToolName.SEARCH_CATALOG,
        status="COMPLETED",
        input_hash=call_hash(ok_call, ctx),
        constraints_revision=0,
        result=CatalogResult(products=[g102]),
        evidence_refs=[g102.evidence_ref],
    )
    records = [
        ToolRecord(call=bad_call, result=bad_res, origin_run_id=run_id, model_step=1),
        ToolRecord(call=ok_call, result=ok_res, origin_run_id=run_id, model_step=2),
    ]
    decision = submission_decision(
        {
            "results": [
                {
                    "refs": [g102.evidence_ref],
                    "explanation": "Chuột Logitech G102 Lightsync hiện có giá 420.000 VND tại shop.",
                }
            ]
        },
        records,
        ctx,
    )
    assert isinstance(decision.action, FinalAnswerAction)
    tasks = evidence_requirements(decision.model_dump(mode="json"), records, ctx)
    assert len(tasks) == 1 and tasks[0].kind == "ANSWER"
    answer = validate_final_answer(
        decision.action,
        [bad_res, ok_res],
        ctx,
        tasks,
        PCBuildApplicationService(),
        user_message=msg,
        records=records,
    )
    assert answer.status == "COMPLETED"
    assert len(answer.task_outcomes) == 1
    assert [c.id for c in public_tool_products(records, answer.evidence_refs)] == [g102.product_id]


def test_exploratory_tools_on_pure_build_do_not_break_build_or_create_fake_tasks(
    realistic_catalog,
) -> None:
    """Scenarios A & B: On a pure BUILD request, exploratory compare_products or an
    exploratory failed research_hardware call must NOT break the valid BuildResult
    or force an unresolved secondary task."""
    req = build_state()
    run_id = uuid4()
    msg = "Build PC chơi game Full HD 30 triệu."
    ctx = ToolContext(
        account_id=uuid4(),
        conversation_id=uuid4(),
        run_id=run_id,
        requirements=req,
        catalog=build_rows(realistic_catalog),
        read_catalog_allowed=True,
        execution_allowed=True,
        build_mutation_allowed=True,
        task_message=msg,
    )
    service = PCBuildApplicationService()
    build_call = ToolCall(call_id="build_1", name=ToolName.BUILD_PC, arguments={})
    build_res = asyncio.run(
        ToolDispatcher(Catalog(), service).execute(build_call, ctx)
    )
    gpu_a = ProductEvidence(
        product_id=uuid4(),
        name="ASUS RTX 4070",
        price_vnd=15_990_000,
        in_stock=True,
        specifications={"vram_gb": 12},
        evidence_ref=f"catalog:product:{uuid4()}:aaaa1111",
        retrieved_at=datetime(2026, 12, 17, tzinfo=UTC),
    )
    gpu_b = ProductEvidence(
        product_id=uuid4(),
        name="MSI RX 7800 XT",
        price_vnd=14_990_000,
        in_stock=True,
        specifications={"vram_gb": 16},
        evidence_ref=f"catalog:product:{uuid4()}:bbbb2222",
        retrieved_at=datetime(2026, 12, 17, tzinfo=UTC),
    )
    cmp_call = ToolCall(
        call_id="cmp_1",
        name=ToolName.COMPARE_PRODUCTS,
        arguments={"product_ids": [str(gpu_a.product_id), str(gpu_b.product_id)]},
    )
    cmp_res = ToolResult(
        tool_call_id="cmp_1",
        tool=ToolName.COMPARE_PRODUCTS,
        status="COMPLETED",
        input_hash=call_hash(cmp_call, ctx),
        constraints_revision=req.revision,
        result=ComparisonResult(products=[gpu_a, gpu_b]),
        evidence_refs=[gpu_a.evidence_ref, gpu_b.evidence_ref],
    )
    web_call = ToolCall(
        call_id="web_1",
        name=ToolName.RESEARCH_HARDWARE,
        arguments={"subjects": ["RTX 4070"], "query": "performance"},
    )
    web_res = ToolResult(
        tool_call_id="web_1",
        tool=ToolName.RESEARCH_HARDWARE,
        status="COMPLETED",
        input_hash=call_hash(web_call, ctx),
        constraints_revision=req.revision,
        result=_failed_research(["RTX 4070"], "RTX 4070 performance"),
        evidence_refs=[],
    )
    records = [
        ToolRecord(call=cmp_call, result=cmp_res, origin_run_id=run_id, model_step=1),
        ToolRecord(call=web_call, result=web_res, origin_run_id=run_id, model_step=1),
        ToolRecord(call=build_call, result=build_res, origin_run_id=run_id, model_step=2),
    ]
    ledger = [cmp_res, web_res, build_res]
    build_task = [CompletionRequirement(kind="BUILD", constraints_revision=req.revision)]

    # Scenario A: pure BUILD + exploratory compare_products -> BUILT COMPLETED
    build_only = FinalAnswerAction(
        outcome="BUILT",
        answer=AnswerCandidate(
            text="Đã dựng cấu hình PC 30 triệu.",
            evidence_refs=list(build_res.evidence_refs),
            build_ref=build_res.result.build_ref,
        ),
        supporting_tool_call_ids=["build_1"],
    )
    ans_a = validate_final_answer(
        build_only, ledger, ctx, build_task, service, user_message=msg, records=records
    )
    assert ans_a.status == "COMPLETED"
    assert ans_a.outcome == "BUILT"
    assert ans_a.build_ref == build_res.result.build_ref

    # Scenario B: pure BUILD + exploratory failed web_1 cited alongside build_ref -> still BUILT COMPLETED
    build_with_exp_web = build_only.model_copy(
        update={"supporting_tool_call_ids": ["build_1", "web_1"]}
    )
    ans_b = validate_final_answer(
        build_with_exp_web, ledger, ctx, build_task, service, user_message=msg, records=records
    )
    assert ans_b.status == "COMPLETED"
    assert ans_b.outcome == "BUILT"
    assert ans_b.build_ref == build_res.result.build_ref


def test_superseded_failed_research_does_not_downgrade_successful_retry() -> None:
    """Scenario E: When research call 1 fails and research call 2 succeeds for the
    same subject, citing call 2's readable evidence alongside call 1 stays COMPLETED."""
    run_id = uuid4()
    msg = "Kiểm tra chiều dài chính thức của ASUS RTX 5070 theo ASUS."
    ctx = ToolContext(
        account_id=uuid4(),
        conversation_id=uuid4(),
        run_id=run_id,
        requirements=CanonicalRequirementState(),
        read_catalog_allowed=True,
        execution_allowed=True,
        task_message=msg,
    )
    failed_call = ToolCall(
        call_id="web_fail",
        name=ToolName.RESEARCH_HARDWARE,
        arguments={"subjects": ["ASUS RTX 5070"], "query": "length"},
    )
    failed_res = ToolResult(
        tool_call_id="web_fail",
        tool=ToolName.RESEARCH_HARDWARE,
        status="COMPLETED",
        input_hash=call_hash(failed_call, ctx),
        constraints_revision=0,
        result=_failed_research(["ASUS RTX 5070"], "ASUS RTX 5070 length"),
        evidence_refs=[],
    )
    quote = "ASUS RTX 5070 card dimensions: 304 mm length."
    page = ReadWebPageResult(
        url="https://www.asus.com/rtx-5070/techspec/",
        final_url="https://www.asus.com/rtx-5070/techspec/",
        title="ASUS RTX 5070 Tech Specs",
        status=WebPageReadStatus.READABLE,
        content=quote,
        content_hash="a" * 64,
        evidence_ref="web:asus5070",
    )
    ok_call = ToolCall(
        call_id="web_ok",
        name=ToolName.RESEARCH_HARDWARE,
        arguments={"subjects": ["ASUS RTX 5070"], "query": "dimensions mm"},
    )
    ok_res = ToolResult(
        tool_call_id="web_ok",
        tool=ToolName.RESEARCH_HARDWARE,
        status="COMPLETED",
        input_hash=call_hash(ok_call, ctx),
        constraints_revision=0,
        result=ResearchResult(
            tool=ToolName.RESEARCH_HARDWARE,
            source_policy_version="v1",
            source_policy_hash="c" * 64,
            sections=[
                ResearchSection(
                    subjects=["ASUS RTX 5070"],
                    focus="OFFICIAL_SPECS",
                    query="ASUS RTX 5070 dimensions mm",
                    official_source_status=OfficialSourceStatus.RESOLVED,
                    status=ResearchSourceStatus.READABLE,
                    search_steps=[],
                    results=[
                        SearchWebItem(
                            title="ASUS RTX 5070 Tech Specs",
                            url=page.url,
                            snippet=quote,
                        )
                    ],
                    pages=[page],
                    covered_subjects=["ASUS RTX 5070"],
                    missing_subjects=[],
                )
            ],
        ),
        evidence_refs=["web:asus5070"],
    )
    records = [
        ToolRecord(call=failed_call, result=failed_res, origin_run_id=run_id, model_step=1),
        ToolRecord(call=ok_call, result=ok_res, origin_run_id=run_id, model_step=2),
    ]
    action = FinalAnswerAction(
        outcome="ANSWERED",
        answer=AnswerCandidate(
            text="ASUS RTX 5070 có chiều dài 304 mm theo trang chính thức ASUS.",
            evidence_refs=["web:asus5070"],
            web_excerpts=[WebExcerpt(evidence_ref="web:asus5070", quote=quote)],
        ),
        supporting_tool_call_ids=["web_fail", "web_ok"],
    )
    ans = validate_final_answer(
        action,
        [failed_res, ok_res],
        ctx,
        [CompletionRequirement(kind="ANSWER")],
        PCBuildApplicationService(),
        user_message=msg,
        records=records,
    )
    assert ans.status == "COMPLETED"
    assert ans.outcome == "ANSWERED"


@pytest.mark.parametrize(
    "mode", [SubmissionMode.NATIVE, SubmissionMode.COMPACT, SubmissionMode.CONSTRAINED]
)
def test_non_build_multi_result_submission_allowed_across_all_modes(
    mode: SubmissionMode,
) -> None:
    """Point 3: Without BUILD and with completion_requirements=[], NATIVE/COMPACT/CONSTRAINED
    all expose maxItems >= 2 and refs+calls for two independent catalog lookups (one found,
    one empty) as well as LOOKUP + RESEARCH."""
    run_id = uuid4()
    msg = "Báo giá màn hình AOC 24G4E ở shop và tìm chuột XYZ-9999 ở shop."
    ctx = ToolContext(
        account_id=uuid4(),
        conversation_id=uuid4(),
        run_id=run_id,
        requirements=CanonicalRequirementState(),
        read_catalog_allowed=True,
        execution_allowed=True,
        task_message=msg,
    )
    aoc = ProductEvidence(
        product_id=uuid4(),
        name="MÀN HÌNH AOC 24G4E",
        price_vnd=4_690_000,
        in_stock=True,
        specifications={"refresh_hz": 180},
        evidence_ref=f"catalog:product:{uuid4()}:aaaa1111",
        retrieved_at=datetime(2026, 12, 17, tzinfo=UTC),
    )
    aoc_call = ToolCall(
        call_id="cat_aoc", name=ToolName.SEARCH_CATALOG, arguments={"query": "AOC 24G4E"}
    )
    aoc_res = ToolResult(
        tool_call_id="cat_aoc",
        tool=ToolName.SEARCH_CATALOG,
        status="COMPLETED",
        input_hash=call_hash(aoc_call, ctx),
        constraints_revision=0,
        result=CatalogResult(products=[aoc]),
        evidence_refs=[aoc.evidence_ref],
    )
    xyz_call = ToolCall(
        call_id="cat_xyz", name=ToolName.SEARCH_CATALOG, arguments={"query": "XYZ-9999"}
    )
    xyz_res = ToolResult(
        tool_call_id="cat_xyz",
        tool=ToolName.SEARCH_CATALOG,
        status="COMPLETED",
        input_hash=call_hash(xyz_call, ctx),
        constraints_revision=0,
        result=CatalogResult(products=[]),
        evidence_refs=[],
    )
    records = [
        ToolRecord(call=aoc_call, result=aoc_res, origin_run_id=run_id, model_step=1),
        ToolRecord(call=xyz_call, result=xyz_res, origin_run_id=run_id, model_step=1),
    ]
    choices = catalog_choices(records, ctx, msg)
    assert choices == ()
    _, schemas, _ = _build_react_request_internal(
        msg,
        records,
        (),
        RepairFeedback(code="TASK_INCOMPLETE", allowed_next_actions=[ActionKind.FINAL_ANSWER]),
        ctx,
        submission_mode=mode,
        choices=choices,
    )
    submit_schema = next(s for s in schemas if s["name"] == "submit_result")
    results_prop = submit_schema["parameters"]["properties"]["results"]
    if mode != SubmissionMode.NATIVE:
        assert results_prop["maxItems"] >= 2
    item_props = results_prop["items"]["properties"]
    assert {"refs", "calls"} <= set(item_props)

