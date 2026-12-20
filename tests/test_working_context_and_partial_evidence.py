"""Targeted regression tests for working context, observation quality,
derived turn progress, and partial evidence handling."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage
from test_native_react_model import Provider

from ai_service.capabilities.assistant.react.actions import (
    ActionKind,
    FinalAnswerAction,
    RepairFeedback,
)
from ai_service.capabilities.assistant.react.contracts import (
    CatalogResult,
    ComparisonResult,
    CompletionRequirement,
    DialogueProductRef,
    DialogueTurn,
    ProductEvidence,
    ProductReview,
    ResearchResult,
    ResearchSearchStep,
    ResearchSection,
    ToolCall,
    ToolContext,
    ToolError,
    ToolName,
    ToolRecord,
    ToolResult,
    dialogue_product_refs,
)
from ai_service.capabilities.assistant.react.control_actions import submission_decision
from ai_service.capabilities.assistant.react.outcomes import (
    AnswerValidationError,
    InvalidTaskAnswer,
    validate_final_answer,
)
from ai_service.capabilities.assistant.react.public_views import public_tool_products
from ai_service.capabilities.assistant.react.submissions import (
    catalog_choices,
    evidence_requirements,
)
from ai_service.capabilities.assistant.react.tools import call_hash
from ai_service.capabilities.assistant.requirements.contracts import (
    CanonicalRequirementState,
)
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
    NativeFlexibleModel,
    _build_react_request_internal,
    build_react_request,
    parse_flexible_response,
)
from ai_service.infrastructure.providers.tool_projection import observation_json


def test_dialogue_product_refs_extracts_deduplicated_canonical_identities_without_prices() -> None:
    """Commit 3: dialogue_product_refs extracts valid (product_id, name) pairs from
    published cards, deduplicates by product_id, ignores malformed rows, and never
    embeds historical prices into conversation history."""
    p1, p2 = uuid4(), uuid4()
    refs = dialogue_product_refs(
        [
            {"product_id": str(p1), "name": "Logitech G102", "list_price": 420_000},
            {"id": str(p1), "name": "Logitech G102 duplicate", "price": 999_000},
            {"id": str(p2), "name": "Razer DeathAdder Essential", "price_vnd": 490_000},
            {"product_id": "not-a-uuid", "name": "Invalid"},
            {"product_id": str(uuid4()), "name": "   "},
            "not-a-dict",
        ]
    )
    assert refs == [
        DialogueProductRef(product_id=p1, name="Logitech G102"),
        DialogueProductRef(product_id=p2, name="Razer DeathAdder Essential"),
    ]
    dumped = [r.model_dump(mode="json") for r in refs]
    assert dumped == [
        {"product_id": str(p1), "name": "Logitech G102"},
        {"product_id": str(p2), "name": "Razer DeathAdder Essential"},
    ]


def test_dialogue_turn_projects_product_references_into_model_history_and_stays_backward_compat() -> None:
    """DialogueTurn without products omits the key for checkpoint backward compatibility;
    DialogueTurn with products projects exact product_ids into Application context."""
    p1 = uuid4()
    plain_turn = DialogueTurn(user_text="Xin chào", assistant_text="Chào bạn!")
    assert "products" not in plain_turn.model_dump(mode="json")

    product_turn = DialogueTurn(
        user_text="Tìm chuột gaming",
        assistant_text="Mình có Logitech G102.",
        products=[DialogueProductRef(product_id=p1, name="Logitech G102")],
    )
    ctx = ToolContext(
        account_id=uuid4(),
        conversation_id=uuid4(),
        run_id=uuid4(),
        requirements=CanonicalRequirementState(),
        read_catalog_allowed=True,
        execution_allowed=True,
        history=[plain_turn, product_turn],
    )
    messages, _ = build_react_request(
        "Xem chi tiết mẫu vừa rồi",
        [],
        (ToolName.GET_PRODUCT_DETAILS, ToolName.COMPARE_PRODUCTS),
        None,
        ctx,
    )
    ctx_json = messages[0].content.split(" Application context (data): ", 1)[1]
    payload = json.loads(ctx_json)
    assert "products" not in payload["history"][0]
    assert payload["history"][1]["products"] == [
        {"product_id": str(p1), "name": "Logitech G102"}
    ]
    assert "turn_progress" not in payload


def test_observation_quality_filters_top_level_spec_keys_and_guides_failed_research() -> None:
    """Commit 4: catalog observations omit price_vnd/in_stock from spec_keys (and omit
    spec_keys when specifications={}); failed research observations include concise
    degraded-mode guidance and prune gracefully under tight byte limits."""
    ctx = ToolContext(
        account_id=uuid4(),
        conversation_id=uuid4(),
        run_id=uuid4(),
        requirements=CanonicalRequirementState(),
        read_catalog_allowed=True,
        execution_allowed=True,
    )
    empty_spec_product = ProductEvidence(
        product_id=uuid4(),
        name="Tai nghe RKX 7.1 Gaming có hộp",
        price_vnd=290_000,
        in_stock=True,
        specifications={},
        evidence_ref=f"catalog:product:{uuid4()}:aaaa1111",
        retrieved_at=datetime(2026, 12, 17, tzinfo=UTC),
    )
    rich_product = ProductEvidence(
        product_id=uuid4(),
        name="Chuột Logitech G102 Lightsync",
        price_vnd=420_000,
        in_stock=True,
        specifications={"dpi": 8000, "weight_g": 85},
        evidence_ref=f"catalog:product:{uuid4()}:bbbb2222",
        retrieved_at=datetime(2026, 12, 17, tzinfo=UTC),
    )
    cat_call = ToolCall(
        call_id="cat_1", name=ToolName.SEARCH_CATALOG, arguments={"query": "G102"}
    )
    cat_res = ToolResult(
        tool_call_id="cat_1",
        tool=ToolName.SEARCH_CATALOG,
        status="COMPLETED",
        input_hash=call_hash(cat_call, ctx),
        constraints_revision=0,
        result=CatalogResult(products=[empty_spec_product, rich_product]),
        evidence_refs=[empty_spec_product.evidence_ref, rich_product.evidence_ref],
    )
    projected_cat = json.loads(observation_json(cat_res, 8192, call=cat_call))
    p_empty, p_rich = projected_cat["result"]["products"]
    assert "spec_keys" not in p_empty
    assert p_rich["spec_keys"] == ["dpi", "weight_g"]
    assert "price_vnd" not in p_rich["spec_keys"]
    assert "in_stock" not in p_rich["spec_keys"]

    # Failed web research observation includes concise degraded-mode guidance
    failed_research = ResearchResult(
        tool=ToolName.RESEARCH_HARDWARE,
        source_policy_version="v1",
        source_policy_hash="a" * 64,
        sections=[
            ResearchSection(
                subjects=["Logitech G102", "Razer Viper Mini"],
                focus="GENERAL",
                query="Logitech G102 vs Razer Viper Mini review",
                status=ResearchSourceStatus.UNAVAILABLE,
                official_source_status=OfficialSourceStatus.UNKNOWN,
                search_steps=[
                    ResearchSearchStep(
                        tier=SourceTier.INDEPENDENT_REVIEW,
                        query="Logitech G102 vs Razer Viper Mini review",
                        target_domains=["rtings.com"],
                        status=ResearchSourceStatus.UNAVAILABLE,
                    )
                ],
                results=[],
                pages=[],
                covered_subjects=[],
                missing_subjects=["Logitech G102", "Razer Viper Mini"],
            )
        ],
    )
    web_call = ToolCall(
        call_id="web_1",
        name=ToolName.RESEARCH_HARDWARE,
        arguments={"subjects": ["Logitech G102", "Razer Viper Mini"], "query": "review"},
    )
    web_res = ToolResult(
        tool_call_id="web_1",
        tool=ToolName.RESEARCH_HARDWARE,
        status="COMPLETED",
        input_hash=call_hash(web_call, ctx),
        constraints_revision=0,
        result=failed_research,
        evidence_refs=[],
    )
    projected_web = json.loads(observation_json(web_res, 8192, call=web_call))
    guidance = projected_web["result"]["guidance"].casefold()
    assert "no readable web sources" in guidance
    assert "verified catalog or build evidence" in guidance

    # Derived turn_progress surfaces exact catalog + failed research state without new state fields
    records = [
        ToolRecord(call=cat_call, result=cat_res, origin_run_id=ctx.run_id, model_step=1),
        ToolRecord(call=web_call, result=web_res, origin_run_id=ctx.run_id, model_step=1),
    ]
    messages, _ = build_react_request(
        "So sánh và review Logitech G102 và Razer Viper Mini",
        records,
        (ToolName.SEARCH_CATALOG, ToolName.RESEARCH_HARDWARE),
        None,
        ctx,
    )
    ctx_payload = json.loads(
        messages[0].content.split(" Application context (data): ", 1)[1]
    )
    progress = ctx_payload["turn_progress"]
    assert progress["catalog"] == {
        "available": True,
        "product_count": 2,
        "with_specs_count": 1,
    }
    assert "catalog_products" not in progress
    assert "build" not in progress
    assert progress["research"] == [
        {
            "call_id": "web_1",
            "status": "UNAVAILABLE",
            "missing_subjects": ["Logitech G102", "Razer Viper Mini"],
        }
    ]
    assert "verified catalog/build evidence is available" in progress["note"].casefold()


@pytest.fixture
def comparison_with_failed_web():
    """Verified comparison and a failed review lookup in the same revision."""
    run_id = uuid4()
    g102 = ProductEvidence(
        product_id=uuid4(),
        name="Chuột Logitech G102 Lightsync",
        price_vnd=420_000,
        in_stock=True,
        specifications={"dpi": 8000, "weight_g": 85},
        evidence_ref=f"catalog:product:{uuid4()}:1111aaaa",
        retrieved_at=datetime(2026, 12, 17, tzinfo=UTC),
    )
    viper = ProductEvidence(
        product_id=uuid4(),
        name="Chuột Razer Viper Mini",
        price_vnd=690_000,
        in_stock=True,
        specifications={"dpi": 8500, "weight_g": 61},
        evidence_ref=f"catalog:product:{uuid4()}:2222bbbb",
        retrieved_at=datetime(2026, 12, 17, tzinfo=UTC),
    )
    msg = (
        "So sánh giá tại shop và review theo nguồn chính thức giữa "
        "Chuột Logitech G102 Lightsync và Chuột Razer Viper Mini"
    )
    ctx = ToolContext(
        account_id=uuid4(),
        conversation_id=uuid4(),
        run_id=run_id,
        requirements=CanonicalRequirementState(),
        read_catalog_allowed=True,
        execution_allowed=True,
        task_message=msg,
        completion_requirements=[
            CompletionRequirement(
                kind="COMPARE", product_ids=[g102.product_id, viper.product_id]
            )
        ],
    )
    cmp_call = ToolCall(
        call_id="cmp_1",
        name=ToolName.COMPARE_PRODUCTS,
        arguments={"product_ids": [str(g102.product_id), str(viper.product_id)]},
    )
    cmp_res = ToolResult(
        tool_call_id="cmp_1",
        tool=ToolName.COMPARE_PRODUCTS,
        status="COMPLETED",
        input_hash=call_hash(cmp_call, ctx),
        constraints_revision=0,
        result=ComparisonResult(products=[g102, viper]),
        evidence_refs=[g102.evidence_ref, viper.evidence_ref],
    )
    failed_research = ResearchResult(
        tool=ToolName.RESEARCH_HARDWARE,
        source_policy_version="v1",
        source_policy_hash="c" * 64,
        sections=[
            ResearchSection(
                subjects=["Logitech G102 Lightsync", "Razer Viper Mini"],
                focus="GENERAL",
                query="Logitech G102 Lightsync vs Razer Viper Mini review",
                status=ResearchSourceStatus.UNAVAILABLE,
                official_source_status=OfficialSourceStatus.UNKNOWN,
                search_steps=[
                    ResearchSearchStep(
                        tier=SourceTier.INDEPENDENT_REVIEW,
                        query="Logitech G102 Lightsync vs Razer Viper Mini review",
                        target_domains=["rtings.com"],
                        status=ResearchSourceStatus.UNAVAILABLE,
                    )
                ],
                results=[],
                pages=[],
                covered_subjects=[],
                missing_subjects=["Logitech G102 Lightsync", "Razer Viper Mini"],
            )
        ],
    )
    web_call = ToolCall(
        call_id="web_1",
        name=ToolName.RESEARCH_HARDWARE,
        arguments={
            "subjects": ["Logitech G102 Lightsync", "Razer Viper Mini"],
            "query": "review",
        },
    )
    web_res = ToolResult(
        tool_call_id="web_1",
        tool=ToolName.RESEARCH_HARDWARE,
        status="COMPLETED",
        input_hash=call_hash(web_call, ctx),
        constraints_revision=0,
        result=failed_research,
        evidence_refs=[],
    )
    records = [
        ToolRecord(call=cmp_call, result=cmp_res, origin_run_id=run_id),
        ToolRecord(call=web_call, result=web_res, origin_run_id=run_id),
    ]
    return ctx, records, g102, viper


@pytest.mark.parametrize("mode", [SubmissionMode.COMPACT, SubmissionMode.CONSTRAINED])
def test_mixed_submission_allows_independent_results_and_failed_call(comparison_with_failed_web, mode):
    ctx, records, _, _ = comparison_with_failed_web
    ctx = ctx.model_copy(update={"completion_requirements": []})
    choices = catalog_choices(records, ctx, ctx.task_message)
    _, schemas, _ = _build_react_request_internal(
        ctx.task_message, records, (),
        RepairFeedback(code="TASK_INCOMPLETE", allowed_next_actions=[ActionKind.FINAL_ANSWER]),
        ctx, submission_mode=mode, choices=choices,
    )
    results = schemas[0]["parameters"]["properties"]["results"]
    assert results["maxItems"] >= 2
    assert "Submit one grounded answer" not in schemas[0]["description"]
    assert {"refs", "calls"} <= results["items"]["properties"].keys()


@pytest.mark.asyncio
@pytest.mark.parametrize("empty_specs", [False, True])
async def test_constrained_mixed_answer_keeps_successful_task_and_scoped_price_error(comparison_with_failed_web, empty_specs):
    ctx, records, first, second = comparison_with_failed_web
    tasks = [*ctx.completion_requirements, CompletionRequirement(kind="ANSWER")]
    ctx = ctx.model_copy(update={"completion_requirements": []})
    payload = {"results": [
        {"explanation": f"{first.name} có giá 420.000 VND.\n{second.name} có giá 690.000 VND.",
         "refs": [first.evidence_ref, second.evidence_ref]},
        {"explanation": "Chưa đọc được review.", "calls": ["web_1"]},
    ]}
    if empty_specs:
        first.specifications.clear()
        second.specifications.clear()
        payload["results"][0]["specs"] = []
        payload["results"][1]["missing_specs_for"] = []
    provider = Provider(AIMessage(content=json.dumps(payload)), name="qwen")
    provider.submission_mode = SubmissionMode.CONSTRAINED
    model = NativeFlexibleModel(provider)
    repair = RepairFeedback(code="TASK_INCOMPLETE", allowed_next_actions=[ActionKind.FINAL_ANSWER])
    decision = await model.decide(ctx.task_message, records, (), repair, ctx)
    assert decision is not None and decision.structured_submission
    assert provider.model.options["response_format"]["type"] == "json_schema"
    ledger = [r.result for r in records]
    answer = validate_final_answer(decision.action, ledger, ctx, tasks, PCBuildApplicationService())
    assert [t.status for t in answer.task_outcomes] == ["COMPLETED", "UNRESOLVED"]
    assert [p.id for p in public_tool_products(records, answer.evidence_refs)] == [
        first.product_id, second.product_id,
    ]
    bad = decision.action.model_copy(deep=True)
    bad.task_answers[0].answer.explanation.text = "G102 giá 9.999.999 VND."
    with pytest.raises(InvalidTaskAnswer) as error:
        validate_final_answer(bad, ledger, ctx, tasks, PCBuildApplicationService())
    assert error.value.task_indices == [0]
    assert error.value.detail.missing_fields[0] == "submit_result.explanation"
    assert "exact catalog price" in error.value.detail.reason
    with pytest.raises(InvalidTaskAnswer) as missing_build:
        validate_final_answer(
            decision.action, ledger, ctx,
            [CompletionRequirement(kind="BUILD", constraints_revision=0), tasks[1]],
            PCBuildApplicationService(),
        )
    assert missing_build.value.detail.repair_code == "MISSING_EVIDENCE"
    assert missing_build.value.detail.missing_fields == ["submit_result.build_ref"]
    if empty_specs:
        payload["results"][1]["missing_specs_for"] = [1]
        invalid = Provider(AIMessage(content=json.dumps(payload)), name="qwen")
        invalid.submission_mode = SubmissionMode.CONSTRAINED
        assert await NativeFlexibleModel(invalid).decide(
            ctx.task_message, records, (), repair, ctx
        ) is None


def test_failed_adapter_keeps_catalog_without_a_fabricated_review(comparison_with_failed_web):
    ctx, records, first, second = comparison_with_failed_web
    failed = ToolResult(
        tool_call_id="web_1", tool=ToolName.RESEARCH_HARDWARE,
        input_hash=records[1].result.input_hash, constraints_revision=0,
        status="FAILED", error=ToolError.WEB_SEARCH_UNAVAILABLE,
    )
    records[1] = records[1].model_copy(update={"result": failed})
    assert not catalog_choices(records, ctx, ctx.task_message)
    action = submission_decision({"results": [{
        "refs": [first.evidence_ref, second.evidence_ref],
        "calls": ["web_1"],
        "explanation": f"{first.name} rẻ hơn {second.name} theo giá tại shop.",
    }]}, records, ctx).action
    answer = validate_final_answer(
        action, [records[0].result, failed], ctx, ctx.completion_requirements,
        PCBuildApplicationService(),
    )
    assert answer.reason == "SOURCE_UNAVAILABLE"
    assert "rẻ hơn" in answer.text
    assert [p.id for p in public_tool_products(records, answer.evidence_refs)] == [
        first.product_id, second.product_id,
    ]


def test_submission_schema_feedback_does_not_echo_invalid_input(comparison_with_failed_web):
    ctx, records, _, _ = comparison_with_failed_web
    reasons = []
    response = AIMessage(content="", tool_calls=[{
        "name": "submit_result", "id": "bad",
        "args": {"results": [{"refs": "private-input-value"}]},
    }])
    assert parse_flexible_response(
        response, (), context=ctx, transcript=records, rejection_out=reasons
    ) is None
    assert "submit_result.refs" in reasons[0]
    assert "private-input-value" not in reasons[0]


@pytest.mark.parametrize("fixed", [True, False])
def test_empty_search_cannot_override_verified_comparison(comparison_with_failed_web, fixed):
    ctx, records, _, _ = comparison_with_failed_web
    if not fixed:
        ctx = ctx.model_copy(update={"completion_requirements": []})
    call = ToolCall(call_id="empty", name=ToolName.SEARCH_CATALOG, arguments={"query": "Logitech G102"})
    empty = ToolResult(
        tool_call_id="empty", tool=ToolName.SEARCH_CATALOG, status="COMPLETED",
        input_hash=call_hash(call, ctx), constraints_revision=0, result=CatalogResult(products=[]),
    )
    records = [records[0], ToolRecord(call=call, result=empty, origin_run_id=ctx.run_id)]
    decision = submission_decision(
        {"results": [{"calls": ["empty"], "explanation": "Không đủ nguồn."}]},
        records, ctx,
    )
    tasks = ctx.completion_requirements or evidence_requirements(decision, records, ctx)
    assert tasks[0].kind == ("COMPARE" if fixed else "ANSWER")
    with pytest.raises(AnswerValidationError, match="comparison"):
        validate_final_answer(decision.action, [records[0].result, empty], ctx,
                              tasks, PCBuildApplicationService())


def test_partial_evidence_g102_preserves_catalog_comparison_and_blocks_catalog_wipeout(comparison_with_failed_web) -> None:
    ctx, records, g102, viper = comparison_with_failed_web
    msg, run_id = ctx.task_message, ctx.run_id
    cmp_res, web_res = [r.result for r in records]
    service = PCBuildApplicationService()

    # 1. Partial evidence submission preserves verified catalog comparison + product cards + honest note
    partial_decision = submission_decision(
        {
            "results": [
                {
                    "explanation": (
                        "Theo dữ liệu catalog tại shop: Chuột Logitech G102 Lightsync có giá 420.000 VND "
                        "(8000 DPI, 85g), phù hợp ngân sách tiết kiệm; Chuột Razer Viper Mini có giá "
                        "690.000 VND (8500 DPI, nhẹ hơn ở mức 61g). Hiện chưa có bài review độc lập."
                    ),
                    "refs": [g102.evidence_ref, viper.evidence_ref],
                    "calls": ["web_1"],
                    "specs": ["dpi", "weight_g"],
                }
            ]
        },
        records,
        ctx,
    )
    assert isinstance(partial_decision.action, FinalAnswerAction)
    ans = validate_final_answer(
        partial_decision.action,
        [cmp_res, web_res],
        ctx,
        ctx.completion_requirements,
        service,
        user_message=msg,
    )
    assert ans.status == "UNRESOLVED"
    assert ans.outcome == "INSUFFICIENT_EVIDENCE"
    assert ans.reason == "SOURCE_UNAVAILABLE"
    assert ans.evidence_refs == [g102.evidence_ref, viper.evidence_ref]
    assert "Chuột Logitech G102 Lightsync" in ans.text
    assert "Chuột Razer Viper Mini" in ans.text
    assert "chưa truy xuất được nguồn web" in ans.text.casefold()
    cards = public_tool_products(records, ans.evidence_refs)
    assert [c.id for c in cards] == [g102.product_id, viper.product_id]

    fabricated = partial_decision.action.model_copy(deep=True)
    fabricated.answer.review = ProductReview(
        product_name=g102.name, summary="Bài đánh giá độc lập.", verdict="Rất tốt."
    )
    with pytest.raises(AnswerValidationError) as review_error:
        validate_final_answer(fabricated, [cmp_res, web_res], ctx, ctx.completion_requirements, service)
    assert "submit_result.quotes" in review_error.value.missing_fields

    # 1b. Direct INSUFFICIENT_EVIDENCE action with catalog refs + failed web call follows same path
    direct_partial = partial_decision.action.model_copy(
        update={"outcome": "INSUFFICIENT_EVIDENCE"}
    )
    ans_direct = validate_final_answer(
        direct_partial,
        [cmp_res, web_res],
        ctx,
        ctx.completion_requirements,
        service,
        user_message=msg,
    )
    assert ans_direct.status == "UNRESOLVED"
    assert ans_direct.reason == "SOURCE_UNAVAILABLE"
    assert ans_direct.evidence_refs == [g102.evidence_ref, viper.evidence_ref]

    # 2. Trying to discard catalog by citing ONLY the failed web call MUST be rejected
    wipe_decision = submission_decision(
        {
            "results": [
                {
                    "explanation": "Nguồn web không khả dụng.",
                    "refs": [],
                    "calls": ["web_1"],
                }
            ]
        },
        records,
        ctx,
    )
    assert isinstance(wipe_decision.action, FinalAnswerAction)
    with pytest.raises(AnswerValidationError) as wipe_exc:
        validate_final_answer(
            wipe_decision.action,
            [cmp_res, web_res],
            ctx,
            ctx.completion_requirements,
            service,
            user_message=msg,
        )
    assert wipe_exc.value.repair_code == "TASK_INCOMPLETE"
    assert any("submit_result.refs" in f for f in wipe_exc.value.missing_fields)

    # 3. Grounding still rejects hallucinated FPS when web research failed
    bad_fps_decision = submission_decision(
        {
            "results": [
                {
                    "explanation": (
                        "Chuột Logitech G102 Lightsync (420.000 VND) và Chuột Razer Viper Mini (690.000 VND) "
                        "cho tốc độ mượt 240 FPS trong Valorant."
                    ),
                    "refs": [g102.evidence_ref, viper.evidence_ref],
                    "calls": ["web_1"],
                }
            ]
        },
        records,
        ctx,
    )
    assert isinstance(bad_fps_decision.action, FinalAnswerAction)
    with pytest.raises(AnswerValidationError):
        validate_final_answer(
            bad_fps_decision.action,
            [cmp_res, web_res],
            ctx,
            ctx.completion_requirements,
            service,
            user_message=msg,
        )

    # 4. Pure official web-only lookup with incidental search_catalog still allows negative answer
    web_only_msg = "Chiều dài chính thức của RTX 5070 theo ASUS là bao nhiêu mm?"
    web_only_ctx = ctx.model_copy(
        update={
            "task_message": web_only_msg,
            "completion_requirements": [CompletionRequirement(kind="ANSWER")],
        }
    )
    incidental_cat_call = ToolCall(
        call_id="cat_inc", name=ToolName.SEARCH_CATALOG, arguments={"query": "RTX 5070"}
    )
    incidental_cat_res = ToolResult(
        tool_call_id="cat_inc",
        tool=ToolName.SEARCH_CATALOG,
        status="COMPLETED",
        input_hash=call_hash(incidental_cat_call, web_only_ctx),
        constraints_revision=0,
        result=CatalogResult(products=[g102]),
        evidence_refs=[g102.evidence_ref],
    )
    web_only_records = [
        ToolRecord(call=incidental_cat_call, result=incidental_cat_res, origin_run_id=run_id),
        records[1],
    ]
    neg_decision = submission_decision(
        {
            "results": [
                {
                    "explanation": "Nguồn web không khả dụng.",
                    "refs": [],
                    "calls": ["web_1"],
                }
            ]
        },
        web_only_records,
        web_only_ctx,
    )
    assert isinstance(neg_decision.action, FinalAnswerAction)
    neg_ans = validate_final_answer(
        neg_decision.action,
        [incidental_cat_res, web_res],
        web_only_ctx,
        web_only_ctx.completion_requirements,
        service,
        user_message=web_only_msg,
    )
    assert neg_ans.status == "UNRESOLVED"
    assert neg_ans.outcome == "INSUFFICIENT_EVIDENCE"
    assert neg_ans.reason == "SOURCE_UNAVAILABLE"


def test_phase3_saved_build_compact_vs_full_projection_and_history_guidance() -> None:
    """Standalone shopping uses compact saved_build preserving identity/flags/variant_id;
    active build, EXPLAIN_SAVED_BUILD, and post-research_pc_build turns receive full snapshot."""
    from ai_service.application.ports.hardware import ComponentCategory
    from ai_service.capabilities.assistant.public_contracts import (
        BuildObjective,
        PublicBuildPartV1,
        PublicBuildV1,
    )
    from ai_service.capabilities.assistant.react.contracts import (
        PendingConversationContext,
        SavedBuildEvidence,
    )
    from ai_service.capabilities.assistant.stateful_contracts import CheckpointRefV1

    conv_id = uuid4()
    cpu_id = uuid4()
    gpu_id = uuid4()
    snapshot = PublicBuildV1(
        objective=BuildObjective.BALANCED,
        parts=[
            PublicBuildPartV1(
                slot=ComponentCategory.CPU,
                variant_id=cpu_id,
                name="AMD Ryzen 5 7600",
                spending_vnd=5_290_000,
                is_pinned=True,
            ),
            PublicBuildPartV1(
                slot=ComponentCategory.GPU,
                variant_id=gpu_id,
                name="ASUS Dual RTX 4070",
                spending_vnd=0,
                is_owned=True,
            ),
            PublicBuildPartV1(
                slot=ComponentCategory.COOLER,
                variant_id=None,
                synthetic_kind="STOCK_COOLER",
                name="AMD Wraith Stealth",
                spending_vnd=0,
            ),
        ],
        total_spending_vnd=5_290_000,
        stale=True,
    )
    saved = SavedBuildEvidence(
        source_ref=CheckpointRefV1(thread_id=conv_id, checkpoint_id="accepted"),
        snapshot=snapshot,
    )
    base_ctx = ToolContext(
        account_id=uuid4(),
        conversation_id=conv_id,
        run_id=uuid4(),
        requirements=CanonicalRequirementState(),
        read_catalog_allowed=True,
        execution_allowed=True,
        saved_build=saved,
    )

    # 1. Standalone shopping -> compact projection (no snapshot wrapper, no build-only variant_id,
    # keeps irrecoverable per-part historical spending_vnd and non-default flags)
    msgs_shop, _ = build_react_request(
        "Cho mình xem vài mẫu tai nghe chơi game dưới 2 triệu",
        [],
        (ToolName.SEARCH_CATALOG, ToolName.GET_PRODUCT_DETAILS),
        None,
        base_ctx,
    )
    sys_text = str(msgs_shop[0].content)
    # saved_build alone must NOT inject product_id/variant_id catalog lookup hint (variant_id != product_id)
    assert "variant_id" not in sys_text
    assert "history[].products" not in sys_text
    shop_payload = json.loads(sys_text.split(" Application context (data): ", 1)[1])
    sb_compact = shop_payload["saved_build"]
    assert "snapshot" not in sb_compact
    assert sb_compact["evidence_ref"] == saved.evidence_ref
    assert sb_compact["total_spending_vnd"] == 5_290_000
    assert sb_compact["objective"] == "BALANCED"
    assert sb_compact["stale"] is True
    assert sb_compact["parts"][0] == {
        "slot": "CPU",
        "name": "AMD Ryzen 5 7600",
        "spending_vnd": 5_290_000,
        "is_pinned": True,
    }
    assert sb_compact["parts"][1] == {
        "slot": "GPU",
        "name": "ASUS Dual RTX 4070",
        "spending_vnd": 0,
        "is_owned": True,
    }
    assert sb_compact["parts"][2] == {
        "slot": "COOLER",
        "name": "AMD Wraith Stealth",
        "spending_vnd": 0,
        "synthetic_kind": "STOCK_COOLER",
    }
    assert all("variant_id" not in p for p in sb_compact["parts"])
    # Canonical saved_build snapshot object itself is never mutated
    assert base_ctx.saved_build.snapshot.parts[0].variant_id == cpu_id

    # 1b. History with products DOES inject product_id reuse guidance
    hist_ctx = base_ctx.model_copy(
        update={
            "saved_build": None,
            "history": [
                DialogueTurn(
                    user_text="Gợi ý tai nghe",
                    assistant_text="Gợi ý Logitech G331.",
                    products=[
                        DialogueProductRef(
                            product_id=uuid4(), name="Tai nghe Logitech G331"
                        )
                    ],
                )
            ],
        }
    )
    msgs_hist, _ = build_react_request(
        "Xem chi tiết mẫu đó",
        [],
        (ToolName.SEARCH_CATALOG, ToolName.GET_PRODUCT_DETAILS),
        None,
        hist_ctx,
    )
    hist_sys = str(msgs_hist[0].content)
    assert "history[].products" in hist_sys
    assert "verify current price and stock" in hist_sys
    assert "variant_id" not in hist_sys

    # 2. Pending BUILD + unrelated shopping -> compact saved_build
    pending_ctx = base_ctx.model_copy(
        update={
            "pending": PendingConversationContext(
                question="Ngân sách bao nhiêu?",
                missing_fields=["BUDGET_REQUIRED"],
                task_message_id=str(uuid4()),
            ),
            "pending_build_continuation_available": True,
            "completion_requirements": [
                CompletionRequirement(kind="BUILD", constraints_revision=0)
            ],
        }
    )
    msgs_pending, _ = build_react_request(
        "Mình muốn mua bàn phím cơ bluetooth dưới 2 triệu",
        [],
        (ToolName.SEARCH_CATALOG,),
        None,
        pending_ctx,
    )
    pending_payload = json.loads(
        str(msgs_pending[0].content).split(" Application context (data): ", 1)[1]
    )
    assert "snapshot" not in pending_payload["saved_build"]

    # 3. EXPLAIN_SAVED_BUILD -> full snapshot
    explain_ctx = base_ctx.model_copy(
        update={
            "completion_requirements": [
                CompletionRequirement(
                    kind="EXPLAIN_SAVED_BUILD", saved_build_ref=saved.evidence_ref
                )
            ]
        }
    )
    msgs_explain, _ = build_react_request(
        "Giải thích cấu hình đã lưu",
        [],
        (ToolName.SEARCH_CATALOG,),
        None,
        explain_ctx,
    )
    explain_payload = json.loads(
        str(msgs_explain[0].content).split(" Application context (data): ", 1)[1]
    )
    assert "snapshot" in explain_payload["saved_build"]
    assert explain_payload["saved_build"]["snapshot"]["parts"][0]["spending_vnd"] == 5_290_000

    # 4. Active build mutation -> full snapshot
    build_ctx = base_ctx.model_copy(update={"build_mutation_allowed": True})
    msgs_build, _ = build_react_request(
        "Đổi GPU sang RTX 4070 Super",
        [],
        (ToolName.SEARCH_CATALOG,),
        None,
        build_ctx,
    )
    build_payload = json.loads(
        str(msgs_build[0].content).split(" Application context (data): ", 1)[1]
    )
    assert "snapshot" in build_payload["saved_build"]


def test_phase3_turn_progress_retains_pruned_catalog_products_and_omits_duplicate_build(
    realistic_catalog,
) -> None:
    """When context pruning evicts an earlier catalog ToolMessage, turn_progress preserves
    the pruned product names/refs; and turn_progress never duplicates build_result."""
    import asyncio

    from test_react_tools import Catalog
    from test_requirement_pipeline import rows as build_rows
    from test_requirement_pipeline import state as build_state

    from ai_service.capabilities.assistant.react.contracts import ReactLimits
    from ai_service.capabilities.assistant.react.tools import ToolDispatcher

    req = build_state()
    run_id = uuid4()
    ctx = ToolContext(
        account_id=uuid4(),
        conversation_id=uuid4(),
        run_id=run_id,
        requirements=req,
        catalog=build_rows(realistic_catalog),
        read_catalog_allowed=True,
        execution_allowed=True,
        build_mutation_allowed=True,
    )
    build_call = ToolCall(call_id="build_1", name=ToolName.BUILD_PC, arguments={})
    build_res = asyncio.run(
        ToolDispatcher(Catalog(), PCBuildApplicationService()).execute(build_call, ctx)
    )
    p1 = ProductEvidence(
        product_id=uuid4(),
        name="Tai nghe HyperX Cloud III",
        price_vnd=2_490_000,
        in_stock=True,
        specifications={"driver_mm": 53, "notes": "x" * 2000},
        evidence_ref=f"catalog:product:{uuid4()}:aaaa1111",
        retrieved_at=datetime(2026, 12, 17, tzinfo=UTC),
    )
    p2 = ProductEvidence(
        product_id=uuid4(),
        name="Chuột Logitech G102 Lightsync",
        price_vnd=420_000,
        in_stock=True,
        specifications={"dpi": 8000, "notes": "y" * 2000},
        evidence_ref=f"catalog:product:{uuid4()}:bbbb2222",
        retrieved_at=datetime(2026, 12, 17, tzinfo=UTC),
    )
    cat_call_1 = ToolCall(
        call_id="cat_1", name=ToolName.SEARCH_CATALOG, arguments={"query": "HyperX"}
    )
    # Include p2 in BOTH cat_1 (pruned) and cat_2 (retained) to verify no duplicate restoration
    cat_res_1 = ToolResult(
        tool_call_id="cat_1",
        tool=ToolName.SEARCH_CATALOG,
        status="COMPLETED",
        input_hash=call_hash(cat_call_1, ctx),
        constraints_revision=req.revision,
        result=CatalogResult(products=[p1, p2]),
        evidence_refs=[p1.evidence_ref, p2.evidence_ref],
    )
    cat_call_2 = ToolCall(
        call_id="cat_2", name=ToolName.SEARCH_CATALOG, arguments={"query": "G102"}
    )
    cat_res_2 = ToolResult(
        tool_call_id="cat_2",
        tool=ToolName.SEARCH_CATALOG,
        status="COMPLETED",
        input_hash=call_hash(cat_call_2, ctx),
        constraints_revision=req.revision,
        result=CatalogResult(products=[p2]),
        evidence_refs=[p2.evidence_ref],
    )
    stale_product = ProductEvidence(
        product_id=uuid4(),
        name="Stale Revision Product",
        price_vnd=999_000,
        in_stock=True,
        specifications={"dpi": 16000},
        evidence_ref=f"catalog:product:{uuid4()}:cccc3333",
        retrieved_at=datetime(2026, 12, 17, tzinfo=UTC),
    )
    stale_call = ToolCall(
        call_id="cat_stale", name=ToolName.SEARCH_CATALOG, arguments={"query": "Stale"}
    )
    stale_res = ToolResult(
        tool_call_id="cat_stale",
        tool=ToolName.SEARCH_CATALOG,
        status="COMPLETED",
        input_hash="f" * 64,
        constraints_revision=req.revision + 1,
        result=CatalogResult(products=[stale_product]),
        evidence_refs=[stale_product.evidence_ref],
    )
    records = [
        ToolRecord(call=build_call, result=build_res, origin_run_id=run_id, model_step=1),
        ToolRecord(call=stale_call, result=stale_res, origin_run_id=run_id, model_step=1),
        ToolRecord(call=cat_call_1, result=cat_res_1, origin_run_id=run_id, model_step=2),
        ToolRecord(call=cat_call_2, result=cat_res_2, origin_run_id=run_id, model_step=3),
    ]

    # Normal budget: build_result is present, turn_progress omits duplicate build and stale revision
    msgs_full, schemas_full = build_react_request(
        "Build PC và tìm tai nghe + chuột",
        records,
        (ToolName.SEARCH_CATALOG,),
        None,
        ctx,
    )
    full_payload = json.loads(
        str(msgs_full[0].content).split(" Application context (data): ", 1)[1]
    )
    assert "build_result" in full_payload
    assert "build" not in full_payload["turn_progress"]
    assert full_payload["turn_progress"]["catalog"] == {
        "available": True,
        "product_count": 2,
        "with_specs_count": 2,
    }
    assert "pruned_catalog_products" not in full_payload["turn_progress"]

    # Tight budget that evicts cat_1 ToolMessage while retaining cat_2:
    # - only evicted p1 appears (p2 is retained in cat_2 so NOT duplicated)
    # - stale revision product is never restored
    # - final request bytes remain strictly <= max_model_input_bytes
    full_bytes = len(
        json.dumps(
            {
                "messages": [m.model_dump(mode="json") for m in msgs_full],
                "tools": schemas_full,
            },
            ensure_ascii=False,
        ).encode()
    )
    tight_limits = ReactLimits(max_model_input_bytes=full_bytes - 2500)
    msgs_pruned, schemas_pruned = build_react_request(
        "Build PC và tìm tai nghe + chuột",
        records,
        (ToolName.SEARCH_CATALOG,),
        None,
        ctx,
        limits=tight_limits,
    )
    final_bytes = len(
        json.dumps(
            {
                "messages": [m.model_dump(mode="json") for m in msgs_pruned],
                "tools": schemas_pruned,
            },
            ensure_ascii=False,
        ).encode()
    )
    assert final_bytes <= tight_limits.max_model_input_bytes
    retained_ids = {
        m.tool_call_id for m in msgs_pruned[2:] if getattr(m, "tool_call_id", None)
    }
    assert "cat_1" not in retained_ids
    assert "cat_2" in retained_ids
    pruned_payload = json.loads(
        str(msgs_pruned[0].content).split(" Application context (data): ", 1)[1]
    )
    assert pruned_payload["turn_progress"]["pruned_catalog_products"] == [
        {
            "name": "Tai nghe HyperX Cloud III",
            "ref": p1.evidence_ref,
            "has_specs": True,
        }
    ]



