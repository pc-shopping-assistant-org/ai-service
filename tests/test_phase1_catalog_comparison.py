"""Phase 1 regression & reproduction suite: catalog comparison & consultation grounding."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from langchain_core.messages import AIMessage

from ai_service.capabilities.assistant.provenance import canonical_hash
from ai_service.capabilities.assistant.react.actions import (
    ActionKind,
    FinalAnswerAction,
    RepairFeedback,
)
from ai_service.capabilities.assistant.react.contracts import (
    AnswerCandidate,
    ComparisonResult,
    CompletionRequirement,
    ConsultationExplanation,
    ProductEvidence,
    ReactLimits,
    ToolCall,
    ToolContext,
    ToolRecord,
    ToolResult,
)
from ai_service.capabilities.assistant.react.control_actions import normalize_control
from ai_service.capabilities.assistant.react.evidence_requirements import (
    requests_catalog_specs,
)
from ai_service.capabilities.assistant.react.outcomes import (
    AnswerValidationError,
    validate_final_answer,
)
from ai_service.capabilities.assistant.react.submissions import (
    catalog_choices,
    evidence_requirements,
)
from ai_service.capabilities.assistant.react.tools import (
    ToolDispatcher,
    allowed_tools,
    call_hash,
    validate_answer,
)
from ai_service.capabilities.assistant.requirements.contracts import (
    CanonicalRequirementState,
)
from ai_service.capabilities.pc_builder.application.service import (
    PCBuildApplicationService,
)
from ai_service.config.qwen import SubmissionMode
from ai_service.infrastructure.providers.react_model import (
    NativeFlexibleModel,
    _build_react_request_internal,
    _field_menu,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
_SNAPSHOT = json.loads(
    (REPO_ROOT / "benchmark/fixtures/catalog_snapshot.json").read_text(encoding="utf-8")
)
_PRODUCTS_BY_ID = {
    row["product_id"]: row
    for row in (_SNAPSHOT if isinstance(_SNAPSHOT, list) else _SNAPSHOT["products"])
}


def _snapshot_evidence(product_id: str) -> ProductEvidence:
    row = _PRODUCTS_BY_ID[product_id]
    active = [v for v in row.get("variants", []) if v.get("status") == "ACTIVE"]
    prices = {v["price"] for v in active if v.get("price") is not None}
    price = next(iter(prices)) if len(prices) == 1 else (min(prices) if prices else None)
    in_stock = any((v.get("quantity") or 0) > 0 for v in active) if active else None
    pid = UUID(row["product_id"])
    return ProductEvidence(
        product_id=pid,
        name=row["product_name"],
        price_vnd=price,
        in_stock=in_stock,
        seo_name=row.get("seo_name"),
        specifications=row.get("specifications") or {},
        evidence_ref=f"catalog:product:{pid}:{canonical_hash(row)}",
        retrieved_at=datetime(2026, 12, 16, tzinfo=UTC),
    )


def _rkx_and_g331() -> list[ProductEvidence]:
    return [
        _snapshot_evidence("01a17de8-a6b6-7cc3-8ed5-b19ffa8c3a6d"),  # RKX 7.1 (290k, specs={})
        _snapshot_evidence("01a17de8-a6b6-7ce4-873e-1a20ecbab3ba"),  # G331 (1,899k, specs={})
    ]


def _g435_g733_hs55() -> list[ProductEvidence]:
    return [
        _snapshot_evidence("01a17de8-a6b6-762b-8912-d4b4e5c7f732"),  # G435 Black
        _snapshot_evidence("01a17de8-a6b4-7452-bcc3-a7fd4cbf5a0d"),  # G733 RGB
        _snapshot_evidence("01a17de8-a6b4-71d7-8e9d-cd0d6446065c"),  # HS55 Wireless White
    ]


def _ctx(msg: str, *, attached_products: list[ProductEvidence] | None = None) -> ToolContext:
    tasks = (
        [CompletionRequirement(kind="COMPARE", product_ids=[p.product_id for p in attached_products])]
        if attached_products
        else []
    )
    return ToolContext(
        account_id=uuid4(),
        conversation_id=uuid4(),
        run_id=uuid4(),
        requirements=CanonicalRequirementState(),
        read_catalog_allowed=True,
        execution_allowed=True,
        read_only_turn=bool(attached_products),
        task_message=msg,
        completion_requirements=tasks,
    )


def _comparison_record(ctx: ToolContext, products: list[ProductEvidence]) -> ToolRecord:
    call = ToolCall(
        call_id="cmp_1",
        name="compare_products",
        arguments={"product_ids": [str(p.product_id) for p in products]},
    )
    res = ToolResult(
        tool_call_id="cmp_1",
        tool="compare_products",
        status="COMPLETED",
        input_hash=call_hash(call, ctx),
        constraints_revision=0,
        result=ComparisonResult(products=products),
        evidence_refs=[p.evidence_ref for p in products],
    )
    return ToolRecord(call=call, result=res, origin_run_id=ctx.run_id, model_step=1)


@pytest.mark.parametrize(
    "case_id,attached,msg",
    [
        ("A1", True, "So sánh 2 sản phẩm tôi gửi kèm"),
        ("A2", False, "So sánh Tai nghe RKX 7.1 Gaming có hộp và Tai nghe Logitech G331 Stereo"),
    ],
)
@pytest.mark.parametrize("specs_arg", [[], ["price_vnd"], ["1:price_vnd", "2:price_vnd"]])
def test_phase1_case_a_rkx_g331_preserves_grounded_comparison_and_notes_missing_specs(
    case_id: str, attached: bool, msg: str, specs_arg: list[str]
) -> None:
    products = _rkx_and_g331()
    ctx = _ctx(msg, attached_products=products if attached else None)
    rec = _comparison_record(ctx, products)

    # Attached COMPARE must NOT force technical specs when user didn't ask for specific specs
    assert requests_catalog_specs(msg, ctx) is False

    explanation = (
        f"So sánh hai mẫu tai nghe dựa trên dữ liệu hiện có: {products[0].name} có giá "
        f"290,000 VND phù hợp ngân sách rất tiết kiệm, còn {products[1].name} ở phân khúc "
        "cao hơn với giá 1,899,000 VND. Catalog hiện chưa có thông số kỹ thuật chi tiết cho cả hai mẫu."
    )
    submit_call = ToolCall(
        call_id="sub_1",
        name="submit_result",
        arguments={
            "results": [
                {
                    "refs": [p.evidence_ref for p in products],
                    "specs": specs_arg,
                    "explanation": explanation,
                }
            ]
        },
    )
    decision = normalize_control(submit_call, [rec], msg, ctx)
    assert isinstance(decision.action, FinalAnswerAction)
    tasks = ctx.completion_requirements or evidence_requirements(
        decision.model_dump(mode="json"), [rec], ctx
    )
    answer = validate_final_answer(
        decision.action,
        [rec.result],
        ctx,
        tasks,
        PCBuildApplicationService(),
        user_message=msg,
    )
    assert answer.status == "COMPLETED"
    assert [t.task.kind for t in answer.task_outcomes] == ["COMPARE"]
    assert "So sánh hai mẫu tai nghe" in answer.text
    assert products[0].name in answer.text and products[1].name in answer.text
    assert "290,000 VND" in answer.text and "1,899,000 VND" in answer.text
    assert "chưa có thông số kỹ thuật chi tiết" in answer.text.casefold()


@pytest.mark.parametrize(
    "case_id,attached,msg",
    [
        ("B1", True, "So sánh 3 sản phẩm tôi gửi kèm"),
        ("B2", False, "So sánh tôi 3 sản phẩm trên"),
    ],
)
@pytest.mark.parametrize(
    "specs_arg",
    [[], ["price_vnd"], ["1:gear_weight"]],
)
def test_phase1_case_b_g435_g733_hs55_preserves_explanation_and_all_products(
    case_id: str, attached: bool, msg: str, specs_arg: list[str]
) -> None:
    products = _g435_g733_hs55()
    ctx = _ctx(msg, attached_products=products if attached else None)
    rec = _comparison_record(ctx, products)

    assert requests_catalog_specs(msg, ctx) is False

    explanation = (
        f"So sánh 3 tai nghe không dây: {products[0].name} (1,390,000 VND) siêu nhẹ 165g và dễ mang theo; "
        f"{products[1].name} (2,390,000 VND) nổi bật với LED RGB và mic tháo rời; "
        f"{products[2].name} (1,899,000 VND) dùng driver 50mm cân bằng giữa giá và tính năng."
    )
    submit_call = ToolCall(
        call_id="sub_b",
        name="submit_result",
        arguments={
            "results": [
                {
                    "refs": [p.evidence_ref for p in products],
                    "specs": specs_arg,
                    "explanation": explanation,
                }
            ]
        },
    )
    decision = normalize_control(submit_call, [rec], msg, ctx)
    assert isinstance(decision.action, FinalAnswerAction)
    tasks = ctx.completion_requirements or evidence_requirements(
        decision.model_dump(mode="json"), [rec], ctx
    )
    answer = validate_final_answer(
        decision.action,
        [rec.result],
        ctx,
        tasks,
        PCBuildApplicationService(),
        user_message=msg,
    )
    assert answer.status == "COMPLETED"
    assert [t.task.kind for t in answer.task_outcomes] == ["COMPARE"]
    assert "So sánh 3 tai nghe không dây" in answer.text
    # Every compared product MUST remain visible even when scoped specs target only product 1
    for p in products:
        assert p.name in answer.text
    if specs_arg == ["1:gear_weight"]:
        assert "165g" in answer.text


def test_phase1_partial_specs_comparison_notes_missing_product() -> None:
    rkx = _rkx_and_g331()[0]  # specs={}
    g435 = _g435_g733_hs55()[0]  # rich specs
    products = [rkx, g435]
    msg = "So sánh 2 sản phẩm tôi gửi kèm"
    ctx = _ctx(msg, attached_products=products)
    rec = _comparison_record(ctx, products)
    submit_call = ToolCall(
        call_id="sub_p",
        name="submit_result",
        arguments={
            "results": [
                {
                    "refs": [p.evidence_ref for p in products],
                    "explanation": (
                        f"{rkx.name} giá 290,000 VND rẻ hơn nhiều so với {g435.name} (1,390,000 VND) "
                        "nhưng catalog chưa có thông số kỹ thuật cho RKX."
                    ),
                }
            ]
        },
    )
    decision = normalize_control(submit_call, [rec], msg, ctx)
    assert isinstance(decision.action, FinalAnswerAction)
    answer = validate_final_answer(
        decision.action,
        [rec.result],
        ctx,
        ctx.completion_requirements,
        PCBuildApplicationService(),
        user_message=msg,
    )
    assert answer.status == "COMPLETED"
    assert rkx.name in answer.text and g435.name in answer.text
    assert f"chưa có thông số kỹ thuật chi tiết cho: {rkx.name}" in answer.text


def test_phase1_compare_without_explanation_cannot_complete_as_bare_listing() -> None:
    products = _rkx_and_g331()
    msg = "So sánh 2 sản phẩm tôi gửi kèm"
    ctx = _ctx(msg, attached_products=products)
    rec = _comparison_record(ctx, products)
    candidate = AnswerCandidate(
        text="Submitted",
        evidence_refs=[p.evidence_ref for p in products],
        explanation=None,
    )
    with pytest.raises(AnswerValidationError, match="consultation") as exc_info:
        validate_answer(candidate, [rec.result], ctx, ctx.completion_requirements)
    assert exc_info.value.repair_code == "TASK_INCOMPLETE"
    assert exc_info.value.missing_fields[0] == "submit_result.explanation"


def test_phase1_catalog_grounding_rejects_wrong_price_swapped_specs_and_unsupported_claims() -> None:
    cpu_a = ProductEvidence(
        product_id=uuid4(),
        name="Intel Core i5-13400",
        price_vnd=5_200_000,
        in_stock=True,
        specifications={"cores": 10, "threads": 16, "tdp_watts": 65},
        evidence_ref="catalog:i5",
        retrieved_at=datetime(2026, 12, 16, tzinfo=UTC),
    )
    cpu_b = ProductEvidence(
        product_id=uuid4(),
        name="AMD Ryzen 5 7600",
        price_vnd=5_800_000,
        in_stock=True,
        specifications={"cores": 6, "threads": 12, "tdp_watts": 65},
        evidence_ref="catalog:r5",
        retrieved_at=datetime(2026, 12, 16, tzinfo=UTC),
    )
    msg = "So sánh 2 CPU này"
    ctx = _ctx(msg, attached_products=[cpu_a, cpu_b])
    rec = _comparison_record(ctx, [cpu_a, cpu_b])
    refs = [cpu_a.evidence_ref, cpu_b.evidence_ref]

    # 1. Contradictory price
    bad_price = AnswerCandidate(
        text="So sánh",
        evidence_refs=refs,
        specs=["price_vnd"],
        explanation=ConsultationExplanation(
            text="Intel Core i5-13400 có giá 3,900,000 VND rẻ hơn AMD Ryzen 5 7600.",
            evidence_refs=refs,
        ),
    )
    with pytest.raises(AnswerValidationError, match="price"):
        validate_answer(bad_price, [rec.result], ctx, ctx.completion_requirements)

    # 2. Swapped cores/threads
    bad_swap = AnswerCandidate(
        text="So sánh",
        evidence_refs=refs,
        explanation=ConsultationExplanation(
            text="Intel Core i5-13400 có 16 nhân 10 luồng, mạnh hơn AMD Ryzen 5 7600.",
            evidence_refs=refs,
        ),
    )
    with pytest.raises(AnswerValidationError, match="cores|threads"):
        validate_answer(bad_swap, [rec.result], ctx, ctx.completion_requirements)

    # 3. Unsupported FPS claim on catalog-only comparison
    bad_fps = AnswerCandidate(
        text="So sánh",
        evidence_refs=refs,
        explanation=ConsultationExplanation(
            text="Intel Core i5-13400 đạt 200 FPS ở 4K cao hơn AMD Ryzen 5 7600.",
            evidence_refs=refs,
        ),
    )
    with pytest.raises(AnswerValidationError, match="FPS|unsupported"):
        validate_answer(bad_fps, [rec.result], ctx, ctx.completion_requirements)

    # 4. Unsupported technical spec on product with empty specifications (RKX)
    rkx, g331 = _rkx_and_g331()
    rkx_ctx = _ctx("So sánh 2 sản phẩm tôi gửi kèm", attached_products=[rkx, g331])
    rkx_rec = _comparison_record(rkx_ctx, [rkx, g331])
    bad_empty_spec = AnswerCandidate(
        text="So sánh",
        evidence_refs=[rkx.evidence_ref, g331.evidence_ref],
        explanation=ConsultationExplanation(
            text=f"{rkx.name} có 144Hz và TDP 65W, mạnh hơn {g331.name}.",
            evidence_refs=[rkx.evidence_ref, g331.evidence_ref],
        ),
    )
    with pytest.raises(AnswerValidationError, match="unsupported|refresh_hz|tdp"):
        validate_answer(
            bad_empty_spec, [rkx_rec.result], rkx_ctx, rkx_ctx.completion_requirements
        )


@pytest.mark.asyncio
async def test_phase1_constrained_native_compact_semantics_consistent_on_case_a1() -> None:
    products = _rkx_and_g331()
    msg = "So sánh 2 sản phẩm tôi gửi kèm"
    ctx = _ctx(msg, attached_products=products)
    rec = _comparison_record(ctx, products)
    choices = catalog_choices([rec], ctx, msg)
    menu = _field_menu(choices, ReactLimits())
    repair = RepairFeedback(
        code="TASK_INCOMPLETE", allowed_next_actions=[ActionKind.FINAL_ANSWER]
    )

    _, schemas_c, _ = _build_react_request_internal(
        msg,
        [rec],
        allowed_tools(ctx, [rec]),
        repair,
        ctx,
        submission_mode=SubmissionMode.CONSTRAINED,
        choices=choices,
        field_menu=menu,
    )
    item_schema = schemas_c[0]["parameters"]["properties"]["results"]["items"]
    # specs must NOT be required when products have no technical specifications
    assert "specs" not in item_schema.get("required", [])

    class _StubModel:
        def __init__(self, response: AIMessage) -> None:
            self.response = response

        def bind_tools(self, tools, **kwargs):
            return self

        async def ainvoke(self, messages):
            return self.response

    class _StubProvider:
        name = "qwen"
        submission_mode = SubmissionMode.CONSTRAINED

        def __init__(self, response: AIMessage) -> None:
            self.model = _StubModel(response)

        def create_model(self):
            return self.model

    explanation = (
        f"{products[0].name} (290,000 VND) phù hợp ngân sách thấp, còn {products[1].name} "
        "(1,899,000 VND) ở tầm giá cao hơn."
    )
    provider = _StubProvider(
        AIMessage(
            content=json.dumps(
                {"results": [{"explanation": explanation, "evidence": [1, 2], "specs": []}]}
            )
        )
    )
    model = NativeFlexibleModel(provider)
    decision = await model.decide(msg, [rec], (), repair, ctx)
    assert decision is not None
    answer = validate_final_answer(
        decision.action,
        [rec.result],
        ctx,
        ctx.completion_requirements,
        PCBuildApplicationService(),
        user_message=msg,
    )
    assert answer.status == "COMPLETED"
    assert "phù hợp ngân sách thấp" in answer.text
    assert "290,000 VND" in answer.text and "1,899,000 VND" in answer.text


@pytest.mark.asyncio
async def test_phase1_compare_products_queries_hydrates_full_specifications() -> None:
    full_g435, full_g733, _ = _g435_g733_hs55()
    summary_g435 = full_g435.model_copy(update={"specifications": {}})
    summary_g733 = full_g733.model_copy(update={"specifications": {}})

    class _SummarySearchCatalog:
        async def search(self, query: str, limit: int, **kwargs):
            if "g435" in query.casefold():
                return [summary_g435]
            if "g733" in query.casefold():
                return [summary_g733]
            return []

        async def get(self, product_id: UUID):
            if product_id == full_g435.product_id:
                return full_g435
            if product_id == full_g733.product_id:
                return full_g733
            return None

    ctx = _ctx("So sánh Logitech G435 và Logitech G733")
    dispatcher = ToolDispatcher(_SummarySearchCatalog(), PCBuildApplicationService())
    res = await dispatcher.execute(
        ToolCall(
            call_id="cmp_q",
            name="compare_products",
            arguments={"queries": ["Logitech G435", "Logitech G733"]},
        ),
        ctx,
    )
    assert res.status == "COMPLETED"
    assert isinstance(res.result, ComparisonResult)
    assert len(res.result.products) == 2
    assert res.result.products[0].specifications == full_g435.specifications
    assert res.result.products[1].specifications == full_g733.specifications
