"""Verification tests for P0 Fact Grounding and P1 Final Submission Parity."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from uuid import UUID

import pytest
from langchain_core.messages import AIMessage
from test_native_tool_batches import Budget, Catalog, context
from test_orchestration_p0_fixes import _publication, _ScriptedProvider

from ai_service.application.ports.stateful_conversation import (
    AcceptedConversationSnapshot,
)
from ai_service.capabilities.assistant.react.action_policy import (
    ActionPolicyConfig,
    semantic_feedback,
)
from ai_service.capabilities.assistant.react.actions import (
    ActionKind,
    FinalAnswerAction,
    RepairFeedback,
)
from ai_service.capabilities.assistant.react.contracts import (
    AnswerCandidate,
    CompletionRequirement,
    ConsultationExplanation,
    ProductEvidence,
    SearchCatalogArgs,
    ToolCall,
    ToolRecord,
)
from ai_service.capabilities.assistant.react.dialogue import lookup_clarification
from ai_service.capabilities.assistant.react.outcomes import (
    AnswerValidationError,
    validate_final_answer,
)
from ai_service.capabilities.assistant.react.tools import ToolDispatcher
from ai_service.capabilities.pc_builder.application.service import (
    PCBuildApplicationService,
)
from ai_service.config.enums import RoutingMode
from ai_service.infrastructure.graph.flexible import build_flexible_graph
from ai_service.infrastructure.providers.react_model import NativeFlexibleModel


class _DualProductCatalog(Catalog):
    def __init__(self) -> None:
        super().__init__()
        self.cpu = ProductEvidence(
            product_id=UUID("11111111-1111-4111-8111-111111111111"),
            name="CPU Intel Core i5-13400",
            price_vnd=5_290_000,
            in_stock=True,
            specifications={"cores": 10, "threads": 16, "tdp_watts": 65, "socket": "LGA1700"},
            evidence_ref="catalog:product:11111111-1111-4111-8111-111111111111:v1",
            retrieved_at=datetime(2026, 12, 15, 0, 0, tzinfo=UTC),
        )
        self.gpu_a = ProductEvidence(
            product_id=UUID("22222222-2222-4222-8222-222222222222"),
            name="VGA MSI GeForce RTX 4060 Ventus 2X 8GB",
            price_vnd=8_000_000,
            in_stock=True,
            specifications={"vram_gb": 8, "tdp_watts": 115},
            evidence_ref="catalog:product:22222222-2222-4222-8222-222222222222:v1",
            retrieved_at=datetime(2026, 12, 15, 0, 0, tzinfo=UTC),
        )
        self.gpu_b = ProductEvidence(
            product_id=UUID("33333333-3333-4333-8333-333333333333"),
            name="VGA Gigabyte GeForce RTX 3060 Gaming OC 12GB",
            price_vnd=7_000_000,
            in_stock=True,
            specifications={"vram_gb": 12, "tdp_watts": 170},
            evidence_ref="catalog:product:33333333-3333-4333-8333-333333333333:v1",
            retrieved_at=datetime(2026, 12, 15, 0, 0, tzinfo=UTC),
        )
        self.monitor = ProductEvidence(
            product_id=UUID("44444444-4444-4444-8444-444444444444"),
            name="Màn hình AOC 24G4E 23.8 inch IPS 180Hz",
            price_vnd=4_690_000,
            in_stock=True,
            specifications={"refresh_hz": 180, "panel": "IPS"},
            evidence_ref="catalog:product:44444444-4444-4444-8444-444444444444:v1",
            retrieved_at=datetime(2026, 12, 15, 0, 0, tzinfo=UTC),
        )
        self.product = self.gpu_a

    async def search(self, query: str, limit: int) -> list[ProductEvidence]:
        q = query.casefold()
        if "5090" in q:
            return []
        if "13400" in q:
            return [self.cpu]
        if "24g4e" in q or "monitor" in q or "màn hình" in q:
            return [self.monitor]
        if "rtx" in q or "gpu" in q or "nvidia" in q:
            return [self.gpu_a, self.gpu_b][:limit]
        return []

    async def get(self, product_id: UUID) -> ProductEvidence | None:
        for p in (self.cpu, self.gpu_a, self.gpu_b, self.monitor):
            if p.product_id == product_id:
                return p
        return None


# ---------------------------------------------------------------------------
# P0 — Fact Grounding: Cross-attribute & Cross-product Swaps
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_grounding_rejects_swapped_cores_and_threads_in_unbound_explanation() -> None:
    """i5-13400 has 10 cores / 16 threads; claiming '16 nhân, 10 luồng' is rejected."""
    store = _DualProductCatalog()
    service = PCBuildApplicationService()
    ctx = context().model_copy(
        update={
            "task_message": "Giá CPU Intel Core i5-13400 tại shop",
            "completion_requirements": [CompletionRequirement(kind="ANSWER")],
        }
    )
    res = await ToolDispatcher(store, service).execute(
        ToolCall(call_id="c1", name="search_catalog", arguments={"query": "i5-13400"}), ctx
    )
    wrong = FinalAnswerAction(
        outcome="ANSWERED",
        supporting_tool_call_ids=["c1"],
        answer=AnswerCandidate(
            text="CPU Intel Core i5-13400 giá 5,290,000 VND, có 16 nhân và 10 luồng.",
            evidence_refs=[store.cpu.evidence_ref],
            explanation=ConsultationExplanation(
                text="CPU Intel Core i5-13400 giá 5,290,000 VND, có 16 nhân và 10 luồng.",
                evidence_refs=[store.cpu.evidence_ref],
            ),
        ),
    )
    with pytest.raises(AnswerValidationError, match="cores=16") as exc:
        validate_final_answer(wrong, [res], ctx, ctx.completion_requirements, service)
    assert exc.value.repair_code == "MISSING_EVIDENCE"

    right = wrong.model_copy(
        update={
            "answer": wrong.answer.model_copy(
                update={
                    "text": "CPU Intel Core i5-13400 giá 5,290,000 VND, có 10 nhân và 16 luồng.",
                    "explanation": ConsultationExplanation(
                        text="CPU Intel Core i5-13400 giá 5,290,000 VND, có 10 nhân và 16 luồng.",
                        evidence_refs=[store.cpu.evidence_ref],
                    ),
                }
            )
        }
    )
    ans = validate_final_answer(right, [res], ctx, ctx.completion_requirements, service)
    assert ans.status == "COMPLETED"


@pytest.mark.asyncio
async def test_grounding_rejects_cross_product_vram_tdp_and_price_swaps() -> None:
    """Swapping VRAM, TDP, or price between RTX 4060 and RTX 3060 must be rejected,
    while accurate per-product attribution (including budget phrases) is accepted."""
    store = _DualProductCatalog()
    service = PCBuildApplicationService()
    ctx = context().model_copy(
        update={
            "task_message": "Tìm mấy mẫu GPU NVIDIA dưới 10 triệu ở shop",
            "completion_requirements": [CompletionRequirement(kind="ANSWER")],
        }
    )
    res = await ToolDispatcher(store, service).execute(
        ToolCall(call_id="c1", name="search_catalog", arguments={"query": "RTX"}), ctx
    )
    refs = [store.gpu_a.evidence_ref, store.gpu_b.evidence_ref]

    def _action(text: str) -> FinalAnswerAction:
        return FinalAnswerAction(
            outcome="ANSWERED",
            supporting_tool_call_ids=["c1"],
            answer=AnswerCandidate(
                text=text,
                evidence_refs=refs,
                explanation=ConsultationExplanation(text=text, evidence_refs=refs),
            ),
        )

    # 1. Swapped VRAM between RTX 4060 (8GB) and RTX 3060 (12GB)
    swapped_vram = (
        "1. VGA MSI GeForce RTX 4060 Ventus 2X 8GB\n- Giá: 8,000,000 VND\n- VRAM: 12GB\n"
        "2. VGA Gigabyte GeForce RTX 3060 Gaming OC 12GB\n- Giá: 7,000,000 VND\n- VRAM: 8GB"
    )
    with pytest.raises(AnswerValidationError, match="vram=12"):
        validate_final_answer(_action(swapped_vram), [res], ctx, ctx.completion_requirements, service)

    # 2. Swapped Price between RTX 4060 (8M) and RTX 3060 (7M)
    swapped_price = (
        "1. VGA MSI GeForce RTX 4060 Ventus 2X 8GB — Giá: 7,000,000 VND.\n"
        "2. VGA Gigabyte GeForce RTX 3060 Gaming OC 12GB — Giá: 8,000,000 VND."
    )
    with pytest.raises(AnswerValidationError, match="price"):
        validate_final_answer(_action(swapped_price), [res], ctx, ctx.completion_requirements, service)

    # 3. Swapped TDP between RTX 4060 (115W) and RTX 3060 (170W)
    swapped_tdp = (
        "RTX 4060 có TDP: 170W.\n"
        "RTX 3060 có TDP: 115W."
    )
    with pytest.raises(AnswerValidationError, match="tdp=170"):
        validate_final_answer(_action(swapped_tdp), [res], ctx, ctx.completion_requirements, service)

    # 4. Accurate per-product attribution with budget threshold phrase ('dưới 10,000,000 VND')
    accurate = (
        "Dưới đây là 2 mẫu card đồ họa NVIDIA dưới 10,000,000 VND:\n"
        "1. VGA MSI GeForce RTX 4060 Ventus 2X 8GB\n- Giá: 8,000,000 VND\n- VRAM: 8GB\n- TDP: 115W\n"
        "2. VGA Gigabyte GeForce RTX 3060 Gaming OC 12GB\n- Giá: 7,000,000 VND\n- VRAM: 12GB\n- TDP: 170W"
    )
    ans = validate_final_answer(_action(accurate), [res], ctx, ctx.completion_requirements, service)
    assert ans.status == "COMPLETED"


@pytest.mark.asyncio
async def test_grounding_rejects_wrong_refresh_rate_on_monitor() -> None:
    store = _DualProductCatalog()
    service = PCBuildApplicationService()
    ctx = context().model_copy(
        update={
            "task_message": "Tần số quét màn hình AOC 24G4E là bao nhiêu?",
            "completion_requirements": [CompletionRequirement(kind="ANSWER")],
        }
    )
    res = await ToolDispatcher(store, service).execute(
        ToolCall(call_id="m1", name="search_catalog", arguments={"query": "AOC 24G4E"}), ctx
    )
    bad = FinalAnswerAction(
        outcome="ANSWERED",
        supporting_tool_call_ids=["m1"],
        answer=AnswerCandidate(
            text="Màn hình AOC 24G4E có tần số quét 240Hz, giá 4,690,000 VND.",
            evidence_refs=[store.monitor.evidence_ref],
            explanation=ConsultationExplanation(
                text="Màn hình AOC 24G4E có tần số quét 240Hz, giá 4,690,000 VND.",
                evidence_refs=[store.monitor.evidence_ref],
            ),
        ),
    )
    with pytest.raises(AnswerValidationError, match="refresh_hz=240"):
        validate_final_answer(bad, [res], ctx, ctx.completion_requirements, service)


# ---------------------------------------------------------------------------
# P1 — Final Submission Parity: Native vs Compact vs Constrained vs Plain Text
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_plain_text_after_catalog_search_cannot_bypass_grounding_and_promotes_accurate_answer() -> None:
    """Fixes SMOKE-S1-506 & P0/P1 bypass: plain text after search_catalog can no longer
    publish with accepted_evidence_refs=[]. Accurate plain text is promoted with verified
    evidence_refs, while swapped/hallucinated specs are rejected."""
    store = _DualProductCatalog()
    msg = "Tìm mấy mẫu card NVIDIA đang có sẵn hàng"

    # (a) Accurate plain text mentioning exact product names -> promoted with verified refs!
    accurate_text = (
        "Hai mẫu card NVIDIA hiện có sẵn:\n"
        "1. VGA MSI GeForce RTX 4060 Ventus 2X 8GB — Giá: 8,000,000 VND, VRAM: 8GB, TDP: 115W\n"
        "2. VGA Gigabyte GeForce RTX 3060 Gaming OC 12GB — Giá: 7,000,000 VND, VRAM: 12GB, TDP: 170W"
    )
    p_ok = _ScriptedProvider(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "s1", "name": "search_catalog", "args": {"query": "NVIDIA"}}
                ],
            ),
            AIMessage(content=accurate_text),
        ]
    )
    g_ok = build_flexible_graph(
        NativeFlexibleModel(p_ok),
        ToolDispatcher(store, PCBuildApplicationService()),
        context(),
        [],
        Budget(),
        conversation_revision=0,
        publication=_publication(msg),
        task_catalog=store,
        action_policy=ActionPolicyConfig(routing_mode=RoutingMode.OFF),
    )
    res_ok = await g_ok.ainvoke({"message": msg})
    assert res_ok["phase"] == "READY_TO_PUBLISH"
    acc_ok = AcceptedConversationSnapshot.model_validate(res_ok["accepted_snapshot"])
    assert acc_ok.flexible is not None and acc_ok.flexible.answer is not None
    assert set(acc_ok.flexible.answer.evidence_refs) == {
        store.gpu_a.evidence_ref,
        store.gpu_b.evidence_ref,
    }

    # (b) Hallucinated/swapped plain text -> unverified prose is stripped and only
    # canonical catalog prices/identities are published (swapped specs never leak)!
    swapped_text = (
        "1. VGA MSI GeForce RTX 4060 Ventus 2X 8GB — Giá: 7,000,000 VND, VRAM: 12GB\n"
        "2. VGA Gigabyte GeForce RTX 3060 Gaming OC 12GB — Giá: 8,000,000 VND, VRAM: 8GB"
    )
    p_plain_bad = _ScriptedProvider(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "s1", "name": "search_catalog", "args": {"query": "NVIDIA"}}
                ],
            ),
            AIMessage(content=swapped_text),
        ]
    )
    g_plain_bad = build_flexible_graph(
        NativeFlexibleModel(p_plain_bad),
        ToolDispatcher(store, PCBuildApplicationService()),
        context(),
        [],
        Budget(),
        conversation_revision=0,
        publication=_publication(msg),
        task_catalog=store,
        action_policy=ActionPolicyConfig(routing_mode=RoutingMode.OFF),
    )
    res_plain_bad = await g_plain_bad.ainvoke({"message": msg})
    acc_plain_bad = AcceptedConversationSnapshot.model_validate(res_plain_bad["accepted_snapshot"])
    assert acc_plain_bad.flexible is not None and acc_plain_bad.flexible.answer is not None
    assert "VRAM: 12GB" not in acc_plain_bad.flexible.answer.text
    assert "VGA MSI GeForce RTX 4060 Ventus 2X 8GB** — 8,000,000 VND" in acc_plain_bad.flexible.answer.text

    # (c) Hallucinated/swapped specs inside submit_result.explanation -> MUST BE REJECTED!
    bad_submit = AIMessage(
        content="",
        tool_calls=[
            {
                "id": "sub_swapped",
                "name": "submit_result",
                "args": {
                    "results": [
                        {
                            "explanation": swapped_text,
                            "refs": [store.gpu_a.evidence_ref, store.gpu_b.evidence_ref],
                        }
                    ]
                },
            }
        ],
    )
    p_bad = _ScriptedProvider(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "s1", "name": "search_catalog", "args": {"query": "NVIDIA"}}
                ],
            ),
            bad_submit,
            bad_submit,
            bad_submit,
            bad_submit,
            bad_submit,
        ]
    )
    g_bad = build_flexible_graph(
        NativeFlexibleModel(p_bad),
        ToolDispatcher(store, PCBuildApplicationService()),
        context(),
        [],
        Budget(),
        conversation_revision=0,
        publication=_publication(msg),
        task_catalog=store,
        action_policy=ActionPolicyConfig(routing_mode=RoutingMode.OFF),
    )
    with pytest.raises(ValueError, match="REACT_VALIDATION_EXHAUSTED"):
        await g_bad.ainvoke({"message": msg})


@pytest.mark.asyncio
async def test_plain_text_after_empty_catalog_search_enforces_insufficient_evidence_submission() -> None:
    """Fixes SMOKE-S7-508 bypass: after empty search_catalog, plain text cannot
    publish without going through submit_result / validate_negative_answer."""
    store = _DualProductCatalog()
    msg = "Shop có bán RTX 5090 Ti không?"
    p = _ScriptedProvider(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "s_empty", "name": "search_catalog", "args": {"query": "RTX 5090 Ti"}}
                ],
            ),
            # First plain text triggers MISSING_EVIDENCE (submit_result.calls) repair
            AIMessage(content="Hiện shop chưa có RTX 5090 Ti."),
            # Model complies via submit_result with calls=["s_empty"]
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "sub_empty",
                        "name": "submit_result",
                        "args": {
                            "results": [
                                {
                                    "explanation": "Không tìm thấy RTX 5090 Ti trong kho.",
                                    "calls": ["s_empty"],
                                }
                            ]
                        },
                    }
                ],
            ),
        ]
    )
    g = build_flexible_graph(
        NativeFlexibleModel(p),
        ToolDispatcher(store, PCBuildApplicationService()),
        context(),
        [],
        Budget(),
        conversation_revision=0,
        publication=_publication(msg),
        task_catalog=store,
        action_policy=ActionPolicyConfig(routing_mode=RoutingMode.OFF),
    )
    res = await g.ainvoke({"message": msg})
    assert res["phase"] == "READY_TO_PUBLISH"
    acc = AcceptedConversationSnapshot.model_validate(res["accepted_snapshot"])
    assert acc.flexible is not None and acc.flexible.answer is not None
    assert acc.flexible.answer.outcome == "INSUFFICIENT_EVIDENCE"
    assert acc.flexible.answer.reason == "NO_RESULTS"


@pytest.mark.asyncio
@pytest.mark.parametrize("submission_mode", ["native", "compact", "constrained"])
async def test_submission_mode_parity_rejects_wrong_spec_and_accepts_grounded_answer(
    submission_mode: str,
) -> None:
    """Native, Compact, and Constrained must apply equivalent grounding standards:
    all three accept verified specs/refs and none can publish a hallucinated/swapped spec."""
    store = _DualProductCatalog()
    service = PCBuildApplicationService()
    ctx = context().model_copy(
        update={
            "task_message": "Cho mình xem tần số quét và giá AOC 24G4E",
            "completion_requirements": [CompletionRequirement(kind="ANSWER")],
        }
    )
    call = ToolCall(call_id="m1", name="search_catalog", arguments={"query": "AOC 24G4E"})
    res = await ToolDispatcher(store, service).execute(call, ctx)
    row = ToolRecord(call=call, result=res, origin_run_id=ctx.run_id)

    if submission_mode == "constrained":
        valid_msg = AIMessage(
            content=json.dumps(
                {
                    "results": [
                        {
                            "explanation": "Màn hình AOC 24G4E có tần số quét 240Hz (prose bị loại khi bound).",
                            "evidence": [1],
                            "specs": ["1:refresh_hz", "1:price_vnd"],
                        }
                    ]
                }
            )
        )
        repair = RepairFeedback(
            code="TASK_INCOMPLETE", allowed_next_actions=[ActionKind.FINAL_ANSWER]
        )
    else:
        valid_msg = AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "sub_ok",
                    "name": "submit_result",
                    "args": {
                        "results": [
                            {
                                "explanation": "Màn hình AOC 24G4E có tần số quét 180Hz, giá 4,690,000 VND.",
                                "refs": [store.monitor.evidence_ref],
                                "specs": ["1:refresh_hz", "1:price_vnd"],
                            }
                        ]
                    },
                }
            ],
        )
        repair = None

    provider = _ScriptedProvider([valid_msg])
    provider.submission_mode = submission_mode
    decision = await NativeFlexibleModel(provider).decide(
        ctx.task_message or "", [row], (), repair, ctx
    )
    assert decision is not None and isinstance(decision.action, FinalAnswerAction)
    validated = validate_final_answer(
        decision.action, [res], ctx, ctx.completion_requirements, service
    )
    assert validated.status == "COMPLETED"
    assert "refresh hz: 180" in validated.text
    assert "240Hz" not in validated.text
    assert store.monitor.evidence_ref in validated.evidence_refs

    # Negative check: unbound wrong spec (240Hz) rejected in all modes via validate_final_answer
    unbound_wrong = FinalAnswerAction(
        outcome="ANSWERED",
        supporting_tool_call_ids=["m1"],
        answer=AnswerCandidate(
            text="AOC 24G4E có tần số quét 240Hz.",
            evidence_refs=[store.monitor.evidence_ref],
            catalog_bindings=[],
            explanation=ConsultationExplanation(
                text="AOC 24G4E có tần số quét 240Hz.",
                evidence_refs=[store.monitor.evidence_ref],
            ),
        ),
    )
    with pytest.raises(AnswerValidationError, match="refresh_hz=240"):
        validate_final_answer(unbound_wrong, [res], ctx, ctx.completion_requirements, service)


# ---------------------------------------------------------------------------
# P1 — Constraint Preservation: Reject Invented Price / Brand / Compound Brand
# ---------------------------------------------------------------------------


def test_constraint_preservation_rejects_invented_price_brand_and_compound_brand() -> None:
    """semantic_feedback / argument_conflict distinguishes exploration parameters from
    confirmed user constraints: allows exploratory single brand and exploratory price bands,
    while rejecting compound Boolean brands, invalid price ranges, and direct contradictions."""
    ctx = context()

    # 1. Exploratory price range is ALLOWED when user has not specified contradictory bounds
    msg_no_price = "Tìm RAM DDR5 32GB đang có hàng ở shop"
    assert semantic_feedback(
        SearchCatalogArgs(query="RAM DDR5 32GB", max_price=3_000_000), msg_no_price, ctx
    ) is None
    assert semantic_feedback(
        SearchCatalogArgs(query="GPU tầm trung", min_price=5_000_000, max_price=10_000_000),
        "Tìm card đồ họa tầm trung chơi game tốt",
        ctx,
    ) is None
    # Invalid range (min_price > max_price) -> REJECTED at contract level
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="min_price"):
        SearchCatalogArgs(query="RAM DDR5 32GB", min_price=5_000_000, max_price=3_000_000)
    # Contradicts user's explicit upper bound ("dưới 10 triệu") -> REJECTED
    assert semantic_feedback(
        SearchCatalogArgs(query="GPU NVIDIA", min_price=12_000_000),
        "Tìm card đồ họa NVIDIA dưới 10 triệu",
        ctx,
    ) is not None
    # Contradicts user's explicit lower bound ("từ 15 triệu") -> REJECTED
    assert semantic_feedback(
        SearchCatalogArgs(query="GPU NVIDIA", max_price=10_000_000),
        "Tìm card đồ họa NVIDIA từ 15 triệu trở lên",
        ctx,
    ) is not None
    # Allowed when consistent with user price bound
    assert semantic_feedback(
        SearchCatalogArgs(query="RAM DDR5 32GB", max_price=3_000_000),
        "Tìm RAM DDR5 32GB dưới 3 triệu",
        ctx,
    ) is None

    # 2. Single exploratory brand is ALLOWED (e.g., Blender render -> brand="NVIDIA")
    assert semantic_feedback(
        SearchCatalogArgs(query="GPU", brand="NVIDIA"),
        "Tìm card đồ họa phù hợp với Blender, ưu tiên khả năng render",
        ctx,
    ) is None
    assert semantic_feedback(
        SearchCatalogArgs(query="RAM DDR5 32GB", brand="Corsair"), msg_no_price, ctx
    ) is None

    # 3. Compound/Boolean brand filter rejected even when both brands were mentioned
    msg_or_brands = "Tìm nguồn Corsair hoặc Antec 850W Gold còn hàng"
    assert semantic_feedback(
        SearchCatalogArgs(query="850W Gold", brand="Corsair, Antec"), msg_or_brands, ctx
    ) is not None
    assert semantic_feedback(
        SearchCatalogArgs(query="850W Gold", brand="Corsair hoặc Antec"), msg_or_brands, ctx
    ) is not None
    # Single brand from OR list is allowed (separate calls per brand)
    assert semantic_feedback(
        SearchCatalogArgs(query="850W Gold", brand="Corsair"), msg_or_brands, ctx
    ) is None
    assert semantic_feedback(
        SearchCatalogArgs(query="850W Gold", brand="Antec"), msg_or_brands, ctx
    ) is None


@pytest.mark.asyncio
async def test_constraint_preservation_graph_semantic_repair_recovers_invented_filter() -> None:
    """With semantic_repair=True (Policy D), a contradictory min_price (exceeding user ceiling)
    or compound brand is rejected before hitting the catalog and repaired on the next step."""
    store = _DualProductCatalog()
    msg = "Tìm mấy mẫu card đồ họa NVIDIA dưới 10 triệu đang có sẵn hàng"
    provider = _ScriptedProvider(
        [
            # Step 1: model sets min_price=12M which contradicts user's 'dưới 10 triệu'
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "bad_search",
                        "name": "search_catalog",
                        "args": {"query": "NVIDIA", "min_price": 12_000_000},
                    }
                ],
            ),
            # Step 2: after SEMANTIC_MISMATCH feedback, model calls clean search_catalog
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "good_search",
                        "name": "search_catalog",
                        "args": {"query": "NVIDIA"},
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "sub_ok",
                        "name": "submit_result",
                        "args": {
                            "results": [
                                {
                                    "explanation": (
                                        "1. VGA MSI GeForce RTX 4060 Ventus 2X 8GB — Giá: 8,000,000 VND\n"
                                        "2. VGA Gigabyte GeForce RTX 3060 Gaming OC 12GB — Giá: 7,000,000 VND"
                                    ),
                                    "refs": [store.gpu_a.evidence_ref, store.gpu_b.evidence_ref],
                                }
                            ]
                        },
                    }
                ],
            ),
        ]
    )
    graph = build_flexible_graph(
        NativeFlexibleModel(provider),
        ToolDispatcher(store, PCBuildApplicationService()),
        context(),
        [],
        Budget(),
        conversation_revision=0,
        publication=_publication(msg),
        task_catalog=store,
        action_policy=ActionPolicyConfig(routing_mode=RoutingMode.OFF, semantic_repair=True),
    )
    res = await graph.ainvoke({"message": msg})
    assert res["phase"] == "READY_TO_PUBLISH"
    rejected_rows = [
        row for row in res["ledger"]
        if row["call"]["call_id"] == "bad_search" and row["result"]["error"] == "SEMANTIC_MISMATCH"
    ]
    assert len(rejected_rows) == 1
    acc = AcceptedConversationSnapshot.model_validate(res["accepted_snapshot"])
    assert acc.flexible is not None and acc.flexible.answer is not None
    assert set(acc.flexible.answer.evidence_refs) == {
        store.gpu_a.evidence_ref,
        store.gpu_b.evidence_ref,
    }


# ---------------------------------------------------------------------------
# P1 — Clarification: Ask Exact Missing Info, Enter WAITING_INPUT, Never Guess
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_clarification_missing_budget_or_workload_enters_waiting_input_with_exact_fields() -> None:
    """Missing budget asks ONLY BUDGET_REQUIRED; missing workload asks ONLY USE_CASE_REQUIRED;
    missing both asks both; no build_pc is run with guessed parameters."""
    store = _DualProductCatalog()

    # (a) Missing budget only (workload given)
    msg_no_budget = "Build giúp mình bộ PC chơi game Full HD"
    p_no_budget = _ScriptedProvider(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "p1",
                        "name": "propose_requirements",
                        "args": {
                            "items": [
                                {
                                    "operation": "SET",
                                    "subject": "WORKLOAD",
                                    "predicate": "use_case",
                                    "target": "GOAL",
                                    "operator": "EQ",
                                    "value": "GAMING_1080P",
                                    "strength": "HARD",
                                    "quote": "chơi game Full HD",
                                }
                            ]
                        },
                    }
                ],
            )
        ]
    )
    g1 = build_flexible_graph(
        NativeFlexibleModel(p_no_budget),
        ToolDispatcher(store, PCBuildApplicationService()),
        context(),
        [],
        Budget(),
        conversation_revision=0,
        publication=_publication(msg_no_budget),
        task_catalog=store,
        action_policy=ActionPolicyConfig(routing_mode=RoutingMode.OFF),
    )
    r1 = await g1.ainvoke({"message": msg_no_budget})
    assert r1["phase"] == "WAITING_INPUT"
    assert r1["clarification"]["missing_fields"] == ["BUDGET_REQUIRED"]

    # (b) Missing both budget & workload (model replies plain text asking clarification)
    msg_both_missing = "Build giúp mình một bộ PC"
    p_both = _ScriptedProvider(
        [AIMessage(content="Bạn dự kiến ngân sách bao nhiêu và dùng PC cho mục đích gì?")]
    )
    g2 = build_flexible_graph(
        NativeFlexibleModel(p_both),
        ToolDispatcher(store, PCBuildApplicationService()),
        context(),
        [],
        Budget(),
        conversation_revision=0,
        publication=_publication(msg_both_missing),
        task_catalog=store,
        action_policy=ActionPolicyConfig(routing_mode=RoutingMode.OFF),
    )
    r2 = await g2.ainvoke({"message": msg_both_missing})
    assert r2["phase"] == "WAITING_INPUT"
    assert set(r2["clarification"]["missing_fields"]) == {
        "BUDGET_REQUIRED",
        "USE_CASE_REQUIRED",
    }

    # (c) Missing OS on driver lookup asks exact OS question instead of guessing Windows 11
    clar = lookup_clarification("Cho mình xin driver NVIDIA RTX 4070 mới nhất", context())
    assert clar is not None
    assert clar.clarification_fields == ["operating_system"]
    assert "hệ điều hành" in clar.text.casefold()
    assert lookup_clarification(
        "Cho mình xin driver NVIDIA RTX 4070 mới nhất cho Windows 11", context()
    ) is None


# ---------------------------------------------------------------------------
# P2 — Context Engineering: Lossless Observation & Context Compaction
# ---------------------------------------------------------------------------


def test_context_engineering_compacts_catalog_and_empty_requirements_losslessly() -> None:
    """Model-facing catalog observations omit non-decision fields (status/seo_name/image_url)
    and empty requirement buckets while keeping every canonical ref, price, stock, and spec."""
    from ai_service.capabilities.assistant.react.contracts import (
        CatalogResult,
        ToolResult,
    )
    from ai_service.infrastructure.providers.react_model import build_react_request
    from ai_service.infrastructure.providers.tool_projection import observation_json

    store = _DualProductCatalog()
    rich = store.gpu_a.model_copy(
        update={
            "seo_name": "vga-msi-geforce-rtx-4060-ventus-2x-8gb",
            "image_url": "https://cdn.example.com/images/rtx-4060-ventus-2x-8gb.webp",
        }
    )
    res = ToolResult(
        tool_call_id="s1",
        tool="search_catalog",
        input_hash="a" * 64,
        constraints_revision=0,
        status="COMPLETED",
        result=CatalogResult(products=[rich]),
        evidence_refs=[rich.evidence_ref],
    )
    projected = json.loads(observation_json(res, 16_000))
    item = projected["result"]["products"][0]
    # Non-decision metadata stripped
    for omitted in ("status", "seo_name", "image_url", "retrieved_at"):
        assert omitted not in item
    # Decision/grounding fields preserved 100%
    assert item["product_id"] == str(rich.product_id)
    assert item["name"] == rich.name
    assert item["price_vnd"] == rich.price_vnd
    assert item["in_stock"] is True
    assert item["specifications"] == rich.specifications
    assert item["evidence_ref"] == rich.evidence_ref
    # Canonical Ledger record untouched
    assert res.result is not None and res.result.products[0].image_url == rich.image_url

    # Empty Turn 1 requirements compacted to {"revision": 0} with compact JSON separators
    messages, _ = build_react_request("Giá RTX 4060 bao nhiêu?", [], (), None, context())
    _, data = messages[0].content.split(" Application context (data): ", 1)
    assert json.loads(data) == {"requirements": {"revision": 0}}
    assert ": " not in data and ", " not in data


def test_propose_requirements_schema_compact_and_goal_defaults() -> None:
    """Simplified propose_requirements schema reduces prompt footprint and automatically
    defaults target='GOAL' when omitted on goal predicates (budget/use_case/objective)."""
    from ai_service.capabilities.assistant.react.control_actions import (
        CONTROL_DESCRIPTIONS,
        ControlName,
    )
    from ai_service.capabilities.assistant.react.model_contracts import (
        RequirementInput,
        RequirementProposalInput,
    )
    from ai_service.infrastructure.providers.tool_schema import model_tool_schema

    schema_bytes = len(
        json.dumps(
            {
                "name": ControlName.PROPOSE_REQUIREMENTS.value,
                "description": CONTROL_DESCRIPTIONS[ControlName.PROPOSE_REQUIREMENTS],
                "parameters": model_tool_schema(RequirementProposalInput),
            },
            ensure_ascii=False,
        ).encode()
    )
    assert schema_bytes < 2700

    # Omitting target on goal predicates defaults deterministically to GOAL
    budget_item = RequirementInput(
        subject="SETUP", predicate="budget", value=20_000_000, unit="VND", quote="20 triệu"
    ).quoted()
    assert budget_item.target == "GOAL"
    assert budget_item.operator == "LTE"

    use_case_item = RequirementInput(
        subject="WORKLOAD", predicate="use_case", value="GAMING_1080P", quote="chơi game Full HD"
    ).quoted()
    assert use_case_item.target == "GOAL"

    # Non-goal component constraints stay REQUIREMENT; explicit RESOURCE stays RESOURCE
    gpu_item = RequirementInput(
        subject="GPU", predicate="brand", value="NVIDIA", quote="NVIDIA"
    ).quoted()
    assert gpu_item.target == "REQUIREMENT"
    owned_item = RequirementInput(
        subject="GPU", predicate="model", value="RTX 4060", target="RESOURCE", quote="đã có RTX 4060"
    ).quoted()
    assert owned_item.target == "RESOURCE"

    # Explicit target="REQUIREMENT" on budget is preserved (lossless pilot roundtrip)
    explicit_req = RequirementInput(
        subject="SETUP", predicate="budget", value=25_000_000, unit="VND", target="REQUIREMENT", quote="25 triệu"
    ).quoted()
    assert explicit_req.target == "REQUIREMENT"

    # Invalid subject/predicate combinations are rejected with registry guidance
    with pytest.raises(ValueError, match='subject="WORKLOAD"'):
        RequirementInput(
            subject="SETUP", predicate="use_case", value="GAMING_1440P", quote="chơi game 2K"
        ).quoted()
    with pytest.raises(ValueError, match='subject="SETUP"'):
        RequirementInput(
            subject="WORKLOAD", predicate="budget", value=20_000_000, unit="VND", quote="20 triệu"
        ).quoted()


@pytest.mark.asyncio
async def test_web_passage_ref_submission_resolves_canonical_excerpt_without_manual_quotes() -> None:
    """Passing 'web:<hash>#p1' in submit_result.refs automatically resolves the canonical
    verbatim passage from the Ledger, passes require_evidence, and rejects invalid #p99."""
    from test_orchestration_p0_fixes import _SteamMhwReader, _SteamMhwSearch

    from ai_service.capabilities.assistant.react.submissions import (
        ResultSelection,
        SubmitResults,
        derive_final_action,
    )
    from ai_service.infrastructure.providers.tool_projection import observation_json

    store = _DualProductCatalog()
    service = PCBuildApplicationService()
    dispatcher = ToolDispatcher(store, service, _SteamMhwSearch(), _SteamMhwReader())
    ctx = context().model_copy(
        update={
            "task_message": "Theo cấu hình chính thức trên Steam, chơi Monster Hunter Wilds Recommended 1080p 60fps cần gì?",
            "completion_requirements": [CompletionRequirement(kind="ANSWER")],
        }
    )
    call = ToolCall(
        call_id="w1",
        name="research_workload",
        arguments={
            "mode": "REQUIREMENTS",
            "workload": "Monster Hunter Wilds",
            "benchmark_kind": "GAMING",
            "resolution": "1080p",
            "preset": "Recommended",
        },
    )
    res = await dispatcher.execute(call, ctx)
    row = ToolRecord(call=call, result=res, origin_run_id=ctx.run_id)
    projected = json.loads(observation_json(res, 12_000))
    source = projected["result"]["sections"][0]["sources"][0]
    passage_ref = source["passage_refs"][0]
    assert passage_ref.endswith("#p1")

    # Positive: model submits passage_ref in refs WITHOUT manually copying quotes!
    sub = SubmitResults(
        results=[
            ResultSelection(
                text="Monster Hunter Wilds Recommended 1080p 60fps yêu cầu i5-10400/Ryzen 5 3600, RAM 16GB, RTX 2060 Super/RX 6600.",
                explanation="Monster Hunter Wilds Recommended 1080p 60fps yêu cầu i5-10400/Ryzen 5 3600, RAM 16GB, RTX 2060 Super/RX 6600.",
                evidence_refs=[passage_ref],
                supporting_tool_call_ids=["w1"],
            )
        ]
    )
    action = derive_final_action(sub, [row])
    validated = validate_final_answer(action, [res], ctx, ctx.completion_requirements, service)
    assert validated.status == "COMPLETED"
    assert "Intel Core i5-10400" in validated.text
    assert "store.steampowered.com" in validated.text
    assert all("#p" not in r for r in validated.evidence_refs)

    # Negative 1: out-of-range passage index (#p99) or unknown page ref is rejected!
    bad_sub = SubmitResults(
        results=[
            ResultSelection(
                text="Test",
                explanation="Test",
                evidence_refs=[passage_ref.replace("#p1", "#p99")],
                supporting_tool_call_ids=["w1"],
            )
        ]
    )
    with pytest.raises(ValueError, match="Unknown web passage reference"):
        derive_final_action(bad_sub, [row], context=ctx)

    # Negative 2: stale constraints_revision web passage ref is rejected when context is provided!
    stale_ctx = ctx.model_copy(
        update={"requirements": ctx.requirements.model_copy(update={"revision": 99})}
    )
    with pytest.raises(ValueError, match="Unknown web passage reference"):
        derive_final_action(sub, [row], context=stale_ctx)


@pytest.mark.asyncio
async def test_multitask_field_selection_exposes_spec_keys_and_validates_scoped_bindings() -> None:
    """Multi-task Build + Lookup exposes exact selectable catalog spec_keys in both
    observations and submit_result schema, renders bound specs canonically, and lists
    exact valid keys when an unknown key is submitted."""
    from test_orchestration_p0_fixes import _MonitorCatalog, _real_catalog_rows

    from ai_service.capabilities.assistant.react.submissions import (
        ResultSelection,
        SubmitResults,
        derive_final_action,
    )
    from ai_service.infrastructure.providers.react_model import build_react_request
    from ai_service.infrastructure.providers.tool_projection import observation_json

    catalog = _real_catalog_rows()
    monitor_ref = "catalog:product:01a119fe-8e6b-79fb-8c0f-23a755806fe9:mt_specs"
    store = _MonitorCatalog(evidence_ref=monitor_ref)
    service = PCBuildApplicationService()
    dispatcher = ToolDispatcher(store, service)

    # 1. Verify spec_keys exposed in catalog observation and submit_result schema on multi-task
    cat_call = ToolCall(call_id="c1", name="search_catalog", arguments={"query": "AOC 24G4E"})
    cat_res = await dispatcher.execute(cat_call, context())
    proj = json.loads(observation_json(cat_res, 16_000))
    assert "refresh_hz" in proj["result"]["products"][0]["spec_keys"]
    assert "panel" in proj["result"]["products"][0]["spec_keys"]

    row = ToolRecord(call=cat_call, result=cat_res, origin_run_id=context().run_id)
    mt_ctx = context().model_copy(
        update={
            "completion_requirements": [
                CompletionRequirement(kind="BUILD", constraints_revision=0),
                CompletionRequirement(kind="ANSWER"),
            ]
        }
    )
    _, schemas = build_react_request(
        "Build PC 20 triệu và báo giá, tần số quét màn hình AOC 24G4E",
        [row],
        (),
        None,
        mt_ctx,
    )
    sub_schema = next(s for s in schemas if s["name"] == "submit_result")
    specs_desc = sub_schema["parameters"]["properties"]["results"]["items"]["properties"]["specs"]["description"]
    assert "refresh_hz" in specs_desc and "panel" in specs_desc

    # 2. Unknown key error (both bare and scoped N:key!) includes exact valid keys for fast self-repair
    for bad_specs in (["refresh_rate"], ["1:refresh_rate"]):
        with pytest.raises(ValueError, match="refresh_hz"):
            derive_final_action(
                SubmitResults(
                    results=[
                        ResultSelection(
                            text="Thông số AOC 24G4E",
                            explanation="Thông số AOC 24G4E",
                            evidence_refs=[monitor_ref],
                            specs=bad_specs,
                        )
                    ]
                ),
                [row],
            )

    # 3. End-to-end multi-task graph with Build + Lookup using scoped N:key binding!
    msg = "Build PC chơi game Full HD 20 triệu và báo giá, tần số quét màn hình AOC 24G4E ở shop."
    provider = _ScriptedProvider(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "p1",
                        "name": "propose_requirements",
                        "args": {
                            "items": [
                                {
                                    "subject": "SETUP",
                                    "predicate": "budget",
                                    "value": 20_000_000,
                                    "unit": "VND",
                                    "quote": "20 triệu",
                                },
                                {
                                    "subject": "WORKLOAD",
                                    "predicate": "use_case",
                                    "value": "GAMING_1080P",
                                    "quote": "chơi game Full HD",
                                },
                            ]
                        },
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "cat1", "name": "search_catalog", "args": {"query": "AOC 24G4E"}}
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "sub_mt",
                        "name": "submit_result",
                        "args": {
                            "results": [
                                {
                                    "task_index": 0,
                                    "explanation": "Đã tối ưu cấu hình PC chơi game Full HD 20 triệu.",
                                    "calls": ["build"],
                                },
                                {
                                    "task_index": 1,
                                    "explanation": "Thông số màn hình AOC 24G4E tại shop.",
                                    "refs": [monitor_ref],
                                    "specs": ["1:refresh_hz", "1:price_vnd"],
                                },
                            ]
                        },
                    }
                ],
            ),
        ]
    )
    graph = build_flexible_graph(
        NativeFlexibleModel(provider),
        dispatcher,
        context().model_copy(update={"catalog": catalog, "catalog_ready": True}),
        [],
        Budget(),
        conversation_revision=0,
        publication=_publication(msg),
        task_catalog=store,
        action_policy=ActionPolicyConfig(routing_mode=RoutingMode.OFF),
    )
    result = await graph.ainvoke({"message": msg})
    assert result["phase"] == "READY_TO_PUBLISH"
    acc = AcceptedConversationSnapshot.model_validate(result["accepted_snapshot"])
    assert acc.public_build is not None
    assert acc.flexible is not None and acc.flexible.answer is not None
    assert acc.flexible.answer.outcome == "MULTI_TASK"
    assert "refresh hz: 180" in acc.flexible.answer.text
    assert monitor_ref in acc.flexible.answer.evidence_refs
