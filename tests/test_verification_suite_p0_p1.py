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
from ai_service.capabilities.assistant.react.action_policy import ActionPolicyConfig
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
    ToolCall,
    ToolRecord,
)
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
