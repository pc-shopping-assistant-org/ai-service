"""Regression suite for unified catalog recommendation rendering, required vs optional
evidence separation, dynamic tool schema semantics, and plain-text normalization.

Covers:
  - Audit Cases A–H and Bonus P across NATIVE and CONSTRAINED submission modes
    on the exact 5 real catalog headsets from benchmark/fixtures/catalog_snapshot.json.
  - All required negative cases (unrelated optional specs, stray missing_specs_for,
    wrong price/FPS with & without specs, plain-text grounding/URL/ref rejection,
    search_catalog comparison, catalog-only vs catalog+web parity, clarification safety).
  - Generalization across GPU, SSD, keyboard, attached/previous-turn comparisons,
    specific spec lookup, incomplete catalog, and mixed Catalog + Web Research.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest

from ai_service.application.ports.web_search import WebPageReadStatus
from ai_service.capabilities.assistant.provenance import canonical_hash
from ai_service.capabilities.assistant.react.actions import (
    ActionKind,
    FinalAnswerAction,
    RepairFeedback,
    RespondAction,
)
from ai_service.capabilities.assistant.react.contracts import (
    WEB_PASSAGE_SEGMENTATION_VERSION,
    CatalogResult,
    ComparisonResult,
    CompletionRequirement,
    ProductEvidence,
    ReactLimits,
    ReadWebPageResult,
    ResearchResult,
    ResearchSearchStep,
    ResearchSection,
    SearchWebItem,
    TaskDraftBatch,
    ToolCall,
    ToolContext,
    ToolName,
    ToolRecord,
    ToolResult,
    WebPassageRecord,
)
from ai_service.capabilities.assistant.react.control_actions import (
    CONTROL_DESCRIPTIONS,
    ControlName,
    normalize_control,
    submission_decision,
)
from ai_service.capabilities.assistant.react.dialogue import validate_response
from ai_service.capabilities.assistant.react.evidence_requirements import (
    requests_catalog_specs,
)
from ai_service.capabilities.assistant.react.model_contracts import EvidenceResultInput
from ai_service.capabilities.assistant.react.outcomes import (
    AnswerValidationError,
    validate_final_answer,
)
from ai_service.capabilities.assistant.react.public_views import public_tool_products
from ai_service.capabilities.assistant.react.submission_normalization import (
    grounded_submission_candidate,
    normalize_plain_text_submission,
)
from ai_service.capabilities.assistant.react.submissions import catalog_choices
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
    REACT_SYSTEM_PROMPT,
    _build_react_request_internal,
    _field_menu,
    _resolve_catalog_selection,
)
from ai_service.infrastructure.providers.tool_projection import (
    observation_json,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
_SNAPSHOT = json.loads(
    (REPO_ROOT / "benchmark/fixtures/catalog_snapshot.json").read_text(encoding="utf-8")
)
_PRODUCTS_BY_ID = {
    row["product_id"]: row
    for row in (_SNAPSHOT if isinstance(_SNAPSHOT, list) else _SNAPSHOT["products"])
}

HEADSET_MSG = "cho tôi mẫu tai nghe bạn có mà chơi game ổn nhất"

HEADSET_RECOMMENDATION = (
    "Dựa trên 5 mẫu tai nghe hiện có tại shop, nếu ưu tiên chơi game ổn nhất:\n"
    "1. **Lựa chọn cân bằng tốt nhất — Tai Nghe Gaming HyperX Cloud III S Wireless (Black)** "
    "(3.999.000 VND): kết nối đa chế độ 2.4GHz Wireless độ trễ thấp + Bluetooth 5.3, pin tới 120 giờ (2.4GHz) và mic boom tháo rời.\n"
    "2. **Phân khúc cao cấp — Tai nghe Gaming không dây ASUS ROG Delta II** (4.990.000 VND): "
    "driver 50mm mạ Titan, hỗ trợ 3 chế độ kết nối và mic boom tháo rời.\n"
    "3. **Tầm giá ~2,4 triệu**: **Tai Nghe Gaming Logitech G Pro X** (2.399.000 VND, có dây) "
    "hoặc **Tai nghe Logitech G733 LIGHTSPEED Wireless Lilac** (2.390.000 VND, không dây).\n"
    "4. **Tai nghe RKX 7.1 Gaming có hộp** (290.000 VND) là lựa chọn giá rẻ cơ bản, catalog hiện chưa có thông số kỹ thuật chi tiết.\n"
    "Lưu ý: đây là tư vấn theo thông số catalog hiện có, chưa có kết quả đo chất âm/mic thực tế."
)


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
        evidence_ref=f"catalog:product:{pid}:{canonical_hash(row)[:8]}",
        retrieved_at=datetime(2026, 12, 16, tzinfo=UTC),
    )


def _five_headsets() -> list[ProductEvidence]:
    rog_id = next(
        pid
        for pid, row in _PRODUCTS_BY_ID.items()
        if "rog delta ii" in str(row.get("product_name") or "").lower()
    )
    return [
        _snapshot_evidence("01a17de8-a6b6-7df7-ae28-04d95601115e"),  # Logitech G Pro X (wired)
        _snapshot_evidence("01a17de8-a6b6-7cc3-8ed5-b19ffa8c3a6d"),  # RKX 7.1 Gaming (specs={})
        _snapshot_evidence("01a17de8-a6b4-71e3-9669-30e71aaa6826"),  # HyperX Cloud III S Wireless
        _snapshot_evidence(rog_id),                                   # ASUS ROG Delta II
        _snapshot_evidence("01a17de8-a6b4-7a72-bbf6-4e89b578dbf8"),  # Logitech G733 Wireless
    ]


def _g331() -> ProductEvidence:
    return _snapshot_evidence("01a17de8-a6b6-7ce4-873e-1a20ecbab3ba")


def _make_turn(
    message: str,
    products: list[ProductEvidence],
    *,
    required: list[CompletionRequirement] | None = None,
    as_compare: bool = False,
) -> tuple[ToolContext, list[ToolRecord]]:
    run_id = uuid4()
    tasks = required if required is not None else [CompletionRequirement(kind="ANSWER")]
    ctx = ToolContext(
        account_id=uuid4(),
        conversation_id=uuid4(),
        run_id=run_id,
        requirements=CanonicalRequirementState(),
        catalog=[],
        catalog_ready=True,
        read_catalog_allowed=True,
        execution_allowed=True,
        task_message=message,
        completion_requirements=tasks,
    )
    if as_compare:
        call = ToolCall(
            call_id="cmp_1",
            name=ToolName.COMPARE_PRODUCTS.value,
            arguments={"product_ids": [str(p.product_id) for p in products]},
        )
        payload: Any = ComparisonResult(products=products)
    else:
        call = ToolCall(
            call_id="search_1",
            name=ToolName.SEARCH_CATALOG.value,
            arguments={"query": "tai nghe gaming", "limit": len(products)},
        )
        payload = CatalogResult(products=products)
    rec = ToolRecord(
        call=call,
        result=ToolResult(
            tool_call_id=call.call_id,
            tool=call.name,
            input_hash=call_hash(call, ctx),
            constraints_revision=0,
            status="COMPLETED",
            result=payload,
            evidence_refs=[p.evidence_ref for p in products],
        ),
        origin_run_id=run_id,
        model_step=1,
    )
    return ctx, [rec]


def _submit_native(
    message: str,
    ctx: ToolContext,
    records: list[ToolRecord],
    *,
    explanation: str,
    refs: list[str],
    specs: list[str],
):
    call = ToolCall(
        call_id="sub_1",
        name=ControlName.SUBMIT_RESULT.value,
        arguments={
            "results": [{"explanation": explanation, "refs": refs, "specs": specs}]
        },
    )
    decision = normalize_control(call, records, message, ctx)
    assert isinstance(decision.action, FinalAnswerAction)
    ledger = [r.result for r in records if r.result is not None]
    return validate_final_answer(
        decision.action,
        ledger,
        ctx,
        ctx.completion_requirements,
        PCBuildApplicationService(),
        user_message=message,
    )


def _submit_constrained(
    message: str,
    ctx: ToolContext,
    records: list[ToolRecord],
    *,
    explanation: str,
    evidence: list[int],
    specs: list[str],
    missing_specs_for: list[int] | None = None,
):
    choices = catalog_choices(records, ctx, message)
    menu = _field_menu(choices, ReactLimits())
    item: dict[str, Any] = {
        "explanation": explanation,
        "evidence": evidence,
        "specs": specs,
    }
    if missing_specs_for is not None:
        item["missing_specs_for"] = missing_specs_for
    bindings = _resolve_catalog_selection(
        item,
        choices,
        menu,
        require_specs=requests_catalog_specs(message, ctx)
        and any(k not in {"price_vnd", "in_stock"} for _, k in menu.values()),
    )
    decision = submission_decision({"results": [item]}, records, ctx)
    assert isinstance(decision.action, FinalAnswerAction)
    if bindings:
        decision.action.answer.catalog_bindings = bindings
    ledger = [r.result for r in records if r.result is not None]
    return validate_final_answer(
        decision.action,
        ledger,
        ctx,
        ctx.completion_requirements,
        PCBuildApplicationService(),
        user_message=message,
    )


def _make_web_record(ctx: ToolContext, subject: str, passage_text: str) -> tuple[ToolRecord, str]:
    web_ref = f"web:{canonical_hash({'s': subject})[:16]}"
    passage_ref = f"{web_ref}#p1"
    doc_hash = canonical_hash({"content": passage_text})
    url = "https://www.rtings.com/headphones/reviews/hyperx/cloud-iii-s-wireless"
    page = ReadWebPageResult(
        url=url,
        final_url=url,
        title=f"{subject} Independent Review",
        status=WebPageReadStatus.READABLE,
        content=passage_text,
        document_hash=doc_hash,
        segmentation_version=WEB_PASSAGE_SEGMENTATION_VERSION,
        evidence_ref=web_ref,
        passages=[
            WebPassageRecord(
                passage_id="p1",
                evidence_ref=passage_ref,
                source_url=url,
                document_hash=doc_hash,
                text=passage_text,
                relevance_score=1.0,
            )
        ],
    )
    call = ToolCall(
        call_id="web_1",
        name=ToolName.RESEARCH_HARDWARE.value,
        arguments={"subjects": [subject], "query": "gaming review"},
    )
    rec = ToolRecord(
        call=call,
        result=ToolResult(
            tool_call_id=call.call_id,
            tool=call.name,
            input_hash=call_hash(call, ctx),
            constraints_revision=0,
            status="COMPLETED",
            result=ResearchResult(
                tool=ToolName.RESEARCH_HARDWARE,
                source_policy_version="v1",
                source_policy_hash="b" * 64,
                sections=[
                    ResearchSection(
                        subjects=[subject],
                        focus="GENERAL",
                        query="gaming review",
                        status=ResearchSourceStatus.READABLE,
                        official_source_status=OfficialSourceStatus.RESOLVED,
                        search_steps=[
                            ResearchSearchStep(
                                tier=SourceTier.INDEPENDENT_REVIEW,
                                query="gaming review",
                                target_domains=["rtings.com"],
                                status=ResearchSourceStatus.READABLE,
                            )
                        ],
                        results=[
                            SearchWebItem(
                                title=f"{subject} Independent Review",
                                url=url,
                                snippet=passage_text[:120],
                            )
                        ],
                        pages=[page],
                        covered_subjects=[subject],
                        missing_subjects=[],
                        page_subjects={web_ref: [subject]},
                        page_tiers={web_ref: SourceTier.INDEPENDENT_REVIEW.value},
                    )
                ],
            ),
            evidence_refs=[web_ref],
        ),
        origin_run_id=ctx.run_id,
        model_step=2,
    )
    return rec, passage_ref


# ---------------------------------------------------------------------------
# Cases A–E: Catalog Recommendation on 5 Real Headsets (NATIVE & CONSTRAINED)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_id,specs_native,specs_constrained",
    [
        ("A_empty_specs", [], []),
        (
            "B_price_only",
            ["price_vnd"],
            ["1:price_vnd", "2:price_vnd", "3:price_vnd", "4:price_vnd", "5:price_vnd"],
        ),
        (
            "C_global_multi_tech_specs",
            ["gear_connection", "gear_battery_life", "gear_driver_size"],
            [
                "1:gear_connection",
                "3:gear_connection",
                "3:gear_battery_life",
                "4:gear_connection",
                "4:gear_battery_life",
                "4:gear_driver_size",
                "5:gear_connection",
            ],
        ),
        (
            "D_scoped_per_product_skip_rkx",
            [
                "1:gear_connection",
                "3:gear_connection",
                "3:gear_battery_life",
                "4:gear_driver_size",
                "5:gear_connection",
            ],
            [
                "1:gear_connection",
                "3:gear_connection",
                "3:gear_battery_life",
                "4:gear_driver_size",
                "5:gear_connection",
            ],
        ),
        (
            "E_partial_optional_missing",
            ["gear_connection", "gear_battery_life"],
            ["1:gear_connection", "3:gear_battery_life"],
        ),
    ],
)
def test_audit_cases_a_to_e_preserve_recommendation_without_false_unresolved(
    case_id: str, specs_native: list[str], specs_constrained: list[str]
) -> None:
    headsets = _five_headsets()
    refs = [p.evidence_ref for p in headsets]
    ctx, records = _make_turn(HEADSET_MSG, headsets)

    ans_native = _submit_native(
        HEADSET_MSG, ctx, records, explanation=HEADSET_RECOMMENDATION, refs=refs, specs=specs_native
    )
    ans_constrained = _submit_constrained(
        HEADSET_MSG,
        ctx,
        records,
        explanation=HEADSET_RECOMMENDATION,
        evidence=[1, 2, 3, 4, 5],
        specs=specs_constrained,
    )

    for ans in (ans_native, ans_constrained):
        assert ans.status == "COMPLETED", case_id
        assert ans.outcome == "ANSWERED", case_id
        assert ans.reason is None, case_id
        assert "Catalog chưa đủ dữ liệu để xác nhận toàn bộ thông số yêu cầu." not in ans.text
        # Recommendation prose is preserved verbatim
        assert "Lựa chọn cân bằng tốt nhất — Tai Nghe Gaming HyperX Cloud III S Wireless (Black)" in ans.text
        assert "Phân khúc cao cấp — Tai nghe Gaming không dây ASUS ROG Delta II" in ans.text
        # All 5 selected products remain visible (including RKX 7.1 with empty specs)
        for p in headsets:
            assert p.name in ans.text
        # Product cards strictly mirror explicit refs
        cards = public_tool_products(records, ans.evidence_refs)
        assert [c.id for c in cards] == [p.product_id for p in headsets]

    if case_id == "C_global_multi_tech_specs":
        # Verify per-product canonical spec rendering: wired G Pro X has connection but no battery;
        # Cloud III S has 120h battery; ROG Delta II has 50mm Titan driver.
        assert "Có dây (dây cao su)" in ans_native.text
        assert "120 giờ (2.4GHz), 200 giờ (Bluetooth)" in ans_native.text
        assert "50mm mạ Titan" in ans_native.text


def test_shop_scoped_recommendation_with_global_optional_specs_passes_require_evidence() -> None:
    """When requires_catalog(msg) is True (e.g. 'shop có mẫu tai nghe nào...'), optional
    global specs missing on some products must NOT trigger MISSING_EVIDENCE in _catalog()."""
    headsets = _five_headsets()
    # Use 3 headsets where NONE has all 3 keys simultaneously (G Pro X, RKX, Cloud III S)
    subset = [headsets[0], headsets[1], headsets[2]]
    msg = "Shop đang bán mẫu tai nghe nào chơi game ổn nhất?"
    ctx, records = _make_turn(msg, subset)
    explanation = (
        "Trong 3 mẫu tại shop, Tai Nghe Gaming HyperX Cloud III S Wireless (Black) (3.999.000 VND) "
        "nổi bật nhất nhờ kết nối 2.4GHz và pin 120 giờ; Tai Nghe Gaming Logitech G Pro X (2.399.000 VND) "
        "phù hợp nếu thích tai nghe có dây; Tai nghe RKX 7.1 Gaming có hộp (290.000 VND) ở phân khúc giá rẻ."
    )
    ans = _submit_native(
        msg,
        ctx,
        records,
        explanation=explanation,
        refs=[p.evidence_ref for p in subset],
        specs=["gear_connection", "gear_battery_life"],
    )
    assert ans.status == "COMPLETED"
    assert "HyperX Cloud III S Wireless" in ans.text
    assert "Catalog chưa đủ dữ liệu" not in ans.text


# ---------------------------------------------------------------------------
# Case F: User genuinely requests a missing technical spec -> UNRESOLVED
# ---------------------------------------------------------------------------


def test_audit_case_f_user_requested_missing_spec_remains_unresolved() -> None:
    rkx = _five_headsets()[1]  # specifications={}
    msg = "Cho tôi biết thông số chi tiết của Tai nghe RKX 7.1 Gaming có hộp"
    ctx, records = _make_turn(msg, [rkx])
    expl = "Catalog hiện chưa có thông số kỹ thuật chi tiết cho Tai nghe RKX 7.1 Gaming có hộp (290.000 VND)."

    ans_native = _submit_native(msg, ctx, records, explanation=expl, refs=[rkx.evidence_ref], specs=["1:"])
    ans_constrained = _submit_constrained(
        msg, ctx, records, explanation=expl, evidence=[1], specs=[], missing_specs_for=[1]
    )
    for ans in (ans_native, ans_constrained):
        assert ans.status == "UNRESOLVED"
        assert ans.outcome == "INSUFFICIENT_EVIDENCE"
        assert ans.reason == "PRODUCT_FOUND_BUT_SPEC_MISSING"
        assert "Catalog chưa đủ dữ liệu để xác nhận toàn bộ thông số yêu cầu." in ans.text
        assert "Catalog hiện chưa có thông số kỹ thuật chi tiết" in ans.text


# ---------------------------------------------------------------------------
# Case G: Contradictory price / FPS rejected WITH and WITHOUT specs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("specs_arg", [[], ["price_vnd"], ["gear_connection"], ["1:gear_connection"]])
@pytest.mark.parametrize(
    "bad_explanation,match_re",
    [
        (
            "Tai Nghe Gaming Logitech G Pro X hiện có giá 1.999.000 VND, là lựa chọn chơi game ổn nhất.",
            "price",
        ),
        (
            "Tai Nghe Gaming Logitech G Pro X (2.399.000 VND) giúp đạt 144 FPS ổn định khi chơi game.",
            "FPS",
        ),
    ],
)
def test_audit_case_g_wrong_price_and_fps_rejected_with_or_without_specs(
    specs_arg: list[str], bad_explanation: str, match_re: str
) -> None:
    gprox = _five_headsets()[0]
    ctx, records = _make_turn(HEADSET_MSG, [gprox])
    with pytest.raises(AnswerValidationError, match=match_re):
        _submit_native(
            HEADSET_MSG,
            ctx,
            records,
            explanation=bad_explanation,
            refs=[gprox.evidence_ref],
            specs=specs_arg,
        )


def test_audit_case_g_constrained_wrong_price_rejected_even_with_tech_spec_binding() -> None:
    gprox = _five_headsets()[0]
    ctx, records = _make_turn(HEADSET_MSG, [gprox])
    with pytest.raises(AnswerValidationError, match="price"):
        _submit_constrained(
            HEADSET_MSG,
            ctx,
            records,
            explanation="Tai Nghe Gaming Logitech G Pro X có giá 1.500.000 VND rất đáng mua.",
            evidence=[1],
            specs=["1:gear_connection"],
        )


# ---------------------------------------------------------------------------
# Case H: Conditional recommendation when catalog data is incomplete
# ---------------------------------------------------------------------------


def test_audit_case_h_honest_conditional_recommendation_when_specs_empty() -> None:
    rkx = _five_headsets()[1]
    g331 = _g331()
    ctx, records = _make_turn(HEADSET_MSG, [rkx, g331])
    honest = (
        "Cả Tai nghe RKX 7.1 Gaming có hộp (290.000 VND) và Tai nghe Logitech G331 Stereo (1.899.000 VND) "
        "đều chưa có thông số kỹ thuật chi tiết trong catalog nên chưa đủ dữ liệu để khẳng định mẫu nào chơi game tốt nhất; "
        "bạn có thể chọn theo ngân sách hoặc cho biết ưu tiên cụ thể (mic, kết nối, độ êm) để mình tra cứu thêm."
    )
    ans = _submit_native(
        HEADSET_MSG,
        ctx,
        records,
        explanation=honest,
        refs=[rkx.evidence_ref, g331.evidence_ref],
        specs=[],
    )
    assert ans.status == "COMPLETED"
    assert "chưa đủ dữ liệu để khẳng định mẫu nào chơi game tốt nhất" in ans.text
    assert "Catalog chưa đủ dữ liệu để xác nhận toàn bộ thông số yêu cầu." not in ans.text


# ---------------------------------------------------------------------------
# Bonus Case P: Plain-text normalization preserves consultation & enforces grounding
# ---------------------------------------------------------------------------


def test_bonus_p_plain_text_promotion_preserves_grounded_recommendation_and_rejects_bad_claims() -> None:
    headsets = _five_headsets()
    ctx, records = _make_turn(HEADSET_MSG, headsets)
    ledger = [r.result for r in records if r.result is not None]

    # 1. Valid grounded plain-text recommendation is preserved end-to-end
    action = grounded_submission_candidate(HEADSET_RECOMMENDATION, records, ctx)
    assert action is not None
    assert action.answer.explanation is not None
    ans = validate_final_answer(
        action, ledger, ctx, ctx.completion_requirements, PCBuildApplicationService(), user_message=HEADSET_MSG
    )
    assert ans.status == "COMPLETED"
    assert "Lựa chọn cân bằng tốt nhất — Tai Nghe Gaming HyperX Cloud III S Wireless (Black)" in ans.text
    assert len(ans.evidence_refs) == 5

    # 2. Plain text with wrong price MUST be rejected (cannot bypass grounding!)
    bad_price_text = (
        "Tai Nghe Gaming Logitech G Pro X có giá 1.999.000 VND nên chơi game ổn nhất."
    )
    bad_action = grounded_submission_candidate(bad_price_text, records, ctx)
    assert bad_action is not None
    with pytest.raises(AnswerValidationError, match="price"):
        validate_final_answer(
            bad_action, ledger, ctx, ctx.completion_requirements, PCBuildApplicationService(), user_message=HEADSET_MSG
        )

    # 3. Plain text with raw URL MUST be rejected (same URL sanitization as submit_result)
    url_text = (
        "Tai Nghe Gaming Logitech G Pro X (2.399.000 VND) xem thêm tại https://example.com/gprox."
    )
    url_action = grounded_submission_candidate(url_text, records, ctx)
    assert url_action is not None
    with pytest.raises(AnswerValidationError, match="citation links"):
        validate_final_answer(
            url_action, ledger, ctx, ctx.completion_requirements, PCBuildApplicationService(), user_message=HEADSET_MSG
        )

    # 4. Plain text with internal web ref leakage MUST be rejected
    web_rec, passage_ref = _make_web_record(
        ctx,
        "HyperX Cloud III S Wireless",
        "HyperX Cloud III S Wireless offers clear directional imaging for FPS games.",
    )
    records_with_web = [*records, web_rec]
    leak_text = (
        f"Tai Nghe Gaming HyperX Cloud III S Wireless (Black) (3.999.000 VND) rất tốt theo {passage_ref}."
    )
    leak_action = grounded_submission_candidate(leak_text, records_with_web, ctx)
    assert leak_action is not None
    with pytest.raises(AnswerValidationError, match="internal web evidence"):
        validate_final_answer(
            leak_action,
            [r.result for r in records_with_web if r.result is not None],
            ctx,
            ctx.completion_requirements,
            PCBuildApplicationService(),
            user_message=HEADSET_MSG,
        )

    # 5. Oversized >4000-char plain text returns None instead of silently dropping explanation
    long_text = HEADSET_RECOMMENDATION + (" chi tiết bổ sung" * 300)
    assert len(long_text) > 4000
    assert normalize_plain_text_submission(long_text, records, ctx, ctx.completion_requirements) is None


# ---------------------------------------------------------------------------
# Negative Cases from Section 6
# ---------------------------------------------------------------------------


def test_negative_user_asks_one_spec_model_adds_missing_optional_spec_stays_completed() -> None:
    """User asks for TDP (present on both CPUs); LLM also picks an optional key from
    CPU A that does not exist on CPU B -> TDP is satisfied, answer stays COMPLETED."""
    cpu_a = ProductEvidence(
        product_id=uuid4(),
        name="AMD Ryzen 5 7600",
        price_vnd=5_200_000,
        in_stock=True,
        specifications={"tdp_watts": 65, "cores": 6, "socket": "AM5", "boost_clock": "5.1 GHz"},
        evidence_ref="catalog:cpu:7600",
        retrieved_at=datetime(2026, 12, 16, tzinfo=UTC),
    )
    cpu_b = ProductEvidence(
        product_id=uuid4(),
        name="AMD Ryzen 5 7600X",
        price_vnd=5_800_000,
        in_stock=True,
        specifications={"tdp_watts": 105, "cores": 6, "socket": "AM5"},  # no boost_clock
        evidence_ref="catalog:cpu:7600x",
        retrieved_at=datetime(2026, 12, 16, tzinfo=UTC),
    )
    msg = "Cho mình biết TDP của hai CPU này"
    ctx, records = _make_turn(msg, [cpu_a, cpu_b])
    ans = _submit_native(
        msg,
        ctx,
        records,
        explanation=(
            "AMD Ryzen 5 7600 (5.200.000 VND) có TDP 65W tiết kiệm điện hơn, "
            "còn AMD Ryzen 5 7600X (5.800.000 VND) có TDP 105W."
        ),
        refs=[cpu_a.evidence_ref, cpu_b.evidence_ref],
        specs=["tdp_watts", "boost_clock"],
    )
    assert ans.status == "COMPLETED"
    assert ans.reason is None
    assert "tdp watts: 65" in ans.text
    assert "tdp watts: 105" in ans.text
    assert "boost clock: 5.1 GHz" in ans.text
    assert "Catalog chưa đủ dữ liệu" not in ans.text


def test_negative_stray_missing_specs_for_on_recommendation_or_satisfied_spec_ignored() -> None:
    """Model sending missing_specs_for / N: when user did NOT request specs—or when the
    single requested tracked attribute (TDP) is already present—must NOT force UNRESOLVED."""
    headsets = _five_headsets()
    ctx, records = _make_turn(HEADSET_MSG, headsets)
    # 1. Recommendation with stray missing_specs_for=[2] (RKX) in CONSTRAINED & NATIVE ("2:")
    ans_c = _submit_constrained(
        HEADSET_MSG,
        ctx,
        records,
        explanation=HEADSET_RECOMMENDATION,
        evidence=[1, 2, 3, 4, 5],
        specs=["1:gear_connection", "3:gear_battery_life"],
        missing_specs_for=[2],
    )
    ans_n = _submit_native(
        HEADSET_MSG,
        ctx,
        records,
        explanation=HEADSET_RECOMMENDATION,
        refs=[p.evidence_ref for p in headsets],
        specs=["1:gear_connection", "2:", "3:gear_battery_life"],
    )
    for ans in (ans_c, ans_n):
        assert ans.status == "COMPLETED"
        assert ans.reason is None
        assert "Catalog chưa đủ dữ liệu" not in ans.text
        assert "Lựa chọn cân bằng tốt nhất" in ans.text
        assert headsets[1].name in ans.text

    # 2. Specific tracked attribute (TDP) IS present, model sends stray missing_specs_for=[1]
    cpu = ProductEvidence(
        product_id=uuid4(),
        name="AMD Ryzen 5 7600",
        price_vnd=5_200_000,
        in_stock=True,
        specifications={"tdp_watts": 65, "cores": 6},
        evidence_ref="catalog:cpu:7600",
        retrieved_at=datetime(2026, 12, 16, tzinfo=UTC),
    )
    msg_tdp = "AMD Ryzen 5 7600 có TDP bao nhiêu?"
    ctx_tdp, rec_tdp = _make_turn(msg_tdp, [cpu])
    ans_tdp = _submit_constrained(
        msg_tdp,
        ctx_tdp,
        rec_tdp,
        explanation="AMD Ryzen 5 7600 có TDP 65W.",
        evidence=[1],
        specs=["1:tdp_watts"],
        missing_specs_for=[1],
    )
    assert ans_tdp.status == "COMPLETED"
    assert "tdp watts: 65" in ans_tdp.text


def test_negative_clarification_is_never_turned_into_fake_recommendation() -> None:
    """A pure clarification RespondAction without tools preserves clarification text as-is."""
    ctx = ToolContext(
        account_id=uuid4(),
        conversation_id=uuid4(),
        run_id=uuid4(),
        requirements=CanonicalRequirementState(),
        read_catalog_allowed=True,
        execution_allowed=True,
        task_message="Tôi muốn mua tai nghe chơi game",
    )
    clarify = RespondAction(
        text="Bạn dự kiến ngân sách khoảng bao nhiêu và thích tai nghe có dây hay không dây?"
    )
    resp = validate_response(clarify, ctx, [], [], user_message=ctx.task_message)
    assert resp.text == clarify.text
    assert resp.evidence_refs == []


# ---------------------------------------------------------------------------
# Generalization Matrix (GPU, SSD, Keyboard, Comparisons, Spec Lookup, Mixed)
# ---------------------------------------------------------------------------


def test_generalization_gpu_ssd_keyboard_recommendations_and_search_comparison() -> None:
    now = datetime(2026, 12, 16, tzinfo=UTC)

    # 1. GPU gaming recommendation within budget with global specs
    gpu_a = ProductEvidence(
        product_id=uuid4(),
        name="ASUS Dual RTX 4060 8GB",
        price_vnd=7_990_000,
        in_stock=True,
        specifications={"vram_gb": 8, "tdp_watts": 115},
        evidence_ref="catalog:gpu:4060",
        retrieved_at=now,
    )
    gpu_b = ProductEvidence(
        product_id=uuid4(),
        name="Sapphire Pulse RX 7600 8GB",
        price_vnd=6_890_000,
        in_stock=True,
        specifications={"vram_gb": 8},  # missing tdp_watts
        evidence_ref="catalog:gpu:7600",
        retrieved_at=now,
    )
    msg_gpu = "Tư vấn GPU chơi game tốt nhất dưới 8 triệu"
    ctx_gpu, rec_gpu = _make_turn(msg_gpu, [gpu_a, gpu_b])
    ans_gpu = _submit_native(
        msg_gpu,
        ctx_gpu,
        rec_gpu,
        explanation="Dưới 8 triệu, ASUS Dual RTX 4060 8GB (7.990.000 VND, TDP 115W) tối ưu DLSS/điện năng; Sapphire Pulse RX 7600 8GB (6.890.000 VND) tiết kiệm hơn 1,1 triệu.",
        refs=[gpu_a.evidence_ref, gpu_b.evidence_ref],
        specs=["vram_gb", "tdp_watts"],
    )
    assert ans_gpu.status == "COMPLETED"
    assert "tối ưu DLSS/điện năng" in ans_gpu.text
    assert "tdp watts: 115" in ans_gpu.text
    assert "Catalog chưa đủ dữ liệu" not in ans_gpu.text

    # 2. SSD recommendation with heterogeneous specs
    ssd_a = ProductEvidence(
        product_id=uuid4(),
        name="Samsung 990 EVO 1TB",
        price_vnd=2_190_000,
        in_stock=True,
        specifications={"capacity_gb": 1000, "interface": "PCIe 4.0/5.0 NVMe", "dram_cache": "HMB"},
        evidence_ref="catalog:ssd:990evo",
        retrieved_at=now,
    )
    ssd_b = ProductEvidence(
        product_id=uuid4(),
        name="Kingston NV2 1TB",
        price_vnd=1_490_000,
        in_stock=True,
        specifications={"capacity_gb": 1000, "interface": "PCIe 4.0 NVMe"},
        evidence_ref="catalog:ssd:nv2",
        retrieved_at=now,
    )
    msg_ssd = "Chọn giúp mình SSD 1TB đáng mua nhất"
    ctx_ssd, rec_ssd = _make_turn(msg_ssd, [ssd_a, ssd_b])
    ans_ssd = _submit_native(
        msg_ssd,
        ctx_ssd,
        rec_ssd,
        explanation="Samsung 990 EVO 1TB (2.190.000 VND) phù hợp nếu ưu tiên hiệu năng/độ bền; Kingston NV2 1TB (1.490.000 VND) tối ưu chi phí.",
        refs=[ssd_a.evidence_ref, ssd_b.evidence_ref],
        specs=["capacity_gb", "interface", "dram_cache"],
    )
    assert ans_ssd.status == "COMPLETED"
    assert "tối ưu chi phí" in ans_ssd.text
    assert "Catalog chưa đủ dữ liệu" not in ans_ssd.text

    # 3. Office keyboard suggestion (wired vs wireless battery_life)
    kb_wired = ProductEvidence(
        product_id=uuid4(),
        name="Bàn phím cơ Filco Majestouch 3 Wired",
        price_vnd=3_200_000,
        in_stock=True,
        specifications={"gear_switch": "Cherry MX Brown", "gear_connection": "Có dây USB"},
        evidence_ref="catalog:kb:filco",
        retrieved_at=now,
    )
    kb_wireless = ProductEvidence(
        product_id=uuid4(),
        name="Bàn phím cơ Keychron K8 Wireless",
        price_vnd=1_790_000,
        in_stock=True,
        specifications={
            "gear_switch": "Gateron Brown",
            "gear_connection": "Bluetooth 5.1 / USB-C",
            "gear_battery_life": "72 giờ",
        },
        evidence_ref="catalog:kb:k8",
        retrieved_at=now,
    )
    msg_kb = "Gợi ý bàn phím cơ phù hợp làm văn phòng"
    ctx_kb, rec_kb = _make_turn(msg_kb, [kb_wired, kb_wireless])
    ans_kb = _submit_native(
        msg_kb,
        ctx_kb,
        rec_kb,
        explanation="Làm văn phòng nên chọn Keychron K8 Wireless (1.790.000 VND) nhờ kết nối Bluetooth gọn bàn và switch Brown êm; Filco Majestouch 3 (3.200.000 VND) phù hợp nếu ưu tiên độ bền có dây.",
        refs=[kb_wired.evidence_ref, kb_wireless.evidence_ref],
        specs=["gear_switch", "gear_connection", "gear_battery_life"],
    )
    assert ans_kb.status == "COMPLETED"
    assert "kết nối Bluetooth gọn bàn" in ans_kb.text
    assert "72 giờ" in ans_kb.text
    assert "Catalog chưa đủ dữ liệu" not in ans_kb.text

    # 4. Previous-turn comparison executed via search_catalog (NO fixed COMPARE task!)
    headsets = _five_headsets()
    msg_prev_cmp = "So sánh hai mẫu trên giúp mình"
    ctx_cmp, rec_cmp = _make_turn(msg_prev_cmp, [headsets[0], headsets[2]], as_compare=False)
    ans_cmp = _submit_native(
        msg_prev_cmp,
        ctx_cmp,
        rec_cmp,
        explanation=(
            "So sánh 2 mẫu: HyperX Cloud III S Wireless (3.999.000 VND) lợi thế không dây 2.4GHz + pin 120 giờ, "
            "còn Logitech G Pro X (2.399.000 VND) dùng dây cố định và tiết kiệm 1,6 triệu."
        ),
        refs=[headsets[0].evidence_ref, headsets[2].evidence_ref],
        specs=["1:gear_connection", "2:gear_connection", "2:gear_battery_life"],
    )
    assert ans_cmp.status == "COMPLETED"
    assert "So sánh 2 mẫu:" in ans_cmp.text
    assert "120 giờ" in ans_cmp.text
    assert "Có dây (dây cao su)" in ans_cmp.text


def test_generalization_catalog_only_and_catalog_web_have_consistent_rendering() -> None:
    """Catalog-only and Catalog + Web Research both preserve grounded consultation
    alongside canonical product specs (plus web citations on the mixed turn)."""
    cloud3 = _five_headsets()[2]
    ctx_cat, rec_cat = _make_turn(HEADSET_MSG, [cloud3])
    expl = (
        "Khuyến nghị Tai Nghe Gaming HyperX Cloud III S Wireless (Black) (3.999.000 VND): "
        "kết nối 2.4GHz Wireless độ trễ thấp, pin 120 giờ và mic boom tháo rời."
    )
    ans_cat = _submit_native(
        HEADSET_MSG,
        ctx_cat,
        rec_cat,
        explanation=expl,
        refs=[cloud3.evidence_ref],
        specs=["1:gear_connection", "1:gear_battery_life"],
    )

    ctx_mix, rec_mix = _make_turn(HEADSET_MSG, [cloud3])
    web_rec, passage_ref = _make_web_record(
        ctx_mix,
        "HyperX Cloud III S Wireless",
        "HyperX Cloud III S Wireless delivers accurate imaging and clear boom mic for FPS gaming.",
    )
    rec_mix.append(web_rec)
    ans_mix = _submit_native(
        HEADSET_MSG,
        ctx_mix,
        rec_mix,
        explanation=expl,
        refs=[cloud3.evidence_ref, passage_ref],
        specs=["1:gear_connection", "1:gear_battery_life"],
    )

    for ans in (ans_cat, ans_mix):
        assert ans.status == "COMPLETED"
        assert "Khuyến nghị Tai Nghe Gaming HyperX Cloud III S Wireless" in ans.text
        assert "120 giờ (2.4GHz), 200 giờ (Bluetooth)" in ans.text
    assert "https://www.rtings.com/headphones/reviews/hyperx/cloud-iii-s-wireless" in ans_mix.text


# ---------------------------------------------------------------------------
# Dynamic Tool Schema Parity (NATIVE vs CONSTRAINED)
# ---------------------------------------------------------------------------


def test_dynamic_tool_schema_preserves_optional_specs_guidance_in_native_and_constrained() -> None:
    headsets = _five_headsets()
    ctx, records = _make_turn(HEADSET_MSG, headsets)

    # 1. NATIVE & CONSTRAINED first-pass (not choices) must preserve Optional + leave []
    for mode in (SubmissionMode.NATIVE, SubmissionMode.CONSTRAINED):
        _, schemas, _ = _build_react_request_internal(
            HEADSET_MSG,
            records,
            (ToolName.SEARCH_CATALOG, ToolName.RESEARCH_HARDWARE),
            None,
            ctx,
            submission_mode=mode,
        )
        submit = next(s for s in schemas if s["name"] == ControlName.SUBMIT_RESULT.value)
        item = submit["parameters"]["properties"]["results"]["items"]
        specs_desc = item["properties"]["specs"]["description"]
        assert "Optional" in specs_desc
        assert "leave []" in specs_desc
        assert "Available keys:" in specs_desc
        assert "specs" not in item.get("required", [])

    # 2. CONSTRAINED repair (with choices & field_menu) must also keep specs optional
    choices = catalog_choices(records, ctx, HEADSET_MSG)
    menu = _field_menu(choices, ReactLimits())
    msgs, schemas_c, _ = _build_react_request_internal(
        HEADSET_MSG,
        records,
        (ToolName.SEARCH_CATALOG, ToolName.RESEARCH_HARDWARE),
        RepairFeedback(
            code="TASK_INCOMPLETE",
            missing_fields=["submit_result.results"],
            allowed_next_actions=[ActionKind.FINAL_ANSWER],
        ),
        ctx,
        submission_mode=SubmissionMode.CONSTRAINED,
        choices=choices,
        field_menu=menu,
    )
    item_c = schemas_c[0]["parameters"]["properties"]["results"]["items"]
    assert "specs" not in item_c.get("required", [])
    sys_text = str(msgs[0].content)
    assert "leave [] for general recommendations/consultations" in sys_text
    assert "ONLY when a user-requested spec is absent" in sys_text


def test_selected_empty_specs_product_not_forced_by_unselected_candidate_specs() -> None:
    """When selected product has specifications={} (RKX 7.1) while an unselected
    candidate in the same ledger has technical specs (HyperX Cloud III S):
    - _resolve_catalog_selection must NOT require 1:price_vnd or reject specs=[].
    - If user genuinely requested technical specs, outcome is still UNRESOLVED/PRODUCT_FOUND_BUT_SPEC_MISSING."""
    headsets = _five_headsets()
    rkx = headsets[1]     # specifications={}
    cloud3 = headsets[2]  # rich technical specs
    msg = "Cho mình biết thông số kỹ thuật của Tai nghe RKX 7.1 Gaming có hộp"
    ctx, records = _make_turn(msg, [rkx, cloud3])
    choices = catalog_choices(records, ctx, msg)
    menu = _field_menu(choices, ReactLimits())

    # Select ONLY product 1 (RKX, specs={}) with specs=[] and missing_specs_for=[]
    item: dict[str, Any] = {
        "explanation": "Catalog hiện chưa có thông số kỹ thuật chi tiết cho Tai nghe RKX 7.1 Gaming có hộp (290.000 VND).",
        "evidence": [1],
        "specs": [],
        "missing_specs_for": [],
    }
    bindings = _resolve_catalog_selection(item, choices, menu, require_specs=True)
    assert bindings == []
    decision = submission_decision({"results": [item]}, records, ctx)
    assert isinstance(decision.action, FinalAnswerAction)
    ans = validate_final_answer(
        decision.action,
        [r.result for r in records if r.result is not None],
        ctx,
        ctx.completion_requirements,
        PCBuildApplicationService(),
        user_message=msg,
    )
    assert ans.status == "UNRESOLVED"
    assert ans.outcome == "INSUFFICIENT_EVIDENCE"
    assert ans.reason == "PRODUCT_FOUND_BUT_SPEC_MISSING"
    assert "Catalog chưa đủ dữ liệu để xác nhận toàn bộ thông số yêu cầu." in ans.text

def test_empty_specs_catalog_omits_specs_schema_yet_preserves_missing_spec_outcome() -> None:
    """When ALL ledger products have specifications={} (RKX 7.1 + Logitech G331):
    - NATIVE, COMPACT, and CONSTRAINED schemas omit specs/missing_specs_for (no top-level
      price_vnd/in_stock clutter).
    - General comparison completes cleanly; explicit spec request STILL returns
      UNRESOLVED / PRODUCT_FOUND_BUT_SPEC_MISSING."""
    rkx = _five_headsets()[1]
    g331 = _g331()
    msg_spec = "Cho mình biết thông số kỹ thuật của hai tai nghe này"
    ctx, records = _make_turn(msg_spec, [rkx, g331])

    for mode in (SubmissionMode.NATIVE, SubmissionMode.COMPACT, SubmissionMode.CONSTRAINED):
        _, schemas, _ = _build_react_request_internal(
            msg_spec,
            records,
            (ToolName.SEARCH_CATALOG,),
            None,
            ctx,
            submission_mode=mode,
        )
        submit = next(s for s in schemas if s["name"] == ControlName.SUBMIT_RESULT.value)
        item = submit["parameters"]["properties"]["results"]["items"]
        assert "specs" not in item["properties"], f"{mode} should omit specs when catalog has no technical keys"

    choices = catalog_choices(records, ctx, msg_spec)
    menu = _field_menu(choices, ReactLimits())
    _, schemas_c, _ = _build_react_request_internal(
        msg_spec,
        records,
        (ToolName.SEARCH_CATALOG,),
        RepairFeedback(
            code="TASK_INCOMPLETE",
            missing_fields=["submit_result.results"],
            allowed_next_actions=[ActionKind.FINAL_ANSWER],
        ),
        ctx,
        submission_mode=SubmissionMode.CONSTRAINED,
        choices=choices,
        field_menu=menu,
    )
    item_c = schemas_c[0]["parameters"]["properties"]["results"]["items"]
    assert set(item_c["properties"]) == {"explanation", "evidence", "missing_specs_for"}
    assert set(item_c["required"]) == {"explanation", "evidence"}

    # On general comparison (not spec request) with empty specs, schema drops both specs & missing_specs_for
    msg_cmp = "So sánh hai tai nghe này giúp mình"
    ctx_cmp, rec_cmp = _make_turn(msg_cmp, [rkx, g331])
    choices_cmp = catalog_choices(rec_cmp, ctx_cmp, msg_cmp)
    menu_cmp = _field_menu(choices_cmp, ReactLimits())
    _, schemas_cmp, _ = _build_react_request_internal(
        msg_cmp,
        rec_cmp,
        (ToolName.SEARCH_CATALOG,),
        RepairFeedback(
            code="TASK_INCOMPLETE",
            missing_fields=["submit_result.results"],
            allowed_next_actions=[ActionKind.FINAL_ANSWER],
        ),
        ctx_cmp,
        submission_mode=SubmissionMode.CONSTRAINED,
        choices=choices_cmp,
        field_menu=menu_cmp,
    )
    item_cmp = schemas_cmp[0]["parameters"]["properties"]["results"]["items"]
    assert set(item_cmp["properties"]) == {"explanation", "evidence"}
    assert set(item_cmp["required"]) == {"explanation", "evidence"}

    # Even without specs/missing_specs_for fields, explicit spec request stays honest UNRESOLVED!
    ans = _submit_native(
        msg_spec,
        ctx,
        records,
        explanation="Catalog hiện chưa có thông số kỹ thuật cho Tai nghe RKX 7.1 Gaming có hộp và Tai nghe Logitech G331 Stereo.",
        refs=[rkx.evidence_ref, g331.evidence_ref],
        specs=[],
    )
    assert ans.status == "UNRESOLVED"
    assert ans.outcome == "INSUFFICIENT_EVIDENCE"
    assert ans.reason == "PRODUCT_FOUND_BUT_SPEC_MISSING"
    assert "Catalog chưa đủ dữ liệu để xác nhận toàn bộ thông số yêu cầu." in ans.text


def test_mixed_catalog_web_review_clause_with_noise_passes_and_does_not_false_unresolved() -> None:
    """E2E-03-CATALOG-WEB regression: when user asks for shop price + real-world noise review
    ('độ ồn' matches legacy catalog 'dba'), mixed Catalog+Web evidence must NOT fail
    require_evidence() or flip to UNRESOLVED when the catalog lacks a 'dba' field."""
    psu = ProductEvidence(
        product_id=uuid4(),
        name="Nguồn máy tính Corsair RM850e 850W 80 Plus Gold",
        price_vnd=3_290_000,
        in_stock=True,
        specifications={"wattage": 850, "efficiency": "80 Plus Gold"},
        evidence_ref=f"catalog:psu:{uuid4()}",
        retrieved_at=datetime(2026, 12, 16, tzinfo=UTC),
    )
    passage_text = (
        "Corsair RM850e delivers tight voltage regulation across all rails and runs around "
        "28 dBA under typical gaming loads according to independent Cybenetics testing."
    )
    page_ref = "web:review:rm850e"
    passage_ref = f"{page_ref}#p1"
    page = ReadWebPageResult(
        url="https://example.com/reviews/corsair-rm850e",
        final_url="https://example.com/reviews/corsair-rm850e",
        title="Corsair RM850e Review — Noise & Voltage Regulation",
        status=WebPageReadStatus.READABLE,
        content=passage_text,
        content_hash=canonical_hash(passage_text),
        segmentation_version=WEB_PASSAGE_SEGMENTATION_VERSION,
        passages=[
            WebPassageRecord(
                passage_id="p1",
                evidence_ref=passage_ref,
                source_url="https://example.com/reviews/corsair-rm850e",
                text=passage_text,
                heading="Noise & Voltage",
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
                subjects=["Corsair RM850e"],
                focus="GENERAL",
                query="Corsair RM850e noise voltage regulation review",
                status=ResearchSourceStatus.READABLE,
                official_source_status=OfficialSourceStatus.RESOLVED,
                search_steps=[
                    ResearchSearchStep(
                        tier=SourceTier.INDEPENDENT_REVIEW,
                        query="Corsair RM850e noise voltage regulation review",
                        target_domains=["example.com"],
                        status=ResearchSourceStatus.READABLE,
                    )
                ],
                results=[
                    SearchWebItem(
                        title="Corsair RM850e Review — Noise & Voltage Regulation",
                        url="https://example.com/reviews/corsair-rm850e",
                        snippet=passage_text[:120],
                    )
                ],
                pages=[page],
                covered_subjects=["Corsair RM850e"],
                missing_subjects=[],
                page_subjects={page_ref: ["Corsair RM850e"]},
                page_tiers={page_ref: SourceTier.INDEPENDENT_REVIEW.value},
            )
        ],
    )
    msg = (
        "Cho mình biết giá bán tại shop của nguồn Corsair RM850e "
        "và đánh giá thực tế về độ ồn, chất lượng điện áp của nó."
    )
    run_id = uuid4()
    ctx = ToolContext(
        account_id=uuid4(),
        conversation_id=uuid4(),
        run_id=run_id,
        requirements=CanonicalRequirementState(),
        read_catalog_allowed=True,
        execution_allowed=True,
        task_message=msg,
        completion_requirements=[CompletionRequirement(kind="ANSWER")],
    )
    cat_call = ToolCall(
        call_id="cat_psu",
        name=ToolName.SEARCH_CATALOG,
        arguments={"query": "Corsair RM850e"},
    )
    web_call = ToolCall(
        call_id="web_psu",
        name=ToolName.RESEARCH_HARDWARE,
        arguments={"subjects": ["Corsair RM850e"], "query": "noise voltage regulation review"},
    )
    cat_res = ToolResult(
        tool_call_id="cat_psu",
        tool=ToolName.SEARCH_CATALOG,
        status="COMPLETED",
        input_hash=call_hash(cat_call, ctx),
        constraints_revision=0,
        result=CatalogResult(products=[psu]),
        evidence_refs=[psu.evidence_ref],
    )
    web_res = ToolResult(
        tool_call_id="web_psu",
        tool=ToolName.RESEARCH_HARDWARE,
        status="COMPLETED",
        input_hash=call_hash(web_call, ctx),
        constraints_revision=0,
        result=research,
        evidence_refs=[page_ref],
    )
    records = [
        ToolRecord(call=cat_call, result=cat_res, origin_run_id=run_id),
        ToolRecord(call=web_call, result=web_res, origin_run_id=run_id),
    ]

    # 1. Mixed Catalog+Web without stray missing marker MUST pass COMPLETED
    ans = _submit_native(
        msg,
        ctx,
        records,
        explanation=(
            "Nguồn máy tính Corsair RM850e 850W 80 Plus Gold hiện có giá 3.290.000 VND và còn hàng tại shop. "
            "Theo bài đánh giá độc lập, mẫu nguồn này giữ điện áp ổn định trên các đường rail và hoạt động khoảng 28 dBA khi chơi game."
        ),
        refs=[psu.evidence_ref, passage_ref],
        specs=[],
    )
    assert ans.status == "COMPLETED"
    assert ans.outcome == "ANSWERED"
    assert "3.290.000" in ans.text

    # 2. Stray explicit missing marker '1:' on a mixed review turn (not general spec request)
    # must NOT manufacture false UNRESOLVED.
    ans_stray = _submit_native(
        msg,
        ctx,
        records,
        explanation=(
            "Nguồn máy tính Corsair RM850e 850W 80 Plus Gold có giá 3.290.000 VND. "
            "Theo đánh giá độc lập, độ ồn khoảng 28 dBA và điện áp ổn định."
        ),
        refs=[psu.evidence_ref, passage_ref],
        specs=["1:"],
    )
    assert ans_stray.status == "COMPLETED"

    # 3. Genuine mixed general-spec request ('thông số kỹ thuật ... và review') with '1:'
    # MUST still honestly report UNRESOLVED / PRODUCT_FOUND_BUT_SPEC_MISSING.
    msg_gen = "Giá, thông số kỹ thuật Corsair RM850e tại shop và review đánh giá độ ồn"
    ctx_gen = ctx.model_copy(update={"task_message": msg_gen})
    ans_gen = _submit_native(
        msg_gen,
        ctx_gen,
        records,
        explanation=(
            "Nguồn máy tính Corsair RM850e 850W 80 Plus Gold có giá 3.290.000 VND, "
            "nhưng catalog thiếu một số thông số kỹ thuật chi tiết; đánh giá độc lập ghi nhận độ ồn khoảng 28 dBA."
        ),
        refs=[psu.evidence_ref, passage_ref],
        specs=["1:"],
    )
    assert ans_gen.status == "UNRESOLVED"
    assert ans_gen.reason == "PRODUCT_FOUND_BUT_SPEC_MISSING"


def test_multitask_scoped_task_message_isolates_required_specs_across_tasks() -> None:
    """In multi-task submissions with registered task spans, a spec keyword in Task 0
    ('TDP') must NOT leak into Task 1's catalog recommendation obligation."""
    cpu = ProductEvidence(
        product_id=uuid4(),
        name="AMD Ryzen 5 7600",
        price_vnd=4_990_000,
        in_stock=True,
        specifications={"tdp_watts": 65, "socket": "AM5"},
        evidence_ref=f"catalog:cpu:{uuid4()}",
        retrieved_at=datetime(2026, 12, 16, tzinfo=UTC),
    )
    headsets = _five_headsets()
    part0 = "Cho mình biết TDP của AMD Ryzen 5 7600"
    part1 = "và gợi ý mẫu tai nghe chơi game ổn nhất"
    full_msg = f"{part0} {part1}"
    run_id = uuid4()
    batch = TaskDraftBatch.model_validate(
        {
            "tasks": [
                {"kind": "ANSWER", "start": 0, "end": len(part0), "quote": part0},
                {
                    "kind": "ANSWER",
                    "start": len(part0) + 1,
                    "end": len(full_msg),
                    "quote": part1,
                },
            ]
        }
    )
    ctx = ToolContext(
        account_id=uuid4(),
        conversation_id=uuid4(),
        run_id=run_id,
        requirements=CanonicalRequirementState(),
        read_catalog_allowed=True,
        execution_allowed=True,
        task_message=full_msg,
        requested_tasks=batch,
        completion_requirements=[
            CompletionRequirement(kind="ANSWER"),
            CompletionRequirement(kind="ANSWER"),
        ],
    )
    c0 = ToolCall(call_id="c_cpu", name=ToolName.SEARCH_CATALOG, arguments={"query": "Ryzen 5 7600"})
    c1 = ToolCall(call_id="c_hs", name=ToolName.SEARCH_CATALOG, arguments={"query": "tai nghe"})
    r0 = ToolResult(
        tool_call_id="c_cpu",
        tool=ToolName.SEARCH_CATALOG,
        status="COMPLETED",
        input_hash=call_hash(c0, ctx),
        constraints_revision=0,
        result=CatalogResult(products=[cpu]),
        evidence_refs=[cpu.evidence_ref],
    )
    r1 = ToolResult(
        tool_call_id="c_hs",
        tool=ToolName.SEARCH_CATALOG,
        status="COMPLETED",
        input_hash=call_hash(c1, ctx),
        constraints_revision=0,
        result=CatalogResult(products=headsets[:2]),
        evidence_refs=[h.evidence_ref for h in headsets[:2]],
    )
    records = [
        ToolRecord(call=c0, result=r0, origin_run_id=run_id),
        ToolRecord(call=c1, result=r1, origin_run_id=run_id),
    ]
    decision = submission_decision(
        {
            "results": [
                {
                    "task_index": 0,
                    "explanation": "AMD Ryzen 5 7600 có mức tiêu thụ nhiệt định mức 65W trên nền tảng AM5.",
                    "refs": [cpu.evidence_ref],
                    "specs": ["1:tdp_watts"],
                },
                {
                    "task_index": 1,
                    "explanation": (
                        "Trong tầm giá phổ thông đến tầm trung, Tai nghe Logitech G Pro X có ưu thế về hoàn thiện "
                        "còn Tai nghe RKX 7.1 Gaming có hộp phù hợp ngân sách tiết kiệm."
                    ),
                    "refs": [headsets[0].evidence_ref, headsets[1].evidence_ref],
                    "specs": ["gear_connection"],
                },
            ]
        },
        records,
        ctx,
    )
    assert isinstance(decision.action, FinalAnswerAction)
    ans = validate_final_answer(
        decision.action,
        [r0, r1],
        ctx,
        ctx.completion_requirements,
        PCBuildApplicationService(),
        user_message=full_msg,
    )
    assert ans.status == "COMPLETED"
    assert ans.outcome == "MULTI_TASK"
    assert all(to.status == "COMPLETED" for to in ans.task_outcomes)
    assert "65" in ans.text
    assert "Tai nghe Logitech G Pro X" in ans.text


def test_plain_text_normalization_preserves_clarification_refusal_and_grounding_gates() -> None:
    """Plain-text normalization must never hijack clarifications/refusals and must
    never bypass canonical price/grounding validation."""
    headsets = _five_headsets()
    msg = "cho tôi mẫu tai nghe bạn có mà chơi game ổn nhất"
    ctx, records = _make_turn(msg, headsets)

    # Clarification without mentioning exact catalog product -> None
    assert (
        normalize_plain_text_submission(
            "Bạn ưu tiên kết nối không dây hay có dây và ngân sách khoảng bao nhiêu?",
            records,
            ctx,
            ctx.completion_requirements,
        )
        is None
    )
    # Out-of-scope refusal with no tool calls -> None
    ctx_empty = ctx.model_copy(update={"completion_requirements": []})
    assert (
        normalize_plain_text_submission(
            "Mình chỉ hỗ trợ tư vấn phần cứng PC và gaming gear tại shop.",
            [],
            ctx_empty,
            [],
        )
        is None
    )
    # Plain text mentioning a real product with an INVENTED price must still be rejected
    # by canonical validate_final_answer (cannot bypass grounding).
    candidate = grounded_submission_candidate(
        f"Mình đề xuất {headsets[2].name} với giá chỉ 999.000 VND.",
        records,
        ctx,
    )
    assert candidate is not None
    with pytest.raises(AnswerValidationError):
        validate_final_answer(
            candidate,
            [r.result for r in records if r.result is not None],
            ctx,
            ctx.completion_requirements,
            PCBuildApplicationService(),
            user_message=msg,
        )


def test_prompt_and_submit_contract_enforce_answer_quality_guidelines() -> None:
    """Prompt and submit_result descriptions must enforce compatible-unit comparison,
    no speculation from price, clean Markdown without HTML/internal schema keys."""
    prompt_low = REACT_SYSTEM_PROMPT.casefold()
    assert "compatible units" in prompt_low
    assert "mah" in prompt_low
    assert "speculate" in prompt_low
    assert "<br>" in prompt_low or "html" in prompt_low
    assert "refresh_hz" in prompt_low or "internal schema field" in prompt_low

    exp_desc = (EvidenceResultInput.model_fields["explanation"].description or "").casefold()
    assert "html" in exp_desc
    assert "refresh_hz" in exp_desc or "internal field" in exp_desc
    assert "mah" in exp_desc or "incompatible units" in exp_desc

    ctrl_desc = CONTROL_DESCRIPTIONS[ControlName.SUBMIT_RESULT].casefold()
    assert "compatible units" in ctrl_desc
    assert "html" in ctrl_desc


def test_empty_search_projection_guides_concise_broadening_and_prunes_cleanly() -> None:
    """When search_catalog returns 0 products, observation guidance directs the model to
    broaden with shorter user/catalog-language keywords or query='*' + category, and still
    prunes gracefully under tight byte limits without slicing JSON."""
    ctx, _ = _make_turn("cho tôi mẫu tai nghe gaming", [])
    call = ToolCall(
        call_id="empty_1",
        name=ToolName.SEARCH_CATALOG,
        arguments={"query": "best gaming headphones for comfort and sound quality"},
    )
    res = ToolResult(
        tool_call_id="empty_1",
        tool=ToolName.SEARCH_CATALOG,
        status="COMPLETED",
        input_hash=call_hash(call, ctx),
        constraints_revision=0,
        result=CatalogResult(products=[]),
        evidence_refs=[],
    )
    projected = json.loads(observation_json(res, 4096, call=call))
    assert projected["result"]["outcome"] == "NO_RESULTS"
    assert projected["result"]["returned_count"] == 0
    guidance = projected["result"]["guidance"].casefold()
    assert "shorter keywords" in guidance
    assert "query='*'" in guidance
    assert "submit_result.calls" in guidance
    assert projected["result"]["submitted_arguments"] == call.arguments

    # Under a tight byte limit, guidance/submitted_arguments drop cleanly with valid JSON
    tight = json.loads(observation_json(res, 260, call=call))
    assert tight["result"]["outcome"] == "NO_RESULTS"
    assert tight["result"]["returned_count"] == 0


def test_mixed_evidence_does_not_transfer_price_to_an_unpriced_product():
    from ai_service.capabilities.assistant.react.tools import (
        _verify_catalog_explanation_grounding,
    )

    rkx = _five_headsets()[1]
    g331 = _g331().model_copy(update={"price_vnd": None})
    _verify_catalog_explanation_grounding(f"{rkx.name}: 290000 đồng", [rkx, g331])
    with pytest.raises(AnswerValidationError):
        _verify_catalog_explanation_grounding(f"{g331.name}: 290000 đồng", [rkx, g331])


@pytest.mark.parametrize("amount", ["1.609.000", "2.189.000", "99.000"])
@pytest.mark.parametrize("missing_price", [True, False])
def test_comparison_does_not_authorize_derived_or_unverified_prices(amount, missing_price):
    rkx = _five_headsets()[1]
    g331 = _g331()
    if missing_price:
        g331 = g331.model_copy(update={"price_vnd": None})
    msg = "So sánh hai tai nghe này"
    ctx, records = _make_turn(msg, [rkx, g331])
    with pytest.raises(AnswerValidationError) as exc:
        _submit_native(
            msg, ctx, records, explanation=f"RKX có giá {amount} đồng.",
            refs=[rkx.evidence_ref, g331.evidence_ref], specs=["1:price_vnd"],
        )
    assert exc.value.missing_fields[0] == "submit_result.explanation"


def test_catalog_explanation_grounding_errors_report_actionable_explanation_feedback() -> None:
    """Commit 1 regression: price/attribute mismatches in submit_result.explanation must
    point repair feedback to submit_result.explanation with the exact static reason
    (never misleading submit_result.specs), and prompt must not demand computed price diffs."""
    rkx = _five_headsets()[1]
    g331 = _g331()
    msg = "So sánh Tai nghe RKX 7.1 Gaming có hộp và Tai nghe Logitech G331 Stereo"
    ctx, records = _make_turn(msg, [rkx, g331])

    with pytest.raises(AnswerValidationError) as price_exc:
        _submit_native(
            msg,
            ctx,
            records,
            explanation=(
                "Tai nghe RKX 7.1 Gaming có hộp giá 290.000 VND và Tai nghe Logitech G331 Stereo "
                "giá 1.899.000 VND, chênh lệch 1.609.000 VND."
            ),
            refs=[rkx.evidence_ref, g331.evidence_ref],
            specs=[],
        )
    assert price_exc.value.repair_code == "MISSING_EVIDENCE"
    assert price_exc.value.missing_fields[0] == "submit_result.explanation"
    assert "exact catalog price" in price_exc.value.reason
    assert "submit_result.specs" not in price_exc.value.missing_fields

    # Quoting each product's exact catalog price directly passes cleanly.
    ok = _submit_native(
        msg,
        ctx,
        records,
        explanation=(
            "Tai nghe RKX 7.1 Gaming có hộp (290.000 VND) phù hợp ngân sách tiết kiệm, "
            "trong khi Tai nghe Logitech G331 Stereo (1.899.000 VND) thuộc phân khúc cao hơn. "
            "Catalog hiện chưa có thông số kỹ thuật chi tiết cho cả hai mẫu."
        ),
        refs=[rkx.evidence_ref, g331.evidence_ref],
        specs=[],
    )
    assert ok.status == "COMPLETED"

    # Prompt/contract align with validator: do not instruct emitting computed price differences
    prompt_low = REACT_SYSTEM_PROMPT.casefold()
    assert "exact catalog price directly" in prompt_low
    assert "exact price differences" not in prompt_low






@pytest.mark.parametrize(
    "message",
    [
        "Tai nghe RKX 7.1 Gaming có hộp chất lượng thế nào?",
        "Cho mình biết nhận xét về Tai nghe RKX 7.1 Gaming có hộp",
        "Số lượng pin của Tai nghe RKX 7.1 Gaming có hộp là gì?",
    ],
)
def test_ambiguous_vietnamese_words_do_not_create_core_or_thread_obligations(
    message: str,
) -> None:
    """'luong'/'nhan' appear in chat luong, so luong and nhan xet. They are not a
    request for cores/threads, so a catalog product without those fields stays answerable."""
    assert requests_catalog_specs(message, None) is False
    rkx = _five_headsets()[1]  # specifications={}
    ctx, records = _make_turn(message, [rkx])
    explanation = "Catalog chưa có đánh giá chi tiết cho Tai nghe RKX 7.1 Gaming có hộp (290.000 VND)."
    ans = _submit_native(
        message, ctx, records, explanation=explanation, refs=[rkx.evidence_ref], specs=[]
    )
    assert ans.reason != "PRODUCT_FOUND_BUT_SPEC_MISSING"
    assert "Catalog chưa đủ dữ liệu để xác nhận toàn bộ thông số yêu cầu." not in ans.text


def test_explicit_english_core_or_thread_request_still_requires_catalog_field() -> None:
    assert requests_catalog_specs("How many cores does it have?", None) is True
    assert requests_catalog_specs("How many threads does it have?", None) is True


def test_user_stated_fps_target_may_be_restated_but_fabricated_fps_is_rejected() -> None:
    from ai_service.capabilities.assistant.react.action_policy import (
        RequestIntent,
        RouteClause,
        TurnRoute,
    )
    from ai_service.capabilities.assistant.react.route_tasks import route_projection

    gprox = _five_headsets()[0]
    msg = "Tai nghe Logitech G Pro X có hợp để chơi game cần 144 FPS không?"
    restated = "Catalog không có số liệu FPS nên mình không xác nhận được mục tiêu 144 FPS của bạn."
    # The product is the task's resolved subject and the route reads a store lookup: the catalog
    # answer is then the evidence the task owes, and only its FPS grounding is under test.
    ctx, records = _make_turn(
        msg, [gprox],
        required=[CompletionRequirement(kind="ANSWER", product_ids=[gprox.product_id])],
    )
    ctx.route = route_projection(
        TurnRoute(
            clauses=[RouteClause(kind=RequestIntent.SEARCH, quote=msg)], slots=[],
            sources=["STORE"], mutation_intent=False, requires_clarification=False,
        ).model_dump(mode="json"),
        msg,
    )
    ok = _submit_native(msg, ctx, records, explanation=restated, refs=[gprox.evidence_ref], specs=[])
    assert ok.status == "COMPLETED"

    with pytest.raises(AnswerValidationError, match="FPS") as exc:
        _submit_native(
            msg, ctx, records,
            explanation="Tai nghe này giúp bạn đạt 240 FPS ổn định.",
            refs=[gprox.evidence_ref], specs=[],
        )
    assert exc.value.missing_fields[0] == "submit_result.explanation"
    assert exc.value.reason is not None

    # Without a route the wording floor reads "144 FPS" as a workload question, which a catalog
    # answer cannot satisfy however honestly it restates the figure.
    ctx.route = None
    with pytest.raises(AnswerValidationError, match="No current evidence"):
        _submit_native(msg, ctx, records, explanation=restated, refs=[gprox.evidence_ref], specs=[])
