"""Phase 2 regression tests: product card precision & explicit canonical selection.

Reproduces Case B from the Architecture & Answer Quality Audit:
- 10 headset retrieval candidates (3x Logitech G435 colors, 3x Logitech G733 colors,
  1x Corsair HS55 Wireless, 2x wired Logitech G335, 1x Dareu EH416).
- Model explicitly recommends/cites 3 products -> published cards MUST be EXACTLY
  those 3 canonical products (zero wired G335, zero unselected color variants).
- Explicit selection of multiple color variants is preserved (no name-based dedup).
- Valid full search listing (all explicit refs selected) still works within limits.
- Multi-product CatalogResult does NOT auto-expand all candidates when refs omitted.
- Legacy/empty explicit selection never infers cards from prose via heuristics.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from ai_service.application.ports.stateful_conversation import (
    AcceptedConversationSnapshot,
)
from ai_service.capabilities.assistant.conversation_core import ConsultationStateV1
from ai_service.capabilities.assistant.react.contracts import (
    CatalogResult,
    ComparisonResult,
    ConversationResponse,
    DetailsResult,
    ProductEvidence,
    ToolCall,
    ToolName,
    ToolRecord,
    ToolResult,
)
from ai_service.capabilities.assistant.react.public_views import public_tool_products
from ai_service.capabilities.assistant.react.published_state import (
    FlexiblePublishedState,
)
from ai_service.capabilities.assistant.react.submissions import (
    ResultSelection,
    SubmitResults,
    derive_final_action,
    resolve_result_selection,
)
from ai_service.capabilities.assistant.requirements.contracts import (
    CanonicalRequirementState,
)
from benchmark.runner.production_runtime import extract_published_product_cards

_NOW = datetime(2026, 12, 16, 12, 0, tzinfo=UTC)
_SNAPSHOT_PATH = (
    Path(__file__).resolve().parents[1]
    / "benchmark"
    / "fixtures"
    / "catalog_snapshot.json"
)
_RAW_SNAPSHOT = json.loads(_SNAPSHOT_PATH.read_text(encoding="utf-8"))
_SNAPSHOT_PRODUCTS: list[dict] = (
    _RAW_SNAPSHOT if isinstance(_RAW_SNAPSHOT, list) else _RAW_SNAPSHOT["products"]
)


def _load_real_headsets() -> list[ProductEvidence]:
    """Load the exact Case B headset cohort from catalog_snapshot.json."""
    wanted_substrings = (
        "Logitech G435",
        "Logitech G733",
        "Corsair HS55 Wireless",
        "Logitech G335",
        "Dareu EH416",
    )
    items: list[ProductEvidence] = []
    for row in _SNAPSHOT_PRODUCTS:
        name = str(row.get("product_name", ""))
        if any(sub.casefold() in name.casefold() for sub in wanted_substrings):
            active = [v for v in row.get("variants", []) if v.get("status") == "ACTIVE"]
            prices = {v["price"] for v in active if v.get("price") is not None}
            price = (
                next(iter(prices))
                if len(prices) == 1
                else (min(prices) if prices else None)
            )
            in_stock = any((v.get("quantity") or 0) > 0 for v in active) if active else None
            pid = UUID(str(row["product_id"]))
            items.append(
                ProductEvidence(
                    product_id=pid,
                    name=name,
                    price_vnd=price,
                    in_stock=in_stock,
                    seo_name=row.get("seo_name"),
                    image_url=row.get("image_url"),
                    specifications=dict(row.get("specifications") or {}),
                    evidence_ref=f"catalog:product:{pid}",
                    retrieved_at=_NOW,
                )
            )
    assert len(items) >= 9, f"Expected >=9 Case B headsets in snapshot, got {len(items)}"
    return items[:10]


def _pick_first(items: list[ProductEvidence], substring: str) -> ProductEvidence:
    for item in items:
        if substring.casefold() in item.name.casefold():
            return item
    raise AssertionError(f"Missing fixture product matching {substring!r}")


def _catalog_record(
    items: list[ProductEvidence],
    *,
    call_id: str = "search_headsets",
    run_id: UUID | None = None,
) -> ToolRecord:
    return ToolRecord(
        call=ToolCall(
            call_id=call_id,
            name=ToolName.SEARCH_CATALOG,
            arguments={"query": "tai nghe không dây gaming"},
        ),
        result=ToolResult(
            tool_call_id=call_id,
            tool=ToolName.SEARCH_CATALOG,
            status="COMPLETED",
            input_hash="a" * 64,
            constraints_revision=0,
            result=CatalogResult(products=items),
            evidence_refs=[item.evidence_ref for item in items],
        ),
        origin_run_id=run_id,
    )


def test_case_b_three_selected_of_ten_publishes_exact_three_cards():
    """Case B core bug: 10 candidates in CatalogResult, model selects 3 wireless headsets.
    Published cards MUST contain ONLY those 3 — zero wired G335, zero unselected color variants."""
    headsets = _load_real_headsets()
    run_id = uuid4()
    record = _catalog_record(headsets, run_id=run_id)

    g435 = _pick_first(headsets, "Logitech G435")
    g733 = _pick_first(headsets, "Logitech G733")
    hs55 = _pick_first(headsets, "Corsair HS55 Wireless")
    selected_refs = [g435.evidence_ref, g733.evidence_ref, hs55.evidence_ref]

    answer_text = (
        f"Mình gợi ý 3 mẫu tai nghe không dây gaming đáng cân nhắc:\n"
        f"- {g435.name}: nhẹ, có Bluetooth + Lightspeed.\n"
        f"- {g733.name}: RGB Lightsync, mic tháo rời.\n"
        f"- {hs55.name}: cân bằng giữa gaming và làm việc."
    )
    cards = public_tool_products(
        [record],
        selected_refs,
        answer_text=answer_text,
        run_id=run_id,
    )

    assert [card.id for card in cards] == [
        g435.product_id,
        g733.product_id,
        hs55.product_id,
    ]
    assert not any("G335" in card.name for card in cards)
    assert not any("EH416" in card.name for card in cards)
    # Canonical identity, price, seo_name, image_url, specs preserved intact
    by_id = {card.id: card for card in cards}
    for expected in (g435, g733, hs55):
        card = by_id[expected.product_id]
        assert card.name == expected.name
        assert card.seo_name == expected.seo_name
        assert card.image_url == expected.image_url
        assert card.list_price == expected.price_vnd
        assert card.specifications == expected.specifications


def test_explicit_color_variants_are_preserved_without_name_dedup():
    """If model explicitly selects two distinct color variants of Logitech G435,
    BOTH canonical cards MUST be returned (no model-name deduplication)."""
    headsets = _load_real_headsets()
    g435_variants = [h for h in headsets if "logitech g435" in h.name.casefold()]
    assert len(g435_variants) >= 2
    v1, v2 = g435_variants[0], g435_variants[1]
    assert v1.product_id != v2.product_id

    run_id = uuid4()
    record = _catalog_record(headsets, run_id=run_id)
    cards = public_tool_products(
        [record],
        [v1.evidence_ref, v2.evidence_ref],
        answer_text=f"Hai phiên bản màu của Logitech G435: {v1.name} và {v2.name}.",
        run_id=run_id,
    )
    assert [c.id for c in cards] == [v1.product_id, v2.product_id]


def test_valid_full_listing_with_explicit_refs_preserves_all_selected_within_limit():
    """When user asks for a full catalog listing and model explicitly cites all
    returned candidate refs, all selected products are published (up to MAX_PUBLIC_PRODUCTS)."""
    headsets = _load_real_headsets()[:6]
    run_id = uuid4()
    record = _catalog_record(headsets, run_id=run_id)
    all_refs = [h.evidence_ref for h in headsets]

    cards = public_tool_products(
        [record],
        all_refs,
        answer_text="Danh sách tai nghe hiện có tại cửa hàng.",
        run_id=run_id,
    )
    assert [c.id for c in cards] == [h.product_id for h in headsets]


def test_legacy_none_or_empty_selection_never_infers_cards_from_prose():
    """Missing explicit selection (None or []) MUST return [] rather than dumping
    all ledger candidates or inferring unrelated products from answer text."""
    headsets = _load_real_headsets()
    run_id = uuid4()
    record = _catalog_record(headsets, run_id=run_id)

    prose = "Tai nghe gaming Logitech có dây hay không dây đều phổ biến cho học sinh sinh viên."
    assert public_tool_products([record], None, answer_text=prose, run_id=run_id) == []
    assert public_tool_products([record], [], answer_text=prose, run_id=run_id) == []


def test_unselected_details_and_comparison_records_not_inferred_into_cards():
    """Even in the same run, DetailsResult/ComparisonResult items that are NOT
    in explicit evidence_refs must NOT leak into published cards."""
    headsets = _load_real_headsets()
    g435 = _pick_first(headsets, "Logitech G435")
    g733 = _pick_first(headsets, "Logitech G733")
    g335 = _pick_first(headsets, "Logitech G335")
    run_id = uuid4()

    details_rec = ToolRecord(
        call=ToolCall(
            call_id="det1",
            name=ToolName.GET_PRODUCT_DETAILS,
            arguments={"product_id": str(g335.product_id)},
        ),
        result=ToolResult(
            tool_call_id="det1",
            tool=ToolName.GET_PRODUCT_DETAILS,
            status="COMPLETED",
            input_hash="b" * 64,
            constraints_revision=0,
            result=DetailsResult(product=g335),
            evidence_refs=[g335.evidence_ref],
        ),
        origin_run_id=run_id,
    )
    comp_rec = ToolRecord(
        call=ToolCall(
            call_id="cmp1",
            name=ToolName.COMPARE_PRODUCTS,
            arguments={"product_ids": [str(g435.product_id), str(g733.product_id)]},
        ),
        result=ToolResult(
            tool_call_id="cmp1",
            tool=ToolName.COMPARE_PRODUCTS,
            status="COMPLETED",
            input_hash="c" * 64,
            constraints_revision=0,
            result=ComparisonResult(products=[g435, g733]),
            evidence_refs=[g435.evidence_ref, g733.evidence_ref],
        ),
        origin_run_id=run_id,
    )

    cards = public_tool_products(
        [details_rec, comp_rec],
        [g435.evidence_ref, g733.evidence_ref],
        answer_text=f"So sánh {g435.name} và {g733.name}.",
        run_id=run_id,
    )
    assert [c.id for c in cards] == [g435.product_id, g733.product_id]


def test_resolve_result_selection_does_not_auto_expand_multi_product_catalog_result():
    """Calling resolve_result_selection with supporting_tool_call_ids=['search_headsets']
    and empty evidence_refs on a 10-product CatalogResult must NOT silently expand all 10 refs."""
    headsets = _load_real_headsets()
    record = _catalog_record(headsets)

    resolved, selected = resolve_result_selection(
        ResultSelection(
            text="Mình gợi ý Logitech G435 và G733.",
            supporting_tool_call_ids=["search_headsets"],
            evidence_refs=[],
        ),
        [record],
    )
    assert selected == [record]
    assert resolved.evidence_refs == []

    # Contrast: single-product CatalogResult IS unambiguous and still auto-expands
    single_rec = _catalog_record([headsets[0]], call_id="single_search")
    resolved_single, _ = resolve_result_selection(
        ResultSelection(
            text="Logitech G435 còn hàng.",
            supporting_tool_call_ids=["single_search"],
            evidence_refs=[],
        ),
        [single_rec],
    )
    assert resolved_single.evidence_refs == [headsets[0].evidence_ref]

    # Contrast: explicit subset of 3 refs on 10-product CatalogResult stays exact 3 refs
    g435 = _pick_first(headsets, "Logitech G435")
    g733 = _pick_first(headsets, "Logitech G733")
    hs55 = _pick_first(headsets, "Corsair HS55 Wireless")
    submission = SubmitResults.model_validate(
        {
            "results": [
                {
                    "task_index": 0,
                    "text": "Gợi ý 3 tai nghe không dây.",
                    "supporting_tool_call_ids": ["search_headsets"],
                    "evidence_refs": [
                        g435.evidence_ref,
                        g733.evidence_ref,
                        hs55.evidence_ref,
                    ],
                }
            ]
        }
    )
    action = derive_final_action(submission, [record])
    assert action.answer.evidence_refs == [
        g435.evidence_ref,
        g733.evidence_ref,
        hs55.evidence_ref,
    ]


@pytest.mark.asyncio
async def test_lifecycle_events_and_benchmark_extractor_never_dump_ledger_on_empty_response_refs(
    monkeypatch,
):
    """Turn 1 searched 10 headsets; Turn 2 is general advice (ConversationResponse
    with empty evidence_refs). Neither SSE lifecycle_events nor benchmark extractor
    may dump Turn 1's 10 headsets as product cards."""
    from ai_service.infrastructure.persistence import lifecycle_events

    headsets = _load_real_headsets()
    turn1_run = uuid4()
    turn2_run = uuid4()
    conv_id = uuid4()
    record = _catalog_record(headsets, run_id=turn1_run)

    snapshot = AcceptedConversationSnapshot(
        consultation=ConsultationStateV1(),
        requirement_state=CanonicalRequirementState(),
        flexible=FlexiblePublishedState(
            conversation_id=conv_id,
            task_message_id=uuid4(),
            task_message="Tai nghe open-back là gì?",
            status="COMPLETED",
            response=ConversationResponse(
                text="Tai nghe open-back có thiết kế hở lưng giúp âm trường rộng hơn.",
                evidence_refs=[],
            ),
        ),
    )
    ledger = [record.model_dump(mode="json")]

    # Benchmark extractor
    assert (
        extract_published_product_cards(
            ledger,
            snapshot,
            answer_text=snapshot.flexible.assistant_message,
            run_id=turn2_run,
        )
        == []
    )

    # Production lifecycle_events SSE terminal event
    events: list[dict] = []

    async def append(*args):
        events.append(args[-1])

    monkeypatch.setattr(lifecycle_events, "append_run_event", append)
    await lifecycle_events.emit_terminal(
        None,
        {
            "id": turn2_run,
            "conversation_id": conv_id,
            "request_id": uuid4(),
            "status": "RUNNING",
            "base_revision": 1,
            "request_payload": {"schema_version": 2},
        },
        "COMPLETED",
        2,
        {
            "accepted_snapshot": snapshot.model_dump(mode="json"),
            "answer": snapshot.flexible.assistant_message,
            "ledger": ledger,
        },
    )
    assert events[-1]["result"]["products"] == []
