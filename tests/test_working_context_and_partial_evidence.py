"""Targeted regression tests for working context, observation quality,
derived turn progress, and partial evidence handling."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from uuid import uuid4

from ai_service.capabilities.assistant.react.contracts import (
    CatalogResult,
    DialogueProductRef,
    DialogueTurn,
    ProductEvidence,
    ResearchResult,
    ResearchSearchStep,
    ResearchSection,
    ToolCall,
    ToolContext,
    ToolName,
    ToolRecord,
    ToolResult,
    dialogue_product_refs,
)
from ai_service.capabilities.assistant.react.tools import call_hash
from ai_service.capabilities.assistant.requirements.contracts import (
    CanonicalRequirementState,
)
from ai_service.capabilities.web_search.research_contracts import ResearchSourceStatus
from ai_service.capabilities.web_search.source_policy import (
    OfficialSourceStatus,
    SourceTier,
)
from ai_service.infrastructure.providers.react_model import build_react_request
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
    assert len(progress["catalog_products"]) == 2
    assert progress["catalog_products"][0]["has_specs"] is False
    assert progress["catalog_products"][1]["has_specs"] is True
    assert progress["research"] == [
        {
            "call_id": "web_1",
            "status": "UNAVAILABLE",
            "missing_subjects": ["Logitech G102", "Razer Viper Mini"],
        }
    ]
    assert "verified catalog/build evidence is available" in progress["note"].casefold()

