"""Targeted regression tests for working context, observation quality,
derived turn progress, and partial evidence handling."""

from __future__ import annotations

import json
from uuid import uuid4

from ai_service.capabilities.assistant.react.contracts import (
    DialogueProductRef,
    DialogueTurn,
    ToolContext,
    ToolName,
    dialogue_product_refs,
)
from ai_service.capabilities.assistant.requirements.contracts import (
    CanonicalRequirementState,
)
from ai_service.infrastructure.providers.react_model import build_react_request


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
