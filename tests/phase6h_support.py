"""Shared fixtures for the Phase 6H contract/validator regression tests.

Products come from the frozen benchmark catalog snapshot so tests exercise real typed
specifications (chipset, polling rate, refresh rate) instead of hand-written look-alikes.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

from ai_service.capabilities.assistant.provenance import canonical_hash
from ai_service.capabilities.assistant.react.contracts import (
    CatalogResult,
    ComparisonResult,
    CompletionRequirement,
    ProductEvidence,
    ToolCall,
    ToolContext,
    ToolName,
    ToolRecord,
    ToolResult,
)
from ai_service.capabilities.assistant.react.tools import call_hash
from ai_service.capabilities.assistant.requirements.contracts import (
    CanonicalRequirementState,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
_SNAPSHOT = json.loads(
    (REPO_ROOT / "benchmark/fixtures/catalog_snapshot.json").read_text(encoding="utf-8")
)
_ROWS = _SNAPSHOT if isinstance(_SNAPSHOT, list) else _SNAPSHOT["products"]


def snapshot_product(name_part: str) -> ProductEvidence:
    """The one snapshot product whose name contains `name_part` (case-insensitive)."""
    rows = [r for r in _ROWS if name_part.casefold() in str(r["product_name"]).casefold()]
    assert len(rows) >= 1, name_part
    row = rows[0]
    active = [v for v in row.get("variants", []) if v.get("status") == "ACTIVE"]
    prices = [v["price"] for v in active if v.get("price") is not None]
    pid = UUID(row["product_id"])
    return ProductEvidence(
        product_id=pid,
        name=row["product_name"],
        price_vnd=min(prices) if prices else None,
        in_stock=any((v.get("quantity") or 0) > 0 for v in active) if active else None,
        seo_name=row.get("seo_name"),
        brand_name=row.get("brand_name"),
        category_name=row.get("category_name"),
        specifications=row.get("specifications") or {},
        evidence_ref=f"catalog:product:{pid}:{canonical_hash(row)[:8]}",
        retrieved_at=datetime(2026, 12, 16, tzinfo=UTC),
    )


def make_context(
    message: str, tasks: list[CompletionRequirement] | None = None
) -> ToolContext:
    return ToolContext(
        account_id=uuid4(),
        conversation_id=uuid4(),
        run_id=uuid4(),
        requirements=CanonicalRequirementState(),
        catalog=[],
        catalog_ready=True,
        read_catalog_allowed=True,
        execution_allowed=True,
        task_message=message,
        completion_requirements=tasks or [CompletionRequirement(kind="ANSWER")],
    )


def catalog_record(
    ctx: ToolContext,
    products: list[ProductEvidence],
    *,
    call_id: str = "search_1",
    compare: bool = False,
    query: str = "query",
) -> ToolRecord:
    call = ToolCall(
        call_id=call_id,
        name=(ToolName.COMPARE_PRODUCTS if compare else ToolName.SEARCH_CATALOG).value,
        arguments=(
            {"product_ids": [str(p.product_id) for p in products]}
            if compare
            else {"query": query, "limit": len(products)}
        ),
    )
    payload = ComparisonResult(products=products) if compare else CatalogResult(products=products)
    return ToolRecord(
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
    )
