"""Regression tests for empty-result negative lane, repair feedback, web quotes, and FrozenProductCatalog."""

from pathlib import Path
from uuid import UUID

import pytest
from test_react_graph import Budget
from test_react_research_tools import (
    MockSearchClient as ScopedSearchClient,
)
from test_react_research_tools import (
    MockWebPageReader as ScopedWebPageReader,
)
from test_react_tools import Catalog, context
from test_react_web_flow import MockSearchClient, MockWebPageReader

from ai_service.capabilities.assistant.react.actions import (
    ActionKind,
    FlexibleDecision,
    RepairFeedback,
)
from ai_service.capabilities.assistant.react.contracts import (
    AnswerCandidate,
    CompletionRequirement,
    ToolCall,
    ToolError,
    ToolRecord,
    ToolResult,
    WebExcerpt,
)
from ai_service.capabilities.assistant.react.outcomes import validate_final_answer
from ai_service.capabilities.assistant.react.submissions import (
    ResultSelection,
    SubmitResults,
    derive_final_action,
    resolve_result_selection,
)
from ai_service.capabilities.assistant.react.tools import (
    ToolDispatcher,
    validate_answer,
)
from ai_service.capabilities.pc_builder.application.service import (
    PCBuildApplicationService,
)
from ai_service.infrastructure.graph.flexible import build_flexible_graph


class EmptyCatalog(Catalog):
    async def search(self, query: str, limit: int, **kwargs):
        self.calls += 1
        return []


@pytest.mark.asyncio
async def test_multiple_empty_catalog_searches_auto_bind_to_insufficient_evidence():
    trusted = context()
    dispatcher = ToolDispatcher(EmptyCatalog(), PCBuildApplicationService())
    records = []
    for cid, q in (("search-1", "RTX 4060"), ("search-2", "4060")):
        call = ToolCall(call_id=cid, name="search_catalog", arguments={"query": q})
        res = await dispatcher.execute(call, trusted)
        records.append(ToolRecord(call=call, result=res))

    submission = SubmitResults.model_validate(
        {
            "results": [
                {
                    "task_index": 0,
                    "text": "Shop hiện không có RTX 4060 trong kho.",
                }
            ]
        }
    )
    action = derive_final_action(submission, records)
    assert action.outcome == "INSUFFICIENT_EVIDENCE"
    assert action.supporting_tool_call_ids == ["search-1", "search-2"]

    answer = validate_final_answer(
        action,
        [r.result for r in records if r.result],
        trusted,
        [CompletionRequirement(kind="ANSWER")],
        PCBuildApplicationService(),
    )
    assert answer.status == "UNRESOLVED"
    assert answer.outcome == "INSUFFICIENT_EVIDENCE"
    assert answer.reason == "NO_RESULTS"


def test_multiple_unavailable_calls_auto_bind_to_dependency_unavailable():
    trusted = context()
    records = [
        ToolRecord(
            call=ToolCall(call_id=cid, name="search_catalog", arguments={"query": "GPU"}),
            result=ToolResult(
                tool_call_id=cid,
                tool="search_catalog",
                input_hash="a" * 64,
                constraints_revision=trusted.requirements.revision,
                status="FAILED",
                error=ToolError.CATALOG_UNAVAILABLE,
            ),
        )
        for cid in ("fail-1", "fail-2")
    ]
    resolved, selected = resolve_result_selection(
        ResultSelection(text="Kho tạm không phản hồi"), records
    )
    assert resolved.supporting_tool_call_ids == ["fail-1", "fail-2"]
    assert len(selected) == 2

    action = derive_final_action(
        SubmitResults(results=[ResultSelection(text="Kho tạm không phản hồi")]),
        records,
    )
    assert action.outcome == "DEPENDENCY_UNAVAILABLE"


@pytest.mark.asyncio
async def test_flexible_graph_guides_empty_search_respond_into_negative_submit():
    seen_repairs: list[RepairFeedback | None] = []

    class EmptySearchModel:
        async def decide(self, message, transcript, allowed, repair, ctx=None):
            seen_repairs.append(repair)
            if not transcript:
                return FlexibleDecision(
                    action={
                        "kind": "CALL_TOOL",
                        "call": {
                            "call_id": "search-empty-1",
                            "name": "search_catalog",
                            "arguments": {"query": "RTX 4060"},
                        },
                    }
                )
            if repair is None:
                return FlexibleDecision(
                    action={
                        "kind": "RESPOND",
                        "text": "Rất tiếc, hiện tại shop không có RTX 4060.",
                    }
                )
            submission = SubmitResults(
                results=[
                    ResultSelection(
                        text="Rất tiếc, hiện tại shop không có RTX 4060.",
                    )
                ]
            )
            return FlexibleDecision(action=derive_final_action(submission, transcript))

    trusted = context()
    compiled = build_flexible_graph(
        EmptySearchModel(),
        ToolDispatcher(EmptyCatalog(), PCBuildApplicationService()),
        trusted,
        [CompletionRequirement(kind="ANSWER")],
        Budget(),
        conversation_revision=0,
    )
    result = await compiled.ainvoke({"message": "Tìm RTX 4060 còn hàng"})
    assert result["phase"] == "READY_TO_PUBLISH"
    assert result["answer"]["outcome"] == "INSUFFICIENT_EVIDENCE"
    assert result["answer"]["reason"] == "NO_RESULTS"
    assert result["answer"]["supporting_tool_call_ids"] == ["search-empty-1"]
    assert seen_repairs[2] is not None
    assert seen_repairs[2].code == "MISSING_EVIDENCE"
    assert seen_repairs[2].missing_fields == ["submit_result.calls"]
    assert seen_repairs[2].allowed_next_actions == [ActionKind.FINAL_ANSWER]


@pytest.mark.asyncio
async def test_web_excerpt_accepts_ordered_ellipsis_and_rejects_misleading_fragments():
    content = (
        "The review lists a 250 W total graphics power, up from 200 W for the RTX 4070. "
        "Testing across 1440p raster workloads shows steady gains over the prior generation. "
        "DLSS 4 Multi Frame Generation can raise displayed frame rate in supported games."
    )
    reader = MockWebPageReader(content=content)
    dispatcher = ToolDispatcher(
        Catalog(), PCBuildApplicationService(), MockSearchClient(), reader
    )
    trusted = context()
    page = await dispatcher.execute(
        ToolCall(
            call_id="read-1",
            name="read_web_page",
            arguments={"url": "https://example.com/rtx-5070"},
        ),
        trusted,
    )
    ref = page.evidence_refs[0]

    # Ordered verbatim ellipsis quote (ASCII ... and Unicode …) passes
    for sep in ("...", "…"):
        quote = (
            "The review lists a 250 W total graphics power, up from 200 W for the RTX 4070"
            f"{sep} DLSS 4 Multi Frame Generation can raise displayed frame rate in supported games"
        )
        ans = validate_answer(
            AnswerCandidate(
                text="Tóm tắt RTX 5070",
                evidence_refs=[ref],
                web_excerpts=[WebExcerpt(evidence_ref=ref, quote=quote)],
            ),
            [page],
            trusted,
            [CompletionRequirement(kind="ANSWER")],
        )
        assert ans.status == "COMPLETED"

    # Out-of-order segments rejected
    with pytest.raises(ValueError, match="Web excerpt must match selected source content"):
        validate_answer(
            AnswerCandidate(
                text="Tóm tắt",
                evidence_refs=[ref],
                web_excerpts=[
                    WebExcerpt(
                        evidence_ref=ref,
                        quote=(
                            "DLSS 4 Multi Frame Generation can raise displayed frame rate in supported games"
                            "... The review lists a 250 W total graphics power, up from 200 W for the RTX 4070"
                        ),
                    )
                ],
            ),
            [page],
            trusted,
            [CompletionRequirement(kind="ANSWER")],
        )

    # Short cherry-picked fragments rejected
    with pytest.raises(ValueError, match="Web excerpt must match selected source content"):
        validate_answer(
            AnswerCandidate(
                text="Tóm tắt",
                evidence_refs=[ref],
                web_excerpts=[WebExcerpt(evidence_ref=ref, quote="250 W... DLSS 4")],
            ),
            [page],
            trusted,
            [CompletionRequirement(kind="ANSWER")],
        )

    # Fabricated claim inside ellipsis rejected
    with pytest.raises(ValueError, match="Web excerpt must match selected source content"):
        validate_answer(
            AnswerCandidate(
                text="Tóm tắt",
                evidence_refs=[ref],
                web_excerpts=[
                    WebExcerpt(
                        evidence_ref=ref,
                        quote=(
                            "The review lists a 250 W total graphics power, up from 200 W for the RTX 4070"
                            "... Average 999 FPS at 4K Ultra"
                        ),
                    )
                ],
            ),
            [page],
            trusted,
            [CompletionRequirement(kind="ANSWER")],
        )


@pytest.mark.asyncio
async def test_flexible_graph_returns_actionable_repair_feedback_for_bad_web_quote():
    content = "The review lists a 250 W total graphics power, up from 200 W for the RTX 4070."
    reader = ScopedWebPageReader(content=content)
    seen_repairs: list[RepairFeedback | None] = []

    class BadQuoteThenFixModel:
        async def decide(self, message, transcript, allowed, repair, ctx=None):
            seen_repairs.append(repair)
            if not transcript:
                return FlexibleDecision(
                    action={
                        "kind": "CALL_TOOL",
                        "call": {
                            "call_id": "research-1",
                            "name": "research_hardware",
                            "arguments": {"model": "RTX 5070"},
                        },
                    }
                )
            ref = transcript[0].result.evidence_refs[0]
            if repair is None:
                return FlexibleDecision(
                    action={
                        "kind": "FINAL_ANSWER",
                        "answer": {
                            "text": "RTX 5070 dùng 250W.",
                            "evidence_refs": [ref],
                            "web_excerpts": [
                                {"evidence_ref": ref, "quote": "fabricated quote"}
                            ],
                        },
                    }
                )
            return FlexibleDecision(
                action={
                    "kind": "FINAL_ANSWER",
                    "answer": {
                        "text": "RTX 5070 dùng 250W.",
                        "evidence_refs": [ref],
                        "web_excerpts": [
                            {"evidence_ref": ref, "quote": content}
                        ],
                    },
                }
            )

    trusted = context()
    compiled = build_flexible_graph(
        BadQuoteThenFixModel(),
        ToolDispatcher(
            Catalog(), PCBuildApplicationService(), ScopedSearchClient(), reader
        ),
        trusted,
        [CompletionRequirement(kind="ANSWER")],
        Budget(),
        conversation_revision=0,
    )
    result = await compiled.ainvoke({"message": "RTX 5070 tiêu thụ bao nhiêu điện?"})
    assert result["phase"] == "READY_TO_PUBLISH"
    assert seen_repairs[-1] is not None
    assert seen_repairs[-1].code == "MISSING_EVIDENCE"
    assert seen_repairs[-1].missing_fields == ["submit_result.quotes_must_be_verbatim"]


@pytest.mark.asyncio
async def test_frozen_product_catalog_enforces_canonical_product_id_contract():
    from benchmark.runner.production_runtime import FrozenProductCatalog

    snapshot = Path("benchmark/fixtures/catalog_snapshot.json")
    if not snapshot.is_file():
        pytest.skip("benchmark/fixtures/catalog_snapshot.json not present")

    catalog = FrozenProductCatalog(snapshot)
    results = await catalog.search("NVMe 1TB", 5, category="SSD")
    assert len(results) >= 2
    first = results[0]
    assert first.evidence_ref.startswith(f"catalog:product:{first.product_id}:")

    # Canonical product_id succeeds with matching identity
    fetched = await catalog.get(first.product_id)
    assert fetched is not None
    assert fetched.product_id == first.product_id

    # Passing a variant_id instead of product_id returns None (never mismatches identity)
    source = catalog.by_product_id[str(first.product_id)]
    variant_id = UUID(source["variants"][0]["variant_id"])
    assert variant_id != first.product_id
    assert await catalog.get(variant_id) is None

    # Compare with variant_id produces clean PRODUCT_NOT_FOUND rejection, not crash
    dispatcher = ToolDispatcher(catalog, PCBuildApplicationService())
    res = await dispatcher.execute(
        ToolCall(
            call_id="cmp-1",
            name="compare_products",
            arguments={
                "product_ids": [str(variant_id), str(results[1].product_id)],
                "question": "So sánh 2 SSD",
            },
        ),
        context(),
    )
    assert res.status == "REJECTED"
    assert res.error == ToolError.PRODUCT_NOT_FOUND
