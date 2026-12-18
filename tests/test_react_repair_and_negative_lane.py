"""Regression tests for empty-result negative lane, repair feedback, web quotes, and FrozenProductCatalog."""

import json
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

from ai_service.application.errors import BackendUnavailableError
from ai_service.capabilities.assistant.react.action_policy import catalog_feedback
from ai_service.capabilities.assistant.react.actions import (
    ActionKind,
    FlexibleDecision,
    RepairFeedback,
)
from ai_service.capabilities.assistant.react.contracts import (
    AnswerCandidate,
    CompletionRequirement,
    ReactLimits,
    ToolCall,
    ToolError,
    ToolName,
    ToolRecord,
    ToolResult,
    WebExcerpt,
)
from ai_service.capabilities.assistant.react.evidence_requirements import (
    require_evidence,
)
from ai_service.capabilities.assistant.react.outcomes import (
    AnswerValidationError,
    validate_final_answer,
)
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
from ai_service.config.enums import RoutingMode
from ai_service.infrastructure.graph.flexible import build_flexible_graph
from ai_service.infrastructure.providers.react_model import build_react_request


class EmptyCatalog(Catalog):
    async def search(self, query: str, limit: int, **kwargs):
        self.calls += 1
        return []


@pytest.mark.asyncio
async def test_catalog_observations_and_repair_use_the_same_immutable_ledger():
    class Offline(Catalog):
        async def search(self, query, limit):
            raise BackendUnavailableError()

    ctx = context()
    message = "Tìm GPU tại shop"
    records = []
    assert "No catalog lookup" in catalog_feedback(message, records, [])
    for key, catalog, arguments in [
        ("a", EmptyCatalog(), {"query": "GPU", "brand": "A"}),
        ("b", EmptyCatalog(), {"query": "GPU", "brand": "B"}),
        ("c", Offline(), {"query": "GPU"}),
        ("d", Catalog(), {"query": "Canonical GPU"}),
    ]:
        call = ToolCall(call_id=key, name="search_catalog", arguments=arguments)
        result = await ToolDispatcher(catalog, PCBuildApplicationService()).execute(call, ctx)
        records.append(ToolRecord(call=call, result=result, origin_run_id=ctx.run_id, model_step=1))

    original = [r.model_dump_json() for r in records]
    messages, _ = build_react_request(message, records, (ToolName.SEARCH_CATALOG,), None, ctx)
    outputs = {m.tool_call_id: json.loads(m.content) for m in messages if m.type == "tool"}
    for record in records[:2]:
        output = outputs[record.call.call_id]
        assert output["status"] == "COMPLETED"
        lookup = output["result"]
        assert lookup["outcome"] == "NO_RESULTS" and lookup["returned_count"] == 0
        assert lookup["submitted_arguments"] == record.call.arguments
        assert lookup["guidance"] and lookup["products"] == []
    assert outputs["c"]["status"] == "FAILED"
    assert outputs["c"]["error"] == "CATALOG_UNAVAILABLE" and "result" not in outputs["c"]
    found = outputs["d"]["result"]
    assert "guidance" not in found
    assert found["products"][0]["evidence_ref"] == result.evidence_refs[0]
    assert "empty searches=2" in catalog_feedback(message, records[:2], [])
    assert "CATALOG_UNAVAILABLE" in catalog_feedback(message, records[2:3], [])
    hint = catalog_feedback(message, records, [])
    assert "failed=1" in hint and "No catalog refs selected" in hint
    assert catalog_feedback(message, records, result.evidence_refs) is None
    answer = AnswerCandidate(text="GPU", evidence_refs=result.evidence_refs)
    with pytest.raises(AnswerValidationError, match="Selected refs do not verify"):
        require_evidence("GPU tại shop có bao nhiêu VRAM?", ctx, [result], [answer])
    assert original == [r.model_dump_json() for r in records]


@pytest.mark.asyncio
async def test_distinct_empty_searches_remain_available_until_model_limit():
    seen = []

    class Model:
        async def decide(self, message, transcript, allowed, repair, ctx):
            assert ToolName.SEARCH_CATALOG in allowed
            seen.append(repair)
            return FlexibleDecision(action={
                "kind": "CALL_TOOL",
                "call": {
                    "call_id": f"lookup-{len(seen)}",
                    "name": "search_catalog",
                    "arguments": {"query": "second" if len(seen) == 2 else "first"},
                },
            })

    graph = build_flexible_graph(
        Model(), ToolDispatcher(EmptyCatalog(), PCBuildApplicationService()),
        context(), [CompletionRequirement(kind="ANSWER")], Budget(),
        conversation_revision=0, limits=ReactLimits(max_model_calls=4, max_repairs=0),
    )
    with pytest.raises(ValueError, match="REACT_MODEL_LIMIT"):
        await graph.ainvoke({"message": "Tìm GPU tại shop"})
    assert seen[:3] == [None] * 3
    assert seen[3].code == "TASK_INCOMPLETE"
    assert "Repeated catalog search" in seen[3].missing_fields[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "selection", ["quote_only", "explicit_conflict", "bad_quote", "stale_source"]
)
async def test_research_submission_recovers_only_authorized_quote_refs(selection):
    from ai_service.capabilities.assistant.react.control_actions import (
        normalize_control,
    )

    trusted = context()
    content = (
        "The processor supports this motherboard after the required firmware update."
    )
    dispatcher = ToolDispatcher(
        Catalog(),
        PCBuildApplicationService(),
        ScopedSearchClient(),
        ScopedWebPageReader(content=content),
    )
    call = ToolCall(
        call_id="research", name="research_hardware", arguments={"model": "RTX 4070 Super"}
    )
    result = await dispatcher.execute(call, trusted)
    ref = result.evidence_refs[0]
    record = ToolRecord(
        call=call, result=result, origin_run_id=trusted.run_id, model_step=1
    )
    arguments = {
        "quotes": [
            {
                "evidence_ref": ref,
                "quote": "Invented fact." if selection == "bad_quote" else content,
            }
        ],
        "explanation": "Kiểm tra phiên bản firmware.",
    }
    if selection == "explicit_conflict":
        arguments["refs"] = ["web:another-source"]
    if selection == "stale_source":
        record = record.model_copy(update={"origin_run_id": trusted.conversation_id})
    decision = normalize_control(
        ToolCall(
            call_id="submit", name="submit_result", arguments={"results": [arguments]}
        ),
        [record],
        "Phiên bản firmware cần thiết?",
        trusted,
    )
    recovered = decision.action.answer.evidence_refs
    if selection == "quote_only":
        assert recovered == [ref]
        assert (
            validate_final_answer(
                decision.action,
                [result],
                trusted,
                [CompletionRequirement(kind="ANSWER")],
                PCBuildApplicationService(),
            ).status
            == "COMPLETED"
        )
    else:
        assert ref not in recovered
        if selection == "explicit_conflict":
            assert recovered == ["web:another-source"]


@pytest.mark.asyncio
@pytest.mark.parametrize("near_match", [False, True])
async def test_missing_comparison_query_can_submit_grounded_negative_result(near_match):
    class PartialCatalog(Catalog):
        async def search(self, query, limit):
            if query == "RX 7600":
                return [self.product.model_copy(update={"name": "ASUS Radeon RX 7600"})]
            if near_match:
                return [
                    self.product.model_copy(
                        update={
                            "name": "ASUS RTX 4060 Ti",
                            "product_id": trusted.conversation_id,
                        }
                    )
                ]
            return []

    trusted = context()
    call = ToolCall(
        call_id="compare",
        name="compare_products",
        arguments={"queries": ["RX 7600", "RTX 4060"]},
    )
    service = PCBuildApplicationService()
    result = await ToolDispatcher(PartialCatalog(), service).execute(call, trusted)
    record = ToolRecord(
        call=call, result=result, origin_run_id=trusted.run_id, model_step=1
    )
    action = derive_final_action(
        SubmitResults(
            results=[
                ResultSelection(
                    text="Chưa tìm thấy đủ sản phẩm.",
                    supporting_tool_call_ids=["compare"],
                )
            ]
        ),
        [record],
    )
    assert action.outcome == "INSUFFICIENT_EVIDENCE"
    answer = validate_final_answer(
        action, [result], trusted, [CompletionRequirement(kind="ANSWER")], service
    )
    assert answer.status == "UNRESOLVED"


@pytest.mark.asyncio
@pytest.mark.parametrize("quote", ["từ 20 đến 25 triệu", "20 triệu"])
async def test_budget_repair_explains_quantity_evidence_and_supported_operations(quote):
    from uuid import uuid4

    from test_flexible_publication import base_snapshot

    from ai_service.capabilities.assistant.react.control_actions import (
        normalize_control,
    )
    from ai_service.capabilities.assistant.react.snapshot_publication import (
        FlexiblePublicationInput,
    )

    msg = f"Build PC với ngân sách {quote}."
    trusted = context()
    seen = []

    class Model:
        async def decide(self, message, transcript, allowed, repair, ctx):
            seen.append(ctx.requirements)
            if repair:
                hint = " ".join(repair.missing_fields)
                assert "item[0]" in hint
                assert quote in hint
                assert "20000000 VND" in hint
                assert "GTE" in hint and "EQ" in hint and "LTE" in hint
                assert "lower bound" in hint
                raise TimeoutError("Stop after inspecting budget repair")
            return normalize_control(
                ToolCall(
                    call_id="budget",
                    name="propose_requirements",
                    arguments={
                        "items": [
                            {
                                "target": "GOAL",
                                "subject": "SETUP",
                                "predicate": "budget",
                                "operator": "GTE",
                                "quote": quote,
                                "value": 20_000_000,
                                "unit": "VND",
                            }
                        ],
                    },
                ),
                transcript,
                message,
                ctx,
            )

    binding = FlexiblePublicationInput(
        accepted=base_snapshot(trusted),
        task_message_id=uuid4(),
        task_message=msg,
        request_message=msg,
    )
    graph = build_flexible_graph(
        Model(),
        ToolDispatcher(Catalog(), PCBuildApplicationService()),
        trusted,
        [],
        Budget(),
        conversation_revision=0,
        publication=binding,
    )
    with pytest.raises(TimeoutError, match="inspecting budget repair"):
        await graph.ainvoke({"message": msg})
    assert seen == [trusted.requirements, trusted.requirements]


@pytest.mark.asyncio
async def test_identical_completed_search_advises_without_blocking_valid_retry():
    class CatalogRetry(EmptyCatalog):
        async def search(self, query, limit, **kwargs):
            if self.calls:
                return await Catalog.search(self, query, limit, **kwargs)
            return await super().search(query, limit, **kwargs)

    # Empty results with the same filters confirm lack of progress. A broader
    # query must remain available, so the advisory does not spend repair budget.
    async def run(catalog, expect_hint):
        seen = []

        class Model:
            async def decide(self, message, transcript, allowed, repair, ctx):
                seen.append(repair)
                if len(transcript) == 2:
                    assert "search_catalog" in allowed
                    if expect_hint:
                        assert repair and "did not find new products" in " ".join(
                            repair.missing_fields
                        )
                    else:
                        assert repair is None
                    raise TimeoutError("Stop after lookup retry")
                return FlexibleDecision(
                    action={
                        "kind": "CALL_TOOL",
                        "call": {
                            "call_id": f"search-{len(transcript)}",
                            "name": "search_catalog",
                            "arguments": {"query": "RX 7600"},
                        },
                    }
                )

        graph = build_flexible_graph(
            Model(),
            ToolDispatcher(catalog, PCBuildApplicationService()),
            context(),
            [CompletionRequirement(kind="ANSWER")],
            Budget(),
            conversation_revision=0,
        )
        with pytest.raises(TimeoutError, match="after lookup retry"):
            await graph.ainvoke({"message": "Tìm RX 7600"})
        assert catalog.calls == 2

    await run(EmptyCatalog(), True)
    await run(CatalogRetry(), False)


@pytest.mark.asyncio
async def test_empty_lookup_cannot_prove_a_different_shop_request():
    from ai_service.capabilities.assistant.react.control_actions import (
        submission_decision,
    )

    trusted = context()
    trusted.task_message = "Shop có RTX 4080 không?"
    dispatcher = ToolDispatcher(EmptyCatalog(), PCBuildApplicationService())
    call = ToolCall(call_id="other", name="search_catalog", arguments={"query": "RTX 4060"})
    result = await dispatcher.execute(call, trusted)
    row = ToolRecord(call=call, result=result, origin_run_id=trusted.run_id)
    for ids in ([], ["other"]):
        with pytest.raises(ValueError, match="requested product"):
            submission_decision({"results": [{"explanation": "Không thấy sản phẩm", "calls": ids}]}, [row], trusted)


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


@pytest.mark.asyncio
async def test_built_explanation_rejects_hallucinated_parts_and_repairs_cleanly(
    realistic_catalog,
):
    from test_react_tools import state

    trusted = context(state())
    catalog_rows = [
        r
        for r in __import__("test_requirement_pipeline").rows(realistic_catalog)
    ]
    trusted = context(state(), catalog_rows)
    dispatcher = ToolDispatcher(Catalog(), PCBuildApplicationService())
    build_res = await dispatcher.execute(
        ToolCall(call_id="build-1", name="build_pc", arguments={}), trusted
    )
    assert build_res.result.receipt.outcome == "BUILT"
    build_ref = build_res.result.build_ref
    actual_parts = build_res.result.receipt.build.parts
    actual_cpu = actual_parts[
        __import__("ai_service.application.ports.hardware", fromlist=["ComponentCategory"]).ComponentCategory.CPU
    ].name

    # Hallucinating an unrelated CPU/GPU/mainboard fails validation with typed repair metadata
    with pytest.raises(
        AnswerValidationError, match="Build explanation references hardware not present"
    ) as exc_info:
        validate_answer(
            AnswerCandidate(
                text="unused",
                evidence_refs=build_res.evidence_refs,
                build_ref=build_ref,
                explanation={
                    "text": "Bộ PC dùng Ryzen 5 7500F + B650M cùng RTX 4070 SUPER cực mạnh.",
                    "evidence_refs": build_res.evidence_refs,
                },
            ),
            [build_res],
            trusted,
            [
                CompletionRequirement(
                    kind="BUILD", constraints_revision=trusted.requirements.revision
                )
            ],
        )
    assert exc_info.value.repair_code == "INVALID_ACTION"
    assert exc_info.value.missing_fields == [
        "submit_result.explanation_must_match_build_parts"
    ]

    actual_gpu = actual_parts[
        __import__(
            "ai_service.application.ports.hardware", fromlist=["ComponentCategory"]
        ).ComponentCategory.GPU
    ].name

    # Comparative prose naming actual slot part alongside an alternative or DDR4/DDR5 passes
    comparative = validate_answer(
        AnswerCandidate(
            text="unused",
            evidence_refs=build_res.evidence_refs,
            build_ref=build_ref,
            explanation={
                "text": (
                    f"Cấu hình sử dụng {actual_cpu} tiết kiệm hơn Ryzen 5 7500F, "
                    f"đi kèm {actual_gpu} mạnh hơn RTX 4060 và chọn DDR4 thay vì DDR5 để tối ưu ngân sách."
                ),
                "evidence_refs": build_res.evidence_refs,
            },
        ),
        [build_res],
        trusted,
        [
            CompletionRequirement(
                kind="BUILD", constraints_revision=trusted.requirements.revision
            )
        ],
    )
    assert comparative.status == "COMPLETED"

    # Naming actual build part passes cleanly
    valid = validate_answer(
        AnswerCandidate(
            text="unused",
            evidence_refs=build_res.evidence_refs,
            build_ref=build_ref,
            explanation={
                "text": f"Cấu hình sử dụng {actual_cpu} cân đối trong tầm giá.",
                "evidence_refs": build_res.evidence_refs,
            },
        ),
        [build_res],
        trusted,
        [
            CompletionRequirement(
                kind="BUILD", constraints_revision=trusted.requirements.revision
            )
        ],
    )
    assert valid.status == "COMPLETED"


@pytest.mark.asyncio
async def test_research_pc_build_falls_back_to_single_current_build_without_build_ref(
    realistic_catalog,
):
    from test_react_tools import state
    from test_requirement_pipeline import rows

    trusted = context(state(), rows(realistic_catalog))
    dispatcher = ToolDispatcher(
        Catalog(),
        PCBuildApplicationService(),
        MockSearchClient(),
        MockWebPageReader(),
    )
    build_res = await dispatcher.execute(
        ToolCall(call_id="build-1", name="build_pc", arguments={}), trusted
    )
    assert build_res.status == "COMPLETED"
    records = [
        ToolRecord(
            call=ToolCall(call_id="build-1", name="build_pc", arguments={}),
            result=build_res,
            origin_run_id=trusted.run_id,
            model_step=1,
        )
    ]

    research_res = await dispatcher.execute(
        ToolCall(
            call_id="res-build-1",
            name="research_pc_build",
            arguments={"slots": ["GPU"]},
        ),
        trusted,
        records=records,
    )
    assert research_res.status == "COMPLETED"
    assert research_res.result.build_source_ref == f"build:{build_res.result.build_ref}"

    # Still rejects if no current build or saved build exists
    no_build_res = await dispatcher.execute(
        ToolCall(
            call_id="res-build-2",
            name="research_pc_build",
            arguments={"slots": ["GPU"]},
        ),
        trusted,
        records=[],
    )
    assert no_build_res.status == "REJECTED"
    assert no_build_res.error == ToolError.PREREQUISITE_MISSING


def test_ecc_registered_ram_is_rejected_on_desktop_boards_in_optimizer_and_rule_engine():
    from ai_service.application.ports.hardware import ComponentCategory, ComponentSpec
    from ai_service.capabilities.pc_builder.optimizer import (
        calculate_power_estimate,
        check_compatibility_status,
    )
    from ai_service.capabilities.pc_builder.schemas import (
        CompatibilityStatus,
        UseCaseProfile,
    )
    from ai_service.infrastructure.hardware import LocalHardwareRuleEngine

    cpu = ComponentSpec(
        id=UUID("11111111-1111-4111-8111-111111111111"),
        name="Intel Core i5 14400F",
        category=ComponentCategory.CPU,
        price=4_000_000,
        socket="LGA1700",
        tdp_watts=65,
        supported_ram_types=["DDR4", "DDR5"],
    )
    mb_desktop = ComponentSpec(
        id=UUID("22222222-2222-4222-8222-222222222222"),
        name="ASUS PRIME B760M-F D4",
        category=ComponentCategory.MAINBOARD,
        price=2_500_000,
        socket="LGA1700",
        ram_type="DDR4",
        form_factor="Micro-ATX",
        ram_slots=2,
        m2_slots=2,
    )
    ram_rdimm = ComponentSpec(
        id=UUID("33333333-3333-4333-8333-333333333333"),
        name="RAM Samsung 16GB DDR4 2133MHz ECC Registered",
        category=ComponentCategory.RAM,
        price=900_000,
        ram_type="DDR4",
        capacity_gb=16,
        kit_modules=1,
        extra_specs={"form": "desktop", "ram_type": "DDR4"},
    )
    gpu = ComponentSpec(
        id=UUID("44444444-4444-4444-8444-444444444444"),
        name="RTX 5060 8GB",
        category=ComponentCategory.GPU,
        price=10_000_000,
        tdp_watts=150,
        gpu_length_mm=220,
    )
    psu = ComponentSpec(
        id=UUID("55555555-5555-4555-8555-555555555555"),
        name="PSU 650W",
        category=ComponentCategory.PSU,
        price=1_500_000,
        wattage=650,
    )
    case = ComponentSpec(
        id=UUID("66666666-6666-4666-8666-666666666666"),
        name="Case mATX",
        category=ComponentCategory.CASE,
        price=800_000,
        supported_form_factors=["Micro-ATX"],
        max_gpu_length_mm=300,
        max_cooler_height_mm=160,
    )
    cooler = ComponentSpec(
        id=UUID("77777777-7777-4777-8777-777777777777"),
        name="Air Cooler",
        category=ComponentCategory.COOLER,
        price=500_000,
        supported_sockets=["LGA1700", "LGA3647"],
        cooler_height_mm=150,
        tdp_watts=150,
    )
    storage = ComponentSpec(
        id=UUID("88888888-8888-4888-8888-888888888888"),
        name="SSD 512GB",
        category=ComponentCategory.STORAGE,
        price=1_000_000,
        capacity_gb=512,
        interface="SATA",
    )

    desktop_parts = {
        ComponentCategory.CPU: cpu,
        ComponentCategory.MAINBOARD: mb_desktop,
        ComponentCategory.RAM: ram_rdimm,
        ComponentCategory.GPU: gpu,
        ComponentCategory.PSU: psu,
        ComponentCategory.CASE: case,
        ComponentCategory.COOLER: cooler,
        ComponentCategory.STORAGE: storage,
    }
    power = calculate_power_estimate(desktop_parts, UseCaseProfile.GAMING_1440P)
    assert (
        check_compatibility_status(desktop_parts, power.minimum_capacity_watts)
        == CompatibilityStatus.INCOMPATIBLE
    )

    report = LocalHardwareRuleEngine().check_compatibility([cpu, mb_desktop, ram_rdimm])
    assert not report.is_compatible
    assert any(issue.category == "RAM_TYPE_MISMATCH" for issue in report.issues)

    # Server / workstation RDIMM platform accepts RDIMM
    xeon = cpu.model_copy(update={"name": "Intel Xeon Silver 4210", "socket": "LGA3647"})
    c621 = mb_desktop.model_copy(
        update={"name": "ASUS WS C621E SAGE Server", "socket": "LGA3647"}
    )
    server_parts = desktop_parts | {
        ComponentCategory.CPU: xeon,
        ComponentCategory.MAINBOARD: c621,
    }
    assert (
        check_compatibility_status(server_parts, power.minimum_capacity_watts)
        == CompatibilityStatus.COMPATIBLE
    )


def test_pareto_pruning_never_lets_rdimm_dominate_udimm_and_optimizer_passes_verify_receipt():
    from ai_service.application.ports.hardware import ComponentCategory, ComponentSpec
    from ai_service.capabilities.pc_builder.pruning import dominates
    from ai_service.capabilities.pc_builder.schemas import (
        BuildObjective,
        UseCaseProfile,
    )

    udimm = ComponentSpec(
        id=UUID("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaa1"),
        name="TLZGD48G3200HC16F01 DDR4 16GB",
        category=ComponentCategory.RAM,
        price=1_100_000,
        ram_type="DDR4",
        capacity_gb=16,
        kit_modules=1,
        speed_mhz=3200,
    )
    cheaper_rdimm = ComponentSpec(
        id=UUID("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaa2"),
        name="RAM Samsung 16GB DDR4 2133MHz ECC Registered",
        category=ComponentCategory.RAM,
        price=900_000,
        ram_type="DDR4",
        capacity_gb=16,
        kit_modules=1,
        speed_mhz=2133,
    )
    assert not dominates(
        cheaper_rdimm, udimm, UseCaseProfile.GAMING_1440P, BuildObjective.PERFORMANCE
    )

    snapshot = Path("benchmark/fixtures/catalog_snapshot.json")
    if snapshot.is_file():
        from test_build_objective_flow import _state_with_objective

        from ai_service.capabilities.assistant.requirements.build import (
            optimize_requirements,
            verify_receipt,
        )
        from ai_service.capabilities.pc_builder.compatibility import (
            is_registered_ecc_ram,
        )
        from benchmark.runner.production_runtime import FrozenProductCatalog

        cat = FrozenProductCatalog(snapshot)
        st = _state_with_objective("PERFORMANCE", budget=30_000_000)
        receipt = optimize_requirements(st, cat.rows, PCBuildApplicationService())
        assert receipt.outcome == "BUILT"
        assert receipt.build is not None
        assert not is_registered_ecc_ram(receipt.build.parts[ComponentCategory.RAM])
        report = verify_receipt(st, receipt, cat.rows)
        assert report is not None and report.hard_satisfied


def test_budget_accepts_lte_and_eq_in_domain_without_keyword_regex(realistic_catalog):
    from uuid import uuid4

    from test_requirement_pipeline import rows

    from ai_service.capabilities.assistant.react.control_actions import (
        normalize_control,
    )
    from ai_service.capabilities.assistant.requirements.build import (
        optimize_requirements,
        verify_receipt,
    )
    from ai_service.capabilities.assistant.requirements.compiler import (
        compile_requirements,
    )
    from ai_service.capabilities.assistant.requirements.contracts import (
        CanonicalRequirementState,
        Evidence,
        QuantityValue,
        Requirement,
        TextValue,
    )
    from ai_service.capabilities.assistant.requirements.diagnostics import (
        CompilationReason,
        CompilationStatus,
    )
    from ai_service.capabilities.assistant.requirements.publication import (
        public_projection,
    )

    # Omitting operator on SETUP.budget defaults to LTE without inspecting quote prose
    call_omitted = ToolCall(
        call_id="prop-1",
        name="propose_requirements",
        arguments={
            "items": [
                {
                    "subject": "SETUP",
                    "predicate": "budget",
                    "target": "GOAL",
                    "strength": "HARD",
                    "value": 30_000_000,
                    "unit": "VND",
                    "quote": "tầm 30 triệu",
                }
            ]
        },
    )
    decision = normalize_control(call_omitted, [], "Build PC tầm 30 triệu")
    assert decision.action.draft.items[0].operator == "LTE"

    # Explicit EQ on SETUP.budget is accepted by compiler, optimizer, verifier, and projection
    catalog = rows(realistic_catalog)
    ev = Evidence(message_id=uuid4(), start=0, end=12, quote="tầm 30 triệu")
    g_budget = Requirement(
        id=uuid4(),
        subject="SETUP",
        predicate="budget",
        operator="EQ",
        value=QuantityValue(amount=30_000_000, unit="VND"),
        strength="HARD",
        evidence=ev,
    )
    g_uc = Requirement(
        id=uuid4(),
        subject="WORKLOAD",
        predicate="use_case",
        operator="EQ",
        value=TextValue(text="GAMING_1440P"),
        strength="HARD",
        evidence=ev,
    )
    st = CanonicalRequirementState(goals={g_budget.id: g_budget, g_uc.id: g_uc})
    compiled = compile_requirements(st, catalog)
    assert compiled.ready
    assert compiled.optimizer_input is not None
    assert compiled.optimizer_input.constraints.target_budget_vnd.value == 30_000_000

    receipt = optimize_requirements(st, catalog, PCBuildApplicationService())
    assert receipt.outcome == "BUILT"
    report = verify_receipt(st, receipt, catalog)
    assert report is not None and report.hard_satisfied
    consultation, _ = public_projection(st, receipt, None)
    assert consultation.constraints.target_budget_vnd.value == 30_000_000

    # GTE on SETUP.budget remains unsupported
    g_floor = g_budget.model_copy(update={"id": uuid4(), "operator": "GTE"})
    compiled_floor = compile_requirements(
        CanonicalRequirementState(goals={g_floor.id: g_floor, g_uc.id: g_uc}),
        catalog,
    )
    assert not compiled_floor.ready
    assert any(
        m.status == CompilationStatus.UNSUPPORTED
        and m.reason == CompilationReason.SUBJECT_PREDICATE_NOT_SUPPORTED
        for m in compiled_floor.mapping
    )


@pytest.mark.asyncio
async def test_plain_respond_after_research_forces_submit_result_with_citations():
    from uuid import uuid4

    from agent_task_proposals import WithTaskProposals
    from test_flexible_publication import base_snapshot
    from test_flexible_registration_graph import Extractor, Products
    from test_react_research_tools import (
        MockSearchClient as ScopedSearchClient,
    )
    from test_react_research_tools import (
        MockWebPageReader as ScopedWebPageReader,
    )

    from ai_service.capabilities.assistant.react.snapshot_publication import (
        FlexiblePublicationInput,
    )

    content = "The review lists a 250 W total graphics power for RTX 5070."
    reader = ScopedWebPageReader(content=content)
    seen_repairs: list[RepairFeedback | None] = []

    class ResearchThenRespondModel:
        async def decide(self, message, transcript, allowed, repair, ctx=None):
            seen_repairs.append(repair)
            if not transcript:
                return FlexibleDecision(
                    action={
                        "kind": "CALL_TOOL",
                        "call": {
                            "call_id": "res-1",
                            "name": "research_hardware",
                            "arguments": {"model": "RTX 5070"},
                        },
                    }
                )
            if repair is None:
                return FlexibleDecision(
                    action={
                        "kind": "RESPOND",
                        "text": "RTX 5070 tiêu thụ khoảng 250W theo GamersNexus.",
                    }
                )
            ref = transcript[0].result.evidence_refs[0]
            return FlexibleDecision(
                action={
                    "kind": "FINAL_ANSWER",
                    "answer": {
                        "text": "RTX 5070 có TGP 250 W.",
                        "evidence_refs": [ref],
                        "web_excerpts": [{"evidence_ref": ref, "quote": content}],
                    },
                }
            )

    trusted = context()
    products = Products()
    question = "RTX 5070 tiêu thụ bao nhiêu điện?"
    compiled = build_flexible_graph(
        WithTaskProposals(ResearchThenRespondModel(), Extractor([])),
        ToolDispatcher(
            products, PCBuildApplicationService(), ScopedSearchClient(), reader
        ),
        trusted,
        [],
        Budget(),
        conversation_revision=0,
        task_catalog=products,
        publication=FlexiblePublicationInput(
            accepted=base_snapshot(trusted),
            task_message_id=uuid4(),
            task_message=question,
            request_message=question,
        ),
    )
    result = await compiled.ainvoke({"message": question})
    assert result["phase"] == "READY_TO_PUBLISH"
    assert seen_repairs[-1] is not None
    assert seen_repairs[-1].allowed_next_actions == [ActionKind.FINAL_ANSWER]
    assert "Nguồn tham khảo:" in result["answer"]["text"]
    assert "https://" in result["answer"]["text"]


@pytest.mark.asyncio
async def test_answer_validation_error_carries_typed_repair_metadata_without_string_map():
    from ai_service.infrastructure.graph import flexible_loop

    assert not hasattr(flexible_loop, "_FINAL_ANSWER_REPAIR_MAP")
    assert not hasattr(flexible_loop, "_final_answer_repair")

    content = "RTX 5070 lists 250 W TGP."
    reader = MockWebPageReader(content=content)
    dispatcher = ToolDispatcher(
        Catalog(), PCBuildApplicationService(), MockSearchClient(), reader
    )
    trusted = context()
    page = await dispatcher.execute(
        ToolCall(
            call_id="read-typed-1",
            name="read_web_page",
            arguments={"url": "https://example.com/rtx-5070"},
        ),
        trusted,
    )
    ref = page.evidence_refs[0]

    with pytest.raises(AnswerValidationError) as bad_quote:
        validate_answer(
            AnswerCandidate(
                text="RTX 5070",
                evidence_refs=[ref],
                web_excerpts=[WebExcerpt(evidence_ref=ref, quote="not in page")],
            ),
            [page],
            trusted,
            [CompletionRequirement(kind="ANSWER")],
        )
    assert bad_quote.value.repair_code == "MISSING_EVIDENCE"
    assert bad_quote.value.missing_fields == ["submit_result.quotes_must_be_verbatim"]

    with pytest.raises(AnswerValidationError) as url_in_text:
        validate_answer(
            AnswerCandidate(
                text="Xem thêm tại https://example.com/rtx-5070",
                evidence_refs=[ref],
                web_excerpts=[WebExcerpt(evidence_ref=ref, quote=content)],
            ),
            [page],
            trusted,
            [CompletionRequirement(kind="ANSWER")],
        )
    assert url_in_text.value.repair_code == "INVALID_ACTION"
    assert url_in_text.value.missing_fields == ["remove_urls_from_text"]


def test_structured_dimm_type_takes_precedence_over_name_heuristics():
    from ai_service.application.ports.hardware import ComponentCategory, ComponentSpec
    from ai_service.capabilities.pc_builder.compatibility import (
        check_ram_ecc_compatibility,
        is_registered_ecc_ram,
    )
    from ai_service.capabilities.pc_builder.schemas import CompatibilityStatus

    cpu_desktop = ComponentSpec(
        id=UUID("11111111-1111-4111-8111-111111111112"),
        name="Intel Core i5 14400F",
        category=ComponentCategory.CPU,
        price=4_000_000,
        socket="LGA1700",
    )
    cpu_rdimm = ComponentSpec(
        id=UUID("11111111-1111-4111-8111-111111111113"),
        name="Workstation CPU",
        category=ComponentCategory.CPU,
        price=12_000_000,
        socket="LGA4677",
        extra_specs={"supported_dimm_types": ["RDIMM"]},
    )
    mb_udimm = ComponentSpec(
        id=UUID("22222222-2222-4222-8222-222222222223"),
        name="ASUS PRIME B760M-F D4",
        category=ComponentCategory.MAINBOARD,
        price=2_500_000,
        socket="LGA1700",
        ram_type="DDR4",
        extra_specs={"supported_dimm_types": ["UDIMM"]},
    )
    mb_rdimm = ComponentSpec(
        id=UUID("22222222-2222-4222-8222-222222222224"),
        name="Custom Board",
        category=ComponentCategory.MAINBOARD,
        price=7_500_000,
        socket="LGA4677",
        ram_type="DDR4",
        extra_specs={"supported_dimm_types": ["RDIMM"]},
    )
    # Clean product name, but structured dimm_type=RDIMM -> rejected on UDIMM board, accepted on RDIMM platform
    ram_structured_rdimm = ComponentSpec(
        id=UUID("33333333-3333-4333-8333-333333333334"),
        name="Samsung 16GB DDR4 3200MHz",
        category=ComponentCategory.RAM,
        price=900_000,
        ram_type="DDR4",
        extra_specs={"dimm_type": "RDIMM"},
    )
    assert ram_structured_rdimm.dimm_type == "RDIMM"
    assert mb_udimm.supported_dimm_types == ["UDIMM"]
    assert is_registered_ecc_ram(ram_structured_rdimm)
    assert (
        check_ram_ecc_compatibility(mb_udimm, ram_structured_rdimm, cpu_desktop)
        == CompatibilityStatus.INCOMPATIBLE
    )
    assert (
        check_ram_ecc_compatibility(mb_rdimm, ram_structured_rdimm, cpu_desktop)
        == CompatibilityStatus.INCOMPATIBLE
    )
    assert (
        check_ram_ecc_compatibility(mb_rdimm, ram_structured_rdimm, cpu_rdimm)
        == CompatibilityStatus.COMPATIBLE
    )

    # Noisy product name, but structured dimm_type=UDIMM -> structured metadata wins
    ram_structured_udimm = ComponentSpec(
        id=UUID("33333333-3333-4333-8333-333333333335"),
        name="Kingston Fury Registered Edition 16GB DDR4",
        category=ComponentCategory.RAM,
        price=1_000_000,
        ram_type="DDR4",
        extra_specs={"dimm_type": "UDIMM"},
    )
    assert not is_registered_ecc_ram(ram_structured_udimm)
    assert (
        check_ram_ecc_compatibility(mb_udimm, ram_structured_udimm, cpu_desktop)
        == CompatibilityStatus.COMPATIBLE
    )
    assert (
        check_ram_ecc_compatibility(mb_rdimm, ram_structured_udimm, cpu_rdimm)
        == CompatibilityStatus.INCOMPATIBLE
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "rejected_action",
    ["submit", "agent_proposal", "user_proposal", "user_proposal_then_submit"],
)
async def test_canonical_build_fallback_recovers_on_repair_exhaustion_only_with_built_outcome(
    realistic_catalog,
    rejected_action,
):
    from uuid import uuid4

    from test_flexible_publication import base_snapshot
    from test_requirement_pipeline import rows
    from test_turn_routing import Router

    from ai_service.capabilities.assistant.react.action_policy import (
        ActionPolicyConfig,
        RequestIntent,
        RouteClause,
        TurnRoute,
    )
    from ai_service.capabilities.assistant.react.contracts import ReactLimits
    from ai_service.capabilities.assistant.react.control_actions import (
        normalize_control,
    )
    from ai_service.capabilities.assistant.react.snapshot_publication import (
        FlexiblePublicationInput,
    )

    # The build exists because the user's quoted requirements were admitted under an anchored
    # BUILD clause of the validated route; nothing builds from standing state or a fixed task.
    trusted = context(None, rows(realistic_catalog))
    msg = "Build giúp mình bộ PC gaming 1440p ngân sách 30 triệu"
    router = Router(
        TurnRoute(
            clauses=[RouteClause(kind=RequestIntent.BUILD, quote=msg)],
            slots=[],
            sources=[],
            mutation_intent=True,
            requires_clarification=False,
        )
    )

    class AlwaysBadAfterBuildModel:
        def __init__(self) -> None:
            self.steps = 0
            self.proposed = False

        async def decide(self, message, transcript, allowed, repair, ctx=None):
            self.steps += 1
            if not transcript:
                return normalize_control(
                    ToolCall(
                        call_id="valid-proposal",
                        name="propose_requirements",
                        arguments={
                            "items": [
                                {
                                    "subject": "SETUP",
                                    "predicate": "budget",
                                    "target": "GOAL",
                                    "operator": "LTE",
                                    "value": 30_000_000,
                                    "unit": "VND",
                                    "quote": "30 triệu",
                                },
                                {
                                    "subject": "WORKLOAD",
                                    "predicate": "use_case",
                                    "target": "GOAL",
                                    "value": "GAMING_1440P",
                                    "quote": "gaming 1440p",
                                },
                            ]
                        },
                    ),
                    [],
                    message,
                    ctx,
                )
            build_result = transcript[0].result
            if rejected_action in {"agent_proposal", "user_proposal"} or (
                rejected_action == "user_proposal_then_submit" and not self.proposed
            ):
                self.proposed = True
                return normalize_control(
                    ToolCall(
                        call_id=f"invalid-proposal-{self.steps}",
                        name="propose_requirements",
                        arguments={
                            "source_text": "Thử gaming 1440p"
                            if rejected_action == "agent_proposal"
                            else None,
                            "items": [
                                {
                                    "subject": "WORKLOAD",
                                    "predicate": "use_case",
                                    "target": "GOAL",
                                    "value": "INVALID_PROFILE",
                                    "quote": "gaming 1440p",
                                }
                            ]
                        },
                    ),
                    [],
                    message,
                    ctx,
                )
            # Two conversational responses and a hallucinated explanation exhaust repair.
            if rejected_action == "submit" and self.steps <= 3:
                return FlexibleDecision(
                    action={"kind": "RESPOND", "text": "Cấu hình đã sẵn sàng."}
                )
            return FlexibleDecision(
                action={
                    "kind": "FINAL_ANSWER",
                    "outcome": "BUILT",
                    "answer": {
                        "text": "BUILT",
                        "evidence_refs": list(build_result.evidence_refs),
                        "build_ref": str(build_result.result.build_ref),
                        "explanation": (
                            {
                                "text": "Bộ PC dùng Ryzen 5 7500F cùng RTX 4070 SUPER.",
                                "evidence_refs": list(build_result.evidence_refs),
                            }
                            if rejected_action == "submit" else None
                        ),
                    },
                    "supporting_tool_call_ids": ["build"],
                }
            )

    compiled = build_flexible_graph(
        AlwaysBadAfterBuildModel(),
        ToolDispatcher(Catalog(), PCBuildApplicationService()),
        trusted,
        [],
        Budget(),
        conversation_revision=0,
        limits=ReactLimits(max_repairs=2),
        publication=FlexiblePublicationInput(
            accepted=base_snapshot(trusted),
            task_message_id=uuid4(),
            task_message=msg,
            request_message=msg,
        ),
        task_catalog=Catalog(),
        router=router,
        action_policy=ActionPolicyConfig(
            routing_mode=RoutingMode.LLM, routing_recovery=True
        ),
    )
    if rejected_action in {"user_proposal", "user_proposal_then_submit"}:
        with pytest.raises(ValueError, match="REACT_VALIDATION_EXHAUSTED"):
            await compiled.ainvoke({"message": msg})
        return
    result = await compiled.ainvoke({"message": msg})
    assert result["phase"] == "READY_TO_PUBLISH"
    assert result["answer"]["outcome"] == "BUILT"
    assert "Ryzen 5 7500F" not in result["answer"]["text"]
    assert "RTX 4070 SUPER" not in result["answer"]["text"]
    assert result["answer"]["evidence_refs"]
    assert result.get("accepted_snapshot") is not None
    assert result["accepted_snapshot"]["public_build"] is not None

    # Without a verified BUILT outcome (e.g., ANSWER task never satisfied), repair exhaustion must still raise
    class AlwaysRespondModel:
        async def decide(self, message, transcript, allowed, repair, ctx=None):
            return FlexibleDecision(
                action={"kind": "RESPOND", "text": "Không cần tool."}
            )

    compiled_no_build = build_flexible_graph(
        AlwaysRespondModel(),
        ToolDispatcher(Catalog(), PCBuildApplicationService()),
        context(),
        [CompletionRequirement(kind="ANSWER")],
        Budget(),
        conversation_revision=0,
        limits=ReactLimits(max_repairs=2),
    )
    with pytest.raises(ValueError, match="REACT_VALIDATION_EXHAUSTED"):
        await compiled_no_build.ainvoke({"message": "So sánh CPU"})


@pytest.mark.asyncio
async def test_unreadable_research_hardware_blocks_plain_respond_on_open_question():
    from uuid import uuid4

    from agent_task_proposals import WithTaskProposals
    from test_flexible_publication import base_snapshot
    from test_flexible_registration_graph import Extractor, Products

    from ai_service.application.ports.web_search import WebSearchResult
    from ai_service.capabilities.assistant.react.snapshot_publication import (
        FlexiblePublicationInput,
    )

    class EmptySearchClient:
        async def search(self, query):
            return WebSearchResult(query=query.query, category=query.category, items=[])

    seen_repairs: list[RepairFeedback | None] = []

    class ResearchNoResultsThenRespondModel:
        async def decide(self, message, transcript, allowed, repair, ctx=None):
            seen_repairs.append(repair)
            if not transcript:
                return FlexibleDecision(
                    action={
                        "kind": "CALL_TOOL",
                        "call": {
                            "call_id": "res-rtx-5070",
                            "name": "research_hardware",
                            "arguments": {"model": "RTX 5070"},
                        },
                    }
                )
            if repair is None:
                return FlexibleDecision(
                    action={
                        "kind": "RESPOND",
                        "text": "Hiện tại NVIDIA chưa công bố RTX 5070.",
                    }
                )
            submission = SubmitResults(
                results=[
                    ResultSelection(
                        text="Chưa đọc được nguồn web chính thức cho RTX 5070.",
                    )
                ]
            )
            return FlexibleDecision(action=derive_final_action(submission, transcript))

    trusted = context()
    products = Products()
    question = "RTX 5070 tiêu thụ bao nhiêu điện và cần nguồn bao nhiêu W?"
    compiled = build_flexible_graph(
        WithTaskProposals(ResearchNoResultsThenRespondModel(), Extractor([])),
        ToolDispatcher(
            products,
            PCBuildApplicationService(),
            EmptySearchClient(),
            ScopedWebPageReader(content="unused"),
        ),
        trusted,
        [],
        Budget(),
        conversation_revision=0,
        task_catalog=products,
        publication=FlexiblePublicationInput(
            accepted=base_snapshot(trusted),
            task_message_id=uuid4(),
            task_message=question,
            request_message=question,
        ),
    )
    result = await compiled.ainvoke({"message": question})
    assert result["phase"] == "READY_TO_PUBLISH"
    assert seen_repairs[-1] is not None
    assert seen_repairs[-1].code == "MISSING_EVIDENCE"
    assert seen_repairs[-1].missing_fields == ["submit_result.calls"]
    assert seen_repairs[-1].allowed_next_actions == [ActionKind.FINAL_ANSWER]
    assert result["answer"]["outcome"] == "INSUFFICIENT_EVIDENCE"
    assert result["answer"]["supporting_tool_call_ids"] == ["res-rtx-5070"]


@pytest.mark.asyncio
async def test_identity_semantics_required_repairs_internally_instead_of_empty_waiting_input():
    from uuid import uuid4

    from test_flexible_publication import base_snapshot
    from test_turn_routing import Router

    from ai_service.capabilities.assistant.react.action_policy import (
        ActionPolicyConfig,
        RequestIntent,
        RouteClause,
        TurnRoute,
    )
    from ai_service.capabilities.assistant.react.control_actions import (
        normalize_control,
    )
    from ai_service.capabilities.assistant.react.snapshot_publication import (
        FlexiblePublicationInput,
    )

    seen_repairs: list[RepairFeedback | None] = []
    proposal_calls = 0
    msg = "Build giúp mình bộ PC văn phòng tầm 15 triệu, không cần card rời"

    class BadIdentityThenFixedProposalModel:
        async def decide(self, message, transcript, allowed, repair, ctx=None):
            nonlocal proposal_calls
            seen_repairs.append(repair)
            proposal_calls += 1
            if proposal_calls == 1:
                return normalize_control(
                    ToolCall(
                        call_id="prop-bad-1",
                        name="propose_requirements",
                        arguments={
                            "items": [
                                {
                                    "target": "GOAL",
                                    "operation": "SET",
                                    "subject": "SETUP",
                                    "predicate": "budget",
                                    "operator": "LTE",
                                    "strength": "HARD",
                                    "value": 15_000_000,
                                    "unit": "VND",
                                    "quote": "tầm 15 triệu",
                                },
                                {
                                    "target": "GOAL",
                                    "operation": "SET",
                                    "subject": "WORKLOAD",
                                    "predicate": "use_case",
                                    "operator": "EQ",
                                    "strength": "HARD",
                                    "value": "OFFICE_BUDGET",
                                    "quote": "PC văn phòng",
                                },
                                {
                                    "target": "REQUIREMENT",
                                    "operation": "SET",
                                    "subject": "GPU",
                                    "predicate": "identity",
                                    "operator": "NEQ",
                                    "strength": "SOFT",
                                    "value": "không cần card rời",
                                    "quote": "không cần card rời",
                                },
                            ]
                        },
                    ),
                    [],
                    msg,
                )
            if proposal_calls == 2:
                return normalize_control(
                    ToolCall(
                        call_id="prop-good-2",
                        name="propose_requirements",
                        arguments={
                            "items": [
                                {
                                    "target": "GOAL",
                                    "operation": "SET",
                                    "subject": "SETUP",
                                    "predicate": "budget",
                                    "operator": "LTE",
                                    "strength": "HARD",
                                    "value": 15_000_000,
                                    "unit": "VND",
                                    "quote": "tầm 15 triệu",
                                },
                                {
                                    "target": "GOAL",
                                    "operation": "SET",
                                    "subject": "WORKLOAD",
                                    "predicate": "use_case",
                                    "operator": "EQ",
                                    "strength": "HARD",
                                    "value": "OFFICE_BUDGET",
                                    "quote": "PC văn phòng",
                                },
                            ]
                        },
                    ),
                    [],
                    msg,
                )
            return FlexibleDecision(
                action={
                    "kind": "RESPOND",
                    "text": "Mình đã ghi nhận cấu hình văn phòng tầm 15 triệu.",
                }
            )

    trusted = context()
    compiled = build_flexible_graph(
        BadIdentityThenFixedProposalModel(),
        ToolDispatcher(Catalog(), PCBuildApplicationService()),
        trusted,
        [],
        Budget(),
        conversation_revision=0,
        publication=FlexiblePublicationInput(
            accepted=base_snapshot(trusted),
            task_message_id=uuid4(),
            task_message=msg,
            request_message=msg,
        ),
        # The model's quoted requirements are only repaired (rather than staged for
        # confirmation) when an anchored BUILD clause of the route admits them directly.
        router=Router(
            TurnRoute(
                clauses=[RouteClause(kind=RequestIntent.BUILD, quote=msg)],
                slots=[],
                sources=[],
                mutation_intent=True,
                requires_clarification=False,
            )
        ),
        action_policy=ActionPolicyConfig(
            routing_mode=RoutingMode.LLM, routing_recovery=True
        ),
    )
    result = await compiled.ainvoke({"message": msg})
    assert result["phase"] == "READY_TO_PUBLISH"
    assert not result.get("pending_draft")
    assert seen_repairs[1] is not None
    assert seen_repairs[1].code == "INVALID_ACTION"
    assert any("propose_requirements" in hint for hint in seen_repairs[1].missing_fields)


def test_waiting_unit_message_includes_budget_prompt_when_budget_is_missing():
    from uuid import uuid4

    from ai_service.capabilities.assistant.react.waiting_publication import (
        _format_pending_resolution_message,
    )
    from ai_service.capabilities.assistant.requirements.contracts import (
        CanonicalRequirementState,
        QuantityValue,
    )
    from ai_service.capabilities.assistant.requirements.resolver import (
        DraftItem,
        RequirementDraft,
        resolve_draft,
    )
    from ai_service.capabilities.assistant.requirements.units import (
        UnresolvedQuantityValue,
    )

    msg = "Ráp PC có ổ cứng 1 và RAM 16"
    draft_no_budget = RequirementDraft(
        items=[
            DraftItem(
                subject="STORAGE",
                predicate="capacity",
                value=UnresolvedQuantityValue(amount=1),
                start=10,
                end=18,
            )
        ]
    )
    res_no_budget = resolve_draft(
        draft_no_budget,
        message_id=uuid4(),
        message=msg,
        state=CanonicalRequirementState(),
        catalog=[],
    )
    rendered_no_budget = _format_pending_resolution_message(
        res_no_budget, state=CanonicalRequirementState()
    )
    assert "ngân sách" in rendered_no_budget

    msg_with_budget = "Ráp PC 20 triệu có ổ cứng 1"
    draft_with_budget = RequirementDraft(
        items=[
            DraftItem(
                target="GOAL",
                subject="SETUP",
                predicate="budget",
                operator="LTE",
                value=QuantityValue(amount=20_000_000, unit="VND"),
                start=7,
                end=15,
            ),
            DraftItem(
                subject="STORAGE",
                predicate="capacity",
                value=UnresolvedQuantityValue(amount=1),
                start=19,
                end=27,
            ),
        ]
    )
    res_with_budget = resolve_draft(
        draft_with_budget,
        message_id=uuid4(),
        message=msg_with_budget,
        state=CanonicalRequirementState(),
        catalog=[],
    )
    rendered_with_budget = _format_pending_resolution_message(
        res_with_budget, state=CanonicalRequirementState()
    )
    assert "ngân sách" not in rendered_with_budget



@pytest.mark.asyncio
async def test_build_research_must_belong_to_the_submitted_build_ref(realistic_catalog):
    from test_react_tools import state
    from test_requirement_pipeline import rows

    from ai_service.application.ports.hardware import ComponentCategory
    from ai_service.application.ports.web_search import (
        WebSearchItem,
        WebSearchResult,
    )

    class SearchSelectedGpu(MockSearchClient):
        """Returns a review of whichever GPU the build selected (set once the build exists)."""

        gpu = ""

        async def search(self, query):
            # Each research stage only accepts pages from its own source domains.
            domain = query.target_domains[0] if query.target_domains else "example.com"
            return WebSearchResult(
                query=query.query,
                category=query.category,
                items=[
                    WebSearchItem(
                        title=f"{self.gpu} benchmark review",
                        url=f"https://{domain}/reviews/selected-gpu",
                        snippet=f"Detailed FPS benchmark for the {self.gpu} at 1440p.",
                    )
                ],
                total_results=1,
            )

    trusted = context(state(), rows(realistic_catalog))
    search = SearchSelectedGpu()
    dispatcher = ToolDispatcher(
        Catalog(),
        PCBuildApplicationService(),
        search,
        MockWebPageReader(),
    )
    build_res = await dispatcher.execute(
        ToolCall(call_id="build-1", name="build_pc", arguments={}), trusted
    )
    build_ref = build_res.result.build_ref
    # The mock page must be about the part the build selected, or the research is rightly empty.
    search.gpu = build_res.result.receipt.build.parts[ComponentCategory.GPU].name
    dispatcher.reader.content = (
        f"# {search.gpu} Review\n\n{search.gpu} averages 72 FPS at 1440p very high.\n"
    )
    records = [
        ToolRecord(
            call=ToolCall(call_id="build-1", name="build_pc", arguments={}),
            result=build_res,
            origin_run_id=trusted.run_id,
            model_step=1,
        )
    ]
    research_res = await dispatcher.execute(
        ToolCall(
            call_id="res-1",
            name="research_pc_build",
            arguments={"build_ref": str(build_ref), "slots": ["GPU"]},
        ),
        trusted,
        records=records,
    )
    assert research_res.status == "COMPLETED"
    assert research_res.evidence_refs, "fixture must produce citable research pages"
    required = [
        CompletionRequirement(
            kind="BUILD", constraints_revision=trusted.requirements.revision
        )
    ]

    def candidate(research: object, *, build: bool = True) -> AnswerCandidate:
        refs = [*build_res.evidence_refs, *research.evidence_refs]
        page_ref = next(ref for ref in research.evidence_refs if "#" not in ref)
        return AnswerCandidate(
            text="unused",
            evidence_refs=refs,
            build_ref=build_ref if build else None,
            web_excerpts=[
                WebExcerpt(evidence_ref=page_ref, quote="averages 72 FPS at 1440p very high")
            ],
        )

    # Review of the submitted build is accepted.
    assert (
        validate_answer(
            candidate(research_res), [build_res, research_res], trusted, required
        ).status
        == "COMPLETED"
    )

    # A review that resolved to a different (saved) build is rejected for this build_ref.
    stale = research_res.model_copy(
        update={
            "result": research_res.result.model_copy(
                update={"build_source_ref": "saved-build:thread:checkpoint:hash"}
            )
        }
    )
    with pytest.raises(AnswerValidationError) as exc_info:
        validate_answer(candidate(stale), [build_res, stale], trusted, required)
    assert exc_info.value.reason is not None
    assert exc_info.value.missing_fields == ["research_pc_build.build_ref"]
