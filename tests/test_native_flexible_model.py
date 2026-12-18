import json

import pytest
from langchain_core.messages import AIMessage
from test_native_react_model import Provider
from test_react_tools import Catalog, context

from ai_service.capabilities.assistant.react.actions import (
    ActionKind,
    RepairFeedback,
    RespondAction,
)
from ai_service.capabilities.assistant.react.contracts import (
    CompletionRequirement,
    ToolCall,
    ToolName,
    ToolRecord,
)
from ai_service.capabilities.assistant.react.tools import ToolDispatcher
from ai_service.capabilities.assistant.recovery_policy import RetryFailure
from ai_service.capabilities.pc_builder.application.service import (
    PCBuildApplicationService,
)
from ai_service.infrastructure.execution.supervisor import ExecutionFailed
from ai_service.infrastructure.providers.react_model import (
    GEMINI_SIGNATURES_KEY,
    NativeFlexibleModel,
)


def clarification():
    return AIMessage(content="Ngân sách bao nhiêu?")


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["native", "compact", "constrained"])
async def test_qwen_submission_modes_use_same_evidence(mode):
    trusted = context()
    catalog = Catalog()
    catalog.product.specifications = {"ram_slots": 4}
    call = ToolCall(call_id="lookup", name="search_catalog", arguments={"query": "GPU"})
    result = await ToolDispatcher(catalog, PCBuildApplicationService()).execute(call, trusted)
    records = [ToolRecord(call=call, result=result, origin_run_id=trusted.run_id)]
    args = {"results": [{"explanation": "Canonical GPU", "refs": result.evidence_refs, "specs": ["ram_slots"]}]}
    if mode == "constrained":
        args = {"results": [{"explanation": "Canonical GPU", "evidence": [1], "specs": ["1:ram_slots"]}]}
    provider = Provider(AIMessage(content=json.dumps(args)) if mode == "constrained" else AIMessage(
        content="", tool_calls=[{"id": "s", "name": "submit_result", "args": args}]
    ), name="qwen")
    provider.submission_mode = mode
    async def unexpected_stream(*args):
        raise AssertionError("Unvalidated catalog explanations cannot stream")
        yield

    async def sink(*args):
        raise AssertionError("Draft leaked")

    provider.model.astream = unexpected_stream
    model = NativeFlexibleModel(provider, text_sink=sink)
    feedback = RepairFeedback(code="TASK_INCOMPLETE", allowed_next_actions=[ActionKind.FINAL_ANSWER])
    decision = await model.decide("GPU", records, (ToolName.SEARCH_CATALOG,), feedback, trusted)
    assert decision.action.answer.evidence_refs == result.evidence_refs
    if mode == "constrained":
        assert [(b.ref, b.key) for b in decision.action.answer.catalog_bindings] == [
            (result.evidence_refs[0], "ram_slots")
        ]
    else:
        assert decision.action.answer.specs == ["ram_slots"]
    if mode == "constrained":
        assert decision.structured_submission
        assert not provider.model.tools
        assert "tool_choice" not in provider.model.options
        schema = provider.model.options["response_format"]["json_schema"]["schema"]
        assert schema["properties"]["results"]["items"]["properties"]["evidence"]["items"]["enum"] == [1]
        for handles in ([], [0], [0, 1], [True], [2], [1, 1]):
            provider.model.response = AIMessage(content=json.dumps({"results": [{"explanation":"GPU", "evidence":handles}]}))
            assert await model.decide("GPU", records, (), feedback, trusted) is None
        for raw in ["plain text", '{"results":[{"explanation":"no evidence"}]}', '{"results":[{"outcome":"BUILT"}]}']:
            provider.model.response = AIMessage(content=raw)
            assert await model.decide("GPU", records, (), feedback, trusted) is None
    else:
        schema = next(t["parameters"] for t in provider.model.tools if t["name"] == "submit_result")
    fields = schema["properties"]["results"]["items"]["properties"]
    assert fields["specs"]["type"] == "array"
    assert ("build_ref" in fields) == (mode == "native")
    assert ("calls" in fields) == (mode == "native")


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["native", "compact", "constrained"])
async def test_call_only_submission_does_not_endorse_near_matches(mode):
    from ai_service.capabilities.assistant.react.action_policy import catalog_feedback
    from ai_service.capabilities.assistant.react.control_actions import (
        submission_decision,
    )
    from ai_service.capabilities.assistant.react.outcomes import validate_final_answer
    from ai_service.capabilities.assistant.react.submissions import catalog_choices

    ctx = context()
    ctx.task_message = "Shop có RTX 4060 không?"
    ctx.completion_requirements = [CompletionRequirement(kind="ANSWER")]
    catalog = Catalog()
    catalog.product.name = "RTX 4060 Ti"
    service = PCBuildApplicationService()
    call = ToolCall(call_id="lookup", name="search_catalog", arguments={"query": "RTX 4060"})
    result = await ToolDispatcher(catalog, service).execute(call, ctx)
    rows = [ToolRecord(call=call, result=result, origin_run_id=ctx.run_id)]
    assert "other models" in catalog_feedback(ctx.task_message, rows, [])
    assert catalog_choices(rows, ctx, ctx.task_message)[0].ref is None
    assert not catalog_choices(rows, ctx, "Shop có RTX 4090 không?")

    data = {"results": [{"explanation": "invented", "calls": ["lookup"]}]}
    if mode == "constrained":
        response = AIMessage(content=json.dumps({"results": [{"explanation": "invented", "evidence": [1]}]}))
    else:
        response = AIMessage(content="", tool_calls=[{"name": "submit_result", "args": data, "id": "submit"}])
    provider = Provider(response, name="qwen")
    provider.submission_mode = mode
    decision = await NativeFlexibleModel(provider).decide(
        ctx.task_message, rows, (), RepairFeedback(
            code="MISSING_EVIDENCE", allowed_next_actions=[ActionKind.FINAL_ANSWER]
        ), ctx,
    )

    def validate(action, message):
        return validate_final_answer(
            action, [result], ctx, ctx.completion_requirements, service, user_message=message
        )

    answer = validate(decision.action, ctx.task_message)
    assert answer.status == "UNRESOLVED" and answer.reason == "FACT_UNKNOWN"
    assert answer.supporting_tool_call_ids == ["lookup"] and not answer.evidence_refs
    assert "invented" not in answer.text
    with pytest.raises(ValueError):
        validate(decision.action, "Shop có RTX 4060 Ti không?")
    data["results"][0]["refs"] = result.evidence_refs
    wrong = submission_decision(data, rows, ctx)
    with pytest.raises(ValueError):
        validate(wrong.action, ctx.task_message)


@pytest.mark.asyncio
async def test_spec_handles_bind_to_one_product_and_survive_revalidation():
    from ai_service.capabilities.assistant.react.actions import FlexibleDecision
    from ai_service.capabilities.assistant.react.outcomes import (
        AnswerValidationError,
        validate_final_answer,
    )

    ctx = context()
    ctx.task_message = "Cho xem thông số hai mẫu tại shop"
    ctx.completion_requirements = [CompletionRequirement(kind="ANSWER")]
    catalog = Catalog()
    catalog.product.specifications = {
        "wifi": False, "memory": ["DDR4", "DDR5"], "absent": None,
        "blank": " ", "empty": [], "partial": ["DDR4", None],
    }
    service = PCBuildApplicationService()
    call = ToolCall(call_id="lookup", name="search_catalog", arguments={"query": "GPU"})
    result = await ToolDispatcher(catalog, service).execute(call, ctx)
    other = catalog.product.model_copy(update={
        "product_id": ctx.account_id, "name": "Second GPU", "evidence_ref": "catalog:second",
        "specifications": {"power_connectors": ["1x16-pin"]},
    })
    result.result.products.append(other)
    result.evidence_refs.append(other.evidence_ref)
    row = ToolRecord(call=call, result=result, origin_run_id=ctx.run_id)
    original = row.model_dump()
    provider = Provider(AIMessage(content=""), name="qwen")
    provider.submission_mode = "constrained"
    model = NativeFlexibleModel(provider)

    async def decide(evidence, specs, missing_specs_for=None, explanation="Tư vấn ngắn dựa trên thông số thực tế của hai sản phẩm."):
        item = {"explanation": explanation, "evidence": evidence, "specs": specs}
        if missing_specs_for is not None:
            item["missing_specs_for"] = missing_specs_for
        provider.model.response = AIMessage(content=json.dumps({"results": [item]}))
        return await model.decide(
            ctx.task_message, [row], (),
            RepairFeedback(code="TASK_INCOMPLETE", allowed_next_actions=[ActionKind.FINAL_ANSWER]), ctx,
        )

    def validate(decision):
        return validate_final_answer(
            decision.action, [row.result], ctx, ctx.completion_requirements, service
        )

    decision = await decide([1, 2], ["1:memory", "1:wifi", "2:power_connectors"])
    schema = provider.model.options["response_format"]["json_schema"]["schema"]
    fields = schema["properties"]["results"]["items"]["properties"]
    assert fields["specs"]["items"] == {
        "type": "string",
        "enum": ["1:memory", "1:wifi", "1:price_vnd", "2:power_connectors", "2:price_vnd"],
    }
    assert fields["missing_specs_for"]["items"] == {"type": "integer", "enum": [1, 2]}
    assert "specs" in schema["properties"]["results"]["items"]["required"]
    stored = FlexibleDecision.model_validate_json(decision.model_dump_json())
    assert [(b.ref, b.key) for b in stored.action.answer.catalog_bindings] == [
        (catalog.product.evidence_ref, "memory"), (catalog.product.evidence_ref, "wifi"),
        (other.evidence_ref, "power_connectors"),
    ]
    answer = validate(stored)
    assert answer.status == "COMPLETED"
    assert "Tư vấn ngắn dựa trên thông số thực tế" in answer.text
    first, second = answer.text.split("Second GPU")
    assert "DDR4, DDR5" in first and "wifi: Không" in first and "1x16-pin" not in first
    assert "1x16-pin" in second and "DDR" not in second
    # Contradictory explanation must be rejected even when technical spec bindings exist.
    bad_expl = await decide(
        [1, 2],
        ["1:memory"],
        explanation="Canonical GPU có giá 1,000,000 VND và đạt 240 FPS.",
    )
    with pytest.raises(AnswerValidationError):
        validate(bad_expl)
    # Selecting both products in evidence preserves Second GPU even without spec bindings on it.
    single = validate(await decide([1, 2], ["1:memory"]))
    assert "DDR4" in single.text and "Second GPU" in single.text
    partial = validate(await decide([1], ["1:memory"], missing_specs_for=[1]))
    assert partial.reason == "PRODUCT_FOUND_BUT_SPEC_MISSING" and "DDR4" in partial.text
    for invalid in ([], [1], ["1:memory", "1:memory"], ["2:power_connectors"], ["1:unknown"], ["memory"]):
        assert await decide([1], invalid) is None
    for invalid_missing in ([2], [0], [1, 1], [True]):
        assert await decide([1], ["1:memory"], missing_specs_for=invalid_missing) is None
    assert row.model_dump() == original
    stored.action.answer.catalog_bindings[0].key = "power_connectors"
    with pytest.raises(AnswerValidationError, match="snapshot"):
        validate(stored)

    model.limits.max_catalog_field_handles = 4
    fallback = await decide([2, 1], ["1:power_connectors", "2:memory"])
    assert "DDR4" in validate(fallback).text
    assert fallback.action.answer.catalog_bindings[0].ref == other.evidence_ref
    assert await decide([1], [1]) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["native", "compact"])
async def test_native_catalog_field_positions_and_unknown_fields(mode):
    from ai_service.capabilities.assistant.react.outcomes import validate_final_answer
    from ai_service.infrastructure.providers.react_model import project_model_response

    ctx = context()
    ctx.task_message = "Thông số hai sản phẩm trong shop"
    ctx.completion_requirements = [CompletionRequirement(kind="ANSWER")]
    service = PCBuildApplicationService()
    catalog = Catalog()
    catalog.product.specifications = {"memory_types": ["DDR4", "DDR5"]}
    call = ToolCall(call_id="lookup", name="search_catalog", arguments={"query": "GPU"})
    result = await ToolDispatcher(catalog, service).execute(call, ctx)
    other = catalog.product.model_copy(update={
        "product_id": ctx.account_id, "evidence_ref": "catalog:other",
        "name": "Other GPU", "specifications": {"power_connectors": ["1x16-pin"]},
    })
    result.result.products.append(other)
    result.evidence_refs.append(other.evidence_ref)
    records = [ToolRecord(call=call, result=result, origin_run_id=ctx.run_id)]
    provider = Provider(AIMessage(content=""), name="gemini")
    provider.submission_mode = mode
    model = NativeFlexibleModel(provider)

    async def decide(specs, explanation="Tóm tắt thông số hai mẫu GPU trong shop."):
        args = {"results": [{"refs": list(reversed(result.evidence_refs)),
                             "explanation": explanation, "specs": specs}]}
        provider.model.response = AIMessage(content="", tool_calls=[
            {"id": "s", "name": "submit_result", "args": args}
        ])
        return await model.decide(ctx.task_message, records, (), None, ctx)

    fields = ["1:power_connectors", "2:memory_types"]
    decision = await decide(fields)
    rendered = validate_final_answer(decision.action, [result], ctx, ctx.completion_requirements, service)
    assert rendered.status == "COMPLETED"
    assert "Tóm tắt thông số hai mẫu GPU" in rendered.text
    assert "DDR5" in rendered.text and "1x16-pin" in rendered.text
    assert project_model_response(decision, ctx.task_message).tool_calls[0]["args"]["results"][0]["specs"] == fields
    for bad in [["3:memory_types"], ["memory_typo"], ["1:power_connectors", "memory_types"]]:
        assert await decide(bad) is None
    missing = await decide(["1:", "2:memory_types"])
    answer = validate_final_answer(missing.action, [result], ctx, ctx.completion_requirements, service)
    assert answer.status == "UNRESOLVED" and "DDR5" in answer.text


@pytest.mark.asyncio
async def test_catalog_handles_are_scoped_and_missing_specs_are_unresolved():
    from ai_service.capabilities.assistant.react.outcomes import validate_final_answer
    from ai_service.capabilities.assistant.react.submissions import catalog_choices

    trusted = context()
    trusted.task_message = "Bộ nguồn 850W ở shop có độ ồn bao nhiêu dBA?"
    trusted.completion_requirements = [CompletionRequirement(kind="ANSWER")]
    service = PCBuildApplicationService()
    catalog = Catalog()
    catalog.product.name = "Bộ nguồn 850W"
    call = ToolCall(call_id="lookup", name="search_catalog", arguments={"query":"850W"})
    result = await ToolDispatcher(catalog, service).execute(call, trusted)
    row = ToolRecord(call=call, result=result, origin_run_id=trusted.run_id)
    assert not catalog_choices([row], trusted, "Bộ nguồn 650W")
    assert not catalog_choices([row], trusted, "GPU 850W")
    old = row.model_copy(deep=True)
    old.result.constraints_revision += 1
    assert not catalog_choices([old], trusted, trusted.task_message)
    trusted.completion_requirements[0].product_ids = [trusted.account_id]
    assert not catalog_choices([row], trusted, trusted.task_message)
    trusted.completion_requirements[0].product_ids = []
    provider = Provider(AIMessage(content=json.dumps({"results":[{"explanation":"Không rõ độ ồn", "evidence":[1], "specs":[], "missing_specs_for":[1]}]})), name="qwen")
    provider.submission_mode = "constrained"
    decision = await NativeFlexibleModel(provider).decide(
        trusted.task_message, [row], (), RepairFeedback(code="TASK_INCOMPLETE",
        allowed_next_actions=[ActionKind.FINAL_ANSWER]), trusted)
    answer = validate_final_answer(decision.action, [result], trusted, trusted.completion_requirements, service)
    assert answer.status == "UNRESOLVED" and answer.reason == "PRODUCT_FOUND_BUT_SPEC_MISSING"
    assert answer.evidence_refs == result.evidence_refs


@pytest.mark.asyncio
async def test_phase2_comparison_handles_minimal_schema_and_respond_bindings():
    from uuid import uuid4

    from ai_service.capabilities.assistant.react.contracts import (
        CatalogResult,
        ComparisonResult,
        ToolResult,
    )
    from ai_service.capabilities.assistant.react.dialogue import validate_response
    from ai_service.capabilities.assistant.react.outcomes import (
        AnswerValidationError,
        validate_final_answer,
    )
    from ai_service.capabilities.assistant.react.submissions import catalog_choices
    from ai_service.capabilities.assistant.react.tools import call_hash
    from ai_service.infrastructure.providers.react_model import _field_menu

    service = PCBuildApplicationService()
    catalog = Catalog()
    p1 = catalog.product.model_copy(update={
        "product_id": uuid4(), "name": "GPU Alpha 8GB", "evidence_ref": "catalog:p1",
        "price_vnd": 7_990_000, "in_stock": True, "specifications": {"vram_gb": 8, "tdp_watts": 165},
    })
    p2 = catalog.product.model_copy(update={
        "product_id": uuid4(), "name": "GPU Beta 12GB", "evidence_ref": "catalog:p2",
        "price_vnd": 10_990_000, "in_stock": False, "specifications": {"vram_gb": 12, "tdp_watts": 170},
    })

    # B1: ComparisonResult + COMPARE task produces Self-Describing Short Handles & Minimal Schema
    ctx = context()
    ctx.task_message = "So sánh VRAM và TDP giữa GPU Alpha và GPU Beta"
    ctx.completion_requirements = [CompletionRequirement(kind="COMPARE", product_ids=[p1.product_id, p2.product_id])]
    comp_call = ToolCall(call_id="cmp1", name="compare_products", arguments={"queries": ["GPU Alpha", "GPU Beta"]})
    comp_res = ToolResult(
        tool="compare_products", tool_call_id="cmp1", status="COMPLETED",
        input_hash=call_hash(comp_call, ctx), constraints_revision=0,
        result=ComparisonResult(products=[p1, p2]),
        evidence_refs=[p1.evidence_ref, p2.evidence_ref],
    )
    comp_row = ToolRecord(call=comp_call, result=comp_res, origin_run_id=ctx.run_id)
    choices = catalog_choices([comp_row], ctx, ctx.task_message)
    assert len(choices) == 2
    assert "price_vnd" in choices[0].keys and "in_stock" in choices[0].keys

    provider = Provider(
        AIMessage(content=json.dumps({
            "results": [{
                "explanation": "Bịa thêm 200 FPS ở 4K không được lọt ra ngoài",
                "evidence": [1, 2],
                "specs": ["1:tdp_watts", "1:vram_gb", "2:tdp_watts", "2:vram_gb"],
            }]
        })),
        name="qwen",
    )
    provider.submission_mode = "constrained"
    model = NativeFlexibleModel(provider)
    decision = await model.decide(
        ctx.task_message, [comp_row], (),
        RepairFeedback(code="TASK_INCOMPLETE", allowed_next_actions=[ActionKind.FINAL_ANSWER]),
        ctx,
    )
    assert decision is not None
    schema = provider.model.options["response_format"]["json_schema"]["schema"]
    item_schema = schema["properties"]["results"]["items"]
    assert set(item_schema["properties"]) == {"explanation", "evidence", "specs", "missing_specs_for"}
    assert set(item_schema["required"]) == {"explanation", "evidence", "specs"}
    # Unsupported FPS claim on catalog-only comparison must be rejected, never published.
    with pytest.raises(AnswerValidationError, match="FPS"):
        validate_final_answer(decision.action, [comp_res], ctx, ctx.completion_requirements, service)

    # Grounded comparison explanation is preserved alongside canonical specs.
    provider.model.response = AIMessage(content=json.dumps({
        "results": [{
            "explanation": "GPU Beta 12GB có 12GB VRAM và TDP 170W cao hơn GPU Alpha 8GB (8GB VRAM, 165W).",
            "evidence": [1, 2],
            "specs": ["1:tdp_watts", "1:vram_gb", "2:tdp_watts", "2:vram_gb"],
        }]
    }))
    good_decision = await model.decide(
        ctx.task_message, [comp_row], (),
        RepairFeedback(code="TASK_INCOMPLETE", allowed_next_actions=[ActionKind.FINAL_ANSWER]),
        ctx,
    )
    assert good_decision is not None
    answer = validate_final_answer(good_decision.action, [comp_res], ctx, ctx.completion_requirements, service)
    assert answer.status == "COMPLETED"
    assert "165" in answer.text and "170" in answer.text and "200 FPS" not in answer.text
    assert "GPU Beta 12GB có 12GB VRAM" in answer.text

    # B4: Reject empty specs=[] without missing_specs_for (no bypass)
    provider.model.response = AIMessage(content=json.dumps({
        "results": [{"explanation": "Bịa 200 FPS", "evidence": [1, 2], "specs": []}]
    }))
    assert await model.decide(
        ctx.task_message, [comp_row], (),
        RepairFeedback(code="TASK_INCOMPLETE", allowed_next_actions=[ActionKind.FINAL_ANSWER]),
        ctx,
    ) is None

    # B2: 8 products x 14 keys (112 handles > old 64 limit) does NOT collapse _field_menu
    many_choices = tuple(
        choices[0].__class__(
            call_id="s1", ref=f"catalog:m{i}", label=f"GPU {i}",
            keys=tuple(f"spec_{j}" for j in range(12)) + ("price_vnd", "in_stock"),
        )
        for i in range(8)
    )
    large_menu = _field_menu(many_choices, model.limits)
    assert len(large_menu) == 8 * 14  # 112 handles

    # B3 + B4: top-level price_vnd/in_stock preserves grounded consultation, rejects unsupported FPS claims
    chat_ctx = context()
    chat_ctx.task_message = "GPU Alpha giá bao nhiêu và còn hàng không?"
    chat_ctx.completion_requirements = [CompletionRequirement(kind="ANSWER")]
    search_call = ToolCall(call_id="s_alpha", name="search_catalog", arguments={"query": "GPU Alpha"})
    search_res = ToolResult(
        tool="search_catalog", tool_call_id="s_alpha", status="COMPLETED",
        input_hash=call_hash(search_call, chat_ctx), constraints_revision=0,
        result=CatalogResult(products=[p1]),
        evidence_refs=[p1.evidence_ref],
    )
    search_row = ToolRecord(call=search_call, result=search_res, origin_run_id=chat_ctx.run_id)
    provider.model.response = AIMessage(content=json.dumps({
        "results": [{"explanation": "Bịa 120 FPS cực mượt", "evidence": [1], "specs": ["1:price_vnd", "1:in_stock"]}]
    }))
    bad_chat_decision = await model.decide(
        chat_ctx.task_message, [search_row], (),
        RepairFeedback(code="TASK_INCOMPLETE", allowed_next_actions=[ActionKind.FINAL_ANSWER]),
        chat_ctx,
    )
    assert bad_chat_decision is not None
    with pytest.raises(AnswerValidationError, match="FPS"):
        validate_final_answer(bad_chat_decision.action, [search_res], chat_ctx, chat_ctx.completion_requirements, service)

    provider.model.response = AIMessage(content=json.dumps({
        "results": [{"explanation": "GPU Alpha 8GB hiện có giá 7,990,000 VND và đang còn hàng.", "evidence": [1], "specs": ["1:price_vnd", "1:in_stock"]}]
    }))
    chat_decision = await model.decide(
        chat_ctx.task_message, [search_row], (),
        RepairFeedback(code="TASK_INCOMPLETE", allowed_next_actions=[ActionKind.FINAL_ANSWER]),
        chat_ctx,
    )
    assert chat_decision is not None
    assert [(b.ref, b.key) for b in chat_decision.action.answer.catalog_bindings] == [
        (p1.evidence_ref, "price_vnd"), (p1.evidence_ref, "in_stock")
    ]
    chat_ans = validate_final_answer(chat_decision.action, [search_res], chat_ctx, chat_ctx.completion_requirements, service)
    assert "7,990,000 VND" in chat_ans.text and "Còn hàng" in chat_ans.text
    assert "FPS" not in chat_ans.text and "price vnd" not in chat_ans.text
    respond_action = RespondAction(
        text="GPU Alpha 8GB hiện có giá 7,990,000 VND và đang còn hàng.",
        evidence_refs=[p1.evidence_ref],
        catalog_bindings=chat_decision.action.answer.catalog_bindings,
    )
    chat_reply = validate_response(respond_action, chat_ctx, [], [search_row], user_message=chat_ctx.task_message)
    assert "7,990,000 VND" in chat_reply.text and "Còn hàng" in chat_reply.text
    assert "FPS" not in chat_reply.text and "price vnd" not in chat_reply.text

    # Minimal schema on negative-only lookup omits specs completely
    neg_ctx = context()
    neg_ctx.task_message = "Shop có RTX 5060 bản thường không?"
    neg_ctx.completion_requirements = [CompletionRequirement(kind="ANSWER")]
    wrong_gpu = p1.model_copy(update={"name": "RTX 5060 Ti 16GB"})
    neg_call = ToolCall(call_id="s_neg", name="search_catalog", arguments={"query": "RTX 5060"})
    neg_res = ToolResult(
        tool="search_catalog", tool_call_id="s_neg", status="COMPLETED",
        input_hash=call_hash(neg_call, neg_ctx), constraints_revision=0,
        result=CatalogResult(products=[wrong_gpu]),
        evidence_refs=[wrong_gpu.evidence_ref],
    )
    neg_row = ToolRecord(call=neg_call, result=neg_res, origin_run_id=neg_ctx.run_id)
    provider.model.response = AIMessage(content=json.dumps({
        "results": [{"explanation": "Không có bản thường", "evidence": [1]}]
    }))
    neg_decision = await model.decide(
        neg_ctx.task_message, [neg_row], (),
        RepairFeedback(code="MISSING_EVIDENCE", allowed_next_actions=[ActionKind.FINAL_ANSWER]),
        neg_ctx,
    )
    assert neg_decision is not None
    neg_schema = provider.model.options["response_format"]["json_schema"]["schema"]
    assert "specs" not in neg_schema["properties"]["results"]["items"]["properties"]


@pytest.mark.asyncio
async def test_submission_repair_requires_exact_product_and_limits_refs():
    from ai_service.infrastructure.providers.react_model import parse_flexible_response

    trusted = context()
    catalog = Catalog()
    catalog.product.name = "MSI B650M Gaming Plus"
    call = ToolCall(
        call_id="lookup", name="search_catalog", arguments={"query": "B650M"}
    )
    result = await ToolDispatcher(catalog, PCBuildApplicationService()).execute(
        call, trusted
    )
    other = catalog.product.model_copy(
        update={
            "product_id": trusted.account_id,
            "name": "ASUS TUF B650M-PLUS",
            "evidence_ref": "catalog:asus",
        }
    )
    result.result.products.append(other)
    result.evidence_refs.append(other.evidence_ref)
    records = [ToolRecord(call=call, result=result, origin_run_id=trusted.run_id)]
    feedback = RepairFeedback(
        code="TASK_INCOMPLETE", allowed_next_actions=[ActionKind.FINAL_ANSWER]
    )

    def decode(text):
        return parse_flexible_response(
            AIMessage(content=text), (), feedback, context=trusted, transcript=records
        )

    assert decode("B650M") is None
    selected = decode("MSI B650M Gaming Plus")
    assert selected.action.answer.evidence_refs == [catalog.product.evidence_ref]
    assert selected.action.supporting_tool_call_ids == ["lookup"]
    records[0].origin_run_id = trusted.account_id
    assert decode("MSI B650M Gaming Plus") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["openai", "gemini"])
async def test_multi_task_final_is_typed_provider_proposal_not_completion_authority(
    name,
):
    from test_flexible_outcomes import fact_result

    trusted = context()
    trusted.completion_requirements = [
        CompletionRequirement(kind="ANSWER"),
        CompletionRequirement(kind="ANSWER"),
    ]
    call = ToolCall(
        call_id="catalog", name="search_catalog", arguments={"query": "GPU"}
    )
    result = await ToolDispatcher(Catalog(), PCBuildApplicationService()).execute(
        call, trusted
    )
    page = fact_result(trusted, "UNKNOWN")
    records = [
        ToolRecord(call=call, result=result, origin_run_id=trusted.run_id),
        ToolRecord(
            call=ToolCall(
                call_id="page",
                name="read_web_page",
                arguments={"url": page.result.url},
            ),
            result=page,
            origin_run_id=trusted.run_id,
        ),
    ]
    payload = {
        "results": [
            {
                "task_index": 0,
                "text": "Typed candidate",
                "refs": result.evidence_refs,
            },
            {
                "task_index": 1,
                "text": "Missing fact",
                "calls": ["page"],
                "refs": page.evidence_refs,
            },
        ]
    }
    decision = await NativeFlexibleModel(
        Provider(
            AIMessage(
                content="",
                tool_calls=[{"id": "submit", "name": "submit_result", "args": payload}],
            ),
            name=name,
        )
    ).decide("GPU và kích thước", records, (), None, trusted)
    assert decision.action.outcome == "MULTI_TASK"
    assert [part.task_index for part in decision.action.task_answers] == [0, 1]
    assert [part.outcome for part in decision.action.task_answers] == [
        "ANSWERED",
        "INSUFFICIENT_EVIDENCE",
    ]
    assert not hasattr(decision.action.task_answers[0], "status")


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["openai", "gemini"])
async def test_native_call_maps_to_one_v2_action_with_provider_signature(name):
    provider = Provider(
        AIMessage(
            content="Let me search",
            tool_calls=[{"id": "s1", "name": "search_web", "args": {"query": "GPU"}}],
            additional_kwargs={GEMINI_SIGNATURES_KEY: {"s1": "opaque-signature"}},
        ),
        name=name,
    )
    decision = await NativeFlexibleModel(provider).decide(
        "GPU", [], (ToolName.SEARCH_WEB,), None
    )
    assert decision.action.kind == "CALL_TOOLS"
    assert decision.action.calls[0].provider_signature == (
        "opaque-signature" if name == "gemini" else None
    )
    tool_names = {tool["name"] for tool in provider.model.tools}
    assert "search_web" in tool_names and "search_catalog" not in tool_names
    assert provider.model.options == (
        {"parallel_tool_calls": True} if name == "openai" else {}
    )


@pytest.mark.asyncio
async def test_clarification_without_tools_and_structured_repair():
    provider = Provider(AIMessage(content="Ngân sách bao nhiêu?"))
    feedback = RepairFeedback(
        code="TASK_INCOMPLETE",
        missing_fields=["budget"],
        allowed_next_actions=[ActionKind.RESPOND, ActionKind.PROPOSE_REQUIREMENTS],
    )
    # The graph marks a turn the route did not rule BUILD out of; only then is a proposal offered.
    eligible = context().model_copy(update={"build_proposal_allowed": True})
    decision = await NativeFlexibleModel(provider).decide(
        "Build PC", [], (), feedback, eligible
    )
    assert decision.action.text == "Ngân sách bao nhiêu?"
    # The typed missing-input request (65e57b6) maps to RESPOND, which this repair allows.
    assert [tool["name"] for tool in provider.model.tools] == [
        "ask_clarification",
        "propose_requirements",
    ]
    assert feedback.model_dump_json() in provider.model.messages[0].content


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content",
    [
        "{invalid json",
        '{"text":"old V1 answer"}',
        json.dumps(
            {
                "schema_version": 2,
                "action": {
                    "kind": "CALL_TOOL",
                    "call": {
                        "call_id": "s1",
                        "name": "search_web",
                        "arguments": {"query": "GPU"},
                    },
                },
            }
        ),
    ],
)
async def test_invalid_or_json_tool_action_needs_repair(content):
    decision = await NativeFlexibleModel(Provider(AIMessage(content=content))).decide(
        "GPU", [], (ToolName.SEARCH_WEB,), None
    )
    assert decision is None


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["multiple", "mixed", "unavailable"])
async def test_batch_calls_reach_application_policy_but_invalid_protocol_needs_repair(
    mode,
):
    calls = [{"id": "s1", "name": "search_web", "args": {"query": "GPU"}}]
    if mode == "multiple":
        calls.append({"id": "s2", "name": "search_web", "args": {"query": "CPU"}})
    provider = Provider(
        AIMessage(
            content=json.dumps(
                {
                    "schema_version": 2,
                    "action": {
                        "kind": "ASK_CLARIFICATION",
                        "question": "Budget?",
                        "missing_fields": ["budget"],
                    },
                }
            )
            if mode == "mixed"
            else "",
            tool_calls=calls,
        )
    )
    decision = await NativeFlexibleModel(provider).decide(
        "GPU", [], () if mode == "unavailable" else (ToolName.SEARCH_WEB,), None
    )
    if mode == "mixed":
        assert decision is None
    else:
        assert [call.call_id for call in decision.action.calls] == [
            call["id"] for call in calls
        ]


@pytest.mark.asyncio
async def test_legacy_model_selected_outcome_is_rejected_by_live_protocol():
    provider = Provider(
        AIMessage(
            content=json.dumps(
                {
                    "schema_version": 2,
                    "action": {
                        "kind": "FINAL_ANSWER",
                        "outcome": "SEARCH_INCOMPLETE",
                        "answer": {"text": "Chưa tìm được", "evidence_refs": []},
                    },
                }
            )
        )
    )
    decision = await NativeFlexibleModel(provider).decide("Build PC", [], (), None)
    assert decision is None


@pytest.mark.asyncio
async def test_requirement_proposal_is_typed_without_mutating_trusted_context():
    trusted = context()
    trusted.build_mutation_allowed = True
    before = trusted.model_dump(mode="json")
    provider = Provider(
        AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "propose",
                    "name": "propose_requirements",
                    "args": {
                        "source_text": "RAM 32GB",
                        "items": [
                            {
                                "subject": "RAM",
                                "predicate": "capacity",
                                "quote": "RAM 32GB",
                                "value": 32,
                                "unit": "GB",
                            }
                        ],
                    },
                }
            ],
        )
    )
    decision = await NativeFlexibleModel(provider).decide(
        "Tư vấn", [], (ToolName.SEARCH_CATALOG,), None, trusted
    )
    assert decision.action.draft.items[0].value.amount == 32
    assert trusted.model_dump(mode="json") == before
    assert str(trusted.account_id) not in provider.model.messages[0].content


@pytest.mark.asyncio
async def test_repair_restricts_action_and_network_failure_is_not_a_fake_answer():
    provider = Provider(clarification())
    feedback = RepairFeedback(
        code="MISSING_EVIDENCE", allowed_next_actions=[ActionKind.CALL_TOOL]
    )
    assert await NativeFlexibleModel(provider).decide("GPU", [], (), feedback) is None

    async def unavailable(messages):
        raise ConnectionError("Provider unavailable")

    provider.model.ainvoke = unavailable
    # Still never a fake answer; now classified so the supervisor can retry the run.
    with pytest.raises(ExecutionFailed) as caught:
        await NativeFlexibleModel(provider).decide("GPU", [], (), None)
    assert caught.value.failure == RetryFailure.UPSTREAM_SERVER_ERROR


@pytest.mark.asyncio
async def test_v2_uses_canonical_gemini_tool_pairs_after_serialization():
    from langchain_core.messages import ToolMessage

    call = ToolCall(
        call_id="c1",
        name="search_catalog",
        arguments={"query": "GPU"},
        provider_signature="opaque",
    )
    result = await ToolDispatcher(Catalog(), PCBuildApplicationService()).execute(
        call, context()
    )
    record = ToolRecord.model_validate_json(
        ToolRecord(call=call, result=result).model_dump_json()
    )
    provider = Provider(clarification(), name="gemini")
    await NativeFlexibleModel(provider).decide("GPU", [record], (), None)
    ai, tool = provider.model.messages[-2:]
    assert ai.additional_kwargs[GEMINI_SIGNATURES_KEY] == {"c1": "opaque"}
    assert isinstance(tool, ToolMessage) and tool.tool_call_id == "c1"
    from ai_service.capabilities.assistant.react.contracts import ReactLimits
    from ai_service.infrastructure.providers.tool_projection import observation_json

    assert tool.content == observation_json(
        result, ReactLimits().max_tool_context_bytes
    )
