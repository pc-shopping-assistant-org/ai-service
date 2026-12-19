from uuid import uuid4

import pytest
from test_flexible_publication import base_snapshot
from test_react_graph import Budget
from test_react_tools import Catalog, context
from test_saved_build_explanation import saved_context

from ai_service.capabilities.assistant.react.action_policy import (
    ActionPolicyConfig,
)
from ai_service.capabilities.assistant.react.actions import (
    FinalAnswerAction,
    FlexibleDecision,
    RespondAction,
)
from ai_service.capabilities.assistant.react.contracts import (
    AnswerCandidate,
    CatalogResult,
    CompletionRequirement,
    ConsultationExplanation,
    DialogueTurn,
    ReadWebPageResult,
    ToolCall,
    ToolRecord,
    ToolResult,
    WebExcerpt,
)
from ai_service.capabilities.assistant.react.dialogue import validate_response
from ai_service.capabilities.assistant.react.outcomes import (
    AnswerValidationError,
    validate_final_answer,
)
from ai_service.capabilities.assistant.react.snapshot_publication import (
    FlexiblePublicationInput,
)
from ai_service.capabilities.assistant.react.tools import ToolDispatcher, call_hash
from ai_service.capabilities.pc_builder.application.service import (
    PCBuildApplicationService,
)
from ai_service.capabilities.web_search.research_contracts import (
    ResearchDriverArgs,
)
from ai_service.infrastructure.graph.flexible import build_flexible_graph

INTEL = "Theo Intel thì i5-12400 có bao nhiêu luồng?"
CLAIM = "Theo Intel, i5-12400 có 999 luồng."
ABSTAIN = "Mình chưa đủ dữ liệu để xác nhận."
ANSWER = [CompletionRequirement(kind="ANSWER")]


def source(ctx, quote="i5-12400: 12 threads", domain="intel.com", ref="page"):
    url = f"https://{domain}/spec"
    page = ReadWebPageResult(
        url=url, final_url=url, content=quote, status="READABLE", evidence_ref=ref
    )
    call = ToolCall(call_id=ref, name=page.tool, arguments={"url": url})
    result = ToolResult(
        tool=page.tool,
        tool_call_id=ref,
        status="COMPLETED",
        input_hash=call_hash(call, ctx),
        constraints_revision=ctx.requirements.revision,
        evidence_refs=[ref],
        result=page,
    )
    return ToolRecord(call=call, result=result, origin_run_id=ctx.run_id), WebExcerpt(
        evidence_ref=ref, quote=quote
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True])
async def test_plain_claim_cannot_publish_even_on_revalidation(enabled):
    ctx = context()
    policy = ActionPolicyConfig(
        routing_recovery=enabled, semantic_repair=enabled
    )
    binding = FlexiblePublicationInput(
        accepted=base_snapshot(ctx),
        task_message_id=uuid4(),
        task_message=INTEL,
        request_message=INTEL,
    )
    service = PCBuildApplicationService()

    class Model:
        async def decide(self, message, transcript, allowed, repair, context):
            if repair:
                assert repair.code == "MISSING_EVIDENCE"
                assert "No current evidence" in repair.missing_fields[0]
            return FlexibleDecision(
                action=RespondAction(text=ABSTAIN if repair else CLAIM)
            )

    graph = build_flexible_graph(
        Model(),
        ToolDispatcher(Catalog(), service),
        ctx,
        [],
        Budget(),
        conversation_revision=0,
        publication=binding,
        action_policy=policy,
    )
    result = await graph.ainvoke({"message": INTEL})
    assert result["repairs"] == 1 and result["response"]["text"] == ABSTAIN
    result["decision"]["action"]["text"] = result["response"]["text"] = CLAIM
    with pytest.raises(AnswerValidationError, match="No current evidence"):
        binding.prepare(result, ctx, [], service, 0)



def test_plain_text_cannot_carry_a_claim_once_lookup_evidence_exists():
    # A plain response is conversation, not a result. Verified lookup evidence in the turn does
    # not make an uncited claim publishable, whatever the claim says.
    ctx = context()
    ctx.task_message = INTEL
    row, _ = source(ctx)
    # The user asked for a lookup: the claim must cite matching current evidence, and none is cited.
    with pytest.raises(AnswerValidationError, match="No current evidence"):
        validate_response(RespondAction(text=CLAIM), ctx, [], [row], user_message=INTEL)
    # Nothing the user asked needs evidence, yet the turn holds verified lookup evidence and the
    # text is a claim: it has to go through submit_result so its citations are validated.
    with pytest.raises(ValueError, match="submit_result"):
        validate_response(RespondAction(text=CLAIM), ctx, [], [row], user_message="Cảm ơn bạn")
    # Abstaining is the one plain response that stays possible.
    assert validate_response(
        RespondAction(text=ABSTAIN), ctx, [], [row], user_message="Cảm ơn bạn"
    ).text == ABSTAIN


@pytest.mark.parametrize(
    ("quote", "domain", "valid"),
    [
        ("i5-12400: 12 threads", "www.intel.com", True),
        ("i5-12400F: 12 threads", "intel.com", False),
        ("i5-12400: 6 cores", "intel.com", False),
        ("i5-12400: 12 threads", "intel.com.example.org", False),
    ],
)
def test_both_paths_require_the_selected_subject_attribute_and_final_domain(
    quote, domain, valid
):
    ctx = context()
    ctx.task_message = INTEL
    row, excerpt = source(ctx, quote, domain)
    other, _ = source(ctx, ref="unselected")
    fields = {
        "text": "Kết quả tra cứu",
        "evidence_refs": ["page"],
        "web_excerpts": [excerpt],
    }

    def respond():
        return validate_response(RespondAction(**fields), ctx, [], [row, other])

    def final():
        return validate_final_answer(
            FinalAnswerAction(answer=AnswerCandidate(**fields)),
            [row.result, other.result],
            ctx,
            ANSWER,
            PCBuildApplicationService(),
        )

    for check in (respond, final):
        if valid:
            assert check().evidence_refs == ["page"]
            row.result.constraints_revision += 1
            with pytest.raises(ValueError):
                check()
            row.result.constraints_revision -= 1
        else:
            with pytest.raises(AnswerValidationError, match="No current evidence"):
                check()


def test_correct_quote_cannot_support_a_contradictory_thread_count():
    ctx = context()
    ctx.task_message = INTEL
    row, excerpt = source(ctx)
    with pytest.raises(AnswerValidationError, match="No current evidence"):
        validate_response(
            RespondAction(text=CLAIM, evidence_refs=["page"], web_excerpts=[excerpt]),
            ctx,
            [],
            [row],
        )


def test_saved_part_is_a_subject_but_not_current_driver_evidence():
    ctx = saved_context()
    ctx.saved_build.snapshot.parts[0].name = "RX 6600"
    ctx.task_message = "Tìm driver mới nhất cho GPU trong cấu hình đã lưu"
    with pytest.raises(AnswerValidationError, match="official source is required"):
        validate_response(
            RespondAction(
                text="Đã có bản mới", evidence_refs=[ctx.saved_build.evidence_ref]
            ),
            ctx,
            [],
            [],
        )


def test_pending_task_is_not_a_source_for_a_side_question():
    ctx = context()
    ctx.task_message = "Build PC"
    ctx.history = [
        DialogueTurn(user_text="Tìm RX 6600", assistant_text="Bạn cần bản nào?")
    ]

    def side(message, text):
        return validate_response(
            RespondAction(text=text),
            ctx,
            [CompletionRequirement(kind="BUILD", constraints_revision=0)],
            [],
            user_message=message,
            continuing_pending=True,
        )

    assert side("Driver là gì?", "Driver giúp hệ điều hành giao tiếp với thiết bị.")
    assert side(INTEL, "Bạn cần thông tin phiên bản nào?")
    assert side("Xin chào", "Xin chào!")
    for question in (
        "Còn giá mẫu đó?",
        "Tìm driver mới nhất cho mẫu đó",
        INTEL,
        "CPU Ryzen 7600 tương thích với mainboard B650 không?",
    ):
        with pytest.raises(AnswerValidationError):
            side(question, CLAIM)


def test_multi_intent_needs_both_sources():
    ctx = context()
    ctx.task_message = INTEL + " Tìm driver mới nhất cho RX 6600"
    cpu, cite = source(ctx)
    gpu, driver = source(ctx, "RX 6600 driver release 26", "amd.com", "driver")

    def submit(quotes):
        return validate_final_answer(
            FinalAnswerAction(
                answer=AnswerCandidate(
                    text="Thông tin từ nhà sản xuất",
                    evidence_refs=[q.evidence_ref for q in quotes],
                    web_excerpts=quotes,
                )
            ),
            [cpu.result, gpu.result],
            ctx,
            ANSWER,
            PCBuildApplicationService(),
        )

    with pytest.raises(AnswerValidationError, match="official source is required"):
        submit([cite])
    assert submit([cite, driver]).status == "COMPLETED"


def test_driver_and_compatibility_are_distinct_obligations():
    ctx = context()
    ctx.task_message = "Ryzen 7600 và B650 có tương thích không? Tìm driver cho RX 6600"
    pair, quote = source(ctx, "Ryzen 7600 compatible with B650", "example.org")
    with pytest.raises(AnswerValidationError, match="official source is required"):
        validate_response(
            RespondAction(text="Kết quả", evidence_refs=["page"], web_excerpts=[quote]),
            ctx,
            [],
            [pair],
        )


def test_catalog_candidates_are_independent_but_comparisons_require_every_target():
    from ai_service.capabilities.assistant.react.contracts import ComparisonResult
    from ai_service.capabilities.assistant.react.evidence_requirements import (
        require_evidence,
    )
    from ai_service.capabilities.assistant.react.submissions import matches_lookup
    from ai_service.capabilities.assistant.react.tools import validate_answer

    ctx = context()
    message = "Shop có RTX 4060 hoặc RTX 4070 không?"
    products = [
        Catalog().product.model_copy(update={
            "product_id": uuid4(), "name": name, "evidence_ref": f"product:{index}"
        })
        for index, name in enumerate(["RTX 4060", "RTX 4070", "RTX 4070 Ti"])
    ]
    assert [matches_lookup(message, None, p) for p in products] == [True, True, False]
    refs = [p.evidence_ref for p in products[:2]]
    result = ToolResult(
        tool="compare_products", tool_call_id="comparison", status="COMPLETED",
        input_hash="a" * 64, constraints_revision=0, evidence_refs=refs,
        result=ComparisonResult(products=products[:2]),
    )
    answer = AnswerCandidate(text="Kết quả", evidence_refs=refs)
    require_evidence(message, ctx, [result], [answer])
    answer.evidence_refs = refs[:1]
    require_evidence(message, ctx, [result], [answer])
    task = CompletionRequirement(kind="COMPARE", product_ids=[p.product_id for p in products[:2]])
    with pytest.raises(AnswerValidationError, match="Comparison completion"):
        validate_answer(answer, [result], ctx, [task])


@pytest.mark.asyncio
async def test_driver_clarification_revalidated_as_server_question():
    from ai_service.capabilities.assistant.react.actions import LookupField
    from ai_service.capabilities.assistant.react.control_actions import (
        normalize_control,
    )
    from ai_service.capabilities.assistant.react.dialogue import lookup_clarification

    ctx = context()
    message = "Tìm driver mới nhất cho RX 6600"
    binding = FlexiblePublicationInput(
        accepted=base_snapshot(ctx), task_message_id=uuid4(), task_message=message, request_message=message
    )
    call = ToolCall(call_id="ask", name="ask_clarification", arguments={"field": "operating_system"})

    class Model:
        async def decide(self, message, transcript, allowed, repair, context):
            assert call.name in context.offered_controls
            return normalize_control(call, transcript, message, context)

    service = PCBuildApplicationService()
    graph = build_flexible_graph(
        Model(), ToolDispatcher(Catalog(), service), ctx, [], Budget(),
        conversation_revision=0, publication=binding,
    )
    result = await graph.ainvoke({"message": message})
    assert result["repairs"] == 0
    assert not result["ledger"]
    assert "hệ điều hành" in result["response"]["text"]
    # Only the server-rendered question for the typed field can be published.
    typed = lookup_clarification(LookupField.OPERATING_SYSTEM)
    assert validate_response(typed, ctx, [], [], user_message=message).text == result["response"]["text"]
    forged = typed.model_copy(update={"text": "Windows 11 hỗ trợ driver 999, bạn đã cài chưa?"})
    with pytest.raises(ValueError):
        validate_response(forged, ctx, [], [], user_message=message)
    result["decision"]["action"]["text"] = result["response"]["text"] = "Driver 999 đã phát hành."
    with pytest.raises(ValueError):
        binding.prepare(result, ctx, [], service, 0)


@pytest.mark.parametrize(("name", "field", "amount", "unit"), [
    ("VRAM", "vram_gb", 8, "GB"), ("TDP", "tdp_watts", 65, "W"),
])
def test_measured_claims_prefer_structured_specs(name, field, amount, unit):
    from ai_service.capabilities.assistant.react.evidence_requirements import (
        _web_attribute_support,
    )

    product = Catalog().product
    product.specifications = {field: amount}
    claim = AnswerCandidate(text=f"{name} 999{unit}")
    request = name.casefold()
    assert not _web_attribute_support(request, f"{request} {amount}{unit}", claim)
    row = catalog_record([product])
    with pytest.raises(AnswerValidationError):
        submit_specs(row, f"Shop cho mình biết {name}?", [], claim.text)
    answer = submit_specs(row, f"Shop cho mình biết {name}?", [], f"{name} {amount}{unit}")
    assert answer.status == "COMPLETED"
    assert str(amount) in answer.text and f"{name} {amount}{unit}" in answer.text


def catalog_record(products):
    return ToolResult(
        tool="search_catalog", tool_call_id="lookup", status="COMPLETED",
        input_hash="a" * 64, constraints_revision=0,
        result=CatalogResult(products=products),
        evidence_refs=[p.evidence_ref for p in products],
    )


def submit_specs(row, question, fields, prose, tasks=ANSWER):
    ctx = context()
    ctx.completion_requirements = tasks
    action = FinalAnswerAction(answer=AnswerCandidate(
        text=prose, evidence_refs=row.evidence_refs, specs=fields,
        explanation=ConsultationExplanation(text=prose, evidence_refs=row.evidence_refs),
    ))
    return validate_final_answer(
        action, [row], ctx, tasks, PCBuildApplicationService(), user_message=question,
    )


def test_bound_fields_never_publish_unverified_prose_or_cross_product_values():
    product = Catalog().product
    product.name = "CPU Ryzen 5 7600"
    product.specifications = {"tdp_watts": 65, "recommended_psu_w": 550}
    question = "Shop cho mình biết TDP và nguồn đề xuất của Ryzen 7600?"
    fields = list(product.specifications)
    row = catalog_record([product])
    original = row.model_dump()
    # Contradictory TDP claim in explanation must be rejected even when specs are bound.
    with pytest.raises(AnswerValidationError, match="tdp"):
        submit_specs(row, question, fields, "Nguồn nên dùng là 65W, TDP: 550W.")
    # Grounded explanation is preserved alongside canonical specs.
    answer = submit_specs(
        row, question, fields, "CPU Ryzen 5 7600 có TDP 65W và nguồn đề xuất 550W."
    )
    assert answer.status == "COMPLETED"
    assert "CPU Ryzen 5 7600 có TDP 65W" in answer.text
    assert "tdp watts: 65" in answer.text and "recommended psu w: 550" in answer.text
    assert row.model_dump() == original
    row.constraints_revision += 1
    with pytest.raises(ValueError, match="revision"):
        submit_specs(row, question, fields, "test")


def test_fields_follow_each_product_and_unknowns_never_echo_model_keys():
    from ai_service.capabilities.assistant.react.contracts import CatalogBinding

    first = Catalog().product
    first.name = "Board A"
    first.specifications = {"ram_slots": 4, "m2_slots": 2}
    second = first.model_copy(update={
        "product_id": uuid4(), "name": "Board B", "evidence_ref": "other",
        "specifications": {"ram_slots": 0, "m2_slots": None},
    })
    row = catalog_record([first, second])
    question = "Shop cho mình xem thông số khe RAM và M.2 trên từng bo?"
    tasks = [CompletionRequirement(kind="ANSWER", product_ids=[first.product_id, second.product_id])]
    # Optional global specs render only where present on each product without false UNRESOLVED.
    answer = submit_specs(row, question, ["ram_slots", "m2_slots"], "Board A có 4 khe RAM và 2 khe M.2.", tasks)
    assert answer.status == "COMPLETED"
    a, b = answer.text.split("Board B")
    assert "ram slots: 4" in a and "m2 slots: 2" in a
    assert "ram slots: 0" in b and "m2 slots" not in b
    # Explicit missing-spec binding on a general spec request marks UNRESOLVED.
    ctx = context()
    ctx.completion_requirements = tasks
    missing_action = FinalAnswerAction(
        answer=AnswerCandidate(
            text="Board B chưa có thông tin khe M.2.",
            evidence_refs=row.evidence_refs,
            catalog_bindings=[
                CatalogBinding(ref=first.evidence_ref, key="ram_slots"),
                CatalogBinding(ref=first.evidence_ref, key="m2_slots"),
                CatalogBinding(ref=second.evidence_ref, key="ram_slots"),
                CatalogBinding(ref=second.evidence_ref, key=None),
            ],
            explanation=ConsultationExplanation(
                text="Board B chưa có thông tin khe M.2.", evidence_refs=row.evidence_refs
            ),
        )
    )
    unresolved = validate_final_answer(
        missing_action, [row], ctx, tasks, PCBuildApplicationService(), user_message=question
    )
    assert unresolved.reason == "PRODUCT_FOUND_BUT_SPEC_MISSING"
    assert unresolved.status == "UNRESOLVED"
    # Unknown global keys are never echoed in published output.
    bad = submit_specs(row, question, ["invented"], "Tóm tắt cấu hình bo mạch.", tasks)
    assert "invented" not in bad.text
    tasks[0].product_ids.pop()
    with pytest.raises(AnswerValidationError, match="outside"):
        submit_specs(row, question, ["ram_slots"], "test", tasks)


def test_catalog_exploration_does_not_grant_wrong_subject_evidence():

    question = "Shop có RTX 4060 không?"
    product = Catalog().product
    product.name = "RTX 5060"
    product.specifications = {"vram_gb": 8}
    with pytest.raises(AnswerValidationError, match="search_catalog"):
        submit_specs(catalog_record([product]), question, ["vram_gb"], "Có")
    correct = product.model_copy(update={
        "product_id": uuid4(), "name": "RTX 4060", "evidence_ref": "correct",
    })
    with pytest.raises(AnswerValidationError, match="search_catalog"):
        submit_specs(catalog_record([correct, product]), question, ["vram_gb"], "Có")


def test_negative_lookup_accepts_category_alias_but_not_an_unrequested_filter():
    from ai_service.capabilities.assistant.react.submissions import matches_lookup

    def matches(query):
        record = ToolRecord(call=ToolCall(
            name="search_catalog", call_id="query", arguments={"query": query}
        ))
        return matches_lookup("Shop có mainboard B650 không?", record)

    assert matches("motherboard B650")
    assert not matches("motherboard B650 white")
    assert not matches("motherboard B550")


@pytest.mark.asyncio
async def test_catalog_size_standard_is_not_a_physical_measurement():
    from ai_service.capabilities.assistant.react.control_actions import (
        submission_decision,
    )

    ctx = context()
    ctx.task_message = "Mainboard ở shop có kích thước chuẩn nào?"
    catalog = Catalog()
    catalog.product.name = "Mainboard"
    catalog.product.specifications = {"form_factor": "Mini-ITX", "socket": "AM5"}
    service = PCBuildApplicationService()
    call = ToolCall(call_id="search", name="search_catalog", arguments={"query": "Mainboard"})
    result = await ToolDispatcher(catalog, service).execute(call, ctx)
    row = ToolRecord(call=call, result=result, origin_run_id=ctx.run_id)

    def submit(text, message=None, *, specs=None):
        decision = submission_decision(
            {"results": [{"explanation": text, "refs": result.evidence_refs, "specs": specs or []}]},
            [row], ctx,
        )
        return validate_final_answer(decision.action, [result], ctx, ANSWER, service, user_message=message)

    assert submit("Form factor: Mini-ITX").status == "COMPLETED"
    assert submit("Mini-ITX", specs=["1:form_factor"]).status == "COMPLETED"
    with pytest.raises(AnswerValidationError):
        submit("Mini-ITX, 900mm", specs=["1:form_factor"])
    for claim in ("Form factor: ATX", "Socket AM5", "Mini-ITX, 900mm"):
        with pytest.raises(AnswerValidationError):
            submit(claim)
    with pytest.raises(AnswerValidationError):
        submit("Mini-ITX", "Mainboard ở shop kích thước bao nhiêu mm?")


def test_stock_is_not_product_visibility_and_nvme_is_not_any_ssd():
    ctx = context()
    ctx.task_message = "SSD NVMe ở shop còn hàng không?"
    product = Catalog().product
    product.name = "SSD SATA"
    row = ToolResult(
        tool="search_catalog",
        tool_call_id="search",
        status="COMPLETED",
        input_hash="a" * 64,
        constraints_revision=0,
        result=CatalogResult(products=[product]),
        evidence_refs=[product.evidence_ref],
    )
    action = FinalAnswerAction(
        answer=AnswerCandidate(text="Kết quả", evidence_refs=row.evidence_refs)
    )

    def submit():
        return validate_final_answer(
            action, [row], ctx, ANSWER, PCBuildApplicationService()
        )

    with pytest.raises(AnswerValidationError):
        submit()
    product.in_stock = False
    with pytest.raises(AnswerValidationError):
        submit()
    product.name = "SSD NVMe"
    assert "Hết hàng" in submit().text


@pytest.mark.parametrize(
    ("request_text", "version", "valid"),
    [
        ("driver mới nhất", "latest", True),
        ("driver moi nhat", None, True),
        ("latest driver", "LATEST", True),
        ("driver mới nhất", "531.64", False),
        ("driver phiên bản 531.64", "531.64", True),
        ("driver v531.64", "531.64", True),
        ("driver 531.64", "531.64.0", False),
        ("driver 531.64", "latest", False),
        ("driver 531.64", None, False),
        ("driver", None, True),
        ("driver", "latest", False),
        ("driver", "4070", False),
        ("driver", "11", False),
        ("driver", "531.64", False),
        ("Tìm game mới nhất. Tìm driver", "latest", False),
    ],
)
def test_driver_version_semantics(request_text, version, valid):
    from ai_service.capabilities.assistant.react.web_research import research_requests

    args = ResearchDriverArgs(component_name="RTX 4070", version=version)
    if valid:
        query = research_requests(args, {}, {})[0].query.query
        assert query.endswith(version or "latest")


def test_revalidation_rejects_a_catalog_only_answer_for_official_specs():
    from ai_service.capabilities.assistant.react.publication import (
        prepare_answer_publication,
    )

    ctx = context()
    product = Catalog().product
    product.name = "Intel i5-12400"
    product.specifications = {"threads": 12}
    call = ToolCall(
        call_id="catalog", name="search_catalog", arguments={"query": product.name}
    )
    item = ToolResult(
        tool=call.name,
        tool_call_id=call.call_id,
        status="COMPLETED",
        input_hash=call_hash(call, ctx),
        constraints_revision=0,
        result=CatalogResult(products=[product]),
        evidence_refs=[product.evidence_ref],
    )
    action = FinalAnswerAction(
        answer=AnswerCandidate(text="Kết quả", evidence_refs=item.evidence_refs)
    )
    answer = validate_final_answer(
        action, [item], ctx, ANSWER, PCBuildApplicationService()
    )
    values = {
        "phase": "READY_TO_PUBLISH",
        "working_requirements": ctx.requirements.model_dump(mode="json"),
        "decision": FlexibleDecision(action=action).model_dump(mode="json"),
        "answer": answer.model_dump(mode="json"),
        "ledger": [
            ToolRecord(call=call, result=item, origin_run_id=ctx.run_id).model_dump(
                mode="json"
            )
        ],
    }
    with pytest.raises(AnswerValidationError, match="No current evidence"):
        prepare_answer_publication(
            values,
            base_snapshot(ctx),
            ctx,
            ANSWER,
            PCBuildApplicationService(),
            user_message=INTEL,
        )

    question = "Shop cho biết Intel i5-12400 có bao nhiêu luồng?"
    action.answer.specs = ["threads"]
    values["decision"] = FlexibleDecision(action=action).model_dump(mode="json")
    values["answer"] = validate_final_answer(
        action, [item], ctx, ANSWER, PCBuildApplicationService(), user_message=question,
    ).model_dump(mode="json")

    def publish():
        return prepare_answer_publication(
            values, base_snapshot(ctx), ctx, ANSWER, PCBuildApplicationService(),
            user_message=question,
        )

    assert "threads: 12" in publish().answer.text
    values["answer"]["text"] = CLAIM
    with pytest.raises(ValueError, match="revalidated"):
        publish()
