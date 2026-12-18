"""Model interaction is text/native calls; application owns business outcomes."""

import json
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage
from test_native_react_model import Provider
from test_react_tools import Catalog, context

from ai_service.capabilities.assistant.react.contracts import (
    CompletionRequirement,
    PendingConversationContext,
    ToolCall,
    ToolName,
    ToolRecord,
)
from ai_service.capabilities.assistant.react.control_actions import normalize_control
from ai_service.capabilities.assistant.react.dialogue import pending_context
from ai_service.capabilities.assistant.react.outcomes import TaskOutcome
from ai_service.capabilities.assistant.react.published_state import (
    FlexiblePublishedState,
)
from ai_service.capabilities.assistant.react.tools import ToolDispatcher
from ai_service.capabilities.assistant.requirements.diagnostics import CompilationReason
from ai_service.capabilities.pc_builder.application.service import (
    PCBuildApplicationService,
)
from ai_service.infrastructure.providers.react_model import (
    NativeFlexibleModel,
    build_react_request,
)


@pytest.mark.asyncio
@pytest.mark.parametrize("provider_name", ["openai", "gemini"])
async def test_plain_text_becomes_response_without_fabricating_business_outcome(
    provider_name,
):
    text = "Chào bạn! Bạn cần tư vấn cấu hình hay chọn linh kiện?"
    provider = Provider(AIMessage(content=text), name=provider_name)
    decision = await NativeFlexibleModel(provider).decide(
        "Chào bạn", [], (ToolName.SEARCH_CATALOG,), None, context()
    )
    assert decision is not None
    assert decision.action.kind == "RESPOND"
    assert decision.action.text == text
    assert not hasattr(decision.action, "outcome")
    assert not hasattr(decision.action, "task_outcomes")


def test_model_request_exposes_small_native_controls_without_decision_envelope():
    from test_saved_build_explanation import saved_context

    trusted = saved_context()
    trusted.completion_requirements = [CompletionRequirement(kind="ANSWER")]
    messages, schemas = build_react_request(
        "GPU?", [], (ToolName.SEARCH_CATALOG,), None, trusted
    )
    system = messages[0].content
    assert "FlexibleDecision" not in system
    assert '"discriminator"' not in system
    by_name = {schema["name"]: schema for schema in schemas}
    assert {"search_catalog", "submit_result"} <= by_name.keys()
    assert "propose_requirements" not in by_name
    # One answer task may need a missing input (typed field); several tasks never do.
    assert "ask_clarification" in by_name
    # The graph sets eligibility from the route; a bare context exposes no BUILD control.
    eligible = trusted.model_copy(update={"build_proposal_allowed": True})
    _, build_schemas = build_react_request(
        "Build PC", [], (ToolName.SEARCH_CATALOG,), None, eligible
    )
    build_by_name = {schema["name"]: schema for schema in build_schemas}
    assert {
        "search_catalog",
        "propose_requirements",
        "submit_result",
    } <= build_by_name.keys()
    for name in ("propose_requirements", "submit_result"):
        schema = json.dumps(build_by_name[name]["parameters"])
        assert "FlexibleDecision" not in schema
        assert '"outcome"' not in schema
        assert '"status"' not in schema
        assert "schema_version" not in build_by_name[name]["parameters"].get("properties", {})


def test_model_gets_pending_build_fields_when_user_answers_a_clarification():
    trusted = context()
    trusted.completion_requirements = [
        CompletionRequirement(kind="BUILD", constraints_revision=0)
    ]
    trusted.pending = pending_context(
        FlexiblePublishedState(
            conversation_id=trusted.conversation_id,
            task_message_id=uuid4(),
            task_message="Build PC",
            status="WAITING_INPUT",
            waiting_message="Ngân sách tối đa của bạn là bao nhiêu?",
            waiting_tasks=[
                TaskOutcome(
                    task=trusted.completion_requirements[0], status="UNRESOLVED"
                )
            ],
            clarification={
                "question": "Ngân sách tối đa của bạn là bao nhiêu?",
                "missing_fields": [CompilationReason.BUDGET_REQUIRED.value],
            },
        )
    )

    messages_unauthorized, _ = build_react_request("30 triệu", [], (), None, trusted)
    assert "call propose_requirements before replying" not in messages_unauthorized[0].content

    trusted.build_mutation_allowed = True
    messages, _ = build_react_request("30 triệu", [], (), None, trusted)
    instruction, data = messages[0].content.split(" Application context (data): ", 1)
    assert json.loads(data)["pending"]["missing_fields"] == ["BUDGET_REQUIRED"]
    assert "call propose_requirements before replying" in instruction


@pytest.mark.parametrize(
    ("raw_operator", "expected_operator"),
    [(None, "LTE"), ("LTE", "LTE"), ("EQ", "EQ")],
)
def test_bare_budget_reply_uses_pending_spending_cap(raw_operator, expected_operator):
    trusted = context()
    trusted.pending = PendingConversationContext(
        question="Ngân sách tối đa của bạn là bao nhiêu?",
        missing_fields=[CompilationReason.BUDGET_REQUIRED],
    )
    item: dict[str, object] = {
        "subject": "SETUP",
        "predicate": "budget",
        "value": 30_000_000,
        "unit": "VND",
        "quote": "30 triệu",
    }
    if raw_operator is not None:
        item["operator"] = raw_operator
    call = ToolCall(
        call_id="budget",
        name="propose_requirements",
        arguments={"items": [item]},
    )
    decision = normalize_control(call, [], "30 triệu", trusted)
    assert decision.action.draft.items[0].operator == expected_operator


@pytest.mark.asyncio
@pytest.mark.parametrize("provider_name", ["openai", "gemini"])
async def test_native_control_call_normalizes_to_internal_action(provider_name):
    trusted = context()
    trusted.build_mutation_allowed = True
    control = "propose_requirements"
    arguments = {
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
    }
    before = trusted.model_dump(mode="json")
    provider = Provider(
        AIMessage(
            content="Accompanying text is not a separate response",
            tool_calls=[{"id": "control", "name": control, "args": arguments}],
        ),
        name=provider_name,
    )
    decision = await NativeFlexibleModel(provider).decide(
        "Tư vấn PC", [], (ToolName.SEARCH_CATALOG,), None, trusted
    )
    assert decision is not None
    assert decision.action.kind == control.upper()
    assert decision.action.draft.items[0].value.amount == 32
    assert decision.action.source_text == "RAM 32GB"
    assert trusted.model_dump(mode="json") == before
    assert "search_catalog" in {tool["name"] for tool in provider.model.tools}


@pytest.mark.asyncio
async def test_submit_result_selects_canonical_evidence_without_model_outcome():
    trusted, catalog = context(), Catalog()
    trusted.completion_requirements = [CompletionRequirement(kind="ANSWER")]
    call = ToolCall(
        call_id="catalog-read", name="search_catalog", arguments={"query": "GPU"}
    )
    result = await ToolDispatcher(catalog, PCBuildApplicationService()).execute(
        call, trusted
    )
    record = ToolRecord(call=call, result=result, origin_run_id=trusted.run_id)
    provider = Provider(
        AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "submit",
                    "name": "submit_result",
                    "args": {
                        "results": [
                            {
                                "task_index": 0,
                                "text": "Sản phẩm hiện có trong catalog.",
                                "refs": result.evidence_refs,
                            }
                        ]
                    },
                }
            ],
        )
    )
    decision = await NativeFlexibleModel(provider).decide(
        "GPU?", [record], (ToolName.SEARCH_CATALOG,), None, trusted
    )
    assert decision is not None
    assert decision.action.kind == "FINAL_ANSWER"
    assert decision.action.outcome == "ANSWERED"
    assert decision.action.answer.evidence_refs == result.evidence_refs
    assert catalog.calls == 1


@pytest.mark.asyncio
async def test_selecting_build_ref_resolves_its_canonical_refs_before_explanation(
    realistic_catalog,
):
    from test_requirement_pipeline import rows, state

    from ai_service.capabilities.assistant.react.actions import FlexibleDecision
    from ai_service.capabilities.assistant.react.outcomes import validate_final_answer
    from ai_service.capabilities.assistant.react.submissions import (
        ResultSelection,
        SubmitResults,
        derive_final_action,
        evidence_requirements,
    )

    trusted = context(state(), rows(realistic_catalog))
    service = PCBuildApplicationService()
    call = ToolCall(call_id="build", name="build_pc", arguments={})
    result = await ToolDispatcher(Catalog(), service).execute(call, trusted)
    record = ToolRecord(call=call, result=result, origin_run_id=trusted.run_id)
    selected = SubmitResults(
        results=[
            ResultSelection(
                text="Untrusted price 1 VND",
                build_ref=result.result.build_ref,
                explanation="Lựa chọn bám theo ngân sách.",
            )
        ]
    )
    action = derive_final_action(selected, [record])
    assert action.answer.evidence_refs == result.evidence_refs
    validated = validate_final_answer(
        action,
        [result],
        trusted,
        [
            CompletionRequirement(
                kind="BUILD", constraints_revision=trusted.requirements.revision
            )
        ],
        service,
    )
    assert validated.outcome == "BUILT"
    assert "Untrusted price" not in validated.text

    fallback = FlexibleDecision(
        action={"kind": "RESPOND", "text": "Đây là cấu hình 1 VND"}
    )
    obligations = evidence_requirements(fallback, [record], trusted)
    assert [task.kind for task in obligations] == ["BUILD"]


@pytest.mark.asyncio
async def test_multiple_control_calls_reject_entire_provider_response():
    call = {
        "name": "propose_requirements",
        "args": {
            "items": [
                {
                    "subject": "SETUP",
                    "predicate": "budget",
                    "operator": "LTE",
                    "value": 20_000_000,
                    "unit": "VND",
                    "quote": "20 triệu",
                }
            ]
        },
    }
    provider = Provider(
        AIMessage(
            content="Do not publish this accompanying response",
            tool_calls=[call | {"id": "one"}, call | {"id": "two"}],
        )
    )
    decision = await NativeFlexibleModel(provider).decide(
        "Build PC 20 triệu", [], (ToolName.SEARCH_CATALOG,), None, context()
    )
    assert decision is None


@pytest.mark.asyncio
async def test_grounded_side_answer_does_not_complete_the_pending_build():
    from ai_service.capabilities.assistant.react.dialogue import validate_response

    trusted, catalog = context(), Catalog()
    task = CompletionRequirement(kind="BUILD", constraints_revision=0)
    trusted.completion_requirements = [task]
    call = ToolCall(call_id="price", name="search_catalog", arguments={"query": "GPU"})
    result = await ToolDispatcher(catalog, PCBuildApplicationService()).execute(
        call, trusted
    )
    records = [ToolRecord(call=call, result=result, origin_run_id=trusted.run_id)]
    provider = Provider(
        AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "side-result",
                    "name": "submit_result",
                    "args": {
                        "results": [
                            {
                                "task_index": None,
                                "text": "Giá tra từ catalog.",
                                "refs": result.evidence_refs,
                            }
                        ]
                    },
                }
            ],
        )
    )
    decision = await NativeFlexibleModel(provider).decide(
        "Giá con đó hiện tại?",
        records,
        (ToolName.SEARCH_CATALOG,),
        None,
        trusted,
    )
    assert decision.action.kind == "RESPOND"
    response = validate_response(
        decision.action, trusted, [task], records, continuing_pending=True
    )
    assert response.text == "Giá tra từ catalog."
    assert response.evidence_refs == result.evidence_refs
    assert not hasattr(response, "outcome")
    with pytest.raises(ValueError, match="business result"):
        validate_response(decision.action, trusted, [task], records)


def test_submit_result_tool_schema_requires_explanation_first():
    from ai_service.capabilities.assistant.react.model_contracts import (
        EvidenceSubmissionInput,
    )
    from ai_service.infrastructure.providers.tool_schema import model_tool_schema

    schema = model_tool_schema(EvidenceSubmissionInput)
    item_schema = schema["properties"]["results"]["items"]
    assert next(iter(item_schema["properties"])) == "explanation"
    assert "text" not in item_schema["properties"]
    assert "explanation" in item_schema["required"]


def test_model_tool_schema_strips_grammar_bloating_constraints():
    import json

    from ai_service.capabilities.assistant.react.control_actions import (
        RequirementProposalInput,
    )
    from ai_service.infrastructure.providers.tool_schema import model_tool_schema

    schema = model_tool_schema(RequirementProposalInput)
    serialized = json.dumps(schema)
    for key in (
        '"minItems"',
        '"maxItems"',
        '"minLength"',
        '"maxLength"',
        '"minimum"',
        '"maximum"',
        '"pattern"',
        '"format"',
    ):
        assert key not in serialized


@pytest.mark.parametrize(
    ("raw_operator", "expected_operator"),
    [(None, "LTE"), ("EQ", "EQ"), ("LTE", "LTE")],
)
def test_budget_operator_defaults_to_lte_when_omitted_and_preserves_explicit_operator(
    raw_operator, expected_operator
):
    trusted = context()
    assert trusted.pending is None
    item: dict[str, object] = {
        "subject": "SETUP",
        "predicate": "budget",
        "value": 25_000_000,
        "unit": "VND",
        "quote": "tầm 25 triệu",
    }
    if raw_operator is not None:
        item["operator"] = raw_operator
    call = ToolCall(
        call_id="budget",
        name="propose_requirements",
        arguments={"items": [item]},
    )
    decision = normalize_control(call, [], "Build PC tầm 25 triệu", trusted)
    assert decision.action.draft.items[0].operator == expected_operator


def test_unitless_quantity_quote_downgrades_guessed_unit_and_formats_vietnamese():
    from ai_service.capabilities.assistant.react.waiting_publication import (
        _format_pending_resolution_message,
    )
    from ai_service.capabilities.assistant.requirements.resolver import resolve_draft
    from ai_service.capabilities.assistant.requirements.units import (
        UnresolvedQuantityValue,
    )

    message = "Build PC 25 triệu chơi game 1080p, RAM 32"
    call = ToolCall(
        call_id="ram_no_unit",
        name="propose_requirements",
        arguments={
            "items": [
                {
                    "subject": "RAM",
                    "predicate": "capacity",
                    "value": 32,
                    "unit": "GB",
                    "quote": "RAM 32",
                }
            ]
        },
    )
    decision = normalize_control(call, [], message, context())
    assert isinstance(decision.action.draft.items[0].value, UnresolvedQuantityValue)
    assert decision.action.draft.items[0].value.amount == 32

    resolution = resolve_draft(
        decision.action.draft,
        message_id=uuid4(),
        message=message,
        state=context().requirements,
        catalog=[],
    )
    assert resolution.patch is None
    assert [item.reason for item in resolution.pending] == ["QUANTITY_UNIT_REQUIRED"]
    rendered = _format_pending_resolution_message(
        ["QUANTITY_UNIT_REQUIRED", "QUANTITY_EVIDENCE_MISMATCH"]
    )
    assert "QUANTITY_" not in rendered
    assert "đơn vị" in rendered


@pytest.mark.asyncio
async def test_submit_result_tolerates_empty_explanation_refs_tool_name_and_raw_build_uuid(
    realistic_catalog,
):
    from test_requirement_pipeline import rows, state

    trusted = context(state(), rows(realistic_catalog))
    dispatcher = ToolDispatcher(Catalog(), PCBuildApplicationService())
    build_call = ToolCall(call_id="build", name="build_pc", arguments={})
    build_result = await dispatcher.execute(build_call, trusted)
    records = [
        ToolRecord(call=build_call, result=build_result, origin_run_id=trusted.run_id)
    ]
    build_ref = str(build_result.result.build_ref)

    messages, _ = build_react_request(
        "Build PC 25 triệu chơi game 1080p",
        records,
        (ToolName.SEARCH_CATALOG,),
        None,
        trusted,
    )
    assert f'"evidence_ref":"build:{build_ref}"' in messages[0].content

    for args in (
        {
            "results": [
                {
                    "build_ref": build_ref,
                    "explanation": "Cấu hình phù hợp gaming 1080p.",
                    "explanation_refs": [],
                }
            ]
        },
        {
            "results": [
                {
                    "calls": ["build_pc"],
                    "explanation": "Cấu hình phù hợp gaming 1080p.",
                }
            ]
        },
        {
            "results": [
                {
                    "refs": [build_ref],
                    "explanation": "Cấu hình phù hợp gaming 1080p.",
                }
            ]
        },
    ):
        call = ToolCall(call_id="submit", name="submit_result", arguments=args)
        decision = normalize_control(call, records, "Build PC", trusted)
        assert decision.action.kind == "FINAL_ANSWER"
        assert decision.action.outcome == "BUILT"
        assert decision.action.answer.build_ref == build_result.result.build_ref
        assert decision.action.answer.evidence_refs == [f"build:{build_ref}"]
        assert decision.action.answer.explanation is not None
        assert decision.action.answer.explanation.evidence_refs == [
            f"build:{build_ref}"
        ]


@pytest.mark.asyncio
async def test_unresolved_tasks_plain_text_transitions_to_waiting_input():
    from test_flexible_publication import base_snapshot
    from test_react_graph import Budget

    from ai_service.capabilities.assistant.react.actions import (
        FlexibleDecision,
        RespondAction,
    )
    from ai_service.capabilities.assistant.react.snapshot_publication import (
        FlexiblePublicationInput,
    )
    from ai_service.capabilities.assistant.requirements.tasks import (
        TaskDraft,
        TaskDraftBatch,
        TaskEvidence,
    )
    from ai_service.infrastructure.graph.flexible import build_flexible_graph

    class AmbiguousCatalog(Catalog):
        async def resolve(self, mention: str):
            second = self.product.model_copy(
                update={
                    "product_id": uuid4(),
                    "name": "MSI RTX 4060 Ventus",
                    "evidence_ref": "catalog:product:second",
                }
            )
            return [self.product, second]

    class Model:
        async def decide(self, message, transcript, allowed, repair, ctx=None):
            return FlexibleDecision(
                action=RespondAction(text="Bạn muốn chọn mẫu RTX 4060 nào?"),
                registration=TaskDraftBatch(
                    tasks=[
                        TaskDraft(
                            kind="COMPARE",
                            start=0,
                            end=len(message),
                            quote=message,
                            subjects=[
                                TaskEvidence(start=8, end=16, quote="RTX 4060"),
                                TaskEvidence(start=20, end=28, quote="RTX 4070"),
                            ],
                        )
                    ]
                ),
            )

    trusted, products = context(), AmbiguousCatalog()
    message = "So sánh RTX 4060 và RTX 4070"
    flow = build_flexible_graph(
        Model(),
        ToolDispatcher(products, PCBuildApplicationService()),
        trusted,
        [],
        Budget(),
        conversation_revision=0,
        task_catalog=products,
        publication=FlexiblePublicationInput(
            accepted=base_snapshot(trusted),
            task_message_id=uuid4(),
            task_message=message,
            request_message=message,
        ),
    )
    terminal = await flow.ainvoke({"message": message})
    assert terminal["phase"] == "WAITING_INPUT"
    assert terminal["clarification"]["missing_fields"] == ["AMBIGUOUS"]
    assert terminal["accepted_snapshot"]["flexible"]["status"] == "WAITING_INPUT"
    assert (
        terminal["accepted_snapshot"]["flexible"]["pending_task_resolution"]
        is not None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider_name", "expected_method"),
    [("gemini", "function_calling"), ("openai", "json_schema")],
)
async def test_structured_extractors_use_provider_compatible_output_method(
    provider_name, expected_method
):
    from ai_service.capabilities.assistant.public_contracts import (
        ClarificationItemV1,
        PublicClarificationV1,
    )
    from ai_service.capabilities.assistant.react.action_policy import (
        RequestIntent,
        TurnRoute,
    )
    from ai_service.capabilities.assistant.source_quotes import (
        QuotedUnitChoice,
        QuotedUnitSelection,
    )
    from ai_service.infrastructure.providers.requirement_extractor import (
        NativeRequirementExtractor,
    )
    from ai_service.infrastructure.providers.task_extractor import NativeTaskExtractor

    calls: list[tuple[type, str | None]] = []

    class PassThroughAttempts:
        async def invoke(self, kind, operation, key, dispatch):
            return await dispatch()

    class FakeStructuredModel:
        def __init__(self, response):
            self.response = response

        async def ainvoke(self, messages):
            return self.response

    class FakeChatModel:
        def __init__(self, responses):
            self.responses = iter(responses)

        def with_structured_output(self, schema, **kwargs):
            calls.append((schema, kwargs.get("method")))
            return FakeStructuredModel(next(self.responses))

    class FakeProvider:
        def __init__(self, responses):
            self.name = provider_name
            self._chat = FakeChatModel(responses)

        def create_model(self):
            return self._chat

    provider = FakeProvider(
        [
            QuotedUnitChoice(
                selections=[
                    QuotedUnitSelection(item_index=0, unit="GB", quote="GB"),
                ]
            ),
            TurnRoute(
                intents=[RequestIntent.GENERAL],
                slots=[],
                sources=[],
                mutation_intent=False,
                requires_clarification=False,
            ),
        ]
    )
    options = PublicClarificationV1(
        pending_message_id=uuid4(),
        constraints_revision=0,
        items=[
            ClarificationItemV1(
                item_index=0,
                reason="QUANTITY_UNIT_REQUIRED",
                quantity_amount=32,
                unit_options=["GB", "TB"],
            )
        ],
    )
    req_extractor = NativeRequirementExtractor(provider, PassThroughAttempts())
    unit_draft = await req_extractor.choose_unit("32 GB", options)
    assert unit_draft.selections[0].unit == "GB"

    task_extractor = NativeTaskExtractor(provider, PassThroughAttempts())
    route = await task_extractor.route({"user_message": "Chào bạn"})
    assert route.intents == [RequestIntent.GENERAL]

    assert calls == [
        (QuotedUnitChoice, expected_method),
        (TurnRoute, expected_method),
    ]


@pytest.mark.asyncio
async def test_proposal_confirmation_without_waiting_tasks_auto_clarifies_core_build():
    from test_flexible_publication import base_snapshot
    from test_react_graph import Budget

    from ai_service.capabilities.assistant.react.snapshot_publication import (
        FlexiblePublicationInput,
        revalidate_flexible_publication,
    )
    from ai_service.capabilities.assistant.react.turn_contracts import TurnRequestV2
    from ai_service.capabilities.assistant.requirements.contracts import (
        Evidence,
        QuantityValue,
        Requirement,
        RequirementPatch,
    )
    from ai_service.capabilities.assistant.requirements.proposals import (
        ProposalConfirmation,
        issue_proposal,
    )
    from ai_service.capabilities.assistant.stateful_contracts import CheckpointRefV1
    from ai_service.infrastructure.graph.flexible import build_flexible_graph

    trusted = context()
    proposal_msg_id = uuid4()
    proposal_text = "Build PC 25 triệu"
    patch = RequirementPatch(
        set_requirements=[
            Requirement(
                id=uuid4(),
                subject="SETUP",
                predicate="budget",
                operator="LTE",
                value=QuantityValue(amount=25_000_000, unit="VND"),
                strength="HARD",
                evidence=Evidence(
                    message_id=proposal_msg_id,
                    start=9,
                    end=17,
                    quote="25 triệu",
                ),
            )
        ]
    )
    pending = issue_proposal(
        trusted.requirements,
        patch,
        {proposal_msg_id: proposal_text},
        owner=trusted.account_id,
        conversation_id=trusted.conversation_id,
        target_revision=trusted.requirements.revision,
    )
    accepted = base_snapshot(trusted).model_copy(
        update={
            "flexible": FlexiblePublishedState(
                conversation_id=trusted.conversation_id,
                task_message_id=proposal_msg_id,
                task_message=proposal_text,
                status="WAITING_INPUT",
                waiting_message="Xác nhận ngân sách 25 triệu?",
                waiting_tasks=[],
                pending_proposal=pending,
            )
        }
    )
    confirmation = ProposalConfirmation(
        proposal_id=pending.proposal_id,
        proposal_hash=pending.proposal_hash,
        target_revision=pending.target_revision,
        base_requirements_hash=pending.base_requirements_hash,
    )

    class FailIfCalledModel:
        async def decide(self, *args, **kwargs):
            raise AssertionError("Model must not be called on proposal confirmation")

    catalog = Catalog()
    service = PCBuildApplicationService()
    flow = build_flexible_graph(
        FailIfCalledModel(),
        ToolDispatcher(catalog, service),
        trusted,
        [],
        Budget(),
        conversation_revision=0,
        task_catalog=catalog,
        publication=FlexiblePublicationInput(
            accepted=accepted,
            task_message_id=proposal_msg_id,
            task_message=proposal_text,
            request_message="Xác nhận đề xuất",
            confirmation=confirmation,
        ),
    )
    terminal = await flow.ainvoke({"message": "Xác nhận đề xuất"})
    assert terminal["phase"] == "WAITING_INPUT"
    assert terminal["clarification"]["missing_fields"] == ["USE_CASE_REQUIRED"]
    assert terminal["accepted_snapshot"]["flexible"]["status"] == "WAITING_INPUT"
    assert terminal["accepted_snapshot"]["flexible"]["pending_proposal"] is None
    assert terminal["accepted_snapshot"]["requirement_state"]["revision"] == 1

    revalidated = revalidate_flexible_publication(
        terminal,
        accepted,
        TurnRequestV2(
            conversation_id=trusted.conversation_id,
            request_id=uuid4(),
            expected_revision=0,
            message="Xác nhận đề xuất",
            confirmation=confirmation,
        ),
        owner=trusted.account_id,
        run_id=trusted.run_id,
        base_ref=CheckpointRefV1(
            thread_id=trusted.conversation_id, checkpoint_id="cp-0"
        ),
        service=service,
    )
    assert revalidated.flexible is not None
    assert revalidated.flexible.clarification is not None
    assert revalidated.flexible.clarification.missing_fields == ["USE_CASE_REQUIRED"]
    assert revalidated.flexible.pending_proposal is None


@pytest.mark.asyncio
async def test_infeasible_build_submission_narrows_mixed_search_catalog_refs(
    realistic_catalog,
):
    from test_requirement_pipeline import requirement, rows

    from ai_service.capabilities.assistant.react.outcomes import validate_final_answer
    from ai_service.capabilities.assistant.requirements.contracts import (
        CanonicalRequirementState,
        QuantityValue,
        TextValue,
    )

    budget = requirement(
        "SETUP",
        "budget",
        QuantityValue(amount=500_000, unit="VND"),
        operator="LTE",
    )
    goal = requirement("WORKLOAD", "use_case", TextValue(text="GAMING_1080P"))
    req_state = CanonicalRequirementState(
        requirements={budget.id: budget},
        goals={goal.id: goal},
    )
    trusted = context(req_state, rows(realistic_catalog))
    service = PCBuildApplicationService()
    dispatcher = ToolDispatcher(Catalog(), service)

    build_call = ToolCall(call_id="build", name="build_pc", arguments={})
    build_result = await dispatcher.execute(build_call, trusted)
    assert build_result.result.search_evidence is not None
    assert build_result.result.search_evidence.outcome == "INFEASIBLE"

    search_call = ToolCall(
        call_id="search", name="search_catalog", arguments={"query": "GPU"}
    )
    search_result = await dispatcher.execute(search_call, trusted)
    records = [
        ToolRecord(call=build_call, result=build_result, origin_run_id=trusted.run_id),
        ToolRecord(
            call=search_call, result=search_result, origin_run_id=trusted.run_id
        ),
    ]

    submit_call = ToolCall(
        call_id="submit",
        name="submit_result",
        arguments={
            "results": [
                {
                    "build_ref": str(build_result.result.build_ref),
                    "refs": [
                        *build_result.evidence_refs,
                        *search_result.evidence_refs,
                    ],
                    "explanation": "Ngân sách 500k không đủ để build PC gaming.",
                }
            ]
        },
    )
    decision = normalize_control(submit_call, records, "Build PC 500k gaming", trusted)
    assert decision.action.kind == "FINAL_ANSWER"
    assert decision.action.outcome == "INFEASIBLE"
    assert decision.action.answer.evidence_refs == build_result.evidence_refs
    assert decision.action.answer.explanation is not None
    assert (
        decision.action.answer.explanation.evidence_refs == build_result.evidence_refs
    )

    validated = validate_final_answer(
        decision.action,
        [build_result, search_result],
        trusted,
        [
            CompletionRequirement(
                kind="BUILD", constraints_revision=trusted.requirements.revision
            )
        ],
        service,
    )
    assert validated.outcome == "INFEASIBLE"


def test_hardware_catalog_maps_board_power_w_and_cores_fallback_aliases():
    import httpx
    from test_react_graph import Budget

    from ai_service.infrastructure.commerce.hardware_catalog import (
        BackendRequirementCatalog,
        HardwareCatalogMapping,
        HardwareDetail,
    )

    catalog = BackendRequirementCatalog(
        httpx.AsyncClient(),
        "https://catalog.test",
        Budget(),
        HardwareCatalogMapping(),
    )
    gpu_pid, gpu_vid = uuid4(), uuid4()
    gpu_rows = catalog._map(
        HardwareDetail.model_validate(
            {
                "id": gpu_pid,
                "name": "RTX 3050",
                "status": "ACTIVE",
                "categoryId": uuid4(),
                "hardwareType": "GPU",
                "specifications": {"board_power_w": 130, "vram_gb": 8},
                "variants": [
                    {
                        "id": gpu_vid,
                        "productId": gpu_pid,
                        "sku": "GPU-3050",
                        "price": 7_990_000,
                        "quantity": 10,
                        "status": "ACTIVE",
                    }
                ],
            }
        )
    )
    assert len(gpu_rows) == 1
    assert gpu_rows[0].component.tdp_watts == 130

    cpu_pid, cpu_vid = uuid4(), uuid4()
    cpu_rows = catalog._map(
        HardwareDetail.model_validate(
            {
                "id": cpu_pid,
                "name": "Core i5-14400F",
                "status": "ACTIVE",
                "categoryId": uuid4(),
                "hardwareType": "CPU",
                "specifications": {"tdp_watts": 65, "board_power_w": 999, "cores": 10},
                "variants": [
                    {
                        "id": cpu_vid,
                        "productId": cpu_pid,
                        "sku": "CPU-14400F",
                        "price": 4_590_000,
                        "quantity": 10,
                        "status": "ACTIVE",
                    }
                ],
            }
        )
    )
    assert len(cpu_rows) == 1
    assert cpu_rows[0].component.tdp_watts == 65
    assert cpu_rows[0].component.extra_specs.get("core_count") == 10


def test_optimize_requirements_converts_case_support_metadata_error_to_search_incomplete(
    realistic_catalog,
):
    from test_requirement_pipeline import requirement, rows

    from ai_service.application.ports.hardware import ComponentCategory
    from ai_service.capabilities.assistant.requirements.build import (
        optimize_requirements,
    )
    from ai_service.capabilities.assistant.requirements.contracts import (
        CanonicalRequirementState,
        QuantityValue,
        TextValue,
    )
    from ai_service.capabilities.assistant.requirements.search_report import (
        search_report,
    )

    broken_case_catalog = [
        part.model_copy(update={"supported_form_factors": [], "form_factor": None})
        if part.category == ComponentCategory.CASE
        else part
        for part in realistic_catalog
    ]
    budget = requirement(
        "SETUP",
        "budget",
        QuantityValue(amount=30_000_000, unit="VND"),
        operator="LTE",
    )
    goal = requirement("WORKLOAD", "use_case", TextValue(text="GAMING_1080P"))
    req_state = CanonicalRequirementState(
        requirements={budget.id: budget},
        goals={goal.id: goal},
    )
    catalog_rows = rows(broken_case_catalog)
    service = PCBuildApplicationService()

    receipt = optimize_requirements(req_state, catalog_rows, service)
    assert receipt.outcome == "INFEASIBLE"
    assert receipt.search_trace is not None
    assert receipt.search_trace.metadata_rejections >= 1
    report = search_report(req_state, catalog_rows, service, receipt, build_ref=uuid4())
    assert report is not None
    assert report.outcome == "SEARCH_INCOMPLETE"


@pytest.mark.asyncio
async def test_prepare_agent_short_circuits_infeasible_build_without_calling_model(
    realistic_catalog,
):
    from test_build_authority_graph import ROUTING, Proposer, routed
    from test_flexible_publication import base_snapshot
    from test_react_graph import Budget
    from test_requirement_pipeline import requirement, rows

    from ai_service.capabilities.assistant.react.snapshot_publication import (
        FlexiblePublicationInput,
        revalidate_flexible_publication,
    )
    from ai_service.capabilities.assistant.react.turn_contracts import TurnRequestV2
    from ai_service.capabilities.assistant.requirements.contracts import (
        CanonicalRequirementState,
        QuantityValue,
        TextValue,
    )
    from ai_service.capabilities.assistant.stateful_contracts import CheckpointRefV1
    from ai_service.infrastructure.graph.flexible import build_flexible_graph

    budget = requirement(
        "SETUP",
        "budget",
        QuantityValue(amount=500_000, unit="VND"),
        operator="LTE",
    )
    goal = requirement("WORKLOAD", "use_case", TextValue(text="GAMING_1080P"))
    req_state = CanonicalRequirementState(
        requirements={budget.id: budget},
        goals={goal.id: goal},
    )
    trusted = context(req_state, rows(realistic_catalog))
    accepted = base_snapshot(trusted)
    service = PCBuildApplicationService()
    catalog = Catalog()
    msg_id = uuid4()
    # The message alone no longer starts a build from the stored requirements: the user's own
    # routed quote is admitted first, and that admission starts the application build.
    message = "Build PC RAM 32GB theo yêu cầu đã xác nhận"

    ram = {
        "target": "REQUIREMENT",
        "subject": "RAM",
        "predicate": "capacity",
        "operator": "GTE",
        "value": 32,
        "unit": "GB",
        "quote": "RAM 32GB",
    }
    model = Proposer(ram)

    flow = build_flexible_graph(
        model,
        ToolDispatcher(catalog, service),
        trusted,
        [],
        Budget(),
        conversation_revision=0,
        task_catalog=catalog,
        router=routed(message),
        action_policy=ROUTING,
        publication=FlexiblePublicationInput(
            accepted=accepted,
            task_message_id=msg_id,
            task_message=message,
            request_message=message,
        ),
    )
    terminal = await flow.ainvoke({"message": message})
    assert terminal["phase"] == "READY_TO_PUBLISH"
    assert terminal["answer"]["outcome"] == "INFEASIBLE"
    # One model call admitted the requirement; the infeasible outcome is published without
    # asking the model again (the other counted call is the route).
    assert model.calls == 1
    assert terminal["model_calls"] == 2

    revalidated = revalidate_flexible_publication(
        terminal,
        accepted,
        TurnRequestV2(
            conversation_id=trusted.conversation_id,
            request_id=msg_id,
            expected_revision=0,
            message=message,
        ),
        owner=trusted.account_id,
        run_id=trusted.run_id,
        base_ref=CheckpointRefV1(
            thread_id=trusted.conversation_id, checkpoint_id="cp-0"
        ),
        service=service,
    )
    assert revalidated.flexible is not None
    assert revalidated.flexible.answer is not None
    assert revalidated.flexible.answer.outcome == "INFEASIBLE"


@pytest.mark.asyncio
async def test_submit_result_binds_single_built_pc_despite_part_uuids_duplicates_or_catalog_only_refs(
    realistic_catalog,
):
    from test_requirement_pipeline import rows, state

    from ai_service.capabilities.assistant.react.outcomes import validate_final_answer

    trusted = context(state(), rows(realistic_catalog))
    service = PCBuildApplicationService()
    dispatcher = ToolDispatcher(Catalog(), service)

    build_call = ToolCall(call_id="build", name="build_pc", arguments={})
    build_result = await dispatcher.execute(build_call, trusted)
    assert build_result.result.receipt.outcome == "BUILT"
    build_ref = str(build_result.result.build_ref)
    part_ids = [
        str(part.id)
        for part in build_result.result.receipt.build.parts.values()
        if part.id is not None
    ]

    search_call = ToolCall(
        call_id="search", name="search_catalog", arguments={"query": "GPU"}
    )
    search_result = await dispatcher.execute(search_call, trusted)
    records = [
        ToolRecord(call=build_call, result=build_result, origin_run_id=trusted.run_id),
        ToolRecord(
            call=search_call, result=search_result, origin_run_id=trusted.run_id
        ),
    ]

    # Case 1 (TC1): duplicate build ref + part UUIDs + bogus string ref
    # Case 2 (TC3 T2): model cites only search_catalog refs and forgets build_ref
    for args in (
        {
            "results": [
                {
                    "refs": [
                        f"build:{build_ref}",
                        build_ref,
                        part_ids[0],
                        f"catalog:variant:{part_ids[1]}",
                        "RTX 3050",
                    ],
                    "explanation": "Cấu hình gaming 1080p hợp lý trong ngân sách.",
                    "explanation_refs": [build_ref, f"build:{build_ref}", "RTX 3050"],
                }
            ]
        },
        {
            "results": [
                {
                    "refs": list(search_result.evidence_refs),
                    "explanation": "Cấu hình gaming 1080p tối ưu cho nhu cầu của bạn.",
                }
            ]
        },
    ):
        call = ToolCall(call_id="submit", name="submit_result", arguments=args)
        decision = normalize_control(call, records, "Build PC 25 triệu 1080p", trusted)
        assert decision.action.kind == "FINAL_ANSWER"
        assert decision.action.outcome == "BUILT"
        assert decision.action.answer.build_ref == build_result.result.build_ref
        assert f"build:{build_ref}" in decision.action.answer.evidence_refs
        assert len(decision.action.answer.evidence_refs) == len(
            set(decision.action.answer.evidence_refs)
        )
        validated = validate_final_answer(
            decision.action,
            [build_result, search_result],
            trusted,
            [
                CompletionRequirement(
                    kind="BUILD", constraints_revision=trusted.requirements.revision
                )
            ],
            service,
        )
        assert validated.outcome == "BUILT"
        assert validated.build_ref == build_result.result.build_ref


def test_hardware_spec_predicates_compile_filter_and_verify():
    from datetime import UTC, datetime

    from test_requirement_pipeline import requirement

    from ai_service.application.ports.hardware import ComponentCategory, ComponentSpec
    from ai_service.capabilities.assistant.provenance import CatalogRowV1
    from ai_service.capabilities.assistant.requirements.build import (
        optimize_requirements,
        verify_receipt,
    )
    from ai_service.capabilities.assistant.requirements.compiler import (
        compile_requirements,
    )
    from ai_service.capabilities.assistant.requirements.contracts import (
        CanonicalRequirementState,
        QuantityValue,
        TextValue,
    )
    from ai_service.capabilities.assistant.requirements.diagnostics import (
        CompilationReason,
        CompilationStatus,
    )

    def _row(part: ComponentSpec, sku: str) -> CatalogRowV1:
        vid = uuid4()
        return CatalogRowV1(
            variant_id=vid,
            sku=sku,
            product_status="ACTIVE",
            variant_status="ACTIVE",
            quantity=10,
            component=part.model_copy(update={"id": vid}),
            retrieved_at=datetime.now(UTC),
            evidence_refs=[f"catalog:variant:{vid}"],
        )

    catalog = [
        _row(
            ComponentSpec(
                name="Core i5-14400F",
                category=ComponentCategory.CPU,
                price=4_500_000,
                socket="LGA1700",
                tdp_watts=65,
                brand="Intel",
            ),
            "CPU-1",
        ),
        _row(
            ComponentSpec(
                name="B760M DDR4 Basic",
                category=ComponentCategory.MAINBOARD,
                price=2_500_000,
                socket="LGA1700",
                ram_type="DDR4",
                ram_slots=2,
                form_factor="mATX",
                extra_specs={"chipset": "B760", "wifi": False},
            ),
            "MB-DDR4",
        ),
        _row(
            ComponentSpec(
                name="B760M DDR5 WiFi",
                category=ComponentCategory.MAINBOARD,
                price=3_800_000,
                socket="LGA1700",
                ram_type="DDR5",
                ram_slots=4,
                form_factor="mATX",
                extra_specs={"chipset": "B760", "wifi": True},
            ),
            "MB-DDR5-WIFI",
        ),
        _row(
            ComponentSpec(
                name="RAM 16GB DDR4",
                category=ComponentCategory.RAM,
                price=1_200_000,
                ram_type="DDR4",
                capacity_gb=16,
            ),
            "RAM-4",
        ),
        _row(
            ComponentSpec(
                name="RAM 32GB DDR5",
                category=ComponentCategory.RAM,
                price=2_800_000,
                ram_type="DDR5",
                capacity_gb=32,
            ),
            "RAM-5",
        ),
        _row(
            ComponentSpec(
                name="RTX 4060 8GB",
                category=ComponentCategory.GPU,
                price=7_500_000,
                tdp_watts=115,
                vram_gb=8,
                gpu_length_mm=240,
            ),
            "GPU-8G",
        ),
        _row(
            ComponentSpec(
                name="RTX 4060 Ti 16GB",
                category=ComponentCategory.GPU,
                price=11_500_000,
                tdp_watts=165,
                vram_gb=16,
                gpu_length_mm=250,
            ),
            "GPU-16G",
        ),
        _row(
            ComponentSpec(
                name="SSD NVMe 1TB",
                category=ComponentCategory.STORAGE,
                price=1_800_000,
                capacity_gb=1000,
                extra_specs={"storage_media": "SSD", "interface": "NVMe"},
            ),
            "SSD-1",
        ),
        _row(
            ComponentSpec(
                name="PSU 550W Bronze",
                category=ComponentCategory.PSU,
                price=1_100_000,
                wattage=550,
                efficiency_rating="bronze",
            ),
            "PSU-550",
        ),
        _row(
            ComponentSpec(
                name="PSU 750W Gold Modular",
                category=ComponentCategory.PSU,
                price=2_200_000,
                wattage=750,
                efficiency_rating="gold",
                extra_specs={"modular": "full"},
            ),
            "PSU-750",
        ),
        _row(
            ComponentSpec(
                name="Case Black",
                category=ComponentCategory.CASE,
                price=900_000,
                supported_form_factors=["mATX", "ATX"],
                max_gpu_length_mm=340,
                max_cooler_height_mm=165,
                extra_specs={"color": "Black", "max_radiator_mm": 240},
            ),
            "CASE-BLK",
        ),
        _row(
            ComponentSpec(
                name="Case White",
                category=ComponentCategory.CASE,
                price=1_300_000,
                supported_form_factors=["mATX", "ATX"],
                max_gpu_length_mm=340,
                max_cooler_height_mm=165,
                extra_specs={"color": "White", "max_radiator_mm": 240},
            ),
            "CASE-WHT",
        ),
        _row(
            ComponentSpec(
                name="Air Cooler",
                category=ComponentCategory.COOLER,
                price=500_000,
                cooler_height_mm=150,
                tdp_watts=180,
                supported_sockets=["LGA1700"],
                extra_specs={"cooler_type": "AIR"},
            ),
            "COOL-AIR",
        ),
        _row(
            ComponentSpec(
                name="AIO 240mm",
                category=ComponentCategory.COOLER,
                price=1_900_000,
                tdp_watts=250,
                supported_sockets=["LGA1700"],
                extra_specs={"cooler_type": "AIO", "radiator_mm": 240},
            ),
            "COOL-AIO",
        ),
    ]

    reqs = [
        requirement(
            "SETUP", "budget", QuantityValue(amount=35_000_000, unit="VND"), operator="LTE"
        ),
        requirement("PSU", "wattage", QuantityValue(amount=750, unit="W"), operator="GTE"),
        requirement("GPU", "vram_gb", QuantityValue(amount=12, unit="GB"), operator="GTE"),
        requirement("MAINBOARD", "ram_type", TextValue(text="DDR5")),
        requirement("MAINBOARD", "form_factor", TextValue(text="Micro-ATX")),
        requirement("MAINBOARD", "wifi", TextValue(text="true")),
        requirement("CASE", "color", TextValue(text="trắng")),
        requirement("COOLER", "cooler_type", TextValue(text="tản nước")),
        requirement("PSU", "efficiency_rating", TextValue(text="80 Plus Gold")),
    ]
    goal = requirement("WORKLOAD", "use_case", TextValue(text="GAMING_1080P"))
    req_state = CanonicalRequirementState(
        requirements={r.id: r for r in reqs},
        goals={goal.id: goal},
    )

    service = PCBuildApplicationService()
    receipt = optimize_requirements(req_state, catalog, service)
    assert receipt.outcome == "BUILT"
    assert receipt.build is not None
    assert receipt.build.parts[ComponentCategory.PSU].wattage == 750
    assert receipt.build.parts[ComponentCategory.GPU].vram_gb == 16
    assert receipt.build.parts[ComponentCategory.MAINBOARD].ram_type == "DDR5"
    assert receipt.build.parts[ComponentCategory.CASE].name == "Case White"
    assert receipt.build.parts[ComponentCategory.COOLER].name == "AIO 240mm"
    report = verify_receipt(req_state, receipt, catalog)
    assert report is not None and report.hard_satisfied

    # Unsupported predicates still stay explicitly unsupported
    unsupported = requirement("GPU", "noise_level", TextValue(text="quiet"))
    bad_state = CanonicalRequirementState(
        requirements={**{r.id: r for r in reqs}, unsupported.id: unsupported},
        goals={goal.id: goal},
    )
    compiled = compile_requirements(bad_state, catalog)
    assert not compiled.ready
    assert any(
        m.status == CompilationStatus.UNSUPPORTED
        and m.reason == CompilationReason.PREDICATE_NOT_SUPPORTED
        for m in compiled.mapping
    )


@pytest.mark.asyncio
async def test_soft_preserve_saved_build_keeps_other_parts_when_swapping_one_slot():
    from datetime import UTC, datetime

    from test_requirement_pipeline import requirement

    from ai_service.application.ports.hardware import ComponentCategory, ComponentSpec
    from ai_service.capabilities.assistant.provenance import CatalogRowV1
    from ai_service.capabilities.assistant.public_contracts import (
        PublicBuildPartV1,
        PublicBuildV1,
    )
    from ai_service.capabilities.assistant.react.contracts import SavedBuildEvidence
    from ai_service.capabilities.assistant.requirements.contracts import (
        CanonicalRequirementState,
        QuantityValue,
        ReferenceValue,
        TextValue,
    )
    from ai_service.capabilities.assistant.stateful_contracts import CheckpointRefV1

    def _row(part: ComponentSpec, sku: str) -> CatalogRowV1:
        vid = uuid4()
        return CatalogRowV1(
            variant_id=vid,
            sku=sku,
            product_status="ACTIVE",
            variant_status="ACTIVE",
            quantity=10,
            component=part.model_copy(update={"id": vid}),
            retrieved_at=datetime.now(UTC),
            evidence_refs=[f"catalog:variant:{vid}"],
        )

    # Two unranked (no performance_score, matching prod) compatible variants per slot:
    # A = cheaper, B = slightly pricier (saved in previous build).
    cpu_a = _row(
        ComponentSpec(name="CPU LGA1700 A", category=ComponentCategory.CPU, price=4_000_000, socket="LGA1700", tdp_watts=65),
        "CPU-A",
    )
    cpu_b = _row(
        ComponentSpec(name="CPU LGA1700 B", category=ComponentCategory.CPU, price=4_500_000, socket="LGA1700", tdp_watts=65),
        "CPU-B",
    )
    cpu_am5 = _row(
        ComponentSpec(name="CPU AM5", category=ComponentCategory.CPU, price=5_000_000, socket="AM5", tdp_watts=65),
        "CPU-AM5",
    )
    mb_a = _row(
        ComponentSpec(name="MB LGA1700 A", category=ComponentCategory.MAINBOARD, price=2_000_000, socket="LGA1700", ram_type="DDR4", ram_slots=2, form_factor="mATX"),
        "MB-A",
    )
    mb_b = _row(
        ComponentSpec(name="MB LGA1700 B", category=ComponentCategory.MAINBOARD, price=2_500_000, socket="LGA1700", ram_type="DDR4", ram_slots=2, form_factor="mATX"),
        "MB-B",
    )
    mb_am5 = _row(
        ComponentSpec(name="MB AM5", category=ComponentCategory.MAINBOARD, price=3_000_000, socket="AM5", ram_type="DDR4", ram_slots=2, form_factor="mATX"),
        "MB-AM5",
    )
    ram_a = _row(
        ComponentSpec(name="RAM 16GB A", category=ComponentCategory.RAM, price=1_000_000, ram_type="DDR4", capacity_gb=16),
        "RAM-A",
    )
    ram_b = _row(
        ComponentSpec(name="RAM 16GB B", category=ComponentCategory.RAM, price=1_300_000, ram_type="DDR4", capacity_gb=16),
        "RAM-B",
    )
    gpu_a = _row(
        ComponentSpec(name="GPU A", category=ComponentCategory.GPU, price=6_000_000, tdp_watts=120, gpu_length_mm=240),
        "GPU-A",
    )
    gpu_b = _row(
        ComponentSpec(name="GPU B", category=ComponentCategory.GPU, price=7_000_000, tdp_watts=120, gpu_length_mm=240),
        "GPU-B",
    )
    ssd_a = _row(
        ComponentSpec(name="SSD A", category=ComponentCategory.STORAGE, price=1_000_000, capacity_gb=512),
        "SSD-A",
    )
    ssd_b = _row(
        ComponentSpec(name="SSD B", category=ComponentCategory.STORAGE, price=1_200_000, capacity_gb=512),
        "SSD-B",
    )
    psu_a = _row(
        ComponentSpec(name="PSU A", category=ComponentCategory.PSU, price=1_000_000, wattage=650),
        "PSU-A",
    )
    psu_b = _row(
        ComponentSpec(name="PSU B", category=ComponentCategory.PSU, price=1_200_000, wattage=650),
        "PSU-B",
    )
    case_a = _row(
        ComponentSpec(name="Case A", category=ComponentCategory.CASE, price=800_000, supported_form_factors=["mATX"], max_gpu_length_mm=300, max_cooler_height_mm=160),
        "CASE-A",
    )
    case_b = _row(
        ComponentSpec(name="Case B", category=ComponentCategory.CASE, price=1_000_000, supported_form_factors=["mATX"], max_gpu_length_mm=300, max_cooler_height_mm=160),
        "CASE-B",
    )
    cooler_a = _row(
        ComponentSpec(name="Cooler A", category=ComponentCategory.COOLER, price=400_000, cooler_height_mm=150, tdp_watts=150, supported_sockets=["LGA1700", "AM5"]),
        "COOL-A",
    )
    cooler_b = _row(
        ComponentSpec(name="Cooler B", category=ComponentCategory.COOLER, price=600_000, cooler_height_mm=150, tdp_watts=150, supported_sockets=["LGA1700", "AM5"]),
        "COOL-B",
    )
    catalog = [
        cpu_a, cpu_b, cpu_am5,
        mb_a, mb_b, mb_am5,
        ram_a, ram_b,
        gpu_a, gpu_b,
        ssd_a, ssd_b,
        psu_a, psu_b,
        case_a, case_b,
        cooler_a, cooler_b,
    ]
    saved_rows = [cpu_b, mb_b, ram_b, gpu_b, ssd_b, psu_b, case_b, cooler_b]
    saved_snapshot = PublicBuildV1(
        objective=None,
        ranking_status="UNRANKED",
        total_spending_vnd=sum(r.component.price for r in saved_rows),
        stale=False,
        parts=[
            PublicBuildPartV1(
                slot=r.component.category,
                variant_id=r.variant_id,
                name=r.component.name,
                spending_vnd=r.component.price,
            )
            for r in saved_rows
        ],
    )

    # Scenario 1: Swap GPU to GPU-A -> keeps ALL 7 other saved B parts!
    budget = requirement("SETUP", "budget", QuantityValue(amount=30_000_000, unit="VND"), operator="LTE")
    pin_gpu = requirement("GPU", "identity", ReferenceValue(variant_id=gpu_a.variant_id))
    goal = requirement("WORKLOAD", "use_case", TextValue(text="GAMING_1080P"))
    req_state = CanonicalRequirementState(
        requirements={budget.id: budget, pin_gpu.id: pin_gpu},
        goals={goal.id: goal},
    )
    trusted = context(req_state, catalog)
    trusted.saved_build = SavedBuildEvidence(
        source_ref=CheckpointRefV1(thread_id=trusted.conversation_id, checkpoint_id="cp-1"),
        snapshot=saved_snapshot,
    )
    dispatcher = ToolDispatcher(Catalog(), PCBuildApplicationService())
    res = await dispatcher.execute(ToolCall(call_id="build", name="build_pc", arguments={}), trusted)
    assert res.result.receipt.outcome == "BUILT"
    parts = res.result.receipt.build.parts
    assert parts[ComponentCategory.GPU].id == gpu_a.variant_id
    for saved in (cpu_b, mb_b, ram_b, ssd_b, psu_b, case_b, cooler_b):
        assert parts[saved.component.category].id == saved.variant_id

    # Scenario 2: Swap CPU to AM5 -> replaces ONLY mainboard (MB-AM5), still preserves the other 6 saved B parts!
    pin_cpu = requirement("CPU", "identity", ReferenceValue(variant_id=cpu_am5.variant_id))
    req_state_am5 = CanonicalRequirementState(
        requirements={budget.id: budget, pin_cpu.id: pin_cpu},
        goals={goal.id: goal},
    )
    trusted_am5 = context(req_state_am5, catalog)
    trusted_am5.saved_build = SavedBuildEvidence(
        source_ref=CheckpointRefV1(thread_id=trusted_am5.conversation_id, checkpoint_id="cp-2"),
        snapshot=saved_snapshot,
    )
    res_am5 = await dispatcher.execute(ToolCall(call_id="build2", name="build_pc", arguments={}), trusted_am5)
    assert res_am5.result.receipt.outcome == "BUILT"
    parts_am5 = res_am5.result.receipt.build.parts
    assert parts_am5[ComponentCategory.CPU].id == cpu_am5.variant_id
    assert parts_am5[ComponentCategory.MAINBOARD].id == mb_am5.variant_id
    for saved in (ram_b, gpu_b, ssd_b, psu_b, case_b, cooler_b):
        assert parts_am5[saved.component.category].id == saved.variant_id


@pytest.mark.asyncio
async def test_neq_operator_excludes_brand_model_and_identity_end_to_end():
    from datetime import UTC, datetime

    from test_requirement_pipeline import requirement

    from ai_service.application.ports.hardware import ComponentCategory, ComponentSpec
    from ai_service.capabilities.assistant.provenance import CatalogRowV1
    from ai_service.capabilities.assistant.requirements.build import (
        optimize_requirements,
    )
    from ai_service.capabilities.assistant.requirements.contracts import (
        CanonicalRequirementState,
        QuantityValue,
        ReferenceValue,
        TextValue,
    )
    from ai_service.capabilities.assistant.requirements.resolver import resolve_draft
    from ai_service.capabilities.assistant.requirements.verifier import (
        verify_satisfaction,
    )
    from ai_service.capabilities.pc_builder.schemas import UseCaseProfile

    def _row(spec: ComponentSpec, sku: str) -> CatalogRowV1:
        vid = uuid4()
        return CatalogRowV1(
            variant_id=vid,
            sku=sku,
            product_status="ACTIVE",
            variant_status="ACTIVE",
            quantity=5,
            component=spec.model_copy(update={"id": vid}),
            retrieved_at=datetime.now(UTC),
            evidence_refs=[f"catalog:variant:{vid}"],
        )

    gpu_asus = _row(
        ComponentSpec(
            name="ASUS RTX 4060 Dual",
            category=ComponentCategory.GPU,
            brand="ASUS",
            price=8_000_000,
            tdp_watts=115,
            vram_gb=8,
            gpu_length_mm=230,
        ),
        "GPU-ASUS-4060",
    )
    gpu_msi = _row(
        ComponentSpec(
            name="MSI RTX 4060 Ti Ventus",
            category=ComponentCategory.GPU,
            brand="MSI",
            price=10_500_000,
            tdp_watts=160,
            vram_gb=8,
            gpu_length_mm=240,
        ),
        "GPU-MSI-4060TI",
    )
    catalog = [
        _row(
            ComponentSpec(
                name="Intel Core i5-14400F",
                category=ComponentCategory.CPU,
                brand="Intel",
                price=4_500_000,
                socket="LGA1700",
                tdp_watts=65,
            ),
            "CPU-14400F",
        ),
        _row(
            ComponentSpec(
                name="MSI B760M",
                category=ComponentCategory.MAINBOARD,
                brand="MSI",
                price=3_000_000,
                socket="LGA1700",
                ram_type="DDR5",
                ram_slots=2,
                form_factor="mATX",
            ),
            "MB-B760M",
        ),
        _row(
            ComponentSpec(
                name="Corsair 32GB DDR5",
                category=ComponentCategory.RAM,
                brand="Corsair",
                price=2_500_000,
                ram_type="DDR5",
                capacity_gb=32,
            ),
            "RAM-32",
        ),
        gpu_asus,
        gpu_msi,
        _row(
            ComponentSpec(
                name="WD 1TB NVMe",
                category=ComponentCategory.STORAGE,
                brand="WD",
                price=1_800_000,
                capacity_gb=1000,
                extra_specs={"storage_media": "SSD"},
            ),
            "SSD-1TB",
        ),
        _row(
            ComponentSpec(
                name="Seasonic 650W",
                category=ComponentCategory.PSU,
                brand="Seasonic",
                price=1_600_000,
                wattage=650,
            ),
            "PSU-650",
        ),
        _row(
            ComponentSpec(
                name="Case M",
                category=ComponentCategory.CASE,
                price=1_000_000,
                supported_form_factors=["mATX"],
                max_gpu_length_mm=300,
                max_cooler_height_mm=160,
            ),
            "CASE-M",
        ),
        _row(
            ComponentSpec(
                name="Cooler A",
                category=ComponentCategory.COOLER,
                price=500_000,
                cooler_height_mm=150,
                tdp_watts=150,
                supported_sockets=["LGA1700"],
            ),
            "COOL-A",
        ),
    ]

    # 1. Model control normalization + draft resolution supports NEQ on brand and identity.
    message = "Không lấy GPU ASUS, cũng bỏ qua ASUS RTX 4060 Dual"
    call = ToolCall(
        call_id="neq_1",
        name="propose_requirements",
        arguments={
            "items": [
                {
                    "subject": "GPU",
                    "predicate": "brand",
                    "operator": "NEQ",
                    "value": "ASUS",
                    "quote": "Không lấy GPU ASUS",
                },
                {
                    "subject": "GPU",
                    "predicate": "identity",
                    "operator": "NEQ",
                    "value": "ASUS RTX 4060 Dual",
                    "quote": "ASUS RTX 4060 Dual",
                },
            ]
        },
    )
    decision = normalize_control(call, [], message, context())
    resolution = resolve_draft(
        decision.action.draft,
        message_id=uuid4(),
        message=message,
        state=context().requirements,
        catalog=catalog,
    )
    assert resolution.patch is not None
    assert [r.operator for r in resolution.patch.set_requirements] == ["NEQ", "NEQ"]
    assert isinstance(resolution.patch.set_requirements[1].value, ReferenceValue)
    assert resolution.patch.set_requirements[1].value.variant_id == gpu_asus.variant_id

    # 2. Optimizer + verifier enforce NEQ on brand, model, and identity.
    budget = requirement(
        "SETUP", "budget", QuantityValue(amount=30_000_000, unit="VND"), operator="LTE"
    )
    goal = requirement("WORKLOAD", "use_case", TextValue(text="GAMING_1080P"))
    service = PCBuildApplicationService()
    for extra in (
        requirement("GPU", "brand", TextValue(text="ASUS"), operator="NEQ"),
        requirement("GPU", "model", TextValue(text="ASUS RTX 4060 Dual"), operator="NEQ"),
        requirement(
            "GPU",
            "identity",
            ReferenceValue(variant_id=gpu_asus.variant_id),
            operator="NEQ",
        ),
    ):
        req_state = CanonicalRequirementState(
            requirements={budget.id: budget, extra.id: extra},
            goals={goal.id: goal},
        )
        receipt = optimize_requirements(req_state, catalog, service)
        assert receipt.outcome == "BUILT"
        assert receipt.build is not None
        assert receipt.build.parts[ComponentCategory.GPU].id == gpu_msi.variant_id
        report = verify_satisfaction(
            req_state,
            receipt.compilation,
            receipt.build,
            catalog,
            observed_use_case=UseCaseProfile.GAMING_1080P,
        )
        assert report.hard_satisfied is True


def test_propose_requirements_schema_stays_synced_with_compiler_predicates():
    from ai_service.capabilities.assistant.react.control_actions import (
        CONTROL_DESCRIPTIONS,
        ControlName,
    )
    from ai_service.capabilities.assistant.react.model_contracts import (
        RequirementInput,
    )
    from ai_service.capabilities.assistant.requirements.compiler import (
        SUPPORTED_PROPOSAL_PREDICATES,
    )

    schema = RequirementInput.model_json_schema()
    predicate_desc = schema["properties"]["predicate"]["description"]
    for predicate in SUPPORTED_PROPOSAL_PREDICATES:
        assert predicate in predicate_desc
    assert "NEQ" in schema["properties"]["operator"]["enum"]
    assert "NEQ" in schema["properties"]["operator"]["description"]
    propose_desc = CONTROL_DESCRIPTIONS[ControlName.PROPOSE_REQUIREMENTS]
    assert "saved_build" in propose_desc
    assert 'operator="NEQ"' in propose_desc
    assert 'value="CURRENT"' in propose_desc


@pytest.mark.asyncio
async def test_saved_build_partial_edit_via_neq_constraints_and_current_slot_swap():
    from datetime import UTC, datetime

    from test_requirement_pipeline import requirement

    from ai_service.application.ports.hardware import ComponentCategory, ComponentSpec
    from ai_service.capabilities.assistant.provenance import CatalogRowV1
    from ai_service.capabilities.assistant.public_contracts import (
        PublicBuildPartV1,
        PublicBuildV1,
    )
    from ai_service.capabilities.assistant.react.contracts import SavedBuildEvidence
    from ai_service.capabilities.assistant.react.proposal_resolution import (
        resolve_requirement_proposal,
    )
    from ai_service.capabilities.assistant.react.tools import ToolDispatcher
    from ai_service.capabilities.assistant.requirements.contracts import (
        CanonicalRequirementState,
        QuantityValue,
        ReferenceValue,
        TextValue,
    )
    from ai_service.capabilities.assistant.requirements.user_admission import (
        UserRequirementReceipt,
        apply_user_receipt,
    )
    from ai_service.capabilities.assistant.requirements.verifier import (
        verify_satisfaction,
    )
    from ai_service.capabilities.assistant.stateful_contracts import CheckpointRefV1
    from ai_service.capabilities.pc_builder.schemas import UseCaseProfile

    def _row(spec: ComponentSpec, sku: str) -> CatalogRowV1:
        vid = uuid4()
        return CatalogRowV1(
            variant_id=vid,
            sku=sku,
            product_status="ACTIVE",
            variant_status="ACTIVE",
            quantity=5,
            component=spec.model_copy(update={"id": vid}),
            retrieved_at=datetime.now(UTC),
            evidence_refs=[f"catalog:variant:{vid}"],
        )

    cpu_a = _row(
        ComponentSpec(name="Intel Core i5-14400F", category=ComponentCategory.CPU, brand="Intel", price=4_500_000, socket="LGA1700", tdp_watts=65),
        "CPU-14400F",
    )
    cpu_saved = _row(
        ComponentSpec(name="Intel Core i5-14500", category=ComponentCategory.CPU, brand="Intel", price=5_200_000, socket="LGA1700", tdp_watts=65),
        "CPU-14500",
    )
    mb_saved = _row(
        ComponentSpec(name="MSI B760M", category=ComponentCategory.MAINBOARD, brand="MSI", price=3_000_000, socket="LGA1700", ram_type="DDR5", ram_slots=2, form_factor="mATX"),
        "MB-B760M",
    )
    ram_saved = _row(
        ComponentSpec(name="Corsair 32GB DDR5", category=ComponentCategory.RAM, brand="Corsair", price=2_500_000, ram_type="DDR5", capacity_gb=32),
        "RAM-32",
    )
    gpu_msi = _row(
        ComponentSpec(name="Vga MSI GTX 1050Ti 4GT OCV1", category=ComponentCategory.GPU, brand="MSI", price=4_899_000, tdp_watts=75, vram_gb=4, gpu_length_mm=220),
        "GPU-MSI-1050TI",
    )
    gpu_colorful = _row(
        ComponentSpec(name="Colorful RTX 4060 NB DUO", category=ComponentCategory.GPU, brand="Colorful", price=7_990_000, tdp_watts=115, vram_gb=8, gpu_length_mm=240),
        "GPU-COLORFUL-4060",
    )
    ssd_saved = _row(
        ComponentSpec(name="WD 1TB NVMe", category=ComponentCategory.STORAGE, brand="WD", price=1_800_000, capacity_gb=1000, extra_specs={"storage_media": "SSD"}),
        "SSD-1TB",
    )
    psu_550 = _row(
        ComponentSpec(name="Gamdias AURA GP550 550W", category=ComponentCategory.PSU, brand="Gamdias", price=640_000, wattage=550),
        "PSU-550",
    )
    psu_650 = _row(
        ComponentSpec(name="ASUS TUF Gaming 650B 650W", category=ComponentCategory.PSU, brand="ASUS", price=1_650_000, wattage=650),
        "PSU-650",
    )
    case_saved = _row(
        ComponentSpec(name="Case M", category=ComponentCategory.CASE, price=1_000_000, supported_form_factors=["mATX"], max_gpu_length_mm=300, max_cooler_height_mm=160),
        "CASE-M",
    )
    cooler_saved = _row(
        ComponentSpec(name="Cooler A", category=ComponentCategory.COOLER, price=500_000, cooler_height_mm=150, tdp_watts=150, supported_sockets=["LGA1700"]),
        "COOL-A",
    )
    catalog = [
        cpu_a, cpu_saved, mb_saved, ram_saved, gpu_msi, gpu_colorful,
        ssd_saved, psu_550, psu_650, case_saved, cooler_saved,
    ]
    saved_rows = [
        cpu_saved, mb_saved, ram_saved, gpu_msi, ssd_saved, psu_550, case_saved, cooler_saved,
    ]
    saved_snapshot = PublicBuildV1(
        objective=None,
        ranking_status="UNRANKED",
        total_spending_vnd=sum(r.component.price for r in saved_rows),
        stale=False,
        parts=[
            PublicBuildPartV1(
                slot=r.component.category,
                variant_id=r.variant_id,
                name=r.component.name,
                spending_vnd=r.component.price,
            )
            for r in saved_rows
        ],
    )
    budget = requirement("SETUP", "budget", QuantityValue(amount=30_000_000, unit="VND"), operator="LTE")
    goal = requirement("WORKLOAD", "use_case", TextValue(text="GAMING_1080P"))
    base_state = CanonicalRequirementState(
        requirements={budget.id: budget},
        goals={goal.id: goal},
    )
    dispatcher = ToolDispatcher(Catalog(), PCBuildApplicationService())

    # Case A: TC2 exact prompt ("không lấy hãng MSI, và nguồn tối thiểu 650W")
    msg_a = "Đổi card đồ họa đi, không lấy hãng MSI, và nguồn tối thiểu 650W"
    ctx_a = context(base_state, catalog)
    ctx_a.saved_build = SavedBuildEvidence(
        source_ref=CheckpointRefV1(thread_id=ctx_a.conversation_id, checkpoint_id="cp-tc2-a"),
        snapshot=saved_snapshot,
    )
    call_a = ToolCall(
        call_id="tc2_a",
        name="propose_requirements",
        arguments={
            "items": [
                {"subject": "GPU", "predicate": "brand", "operator": "NEQ", "value": "MSI", "quote": "không lấy hãng MSI"},
                {"subject": "PSU", "predicate": "wattage", "operator": "GTE", "value": 650, "unit": "W", "quote": "nguồn tối thiểu 650W"},
            ]
        },
    )
    decision_a = normalize_control(call_a, [], msg_a, ctx_a)
    resolved_a = await resolve_requirement_proposal(decision_a.action, ctx_a, msg_a, 1)
    assert isinstance(resolved_a, UserRequirementReceipt)
    updated_a = apply_user_receipt(
        ctx_a.requirements,
        resolved_a,
        run_id=ctx_a.run_id,
        message=msg_a,
        catalog=ctx_a.catalog,
        saved_build=ctx_a.saved_build.snapshot,
    )
    ctx_a = ctx_a.model_copy(update={"requirements": updated_a})
    build_a = await dispatcher.execute(ToolCall(call_id="build_a", name="build_pc", arguments={}), ctx_a)
    assert build_a.result.receipt.outcome == "BUILT"
    parts_a = build_a.result.receipt.build.parts
    assert parts_a[ComponentCategory.GPU].id == gpu_colorful.variant_id
    assert parts_a[ComponentCategory.PSU].id == psu_650.variant_id
    assert parts_a[ComponentCategory.CPU].id == cpu_saved.variant_id
    report_a = verify_satisfaction(
        updated_a, build_a.result.receipt.compilation, build_a.result.receipt.build, catalog, observed_use_case=UseCaseProfile.GAMING_1080P
    )
    assert report_a.hard_satisfied is True

    # Case B: Implicit slot swap without naming brand/SKU ("Đổi card đồ họa sang mẫu khác đi")
    msg_b = "Đổi card đồ họa sang mẫu khác đi"
    ctx_b = context(base_state, catalog)
    ctx_b.saved_build = SavedBuildEvidence(
        source_ref=CheckpointRefV1(thread_id=ctx_b.conversation_id, checkpoint_id="cp-tc2-b"),
        snapshot=saved_snapshot,
    )
    call_b = ToolCall(
        call_id="tc2_b",
        name="propose_requirements",
        arguments={
            "items": [
                {"subject": "GPU", "predicate": "identity", "operator": "NEQ", "value": "CURRENT", "quote": "Đổi card đồ họa sang mẫu khác đi"},
            ]
        },
    )
    decision_b = normalize_control(call_b, [], msg_b, ctx_b)
    resolved_b = await resolve_requirement_proposal(decision_b.action, ctx_b, msg_b, 1)
    assert isinstance(resolved_b, UserRequirementReceipt)
    updated_b = apply_user_receipt(
        ctx_b.requirements,
        resolved_b,
        run_id=ctx_b.run_id,
        message=msg_b,
        catalog=ctx_b.catalog,
        saved_build=ctx_b.saved_build.snapshot,
    )
    excluded_reqs = [
        r for r in updated_b.requirements.values() if r.subject == "GPU" and r.predicate == "identity"
    ]
    assert len(excluded_reqs) == 1
    assert excluded_reqs[0].operator == "NEQ"
    assert excluded_reqs[0].value == ReferenceValue(variant_id=gpu_msi.variant_id)
    ctx_b = ctx_b.model_copy(update={"requirements": updated_b})
    build_b = await dispatcher.execute(ToolCall(call_id="build_b", name="build_pc", arguments={}), ctx_b)
    assert build_b.result.receipt.outcome == "BUILT"
    parts_b = build_b.result.receipt.build.parts
    assert parts_b[ComponentCategory.GPU].id == gpu_colorful.variant_id
    for saved in (cpu_saved, mb_saved, ram_saved, ssd_saved, psu_550, case_saved, cooler_saved):
        assert parts_b[saved.component.category].id == saved.variant_id
    report_b = verify_satisfaction(
        updated_b, build_b.result.receipt.compilation, build_b.result.receipt.build, catalog, observed_use_case=UseCaseProfile.GAMING_1080P
    )
    assert report_b.hard_satisfied is True

    # Case C: Compact string quantity ("650W" without separate unit), lowercased quote,
    # and saved_build variant_id mistakenly placed in target_id all normalize cleanly.
    call_c = ToolCall(
        call_id="tc2_c",
        name="propose_requirements",
        arguments={
            "source_text": msg_a,
            "items": [
                {
                    "subject": "GPU",
                    "predicate": "identity",
                    "operator": "NEQ",
                    "target_id": str(gpu_msi.variant_id),
                    "value": str(gpu_msi.variant_id),
                    "quote": "đổi card đồ họa đi",
                },
                {
                    "subject": "PSU",
                    "predicate": "wattage",
                    "operator": "GTE",
                    "value": "650W",
                    "quote": "nguồn tối thiểu 650w",
                },
            ]
        },
    )
    decision_c = normalize_control(call_c, [], msg_a, ctx_a.model_copy(update={"requirements": base_state}))
    assert decision_c.action.draft.items[0].target_id is None
    assert decision_c.action.draft.items[1].value == QuantityValue(amount=650, unit="W")
    resolved_c = await resolve_requirement_proposal(
        decision_c.action, ctx_a.model_copy(update={"requirements": base_state}), msg_a, 1
    )
    assert isinstance(resolved_c, UserRequirementReceipt)


@pytest.mark.asyncio
@pytest.mark.parametrize("echo_latest_message", [False, True])
async def test_multi_turn_history_quote_promotes_to_proposal_and_repair_reports_reason(
    echo_latest_message: bool,
):
    from langchain_core.messages import AIMessage
    from test_flexible_graph import graph
    from test_react_tools import Catalog

    from ai_service.capabilities.assistant.react.actions import FlexibleDecision
    from ai_service.capabilities.assistant.react.contracts import (
        CompletionRequirement,
        DialogueTurn,
    )
    from ai_service.capabilities.assistant.react.proposal_resolution import (
        resolve_requirement_proposal,
    )
    from ai_service.capabilities.assistant.requirements.admission import (
        RequirementAdmission,
    )
    from ai_service.infrastructure.providers.react_model import parse_flexible_response

    # 1. Turn 1: "Tư vấn PC gaming 1440p" (assistant asked for budget in plain text).
    # Turn 2: "Chắc tầm 15tr thôi đủ không nhỉ?" -> model quotes both turns.
    ctx = context()
    ctx.history = [
        DialogueTurn(
            user_text="Tư vấn PC gaming 1440p",
            assistant_text="Bạn dự kiến ngân sách khoảng bao nhiêu?",
        )
    ]
    msg = "Chắc tầm 15tr thôi đủ không nhỉ?"
    call = ToolCall(
        call_id="multi_turn_1",
        name="propose_requirements",
        arguments={
            **({"source_text": msg} if echo_latest_message else {}),
            "items": [
                {
                    "subject": "SETUP",
                    "predicate": "budget",
                    "target": "GOAL",
                    "operator": "LTE",
                    "value": 15_000_000,
                    "unit": "VND",
                    "quote": "15tr",
                },
                {
                    "subject": "WORKLOAD",
                    "predicate": "use_case",
                    "target": "GOAL",
                    "operator": "EQ",
                    "value": "GAMING_1440P",
                    "quote": "gaming 1440p",
                },
            ]
        },
    )
    decision = normalize_control(call, [], msg, ctx)
    assert decision.action.source_text == "Tư vấn PC gaming 1440p\nChắc tầm 15tr thôi đủ không nhỉ?"
    admission = await resolve_requirement_proposal(decision.action, ctx, msg, 1)
    assert isinstance(admission, RequirementAdmission)
    assert admission.disposition == "NEEDS_CONFIRMATION"
    assert admission.pending is not None
    assert len(admission.pending.patch.set_goals) == 2

    # 2. Fabricated quote not in message or history still fails and surfaces actionable reason.
    bad_msg = AIMessage(
        content="",
        tool_calls=[
            {
                "id": "bad_q",
                "name": "propose_requirements",
                "args": {
                    "items": [
                        {
                            "subject": "GPU",
                            "predicate": "brand",
                            "operator": "NEQ",
                            "value": "ASUS",
                            "quote": "không lấy ASUS",
                        }
                    ]
                },
                "type": "tool_call",
            }
        ],
    )
    reasons: list[str] = []
    ctx.build_mutation_allowed = True
    assert (
        parse_flexible_response(
            bad_msg, (), message=msg, context=ctx, rejection_out=reasons
        )
        is None
    )
    assert reasons and "Source quote not found" in reasons[0]

    # 3. Flexible loop passes last_rejection_reason into RepairFeedback.missing_fields.
    seen_feedback = []

    class RejectThenReply:
        def __init__(self):
            self.last_rejection_reason: str | None = None
            self.step = 0

        async def decide(self, message, transcript, allowed, repair, ctx):
            self.step += 1
            seen_feedback.append(repair)
            if self.step == 1:
                self.last_rejection_reason = reasons[0]
                return None
            self.last_rejection_reason = None
            return FlexibleDecision(
                action={
                    "kind": "ASK_CLARIFICATION",
                    "question": "Ngân sách?",
                    "missing_fields": ["BUDGET_REQUIRED", "USE_CASE_REQUIRED"],
                }
            )

    model = RejectThenReply()
    await graph(
        model,
        Catalog(),
        context(),
        required=[CompletionRequirement(kind="BUILD", constraints_revision=0)],
    ).ainvoke({"message": "Tư vấn"})
    assert seen_feedback[1] is not None
    assert any("Source quote not found" in f for f in seen_feedback[1].missing_fields)
