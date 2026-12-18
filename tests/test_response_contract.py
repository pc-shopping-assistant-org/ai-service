"""Response kinds through validate_response: what is typed, what is still read (static, unrun).

The table in the S3H.2 report maps each kind to its action, validator and wording involvement;
these tests pin the rows that are decided by contract and the rows that are still decided by the
wording floor, so a change to either shows up as a failure rather than a silent shift.
"""

import pytest
from test_react_tools import context
from test_typed_clarification_and_identity import routed_context

from ai_service.capabilities.assistant.react.actions import (
    FinalAnswerAction,
    LookupField,
    RespondAction,
)
from ai_service.capabilities.assistant.react.contracts import (
    AnswerCandidate,
    CompletionRequirement,
)
from ai_service.capabilities.assistant.react.control_actions import (
    ClarificationRequestInput,
    ControlName,
    allowed_controls,
)
from ai_service.capabilities.assistant.react.dialogue import (
    LOOKUP_QUESTIONS,
    lookup_clarification,
    validate_response,
)
from ai_service.capabilities.assistant.react.outcomes import (
    AnswerValidationError,
    validate_negative_answer,
)

PRICE_QUESTION = "Card RTX 4070 giá bao nhiêu?"
CLAIM = "Card RTX 4070 đang có giá 15 triệu và còn hàng."


@pytest.mark.parametrize("text", ["Xin chào!", "Cảm ơn bạn, hẹn gặp lại!"])
def test_greetings_and_thanks_publish_as_plain_conversation_with_no_route(text):
    ctx = context()  # router OFF: no projection at all
    assert validate_response(RespondAction(text=text), ctx, [], [], user_message=text).text == text


def test_every_typed_field_has_a_server_rendered_question():
    assert set(LOOKUP_QUESTIONS) == set(LookupField)
    schema = ClarificationRequestInput.model_json_schema()
    enum = schema["$defs"]["LookupField"]["enum"] if "$defs" in schema else None
    assert enum is None or set(enum) == {f.value for f in LookupField}


@pytest.mark.parametrize("field", list(LookupField))
def test_a_typed_clarification_publishes_only_as_the_server_wrote_it(field):
    ctx = context()
    typed = lookup_clarification(field)
    assert validate_response(typed, ctx, [], []).text == LOOKUP_QUESTIONS[field]
    forged = typed.model_copy(update={"text": CLAIM + " " + typed.text})
    with pytest.raises(ValueError):
        validate_response(forged, ctx, [], [])
    assert ControlName.ASK_CLARIFICATION in allowed_controls([], ctx, None)


@pytest.mark.asyncio
@pytest.mark.parametrize("field", [f.value for f in LookupField])
async def test_a_typed_clarification_survives_the_graph_and_publication_replay(field):
    from test_turn_evidence import (
        Budget,
        Catalog,
        FlexiblePublicationInput,
        PCBuildApplicationService,
        ToolCall,
        ToolDispatcher,
        base_snapshot,
        build_flexible_graph,
        uuid4,
    )

    from ai_service.capabilities.assistant.react.control_actions import (
        normalize_control,
    )

    ctx = context()
    message = "Cho mình driver mới nhất"
    binding = FlexiblePublicationInput(
        accepted=base_snapshot(ctx), task_message_id=uuid4(), task_message=message,
        request_message=message,
    )
    call = ToolCall(call_id="ask", name="ask_clarification", arguments={"field": field})

    class Model:
        async def decide(self, message, transcript, allowed, repair, context):
            return normalize_control(call, transcript, message, context)

    service = PCBuildApplicationService()
    graph = build_flexible_graph(
        Model(), ToolDispatcher(Catalog(), service), ctx, [], Budget(),
        conversation_revision=0, publication=binding,
    )
    result = await graph.ainvoke({"message": message})
    assert result["repairs"] == 0 and not result["ledger"]
    assert result["response"]["text"] == LOOKUP_QUESTIONS[LookupField(field)]
    # Replay on publication accepts the server wording and nothing else.
    result["decision"]["action"]["text"] = result["response"]["text"] = "Driver 999 đã phát hành."
    with pytest.raises(ValueError):
        binding.prepare(result, ctx, [], service, 0)


def test_a_wrong_general_label_does_not_exempt_a_business_claim():
    """The route says GENERAL; the user's words and the reply say otherwise."""
    ctx = routed_context(PRICE_QUESTION, "GENERAL")
    with pytest.raises(AnswerValidationError):
        validate_response(
            RespondAction(text=CLAIM), ctx, [], [], user_message=PRICE_QUESTION
        )


def test_router_off_reads_the_wording_floor_for_the_same_claim():
    with pytest.raises(AnswerValidationError):
        validate_response(
            RespondAction(text=CLAIM), context(), [], [], user_message=PRICE_QUESTION
        )


def test_a_plain_abstention_is_still_recognised_by_wording_only():
    """DEFERRED limit: with no tool run there is no typed abstention, so non_claim decides."""
    abstention = RespondAction(text="Mình chưa có đủ dữ liệu để xác nhận")
    assert validate_response(
        abstention, context(), [], [], user_message=PRICE_QUESTION
    ).text == abstention.text


def test_a_typed_negative_outcome_needs_a_real_tool_outcome_not_a_label():
    action = FinalAnswerAction(
        outcome="INSUFFICIENT_EVIDENCE",
        answer=AnswerCandidate(text="Không tìm thấy."),
        supporting_tool_call_ids=[],
    )
    with pytest.raises(ValueError):
        validate_negative_answer(
            action, [], context(), [CompletionRequirement(kind="ANSWER")]
        )


def test_a_typed_clarification_is_refused_once_the_turn_holds_lookup_evidence():
    """The question is only for a lookup that has not run; evidence in hand must be submitted."""
    from test_turn_evidence import INTEL, source

    ctx = context()
    row, _ = source(ctx)
    typed = lookup_clarification(LookupField.OPERATING_SYSTEM)
    with pytest.raises(ValueError, match="Invalid lookup clarification"):
        validate_response(typed, ctx, [], [row], user_message=INTEL)
    assert validate_response(typed, ctx, [], [], user_message=INTEL).text == typed.text
