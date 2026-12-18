"""Router context stays compact: last answer, its product names and the open question kind."""

from uuid import uuid4

from ai_service.capabilities.assistant.react.action_policy import RouteInput
from ai_service.capabilities.assistant.react.contracts import (
    DialogueProductRef,
    DialogueTurn,
    PendingConversationContext,
    ToolContext,
)
from ai_service.capabilities.assistant.requirements.contracts import (
    CanonicalRequirementState,
)


def context(**extra) -> ToolContext:
    return ToolContext(
        account_id=uuid4(),
        conversation_id=uuid4(),
        run_id=uuid4(),
        requirements=CanonicalRequirementState(),
        read_catalog_allowed=True,
        execution_allowed=True,
        **extra,
    )


def test_fresh_conversation_payload_keeps_its_previous_shape():
    payload = RouteInput.from_turn("xin chào", context()).model_dump(mode="json")
    assert set(payload) == {
        "user_message",
        "recent_requests",
        "saved_parts",
        "accepted_quotes",
        "pending_question",
    }


def test_follow_up_gets_last_answer_and_product_names_without_ids_or_history():
    turns = [
        DialogueTurn(user_text="old question", assistant_text="old answer"),
        DialogueTurn(
            user_text="tìm tai nghe",
            assistant_text="x" * 1000,
            products=[
                DialogueProductRef(product_id=uuid4(), name=f"Headset {i}" + "y" * 200)
                for i in range(9)
            ],
        ),
    ]
    request = RouteInput.from_turn("so sánh chúng", context(history=turns))
    payload = request.model_dump(mode="json")
    assert len(payload["last_assistant"]) == 300
    assert len(payload["recent_products"]) == 6
    assert all(len(name) <= 80 for name in payload["recent_products"])
    assert "old answer" not in str(payload) and "product_id" not in str(payload)


def test_pending_kind_tells_which_question_is_open():
    pending = PendingConversationContext(question="Bạn chọn mẫu nào?")
    request = RouteInput.from_turn("cái đầu", context(pending=pending))
    assert request.pending_kind == "CLARIFICATION"
