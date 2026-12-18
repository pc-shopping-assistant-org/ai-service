"""Routed tasks stay obligations; the model's extra parts never get rejected for them."""

from uuid import uuid4

from ai_service.capabilities.assistant.react.actions import (
    AnswerCandidate,
    FinalAnswerAction,
    FlexibleDecision,
    TaskFinalCandidate,
)
from ai_service.capabilities.assistant.react.contracts import (
    CompletionRequirement,
    ToolContext,
)
from ai_service.capabilities.assistant.react.submissions import (
    reconcile_registered_tasks,
)
from ai_service.capabilities.assistant.requirements.contracts import (
    CanonicalRequirementState,
)

ROUTED = [CompletionRequirement(kind="ANSWER"), CompletionRequirement(kind="ANSWER")]


def context() -> ToolContext:
    return ToolContext(
        account_id=uuid4(),
        conversation_id=uuid4(),
        run_id=uuid4(),
        requirements=CanonicalRequirementState(),
        read_catalog_allowed=True,
        execution_allowed=True,
    )


def decision(*indexes: int) -> dict:
    return FlexibleDecision(
        action=FinalAnswerAction(
            outcome="MULTI_TASK",
            answer=AnswerCandidate(text="summary"),
            task_answers=[
                TaskFinalCandidate(answer=AnswerCandidate(text="part"), task_index=i)
                for i in indexes
            ],
        )
    ).model_dump(mode="json")


def test_extra_parts_are_validated_as_supporting_tasks():
    required = reconcile_registered_tasks(ROUTED, decision(0, 1, 2), [], context())
    assert len(required) == 3
    assert required[:2] == ROUTED


def test_router_missing_a_task_does_not_hide_the_models_part_indexes():
    required = reconcile_registered_tasks(ROUTED, decision(0, 1, 2, 3), [], context())
    assert len(required) == 4


def test_omitted_routed_task_stays_an_obligation():
    assert reconcile_registered_tasks(ROUTED, decision(0), [], context()) == ROUTED


def test_no_final_answer_leaves_the_routed_tasks_untouched():
    assert reconcile_registered_tasks(ROUTED, None, [], context()) == ROUTED
    assert reconcile_registered_tasks([], decision(0, 1), [], context()) == []
