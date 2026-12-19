"""Replay of recorded production submissions whose evidence refs lacked the digest.

Fixtures are checkpoints of three production runs that ended in
REACT_VALIDATION_EXHAUSTED; ids were anonymised. Each recorded `submit_result`
goes through the real resolver and the real whole-answer validator (no model).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ai_service.capabilities.assistant.react.contracts import (
    CompletionRequirement,
    ToolCall,
    ToolRecord,
)
from ai_service.capabilities.assistant.react.control_actions import submission_decision
from ai_service.capabilities.assistant.react.outcomes import (
    AnswerValidationError,
    InvalidTaskAnswer,
    validate_final_answer,
)
from ai_service.capabilities.assistant.react.route_tasks import route_projection
from ai_service.capabilities.assistant.react.snapshot_publication import (
    FlexibleExecutionContext,
)
from ai_service.capabilities.assistant.react.submissions import SubmissionContractError
from ai_service.capabilities.assistant.react.tools import project_current_tools
from ai_service.capabilities.pc_builder.application.service import (
    PCBuildApplicationService,
)

FIXTURES = Path(__file__).parent / "fixtures" / "phase8c_refs"
UNKNOWN_REF = "Unknown or duplicate evidence reference"


def _replay(name: str):
    data = json.loads((FIXTURES / f"{name}.json").read_text())
    execution = FlexibleExecutionContext.model_validate(data["publication_context"])
    ctx = execution.context.model_copy(deep=True)
    resolution = data["task_resolution"]
    required = [
        CompletionRequirement.model_validate(item)
        for item in (resolution or {}).get("requirements", [])
    ] or list(execution.required) or [CompletionRequirement(kind="ANSWER")]
    ctx.completion_requirements = required
    message = ctx.task_message or data["message"]
    ctx.task_message = message
    ctx.route = (
        route_projection(data["turn_route"], message, resolution)
        if data["turn_route"]
        else None
    )
    transcript = project_current_tools(
        [ToolRecord.model_validate(item) for item in data["ledger"]], ctx
    )
    results = []
    for raw in data["submissions"]:
        call = ToolCall.model_validate(
            {key: raw[key] for key in ("call_id", "name", "arguments") if key in raw}
        )
        try:
            decision = submission_decision(call.arguments, transcript, ctx, call)
            answer = validate_final_answer(
                decision.action,
                [record.result for record in transcript if record.result],
                ctx,
                required,
                PCBuildApplicationService(),
                user_message=message,
                records=transcript,
            )
            results.append(("ACCEPTED", answer))
        except (SubmissionContractError, AnswerValidationError, InvalidTaskAnswer) as error:
            results.append(("REJECTED", str(error)))
    return transcript, results


@pytest.mark.parametrize("name", ["A", "B", "C"])
def test_recorded_digestless_submissions_are_no_longer_unknown_refs(name):
    transcript, results = _replay(name)
    assert transcript, "recorded evidence must still be current"
    assert results
    assert all(UNKNOWN_REF not in str(detail) for state, detail in results)


@pytest.mark.parametrize("name", ["A", "C"])
def test_recorded_submissions_are_accepted_with_full_answer_validation(name):
    _, results = _replay(name)
    assert [state for state, _ in results] == ["ACCEPTED"] * len(results)
    for _, answer in results:
        assert answer.evidence_refs
        assert all(ref.count(":") >= 3 for ref in answer.evidence_refs)


def test_next_honest_rejection_surfaces_instead_of_being_masked():
    _, results = _replay("B")
    assert results[0][0] == "REJECTED"
    assert "Unknown specification key" in results[0][1]
    assert results[-1][0] == "ACCEPTED"
