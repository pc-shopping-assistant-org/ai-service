"""Repair feedback names the figures/products a refusal is about (replay of two production runs).

Fixtures are anonymised checkpoints of production runs that ended REACT_VALIDATION_EXHAUSTED:
the refusals were correct but the typed feedback never said which number or which result was at
fault. Grounding is unchanged: every recorded submission is still refused.
"""

from __future__ import annotations

import json

import test_phase8c_replay as base

from ai_service.capabilities.assistant.react.contracts import ToolCall
from ai_service.capabilities.assistant.react.control_actions import submission_decision
from ai_service.capabilities.assistant.react.evidence_requirements import (
    rejected_claim_hint,
)
from ai_service.capabilities.assistant.react.outcomes import AnswerValidationError
from ai_service.capabilities.assistant.react.tools import project_current_tools


def _load(name: str):
    data = json.loads((base.FIXTURES / f"{name}.json").read_text())
    execution = base.FlexibleExecutionContext.model_validate(data["publication_context"])
    ctx = execution.context.model_copy(deep=True)
    required = list(execution.required) or [base.CompletionRequirement(kind="ANSWER")]
    ctx.completion_requirements = required
    ctx.task_message = ctx.task_message or data["message"]
    transcript = project_current_tools(
        [base.ToolRecord.model_validate(item) for item in data["ledger"]], ctx
    )
    return data, ctx, required, transcript


def _first_refusal(name: str) -> AnswerValidationError:
    data, ctx, required, transcript = _load(name)
    raw = data["submissions"][0]
    call = ToolCall.model_validate({k: raw[k] for k in ("call_id", "name", "arguments")})
    decision = submission_decision(call.arguments, transcript, ctx, call)
    try:
        base.validate_final_answer(
            decision.action,
            [r.result for r in transcript if r.result],
            ctx,
            required,
            base.PCBuildApplicationService(),
            user_message=ctx.task_message,
            records=transcript,
        )
    except AnswerValidationError as error:
        return error
    raise AssertionError("the recorded submission must still be refused")


def test_a_request_threshold_read_as_a_product_value_is_named_with_the_verified_values() -> None:
    _, results = base._replay("ASUS")
    assert all(state == "REJECTED" for state, _ in results)  # refused as before, not relaxed
    error = _first_refusal("ASUS")
    assert "refresh_hz=144 contradicting" in str(error)
    assert error.missing_fields[0] == "submit_result.explanation"
    hint = " ".join(error.missing_fields[1:])
    assert "144" in hint and "146" in hint and "180" in hint


def test_a_missing_data_claim_next_to_products_names_what_the_lookup_returned() -> None:
    _, results = base._replay("SSD")
    assert all(state == "REJECTED" for state, _ in results)
    _, ctx, _, transcript = _load("SSD")
    hint = rejected_claim_hint(
        "Tool result does not support the missing-data claim",
        ctx.task_message,
        ctx,
        [entry.result for entry in transcript if entry.result],
    )
    assert "Samsung 980 PRO" in hint and "10 product(s)" in hint
    assert len(hint) < 500
