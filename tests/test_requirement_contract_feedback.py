"""A malformed propose_requirements call must tell the model what is wrong, not a generic refusal."""

import logging

import pytest
from langchain_core.messages import AIMessage
from test_react_tools import context
from test_requirement_pipeline import rows, state

from ai_service.capabilities.assistant.react.contracts import ToolName
from ai_service.infrastructure.providers.react_model import parse_flexible_response

MESSAGE = "Build cho mình PC chơi game 1080p, tầm 20 triệu"


def _call(items: list[dict]) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"id": "p", "name": "propose_requirements", "args": {"items": items}}],
    )


@pytest.mark.parametrize(
    ("item", "expected"),
    [
        (
            {"subject": "SETUP", "predicate": "use_case", "value": "GAMING_1080P", "quote": "chơi game 1080p"},
            'Use subject="WORKLOAD" for predicate="use_case"',
        ),
        (
            {"subject": "WORKLOAD", "predicate": "budget", "value": 20000000, "unit": "VND", "quote": "20 triệu"},
            'Use subject="SETUP" for budget/accessory_budget',
        ),
        (
            {"subject": "SETUP", "predicate": "budget", "value": "20 triệu", "unit": "VND", "quote": "20 triệu"},
            "Only a numeric quantity can have a unit",
        ),
    ],
)
def test_contract_violation_reaches_the_model_and_log_has_no_user_text(
    realistic_catalog, caplog, item, expected
):
    trusted = context(state(), rows(realistic_catalog))
    trusted.build_proposal_allowed = True
    rejections: list[str] = []
    with caplog.at_level(logging.WARNING):
        decision = parse_flexible_response(
            _call([item]),
            tuple(ToolName),
            message=MESSAGE,
            context=trusted,
            rejection_out=rejections,
        )
    assert decision is None
    assert expected in rejections[0]
    assert "Invalid action. Use the offered schema" not in rejections[0]
    log = " ".join(record.getMessage() for record in caplog.records)
    assert "where=model_contracts.py:" in log
    assert f"{item['subject']}.{item['predicate']}/unit=" in log
    assert "triệu" not in log
    assert "GAMING_1080P" not in log


def test_unit_on_a_text_use_case_is_dropped_instead_of_rejected(realistic_catalog):
    """GPT fills the optional unit (observed: use_case + FPS); it means nothing on a text value."""
    trusted = context(state(), rows(realistic_catalog))
    trusted.build_proposal_allowed = True
    decision = parse_flexible_response(
        _call(
            [
                {"subject": "SETUP", "predicate": "budget", "value": 20000000, "unit": "VND", "quote": "20 triệu"},
                {"subject": "WORKLOAD", "predicate": "use_case", "value": "GAMING_1080P", "unit": "FPS", "quote": "chơi game 1080p"},
            ]
        ),
        tuple(ToolName),
        message=MESSAGE,
        context=trusted,
        rejection_out=[],
    )
    assert decision is not None
    use_case = next(i for i in decision.action.draft.items if i.predicate == "use_case")
    assert use_case.value.text == "GAMING_1080P"
