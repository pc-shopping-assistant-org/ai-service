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


def test_unit_on_a_quantity_or_component_text_value_is_still_rejected(realistic_catalog):
    """Dropping the unit would change the meaning there, so the model must correct it."""
    trusted = context(state(), rows(realistic_catalog))
    trusted.build_proposal_allowed = True
    for item in (
        {"subject": "SETUP", "predicate": "budget", "value": "20 triệu", "unit": "VND", "quote": "20 triệu"},
        {"subject": "RAM", "predicate": "capacity", "value": "16 GB DDR5", "unit": "GB", "quote": "16 GB DDR5"},
    ):
        rejections: list[str] = []
        decision = parse_flexible_response(
            _call([item]), tuple(ToolName), message=MESSAGE, context=trusted, rejection_out=rejections
        )
        assert decision is None
        assert "Only a numeric quantity can have a unit" in rejections[0]


@pytest.mark.asyncio
async def test_gpt_shaped_proposal_with_extra_unit_does_not_fail_the_run(realistic_catalog):
    """Whole graph: the exact call gpt-6-luna made (use_case + unit=FPS) must be accepted."""
    from uuid import uuid4

    from test_build_authority_graph import ROUTING, routed
    from test_flexible_publication import base_snapshot
    from test_native_react_model import Provider
    from test_react_graph import Budget
    from test_react_tools import Catalog

    from ai_service.capabilities.assistant.react.snapshot_publication import (
        FlexiblePublicationInput,
    )
    from ai_service.capabilities.assistant.react.tools import ToolDispatcher
    from ai_service.capabilities.assistant.requirements.contracts import (
        CanonicalRequirementState,
    )
    from ai_service.capabilities.pc_builder.application.service import (
        PCBuildApplicationService,
    )
    from ai_service.infrastructure.graph.flexible import build_flexible_graph
    from ai_service.infrastructure.providers.react_model import NativeFlexibleModel

    # A fresh conversation, like the failing trace: no existing requirements to replace.
    trusted = context(CanonicalRequirementState(), rows(realistic_catalog))
    provider = Provider(None, name="openai")
    seen: list[str] = []

    async def respond(messages):
        seen.append("call")
        if len(seen) == 1:
            return _call(
                [
                    {"subject": "SETUP", "predicate": "budget", "value": 20000000, "unit": "VND", "quote": "20 triệu"},
                    {"subject": "WORKLOAD", "predicate": "use_case", "value": "GAMING_1080P", "unit": "FPS", "quote": "chơi game 1080p"},
                ]
            )
        if len(seen) == 2:
            return AIMessage(content="Cấu hình đã sẵn sàng.")
        return AIMessage(
            content="",
            tool_calls=[
                {"id": "publish", "name": "submit_result", "args": {"results": [{"text": "x", "calls": ["build"]}]}}
            ],
        )

    provider.model.ainvoke = respond
    graph = build_flexible_graph(
        NativeFlexibleModel(provider),
        ToolDispatcher(Catalog(), PCBuildApplicationService()),
        trusted,
        [],
        Budget(),
        conversation_revision=0,
        task_catalog=Catalog(),
        router=routed(MESSAGE),
        action_policy=ROUTING,
        publication=FlexiblePublicationInput(
            accepted=base_snapshot(trusted),
            task_message_id=uuid4(),
            task_message=MESSAGE,
            request_message=MESSAGE,
        ),
    )
    terminal = await graph.ainvoke({"message": MESSAGE})
    # Before the fix the first call was rejected and repeated until REACT_VALIDATION_EXHAUSTED.
    assert len(seen) == 3
    assert terminal["answer"]["outcome"] == "BUILT"
