"""Catalog-scale checkpoints must fit even though model observations stay small."""

import json
from uuid import uuid4

import pytest
from test_flexible_publication import base_snapshot
from test_react_graph import Budget
from test_react_tools import Catalog, context
from test_requirement_pipeline import rows
from test_turn_routing import Router

from ai_service.capabilities.assistant.react.action_policy import (
    ActionPolicyConfig,
    RequestIntent,
    RouteClause,
    TurnRoute,
)
from ai_service.capabilities.assistant.react.actions import FlexibleDecision
from ai_service.capabilities.assistant.react.contracts import ToolCall
from ai_service.capabilities.assistant.react.control_actions import normalize_control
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
from ai_service.config.enums import RoutingMode
from ai_service.infrastructure.graph.flexible import build_flexible_graph
from ai_service.infrastructure.providers.tool_projection import observation_json


@pytest.mark.asyncio
@pytest.mark.parametrize("metadata_complete", [True, False])
async def test_catalog_sized_build_preserves_provenance_and_only_projects_chosen_parts(
    realistic_catalog,
    metadata_complete,
):
    parts = list(realistic_catalog)
    expensive_gpu = next(p for p in parts if p.category == "GPU")
    parts += [
        expensive_gpu.model_copy(update={"price": 100_000_000, "name": f"Premium {i}"})
        for i in range(2391 - len(parts))
    ]
    if not metadata_complete:
        parts = [
            part.model_copy(update={"tdp_watts": None})
            if part.category == "GPU"
            else part.model_copy(update={"has_integrated_graphics": False})
            if part.category == "CPU"
            else part
            for part in parts
        ]
    # Requirements arrive the way production admits them: the user's own quoted words inside an
    # anchored BUILD clause of the validated route. build_pc is then started by the application.
    message = "Build PC chơi game Full HD 30 triệu"
    trusted = context(CanonicalRequirementState(), rows(parts))

    class Model:
        async def decide(self, message, transcript, allowed, repair, context=None):
            if not transcript:
                return normalize_control(
                    ToolCall(
                        call_id="propose",
                        name="propose_requirements",
                        arguments={
                            "items": [
                                {
                                    "target": "GOAL",
                                    "subject": "SETUP",
                                    "predicate": "budget",
                                    "operator": "LTE",
                                    "value": 30_000_000,
                                    "unit": "VND",
                                    "quote": "30 triệu",
                                },
                                {
                                    "target": "GOAL",
                                    "subject": "WORKLOAD",
                                    "predicate": "use_case",
                                    "value": "GAMING_1080P",
                                    "quote": "chơi game Full HD",
                                },
                            ]
                        },
                    ),
                    [],
                    message,
                    context,
                )
            result = transcript[0].result
            projected = json.loads(observation_json(result, 12000))
            assert "Premium 2000" not in json.dumps(projected)
            assert projected["result"]["build_ref"] == str(result.result.build_ref)
            return FlexibleDecision(
                action={
                    "kind": "FINAL_ANSWER",
                    "outcome": "BUILT" if metadata_complete else "SEARCH_INCOMPLETE",
                    "supporting_tool_call_ids": [] if metadata_complete else ["build"],
                    "answer": {
                        "text": "Untrusted estimate",
                        "build_ref": result.result.build_ref
                        if metadata_complete
                        else None,
                        "evidence_refs": result.evidence_refs,
                    },
                }
            )

    graph = build_flexible_graph(
        Model(),
        ToolDispatcher(Catalog(), PCBuildApplicationService()),
        trusted,
        [],
        Budget(),
        conversation_revision=0,
        publication=FlexiblePublicationInput(
            accepted=base_snapshot(trusted),
            task_message_id=uuid4(),
            task_message=message,
            request_message=message,
        ),
        task_catalog=Catalog(),
        router=Router(
            TurnRoute(
                clauses=[RouteClause(kind=RequestIntent.BUILD, quote=message)],
                slots=[],
                sources=[],
                mutation_intent=True,
                requires_clarification=False,
            )
        ),
        action_policy=ActionPolicyConfig(
            routing_mode=RoutingMode.LLM, routing_recovery=True
        ),
    )
    terminal = await graph.ainvoke({"message": message})
    assert terminal["answer"]["outcome"] == (
        "BUILT" if metadata_complete else "SEARCH_INCOMPLETE"
    )
    assert bool(terminal["accepted_snapshot"]["public_build"]) == metadata_complete
    assert (
        len(
            terminal["ledger"][0]["result"]["result"]["receipt"]["compilation"][
                "optimizer_input"
            ]["candidates"]
        )
        == 2391
    )
