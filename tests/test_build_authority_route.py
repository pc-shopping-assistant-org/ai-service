"""BUILD authority comes from the validated turn route, never from wording.

Pure contract tests: eligibility to propose, direct mutation authority and staging are
separate decisions, and a missing or unusable route never grants direct authority.
"""

from types import SimpleNamespace
from uuid import uuid4

import pytest

from ai_service.capabilities.assistant.react.action_policy import (
    RequestIntent,
    RouteClause,
    TurnRoute,
    can_stage_requirements,
    derive_build_mutation_authority,
)
from ai_service.capabilities.assistant.react.actions import ProposeRequirementsAction
from ai_service.capabilities.assistant.react.contracts import ToolContext
from ai_service.capabilities.assistant.react.control_actions import (
    ControlName,
    allowed_controls,
)
from ai_service.capabilities.assistant.react.proposal_resolution import (
    resolve_requirement_proposal,
)
from ai_service.capabilities.assistant.react.route_tasks import (
    items_outside_build,
    routed_build,
)
from ai_service.capabilities.assistant.requirements.contracts import (
    CanonicalRequirementState,
)
from ai_service.capabilities.assistant.requirements.resolver import (
    DraftItem,
    RequirementDraft,
)
from ai_service.capabilities.assistant.requirements.user_admission import (
    UserRequirementReceipt,
)

IMPLICIT = "Cần máy tính làm đồ họa 3D tầm 30 triệu"
MIXED = "Tìm bàn phím Bluetooth dưới 2 triệu và build PC chơi game 30 triệu"
SEARCH_PART = "Tìm bàn phím Bluetooth dưới 2 triệu"
BUILD_PART = "build PC chơi game 30 triệu"


def route(*clauses: tuple[RequestIntent, str], mutation: bool) -> dict:
    return TurnRoute(
        clauses=[RouteClause(kind=kind, quote=quote) for kind, quote in clauses],
        slots=[],
        sources=[],
        mutation_intent=mutation,
        requires_clarification=False,
    ).model_dump(mode="json")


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


# --- structural recognition of a routed BUILD ---------------------------------------


def test_implicit_vietnamese_build_is_recognised_from_the_route_not_the_words():
    implicit = route((RequestIntent.BUILD, IMPLICIT), mutation=True)
    assert routed_build(implicit, IMPLICIT)
    # The same words with a shopping route carry no BUILD, whatever they say.
    shopping = route((RequestIntent.SEARCH, IMPLICIT), mutation=False)
    assert not routed_build(shopping, IMPLICIT)


@pytest.mark.parametrize(
    "stored",
    [
        None,
        {},  # router off, timed out or schema failure: durable broad fallback
        {"intents": 5},  # malformed
        {"intents": ["BUILD"], "slots": [], "sources": [], "mutation_intent": True,
         "requires_clarification": False},  # intent without an anchored clause
    ],
)
def test_missing_or_unusable_route_grants_nothing(stored):
    assert not routed_build(stored, IMPLICIT)
    assert not derive_build_mutation_authority(IMPLICIT, route=stored)


def test_build_clause_must_be_anchored_and_consistent_with_mutation_intent():
    assert not routed_build(route((RequestIntent.BUILD, IMPLICIT), mutation=False), IMPLICIT)
    assert not routed_build(
        route((RequestIntent.BUILD, "Lắp PC cho văn phòng"), mutation=True), IMPLICIT
    )


# --- authority is not the route alone ----------------------------------------------


def test_route_build_still_obeys_read_only_discard_and_confirmation_rules():
    build = route((RequestIntent.BUILD, IMPLICIT), mutation=True)
    assert derive_build_mutation_authority(IMPLICIT, route=build)
    assert not derive_build_mutation_authority(IMPLICIT, route=build, read_only_turn=True)
    assert not derive_build_mutation_authority(IMPLICIT, route=build, discard_pending=True)
    assert derive_build_mutation_authority(IMPLICIT, confirmation=True)


def test_staging_needs_no_direct_authority_but_binds_a_continuation():
    task = uuid4()
    assert can_stage_requirements(read_only_turn=False)
    assert not can_stage_requirements(read_only_turn=True)
    assert can_stage_requirements(
        read_only_turn=False, continuation_task_id=task, expected_continuation_task_id=task
    )
    assert not can_stage_requirements(
        read_only_turn=False, continuation_task_id=uuid4(), expected_continuation_task_id=task
    )
    assert not can_stage_requirements(
        read_only_turn=False, continuation_task_id=None, expected_continuation_task_id=task
    )


def test_proposal_is_offered_by_eligibility_alone_never_when_read_only():
    assert ControlName.PROPOSE_REQUIREMENTS not in allowed_controls([], context(), None, "")
    eligible = context(build_proposal_allowed=True)
    assert ControlName.PROPOSE_REQUIREMENTS in allowed_controls([], eligible, None, "")
    read_only = context(build_proposal_allowed=True, read_only_turn=True)
    assert ControlName.PROPOSE_REQUIREMENTS not in allowed_controls([], read_only, None, "")


# --- scope: shopping text never reaches BUILD admission ------------------------------


def test_requirement_quotes_must_lie_inside_the_routed_build_clause():
    stored = route(
        (RequestIntent.SEARCH, SEARCH_PART), (RequestIntent.BUILD, BUILD_PART), mutation=True
    )
    assert routed_build(stored, MIXED)
    shopping = SimpleNamespace(start=MIXED.index("dưới 2"), end=MIXED.index("dưới 2") + 11)
    build = SimpleNamespace(start=MIXED.index("30 triệu"), end=MIXED.index("30 triệu") + 8)
    assert items_outside_build(stored, MIXED, [shopping, build]) == [0]


def test_single_build_clause_scopes_to_its_own_quote():
    message = "Lắp PC 30 triệu. Ngoài ra tôi thích màu đen"
    stored = route((RequestIntent.BUILD, "Lắp PC 30 triệu"), mutation=True)
    inside = SimpleNamespace(start=0, end=len("Lắp PC 30 triệu"))
    outside = SimpleNamespace(start=message.index("màu"), end=message.index("màu") + 7)
    assert items_outside_build(stored, message, [inside, outside]) == [1]


# --- direct admission versus staging --------------------------------------------------


def ram_proposal() -> ProposeRequirementsAction:
    message = "RAM 32GB"
    return ProposeRequirementsAction(
        draft=RequirementDraft(
            items=[
                DraftItem(
                    target="REQUIREMENT",
                    subject="RAM",
                    predicate="capacity",
                    operator="GTE",
                    value={"amount": 32, "unit": "GB"},
                    start=0,
                    end=len(message),
                    quote=message,
                )
            ]
        )
    )


@pytest.mark.asyncio
async def test_user_sourced_draft_is_direct_only_with_authority_otherwise_staged():
    direct = await resolve_requirement_proposal(
        ram_proposal(), context(), "RAM 32GB", 0, direct=True
    )
    assert isinstance(direct, UserRequirementReceipt)

    staged = await resolve_requirement_proposal(
        ram_proposal(), context(), "RAM 32GB", 0, direct=False
    )
    assert not isinstance(staged, UserRequirementReceipt)
    assert staged.disposition == "NEEDS_CONFIRMATION" and staged.pending is not None
    # Nothing changed in the canonical state until the exact patch is confirmed.
    assert staged.requirements == CanonicalRequirementState()
