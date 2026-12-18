"""Model wire stays small; domain admission and publication stay authoritative."""

import json
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage
from test_explicit_user_admission import draft
from test_native_react_model import Provider
from test_react_tools import context

from ai_service.capabilities.assistant.react.actions import ProposeRequirementsAction
from ai_service.capabilities.assistant.react.proposal_resolution import (
    resolve_requirement_proposal,
)
from ai_service.capabilities.assistant.requirements.resolver import RequirementDraft
from ai_service.capabilities.assistant.requirements.user_admission import (
    apply_user_receipt,
)
from ai_service.infrastructure.providers.react_model import (
    NativeFlexibleModel,
    build_react_request,
)


@pytest.mark.asyncio
async def test_flat_requirement_tool_binds_quote_and_quantity_without_nested_value():
    args = {
        "items": [
            {
                "subject": "RAM",
                "predicate": "capacity",
                "value": 32,
                "unit": "GB",
                "quote": "RAM 32GB",
            }
        ]
    }
    response = AIMessage(
        content="",
        tool_calls=[
            {"id": "requirement", "name": "propose_requirements", "args": args}
        ],
    )
    ctx = context()
    ctx.build_mutation_allowed = True
    decision = await NativeFlexibleModel(Provider(response)).decide(
        "RAM 32GB", [], (), None, ctx
    )
    assert decision is not None
    item = decision.action.draft.items[0]
    assert item.value.amount == 32 and item.value.unit == "GB"
    assert (item.start, item.end) == (0, 8)


def test_fresh_chat_exposes_no_business_clarification_or_schema_metadata():
    _, chat_tools = build_react_request("Xin chào", [], (), None, context())
    # The only control a bare turn gets is the typed missing-lookup-input request (65e57b6),
    # offered without reading the wording; no BUILD or result control, no business question.
    assert {tool["name"] for tool in chat_tools} == {"ask_clarification"}
    clarification = chat_tools[0]["parameters"]
    assert set(clarification["properties"]) == {"field"}
    assert clarification["properties"]["field"]["enum"] == ["operating_system", "product_model"]
    assert '"title":' not in json.dumps(clarification)
    assert '"default":' not in json.dumps(clarification)
    # Offering the control follows the route-derived eligibility flag, not the wording.
    eligible = context()
    eligible.build_proposal_allowed = True
    _, tools = build_react_request("Build PC", [], (), None, eligible)
    names = {tool["name"] for tool in tools}
    assert names == {"ask_clarification", "propose_requirements"}
    proposal = next(tool for tool in tools if tool["name"] == "propose_requirements")[
        "parameters"
    ]
    assert "items" in proposal["properties"] and "draft" not in proposal["properties"]
    assert '"title":' not in json.dumps(proposal)
    assert '"default":' not in json.dumps(proposal)


@pytest.mark.asyncio
async def test_source_bound_user_proposal_merges_without_another_extractor():
    ctx = context()
    action = ProposeRequirementsAction(draft=draft())
    receipt = await resolve_requirement_proposal(action, ctx, "RAM 32GB", 0)
    assert receipt.policy_version == "source-bound-draft-v2"
    assert receipt.extracted is None
    changed = apply_user_receipt(
        ctx.requirements, receipt, run_id=ctx.run_id, message="RAM 32GB", catalog=[]
    )
    assert next(iter(changed.requirements.values())).value.amount == 32
    assert not ctx.requirements.requirements
    with pytest.raises(ValueError):
        apply_user_receipt(
            ctx.requirements, receipt, run_id=uuid4(), message="RAM 32GB", catalog=[]
        )


@pytest.mark.asyncio
async def test_agent_suggestion_still_requires_bound_confirmation():
    result = await resolve_requirement_proposal(
        ProposeRequirementsAction(draft=draft(), source_text="RAM 32GB"),
        context(),
        "Tư vấn giúp tôi",
        0,
    )
    assert result.disposition == "NEEDS_CONFIRMATION" and result.pending is not None


@pytest.mark.asyncio
async def test_quote_does_not_authorize_a_different_quantity():
    result = await resolve_requirement_proposal(
        ProposeRequirementsAction(draft=draft(16)), context(), "RAM 32GB", 0
    )
    assert not hasattr(result, "policy_version")
    assert result.draft.resolution.patch is None


@pytest.mark.asyncio
async def test_two_source_bound_proposals_in_one_run_preserve_both_requirements():
    ctx = context()
    message = "RAM 32GB; SSD 32GB"
    first = await resolve_requirement_proposal(
        ProposeRequirementsAction(draft=draft()), ctx, message, 0
    )
    ctx.requirements = apply_user_receipt(
        ctx.requirements, first, run_id=ctx.run_id, message=message, catalog=[]
    )
    second = RequirementDraft(
        items=[
            {
                "subject": "STORAGE",
                "predicate": "capacity",
                "start": 10,
                "end": 18,
                "value": {"kind": "QUANTITY", "amount": 32, "unit": "GB"},
            }
        ]
    )
    receipt = await resolve_requirement_proposal(
        ProposeRequirementsAction(draft=second), ctx, message, 0
    )
    receipt = type(receipt).model_validate_json(receipt.model_dump_json())
    changed = apply_user_receipt(
        ctx.requirements, receipt, run_id=ctx.run_id, message=message, catalog=[]
    )
    assert {item.subject for item in changed.requirements.values()} == {
        "RAM",
        "STORAGE",
    }
    assert len(ctx.requirements.requirements) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["SET", "CLEAR"])
async def test_source_admission_cannot_target_another_requirement(operation):
    ctx = context()
    receipt = await resolve_requirement_proposal(
        ProposeRequirementsAction(draft=draft()), ctx, "RAM 32GB", 0
    )
    ctx.requirements = apply_user_receipt(
        ctx.requirements, receipt, run_id=ctx.run_id, message="RAM 32GB", catalog=[]
    )
    identity = next(iter(ctx.requirements.requirements))
    replacement = RequirementDraft(
        items=[
            {
                "target_id": identity,
                "operation": operation,
                "subject": "STORAGE",
                "predicate": "capacity",
                "start": 0,
                "end": 8,
                "value": {"kind": "QUANTITY", "amount": 64, "unit": "GB"}
                if operation == "SET"
                else None,
            }
        ]
    )
    with pytest.raises(ValueError, match="target"):
        await resolve_requirement_proposal(
            ProposeRequirementsAction(draft=replacement), ctx, "SSD 64GB", 0
        )


def test_model_tool_schema_trims_research_aliases_and_server_budget_while_preserving_pydantic_compat():
    """Model-facing schemas omit legacy research_hardware aliases (model/question) and
    server-owned max_sources while exposing optional HardwareResearchFocus (`focus`,
    default GENERAL) across providers and preserving legacy Pydantic validation."""
    from ai_service.application.ports.web_search import WebSearchCategory
    from ai_service.capabilities.assistant.react.contracts import (
        TOOL_SCHEMAS,
        CompareProductsArgs,
        ToolName,
    )
    from ai_service.capabilities.assistant.react.web_research import (
        hardware_request,
        source_plan,
    )
    from ai_service.capabilities.web_search.research_contracts import (
        HardwareResearchFocus,
        ResearchHardwareArgs,
    )
    from ai_service.capabilities.web_search.source_policy import (
        ResearchSourcePolicy,
        SourceTier,
    )
    from ai_service.infrastructure.providers.react_model import build_react_request
    from ai_service.infrastructure.providers.tool_schema import model_tool_schema

    hw_schema = model_tool_schema(ResearchHardwareArgs)
    assert set(hw_schema["properties"]) == {
        "subjects",
        "query",
        "focus",
        "source_preference",
    }
    assert hw_schema["required"] == ["subjects"]
    assert hw_schema["properties"]["focus"]["enum"] == [
        item.value for item in HardwareResearchFocus
    ]
    assert ResearchHardwareArgs(subjects=["RTX 5070"]).focus == HardwareResearchFocus.GENERAL

    # Provider parity across openai, qwen, and gemini request builders
    provider_schemas = []
    for provider_name in ("openai", "qwen", "gemini"):
        _, tools = build_react_request(
            "Check PSU tier list",
            [],
            (ToolName.RESEARCH_HARDWARE,),
            None,
            context(),
            provider_name=provider_name,
        )
        provider_schemas.append(tools[0]["parameters"])
        # The provider gets the tool description once, as the tool's own, not repeated in
        # its parameters (f6738e4).
        assert tools[0]["description"] == hw_schema["description"]
    assert (
        provider_schemas[0]
        == provider_schemas[1]
        == provider_schemas[2]
        == {key: value for key, value in hw_schema.items() if key != "description"}
    )

    # Preset routing and source_preference interaction preserve model query & source policy
    policy = ResearchSourcePolicy()
    psu_req = hardware_request(
        ResearchHardwareArgs(
            subjects=["Corsair RM850e"],
            query="tier list rating",
            focus=HardwareResearchFocus.PSU_TIER,
        )
    )
    assert psu_req.focus == HardwareResearchFocus.PSU_TIER.value
    assert psu_req.query.category == WebSearchCategory.PSU_TIER
    assert "tier list rating" in psu_req.query.query
    _, psu_stages = source_plan(psu_req, policy)
    review_stage = next(q for tier, q in psu_stages if tier == SourceTier.INDEPENDENT_REVIEW)
    assert review_stage.target_domains == ["cultists.network", "hwbusters.com"]

    for pref in ("AUTO", "OFFICIAL"):
        issues_req = hardware_request(
            ResearchHardwareArgs(
                subjects=["Intel Core i9-14900K"],
                query="instability microcode advisory",
                focus=HardwareResearchFocus.KNOWN_ISSUES,
                source_preference=pref,
            )
        )
        assert issues_req.focus == HardwareResearchFocus.KNOWN_ISSUES.value
        assert issues_req.query.category == WebSearchCategory.HARDWARE_ISSUES
        _, issue_stages = source_plan(issues_req, policy)
        official_stage = next(q for tier, q in issue_stages if tier == SourceTier.OFFICIAL)
        assert "instability microcode advisory" in official_stage.query
        if pref == "OFFICIAL":
            assert all(tier == SourceTier.OFFICIAL for tier, _ in issue_stages)

    official_default = hardware_request(
        ResearchHardwareArgs(
            subjects=["ASUS RTX 5070"],
            query="length mm",
            source_preference="OFFICIAL",
        )
    )
    assert official_default.focus == HardwareResearchFocus.OFFICIAL_SPECS.value
    assert official_default.query.category == WebSearchCategory.VENDOR_SPECS

    for tool_name in (
        ToolName.RESEARCH_HARDWARE,
        ToolName.RESEARCH_COMPATIBILITY,
        ToolName.RESEARCH_WORKLOAD,
        ToolName.RESEARCH_DRIVER,
    ):
        schema = model_tool_schema(TOOL_SCHEMAS[tool_name])
        assert "max_sources" not in schema["properties"]

    # Primary question field on compare_products and research_pc_build stays intact
    assert "question" in model_tool_schema(CompareProductsArgs)["properties"]
    assert "question" in model_tool_schema(TOOL_SCHEMAS[ToolName.RESEARCH_PC_BUILD])["properties"]

    # Legacy Pydantic deserialization remains 100% compatible
    legacy = ResearchHardwareArgs.model_validate(
        {"model": "RTX 5070", "focus": "PERFORMANCE", "question": "1440p", "max_sources": 2}
    )
    assert legacy.subjects == ["RTX 5070"]
    assert legacy.query == "1440p"
    assert legacy.max_sources == 2



def test_business_tool_description_is_sent_once_in_provider_payload():
    from ai_service.capabilities.assistant.react.contracts import ToolName

    _, tools = build_react_request(
        "Check PSU tier list", [], (ToolName.RESEARCH_HARDWARE,), None, context()
    )
    hardware = next(tool for tool in tools if tool["name"] == "research_hardware")
    assert hardware["description"]
    assert "description" not in hardware["parameters"]
    assert "properties" in hardware["parameters"]
