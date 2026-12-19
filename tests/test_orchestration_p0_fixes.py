"""Regression tests for P0 orchestration fixes:
1. Mixed control action + business tool batch contract (structured feedback, no empty
   INVALID_ACTION, parallel_tool_calls gating, zero state mutation on invalid batch).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from test_native_tool_batches import Budget, Catalog, context
from test_real_catalog_pc_build import _real_catalog_rows, _state
from test_turn_routing import Router

from ai_service.application.ports.stateful_conversation import (
    AcceptedConversationSnapshot,
)
from ai_service.application.ports.web_search import (
    WebExtractionStatus,
    WebPageReadResult,
    WebPageReadStatus,
    WebSearchItem,
    WebSearchQuery,
    WebSearchResult,
)
from ai_service.capabilities.assistant.conversation_core import ConsultationStateV1
from ai_service.capabilities.assistant.provenance import canonical_hash
from ai_service.capabilities.assistant.react.action_policy import (
    ActionPolicyConfig,
    RequestIntent,
    RouteClause,
    TurnRoute,
)
from ai_service.capabilities.assistant.react.actions import (
    ActionKind,
    FinalAnswerAction,
    RepairFeedback,
)
from ai_service.capabilities.assistant.react.contracts import (
    AnswerCandidate,
    CatalogBinding,
    CompletionRequirement,
    ConsultationExplanation,
    ProductEvidence,
    ToolCall,
    ToolName,
    WebExcerpt,
)
from ai_service.capabilities.assistant.react.outcomes import (
    AnswerValidationError,
    TaskOutcome,
    validate_final_answer,
)
from ai_service.capabilities.assistant.react.published_state import (
    FlexiblePublishedState,
)
from ai_service.capabilities.assistant.react.snapshot_publication import (
    FlexiblePublicationInput,
)
from ai_service.capabilities.assistant.react.tools import ToolDispatcher
from ai_service.capabilities.assistant.requirements.contracts import (
    CanonicalRequirementState,
    Evidence,
    QuantityValue,
    Requirement,
    RequirementPatch,
)
from ai_service.capabilities.assistant.requirements.proposals import issue_proposal
from ai_service.capabilities.pc_builder.application.service import (
    PCBuildApplicationService,
)
from ai_service.capabilities.pc_builder.schemas import UseCaseProfile
from ai_service.config.enums import RoutingMode
from ai_service.infrastructure.graph.flexible import build_flexible_graph
from ai_service.infrastructure.providers.react_model import (
    MAX_NATIVE_TOOL_CALLS,
    NativeFlexibleModel,
    parse_flexible_response,
)


def _routed(*clauses: tuple[str, str], sources: tuple[str, ...] = ()) -> Router:
    """A faithful stored route: one anchored clause per (kind, verbatim quote) pair.

    BUILD authority and task registration come from the validated route, never from wording,
    so these fixtures state the user's clauses the way the router would.
    """
    return Router(
        TurnRoute(
            clauses=[RouteClause(kind=RequestIntent(k), quote=q) for k, q in clauses],
            slots=[],
            sources=list(sources),  # type: ignore[arg-type]
            mutation_intent=any(k == "BUILD" for k, _ in clauses),
            requires_clarification=False,
        )
    )


def _llm_routing(**kwargs: Any) -> ActionPolicyConfig:
    return ActionPolicyConfig(routing_mode=RoutingMode.LLM, routing_recovery=True, **kwargs)


def _feedback(provider: _ScriptedProvider) -> list[dict[str, Any]]:
    """Typed validation feedback the scripted model was shown, in step order."""
    found = []
    for call in provider.model.invocations:
        text = str(call["messages"][0].content)
        match = re.search(r"Application validation feedback: (\{.*?\}) Application context", text)
        found.append(json.loads(match.group(1)) if match else {})
    return found


class _ScriptedToolModel:
    def __init__(self, responses: list[AIMessage | Callable[[list[Any]], AIMessage]]) -> None:
        self._responses = list(responses)
        self.invocations: list[dict[str, Any]] = []
        self._bound_tools: list[dict[str, Any]] = []
        self._bound_options: dict[str, Any] = {}

    def bind_tools(self, tools: list[dict[str, Any]], **kwargs: Any) -> _ScriptedToolModel:
        self._bound_tools = list(tools)
        self._bound_options = dict(kwargs)
        return self

    async def ainvoke(self, messages: list[Any]) -> AIMessage:
        self.invocations.append(
            {
                "messages": list(messages),
                "tools": [t["name"] for t in self._bound_tools],
                "options": dict(self._bound_options),
            }
        )
        nxt = self._responses.pop(0)
        return nxt(messages) if callable(nxt) else nxt


class _ScriptedProvider:
    def __init__(
        self,
        responses: list[AIMessage | Callable[[list[Any]], AIMessage]],
        *,
        name: str = "qwen",
    ) -> None:
        self.name = name
        self.model = _ScriptedToolModel(responses)

    def create_model(self) -> _ScriptedToolModel:
        return self.model


def _publication(
    message: str,
    *,
    accepted: AcceptedConversationSnapshot | None = None,
) -> FlexiblePublicationInput:
    snap = accepted or AcceptedConversationSnapshot(
        consultation=ConsultationStateV1(),
        requirement_state=CanonicalRequirementState(revision=0),
    )
    return FlexiblePublicationInput(
        accepted=snap,
        task_message_id=uuid4(),
        task_message=message,
        request_message=message,
    )


class _MonitorCatalog(Catalog):
    def __init__(self, *, evidence_ref: str = "catalog:monitor:24g4e") -> None:
        super().__init__()
        self.monitor_id = UUID("01a119fe-8e6b-79fb-8c0f-23a755806fe9")
        self.product = ProductEvidence(
            product_id=self.monitor_id,
            name="MÀN HÌNH AOC 24G4E (23.8 INCH/FHD/FAST IPS/180HZ/0.5MS)",
            price_vnd=4_690_000,
            in_stock=True,
            specifications={"screen_inch": 23.8, "refresh_hz": 180, "panel": "IPS"},
            evidence_ref=evidence_ref,
            retrieved_at=datetime(2026, 12, 15, 0, 0, tzinfo=UTC),
        )


# ---------------------------------------------------------------------------
# P0-1: Mixed Control Action + Business Tool batch contract
# ---------------------------------------------------------------------------


def test_parse_flexible_response_explains_mixed_control_and_business_batch() -> None:
    msg = AIMessage(
        content="",
        tool_calls=[
            {
                "id": "c1",
                "name": "propose_requirements",
                "args": {
                    "items": [
                        {
                            "operation": "SET",
                            "subject": "SETUP",
                            "predicate": "budget",
                            "target": "GOAL",
                            "operator": "LTE",
                            "value": 20_000_000,
                            "unit": "VND",
                            "strength": "HARD",
                            "quote": "20 triệu",
                        }
                    ]
                },
            },
            {
                "id": "c2",
                "name": "search_catalog",
                "args": {"query": "AOC 24G4E"},
            },
        ],
    )
    rejections: list[str] = []
    rejection_codes: list[str] = []
    decision = parse_flexible_response(
        msg,
        (ToolName.SEARCH_CATALOG,),
        None,
        message="Build PC 20 triệu và hỏi giá AOC 24G4E",
        context=context(),
        rejection_out=rejections,
        rejection_code_out=rejection_codes,
    )
    assert decision is None
    assert rejection_codes == ["MIXED_CONTROL_TOOL_BATCH"]
    assert len(rejections) == 1
    assert "propose_requirements" in rejections[0]
    assert "search_catalog" in rejections[0]


def test_parse_flexible_response_never_returns_empty_rejection_reason() -> None:
    ctx = context()
    # 1. Multiple control actions in one batch
    rej_multi_ctrl: list[str] = []
    assert (
        parse_flexible_response(
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "c1", "name": "propose_requirements", "args": {"items": []}},
                    {"id": "c2", "name": "submit_result", "args": {"results": []}},
                ],
            ),
            (ToolName.SEARCH_CATALOG,),
            context=ctx,
            rejection_out=rej_multi_ctrl,
        )
        is None
    )
    assert rej_multi_ctrl and "Only one control action" in rej_multi_ctrl[0]

    # 2. Single ineligible control action (submit_result before any tool evidence or saved_build)
    rej_inelig: list[str] = []
    assert (
        parse_flexible_response(
            AIMessage(
                content="",
                tool_calls=[{"id": "c1", "name": "submit_result", "args": {"results": []}}],
            ),
            (ToolName.SEARCH_CATALOG,),
            context=ctx,
            rejection_out=rej_inelig,
        )
        is None
    )
    assert rej_inelig and "not eligible" in rej_inelig[0]

    # 3. Malformed tool call in invalid_tool_calls
    rej_invalid: list[str] = []
    assert (
        parse_flexible_response(
            AIMessage(
                content="",
                invalid_tool_calls=[
                    {"name": "search_catalog", "args": "{bad", "id": "bad1", "error": "json"}
                ],
            ),
            (ToolName.SEARCH_CATALOG,),
            context=ctx,
            rejection_out=rej_invalid,
        )
        is None
    )
    assert rej_invalid and "Malformed tool call" in rej_invalid[0]

    # 4. Exceeding MAX_NATIVE_TOOL_CALLS
    rej_too_many: list[str] = []
    too_many = [
        {"id": f"c{i}", "name": "search_catalog", "args": {"query": f"item {i}"}}
        for i in range(MAX_NATIVE_TOOL_CALLS + 1)
    ]
    assert (
        parse_flexible_response(
            AIMessage(content="", tool_calls=too_many),
            (ToolName.SEARCH_CATALOG,),
            context=ctx,
            rejection_out=rej_too_many,
        )
        is None
    )
    assert rej_too_many and "Too many tool calls" in rej_too_many[0]

    # 5. Raw JSON text fallback
    rej_json: list[str] = []
    assert (
        parse_flexible_response(
            AIMessage(content='{"action": "search"}'),
            (ToolName.SEARCH_CATALOG,),
            context=ctx,
            rejection_out=rej_json,
        )
        is None
    )
    assert rej_json and "raw JSON" in rej_json[0]


@pytest.mark.asyncio
async def test_parallel_tool_calls_disabled_on_control_only_and_mixed_batch_retry() -> None:
    ctx = context()
    # Normal step with business tools -> parallel_tool_calls=True
    p_normal = _ScriptedProvider(
        [AIMessage(content="", tool_calls=[{"id": "s1", "name": "search_catalog", "args": {"query": "GPU"}}])]
    )
    await NativeFlexibleModel(p_normal).decide("GPU", [], (ToolName.SEARCH_CATALOG,), None, ctx)
    assert p_normal.model.invocations[0]["options"]["parallel_tool_calls"] is True

    # No business tools offered (control-only step) -> parallel_tool_calls=False
    p_ctrl = _ScriptedProvider([AIMessage(content="Ngân sách bao nhiêu?")])
    await NativeFlexibleModel(p_ctrl).decide("Build PC", [], (), None, ctx)
    assert p_ctrl.model.invocations[0]["options"]["parallel_tool_calls"] is False

    # Retry immediately after mixed control/business batch rejection -> controlled strictly by typed code!
    mixed_repair = RepairFeedback(
        code="MIXED_CONTROL_TOOL_BATCH",
        missing_fields=["Custom localized guidance text with no English keywords"],
        allowed_next_actions=list(ActionKind),
    )
    p_retry = _ScriptedProvider([AIMessage(content="OK")])
    await NativeFlexibleModel(p_retry).decide(
        "Build PC và hỏi màn hình", [], (ToolName.SEARCH_CATALOG,), mixed_repair, ctx
    )
    assert p_retry.model.invocations[0]["options"]["parallel_tool_calls"] is False

    # Conversely, INVALID_ACTION keeps parallel_tool_calls=True even if prose mentions old phrasing!
    non_mixed_repair = RepairFeedback(
        code="INVALID_ACTION",
        missing_fields=["cannot be combined with unrelated text"],
        allowed_next_actions=list(ActionKind),
    )
    p_non_mixed = _ScriptedProvider([AIMessage(content="OK")])
    await NativeFlexibleModel(p_non_mixed).decide(
        "Build PC và hỏi màn hình", [], (ToolName.SEARCH_CATALOG,), non_mixed_repair, ctx
    )
    assert p_non_mixed.model.invocations[0]["options"]["parallel_tool_calls"] is True


@pytest.mark.asyncio
async def test_graph_rejects_mixed_batch_without_mutating_revision_and_recovers_on_retry() -> None:
    """Step 1 mixes propose_requirements + search_catalog -> rejected with structured feedback,
    zero requirement mutation, parallel_tool_calls=False on retry -> Step 2 recovers cleanly."""
    catalog = _real_catalog_rows()
    store = _MonitorCatalog()
    provider = _ScriptedProvider(
        [
            # Step 1: invalid mixed batch (control + business tool)
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "mix_ctrl",
                        "name": "propose_requirements",
                        "args": {
                            "items": [
                                {
                                    "operation": "SET",
                                    "subject": "SETUP",
                                    "predicate": "budget",
                                    "target": "GOAL",
                                    "operator": "LTE",
                                    "value": 20_000_000,
                                    "unit": "VND",
                                    "strength": "HARD",
                                    "quote": "20 triệu",
                                },
                                {
                                    "operation": "SET",
                                    "subject": "WORKLOAD",
                                    "predicate": "use_case",
                                    "target": "GOAL",
                                    "operator": "EQ",
                                    "value": "GAMING_1080P",
                                    "strength": "HARD",
                                    "quote": "chơi game Full HD",
                                },
                            ]
                        },
                    },
                    {"id": "mix_tool", "name": "search_catalog", "args": {"query": "AOC 24G4E"}},
                ],
            ),
            # Step 2 (retry): calls propose_requirements alone
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "ctrl_only",
                        "name": "propose_requirements",
                        "args": {
                            "items": [
                                {
                                    "operation": "SET",
                                    "subject": "SETUP",
                                    "predicate": "budget",
                                    "target": "GOAL",
                                    "operator": "LTE",
                                    "value": 20_000_000,
                                    "unit": "VND",
                                    "strength": "HARD",
                                    "quote": "20 triệu",
                                },
                                {
                                    "operation": "SET",
                                    "subject": "WORKLOAD",
                                    "predicate": "use_case",
                                    "target": "GOAL",
                                    "operator": "EQ",
                                    "value": "GAMING_1080P",
                                    "strength": "HARD",
                                    "quote": "chơi game Full HD",
                                },
                            ]
                        },
                    }
                ],
            ),
            # Step 3 (after build_pc completes): the routed lookup task still needs its evidence
            AIMessage(
                content="",
                tool_calls=[{"id": "look_1", "name": "search_catalog", "args": {"query": "AOC 24G4E"}}],
            ),
            # Step 4: submit the build and the monitor lookup as the two registered tasks
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "sub_1",
                        "name": "submit_result",
                        "args": {
                            "results": [
                                {
                                    "task_index": 0,
                                    "explanation": "Đã dựng cấu hình chơi game Full HD 20 triệu.",
                                    "calls": ["build"],
                                },
                                {
                                    "task_index": 1,
                                    "explanation": "Màn hình AOC 24G4E tại shop giá 4.690.000 VND.",
                                    "refs": [store.product.evidence_ref],
                                    "calls": ["look_1"],
                                },
                            ]
                        },
                    }
                ],
            ),
        ]
    )
    trusted = context().model_copy(update={"catalog": catalog, "catalog_ready": True})
    msg = "Build PC chơi game Full HD 20 triệu và hỏi giá màn hình AOC 24G4E"
    graph = build_flexible_graph(
        NativeFlexibleModel(provider),
        ToolDispatcher(store, PCBuildApplicationService()),
        trusted,
        [],
        Budget(),
        conversation_revision=0,
        publication=_publication(msg),
        task_catalog=store,
        router=_routed(
            ("BUILD", "Build PC chơi game Full HD 20 triệu"),
            ("SEARCH", "hỏi giá màn hình AOC 24G4E"),
            sources=("STORE",),
        ),
        action_policy=_llm_routing(),
    )
    result = await graph.ainvoke({"message": msg})
    assert result["phase"] == "READY_TO_PUBLISH"
    assert result["repairs"] == 1
    # Verify Step 2 received typed MIXED_CONTROL_TOOL_BATCH code, structured guidance,
    # parallel_tool_calls=False, and revision remained 0 before Step 2
    step2 = provider.model.invocations[1]
    assert step2["options"]["parallel_tool_calls"] is False
    sys_text = step2["messages"][0].content
    assert "MIXED_CONTROL_TOOL_BATCH" in sys_text
    assert '"revision":0' in sys_text
    # After Step 2 succeeded, working_requirements advanced to revision 1 cleanly
    assert result["working_requirements"]["revision"] == 1


# ---------------------------------------------------------------------------
# P0-2: Post-build tool lock without RULE_BASED (6 scenarios)
# ---------------------------------------------------------------------------


class _SteamMhwSearch:
    url = "https://store.steampowered.com/app/2246340/Monster_Hunter_Wilds/"

    async def search(self, query: WebSearchQuery) -> WebSearchResult:
        return WebSearchResult(
            query=query.query,
            category=query.category,
            items=[
                WebSearchItem(
                    title="Monster Hunter Wilds — Official Steam Requirements",
                    url=self.url,
                    snippet="Recommended 1080p 60fps: i5-10400 / Ryzen 5 3600, RTX 2060 Super / RX 6600, 16GB RAM.",
                )
            ],
            total_results=1,
        )


class _SteamMhwReader:
    content = (
        "Monster Hunter Wilds Official Steam Recommended (1080p 60fps with Frame Generation): "
        "CPU Intel Core i5-10400 or AMD Ryzen 5 3600, RAM 16GB, GPU RTX 2060 Super or RX 6600."
    )
    content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
    evidence_ref = "web:" + canonical_hash(
        {
            "url": _SteamMhwSearch.url,
            "content_hash": content_hash,
        }
    )

    async def read(self, url: str) -> WebPageReadResult:
        return WebPageReadResult(
            url=url,
            final_url=url,
            title="Monster Hunter Wilds — Official Steam Requirements",
            status=WebPageReadStatus.READABLE,
            extraction_status=WebExtractionStatus.CONTENT_ONLY,
            content=self.content,
            content_hash=self.content_hash,
            retrieved_at=datetime(2026, 12, 15, 0, 0, tzinfo=UTC),
            evidence_ref=self.evidence_ref,
        )


@pytest.mark.asyncio
async def test_post_build_keeps_read_tools_for_routed_build_plus_lookup() -> None:
    """Routed Build + Lookup: after build_pc completes, search_catalog stays
    eligible, agent executes lookup and publishes BOTH build and monitor evidence without
    triggering a duplicate build_pc."""
    catalog = _real_catalog_rows()
    monitor_ref = "catalog:product:01a119fe-8e6b-79fb-8c0f-23a755806fe9:test"
    store_with_ref = _MonitorCatalog(evidence_ref=monitor_ref)
    msg = "Build PC chơi game Full HD 20 triệu và báo giá màn hình AOC 24G4E ở shop."
    provider = _ScriptedProvider(
        [
            # Step 1: propose build requirements alone -> prepare_agent runs build_pc
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "prop_1",
                        "name": "propose_requirements",
                        "args": {
                            "items": [
                                {
                                    "operation": "SET",
                                    "subject": "SETUP",
                                    "predicate": "budget",
                                    "target": "GOAL",
                                    "operator": "LTE",
                                    "value": 20_000_000,
                                    "unit": "VND",
                                    "strength": "HARD",
                                    "quote": "20 triệu",
                                },
                                {
                                    "operation": "SET",
                                    "subject": "WORKLOAD",
                                    "predicate": "use_case",
                                    "target": "GOAL",
                                    "operator": "EQ",
                                    "value": "GAMING_1080P",
                                    "strength": "HARD",
                                    "quote": "chơi game Full HD",
                                },
                            ]
                        },
                    }
                ],
            ),
            # Step 2 (post-build): search_catalog MUST still be offered!
            AIMessage(
                content="",
                tool_calls=[{"id": "look_1", "name": "search_catalog", "args": {"query": "AOC 24G4E"}}],
            ),
            # Step 3: submit BOTH build and monitor evidence as two task results
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "sub_multi",
                        "name": "submit_result",
                        "args": {
                            "results": [
                                {
                                    "task_index": 0,
                                    "explanation": "Đã dựng cấu hình chơi game Full HD trong ngân sách 20 triệu.",
                                    "calls": ["build"],
                                },
                                {
                                    "task_index": 1,
                                    "explanation": "Màn hình AOC 24G4E tại shop giá 4.690.000 VND, 180Hz.",
                                    "refs": [monitor_ref],
                                    "calls": ["look_1"],
                                },
                            ]
                        },
                    }
                ],
            ),
        ]
    )
    trusted = context().model_copy(update={"catalog": catalog, "catalog_ready": True})
    graph = build_flexible_graph(
        NativeFlexibleModel(provider),
        ToolDispatcher(store_with_ref, PCBuildApplicationService()),
        trusted,
        [],
        Budget(),
        conversation_revision=0,
        publication=_publication(msg),
        task_catalog=store_with_ref,
        router=_routed(
            ("BUILD", "Build PC chơi game Full HD 20 triệu"),
            ("SEARCH", "báo giá màn hình AOC 24G4E ở shop."),
            sources=("STORE",),
        ),
        action_policy=_llm_routing(),
    )
    result = await graph.ainvoke({"message": msg})
    assert result["phase"] == "READY_TO_PUBLISH"
    # Step 2 (immediately post-build) MUST expose search_catalog + research_pc_build!
    step2_tools = set(provider.model.invocations[1]["tools"])
    assert ToolName.SEARCH_CATALOG.value in step2_tools
    assert ToolName.RESEARCH_PC_BUILD.value in step2_tools
    # build_pc MUST have executed exactly ONCE (no duplicate build on step 2/3)
    build_calls = [row for row in result["ledger"] if row["call"]["name"] == ToolName.BUILD_PC]
    assert len(build_calls) == 1
    # Published snapshot contains BOTH the built PC AND the monitor evidence_ref
    accepted = AcceptedConversationSnapshot.model_validate(result["accepted_snapshot"])
    assert accepted.public_build is not None
    assert accepted.flexible is not None and accepted.flexible.answer is not None
    assert accepted.flexible.answer.build_ref is not None
    assert monitor_ref in accepted.flexible.answer.evidence_refs


@pytest.mark.asyncio
async def test_post_build_keeps_research_tools_for_routed_build_plus_research() -> None:
    """Routed Build + Research: after build_pc completes, research_workload
    stays eligible and agent publishes BOTH build and Steam web evidence."""
    catalog = _real_catalog_rows()
    store = _MonitorCatalog()
    msg = (
        "Build PC chơi game Full HD 20 triệu và tra cứu cấu hình Recommended trên Steam "
        "của Monster Hunter Wilds ở 1080p 60fps."
    )
    captured_web_ref: list[str] = []

    def _submit_build_and_web(messages: list[Any]) -> AIMessage:
        tool_msg = next(m for m in reversed(messages) if isinstance(m, ToolMessage) and m.name == "research_workload")
        payload = json.loads(tool_msg.content)

        def _find_web_ref(obj: Any) -> str | None:
            if isinstance(obj, str) and obj.startswith("web:"):
                return obj
            if isinstance(obj, dict):
                for v in obj.values():
                    found = _find_web_ref(v)
                    if found:
                        return found
            elif isinstance(obj, list):
                for item in obj:
                    found = _find_web_ref(item)
                    if found:
                        return found
            return None

        web_ref = _find_web_ref(payload)
        assert web_ref is not None
        captured_web_ref.append(web_ref)
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "sub_multi",
                    "name": "submit_result",
                    "args": {
                        "results": [
                            {
                                "task_index": 0,
                                "explanation": "Đã dựng cấu hình Full HD 20 triệu.",
                                "calls": ["build"],
                            },
                            {
                                "task_index": 1,
                                "explanation": "Cấu hình Recommended Steam Monster Hunter Wilds 1080p 60fps cần i5-10400/Ryzen 5 3600, RTX 2060 Super/RX 6600, 16GB RAM.",
                                "refs": [web_ref],
                                "calls": ["res_1"],
                                "quotes": [
                                    {
                                        "evidence_ref": web_ref,
                                        "quote": "Monster Hunter Wilds Official Steam Recommended (1080p 60fps with Frame Generation)",
                                    }
                                ],
                            },
                        ]
                    },
                }
            ],
        )

    provider = _ScriptedProvider(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "prop_1",
                        "name": "propose_requirements",
                        "args": {
                            "items": [
                                {
                                    "operation": "SET",
                                    "subject": "SETUP",
                                    "predicate": "budget",
                                    "target": "GOAL",
                                    "operator": "LTE",
                                    "value": 20_000_000,
                                    "unit": "VND",
                                    "strength": "HARD",
                                    "quote": "20 triệu",
                                },
                                {
                                    "operation": "SET",
                                    "subject": "WORKLOAD",
                                    "predicate": "use_case",
                                    "target": "GOAL",
                                    "operator": "EQ",
                                    "value": "GAMING_1080P",
                                    "strength": "HARD",
                                    "quote": "chơi game Full HD",
                                },
                            ]
                        },
                    }
                ],
            ),
            # Step 2 (post-build): research_workload MUST stay offered for the routed research task!
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "res_1",
                        "name": "research_workload",
                        "args": {
                            "mode": "REQUIREMENTS",
                            "workload": "Monster Hunter Wilds",
                            "benchmark_kind": "GAMING",
                            "resolution": "1080p",
                            "preset": "Recommended",
                        },
                    }
                ],
            ),
            _submit_build_and_web,
        ]
    )
    trusted = context().model_copy(update={"catalog": catalog, "catalog_ready": True})
    graph = build_flexible_graph(
        NativeFlexibleModel(provider),
        ToolDispatcher(
            store,
            PCBuildApplicationService(),
            _SteamMhwSearch(),
            _SteamMhwReader(),
        ),
        trusted,
        [],
        Budget(),
        conversation_revision=0,
        publication=_publication(msg),
        task_catalog=store,
        router=_routed(
            ("BUILD", "Build PC chơi game Full HD 20 triệu"),
            (
                "WORKLOAD",
                ("tra cứu cấu hình Recommended trên Steam của Monster Hunter Wilds ở 1080p 60fps."),
            ),
            sources=("WEB",),
        ),
        action_policy=_llm_routing(),
    )
    result = await graph.ainvoke({"message": msg})
    assert result["phase"] == "READY_TO_PUBLISH"
    step2_tools = set(provider.model.invocations[1]["tools"])
    assert ToolName.RESEARCH_WORKLOAD.value in step2_tools
    assert ToolName.RESEARCH_PC_BUILD.value in step2_tools
    build_calls = [row for row in result["ledger"] if row["call"]["name"] == ToolName.BUILD_PC]
    assert len(build_calls) == 1
    accepted = AcceptedConversationSnapshot.model_validate(result["accepted_snapshot"])
    assert accepted.public_build is not None
    assert accepted.flexible is not None and accepted.flexible.answer is not None
    # The model now sees only the passage ref; the accepted answer cites its page.
    assert captured_web_ref and captured_web_ref[0].split("#p")[0] in accepted.flexible.answer.evidence_refs


@pytest.mark.asyncio
async def test_post_build_locks_explicit_build_only_turn_without_rule_based() -> None:
    """Explicit caller-fixed [BUILD] task STILL locks post-build tools to research_pc_build."""
    catalog = _real_catalog_rows()
    req_state = _state(20_000_000, UseCaseProfile.GAMING_1080P)
    provider = _ScriptedProvider(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "sub_build",
                        "name": "submit_result",
                        "args": {
                            "results": [
                                {
                                    "explanation": "Cấu hình gaming 20 triệu tối ưu.",
                                    "calls": ["build"],
                                }
                            ]
                        },
                    }
                ],
            )
        ]
    )
    trusted = context().model_copy(
        update={"requirements": req_state, "catalog": catalog, "catalog_ready": True}
    )
    graph = build_flexible_graph(
        NativeFlexibleModel(provider),
        ToolDispatcher(_MonitorCatalog(), PCBuildApplicationService()),
        trusted,
        [CompletionRequirement(kind="BUILD", constraints_revision=0)],
        Budget(),
        conversation_revision=0,
        action_policy=ActionPolicyConfig(routing_mode=RoutingMode.OFF),
    )
    result = await graph.ainvoke({"message": "Build PC chơi game 20 triệu"})
    assert result["phase"] == "READY_TO_PUBLISH"
    offered = set(provider.model.invocations[0]["tools"])
    assert ToolName.RESEARCH_PC_BUILD.value in offered
    assert ToolName.SEARCH_CATALOG.value not in offered


@pytest.mark.asyncio
async def test_missing_build_data_clarifies_cleanly_without_running_build() -> None:
    """Budget without workload -> WAITING_INPUT clarification asking for workload, 0 build_pc calls."""
    catalog = _real_catalog_rows()
    store = _MonitorCatalog()
    msg = "Build giúp mình dàn PC tầm 20 triệu"
    provider = _ScriptedProvider(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "prop_budget_only",
                        "name": "propose_requirements",
                        "args": {
                            "items": [
                                {
                                    "operation": "SET",
                                    "subject": "SETUP",
                                    "predicate": "budget",
                                    "target": "GOAL",
                                    "operator": "LTE",
                                    "value": 20_000_000,
                                    "unit": "VND",
                                    "strength": "HARD",
                                    "quote": "20 triệu",
                                }
                            ]
                        },
                    }
                ],
            )
        ]
    )
    trusted = context().model_copy(update={"catalog": catalog, "catalog_ready": True})
    graph = build_flexible_graph(
        NativeFlexibleModel(provider),
        ToolDispatcher(store, PCBuildApplicationService()),
        trusted,
        [],
        Budget(),
        conversation_revision=0,
        publication=_publication(msg),
        task_catalog=store,
        router=_routed(("BUILD", msg)),
        action_policy=_llm_routing(),
    )
    result = await graph.ainvoke({"message": msg})
    assert result["phase"] == "WAITING_INPUT"
    assert not [row for row in result["ledger"] if row["call"]["name"] == ToolName.BUILD_PC]
    assert result.get("clarification") is not None


@pytest.mark.asyncio
async def test_requirement_mutation_rebuilds_at_new_revision_and_keeps_read_tools() -> None:
    """Mutating budget from 20M (rev=1) to 25M advances to rev=2 and runs a fresh build_pc."""
    catalog = _real_catalog_rows()
    store = _MonitorCatalog()
    rev1 = _state(20_000_000, UseCaseProfile.GAMING_1080P).model_copy(update={"revision": 1})
    budget_id = next(
        str(req_id) for req_id, req in rev1.goals.items() if req.predicate == "budget"
    )
    accepted_base = AcceptedConversationSnapshot(
        consultation=ConsultationStateV1(),
        requirement_state=rev1,
    )
    msg = "Tăng ngân sách lên 25 triệu giúp mình nhé"
    provider = _ScriptedProvider(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "prop_25m",
                        "name": "propose_requirements",
                        "args": {
                            "items": [
                                {
                                    "operation": "SET",
                                    "target_id": budget_id,
                                    "subject": "SETUP",
                                    "predicate": "budget",
                                    "target": "GOAL",
                                    "operator": "LTE",
                                    "value": 25_000_000,
                                    "unit": "VND",
                                    "strength": "HARD",
                                    "quote": "25 triệu",
                                }
                            ]
                        },
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "sub_25m",
                        "name": "submit_result",
                        "args": {
                            "results": [
                                {
                                    "explanation": "Đã cập nhật cấu hình lên ngân sách 25 triệu.",
                                    "calls": ["build"],
                                }
                            ]
                        },
                    }
                ],
            ),
        ]
    )
    trusted = context().model_copy(
        update={"requirements": rev1, "catalog": catalog, "catalog_ready": True}
    )
    graph = build_flexible_graph(
        NativeFlexibleModel(provider),
        ToolDispatcher(store, PCBuildApplicationService()),
        trusted,
        [],
        Budget(),
        conversation_revision=1,
        publication=_publication(msg, accepted=accepted_base),
        task_catalog=store,
        router=_routed(("BUILD", msg)),
        action_policy=_llm_routing(),
    )
    result = await graph.ainvoke({"message": msg})
    assert result["phase"] == "READY_TO_PUBLISH"
    assert result["working_requirements"]["revision"] == 2
    build_rows = [row for row in result["ledger"] if row["call"]["name"] == ToolName.BUILD_PC]
    assert len(build_rows) == 1
    assert build_rows[0]["result"]["constraints_revision"] == 2


@pytest.mark.asyncio
async def test_topic_switch_side_read_during_pending_confirmation_preserves_pending_state() -> None:
    """While a pending requirement proposal awaits confirmation, a side catalog question
    answers using search_catalog without mutating accepted requirements or dropping pending."""
    catalog = _real_catalog_rows()
    monitor_ref = "catalog:product:01a119fe-8e6b-79fb-8c0f-23a755806fe9:side"
    store = _MonitorCatalog(evidence_ref=monitor_ref)
    base_reqs = CanonicalRequirementState(revision=1)
    conv_id = uuid4()
    owner_id = uuid4()
    src_msg_id = uuid4()
    src_text = "Đề xuất nâng ngân sách lên 22 triệu"
    pending_prop = issue_proposal(
        base_reqs,
        RequirementPatch(
            set_goals=[
                Requirement(
                    id=uuid4(),
                    subject="SETUP",
                    predicate="budget",
                    operator="LTE",
                    value=QuantityValue(amount=22_000_000, unit="VND"),
                    strength="HARD",
                    evidence=Evidence(
                        message_id=src_msg_id,
                        quote="22 triệu",
                        start=src_text.index("22 triệu"),
                        end=src_text.index("22 triệu") + len("22 triệu"),
                    ),
                )
            ],
        ),
        {src_msg_id: src_text},
        owner=owner_id,
        conversation_id=conv_id,
        target_revision=1,
    )
    accepted_pending = AcceptedConversationSnapshot(
        consultation=ConsultationStateV1(),
        requirement_state=base_reqs,
        flexible=FlexiblePublishedState(
            conversation_id=conv_id,
            task_message_id=uuid4(),
            task_message="Build PC gaming 20 triệu",
            status="WAITING_INPUT",
            waiting_message="Bạn xác nhận nâng ngân sách lên 22 triệu nhé?",
            pending_proposal=pending_prop,
            waiting_tasks=[
                TaskOutcome(
                    task=CompletionRequirement(kind="BUILD", constraints_revision=1),
                    status="UNRESOLVED",
                    reason="INCOMPLETE_SEARCH",
                )
            ],
        ),
    )
    side_msg = "Khoan đã, màn hình AOC 24G4E ở shop giá bao nhiêu vậy?"
    provider = _ScriptedProvider(
        [
            AIMessage(
                content="",
                tool_calls=[{"id": "side_s1", "name": "search_catalog", "args": {"query": "AOC 24G4E"}}],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "side_sub",
                        "name": "submit_result",
                        "args": {
                            "results": [
                                {
                                    "explanation": "Màn hình AOC 24G4E tại shop đang có giá 4.690.000 VND.",
                                    "refs": [monitor_ref],
                                    "calls": ["side_s1"],
                                }
                            ]
                        },
                    }
                ],
            ),
        ]
    )
    trusted = context().model_copy(
        update={
            "conversation_id": accepted_pending.flexible.conversation_id,
            "requirements": base_reqs,
            "catalog": catalog,
            "catalog_ready": True,
        }
    )
    pub = FlexiblePublicationInput(
        accepted=accepted_pending,
        task_message_id=accepted_pending.flexible.task_message_id,
        task_message=accepted_pending.flexible.task_message,
        request_message=side_msg,
    )
    graph = build_flexible_graph(
        NativeFlexibleModel(provider),
        ToolDispatcher(store, PCBuildApplicationService()),
        trusted,
        [],
        Budget(),
        conversation_revision=1,
        publication=pub,
        task_catalog=store,
        action_policy=ActionPolicyConfig(routing_mode=RoutingMode.OFF),
    )
    result = await graph.ainvoke({"message": side_msg})
    accepted_out = AcceptedConversationSnapshot.model_validate(result["accepted_snapshot"])
    # Pending proposal and requirement_state MUST be preserved untouched!
    assert accepted_out.requirement_state == base_reqs
    assert accepted_out.flexible is not None
    assert accepted_out.flexible.status == "WAITING_INPUT"
    assert accepted_out.flexible.pending_proposal is not None
    assert accepted_out.flexible.pending_proposal.proposal_id == pending_prop.proposal_id
    assert accepted_out.flexible.response is not None
    assert monitor_ref in accepted_out.flexible.response.evidence_refs


# ---------------------------------------------------------------------------
# P0-3: Reproduce & fix prepare_publish schema collision (SMOKE-S5-516)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_plain_text_promotion_after_build_persists_final_decision_for_prepare_publish() -> None:
    """Reproduces SMOKE-S5-516 prepare_publish crash: after build_pc completes, model
    returns plain text (RespondAction) which validate_action promotes via promote_plain_text().
    LangGraph MUST persist the promoted FinalAnswerAction in state['decision'] so
    prepare_publish validates FinalAnswerAction instead of crashing on RespondAction."""
    catalog = _real_catalog_rows()
    store = _MonitorCatalog()
    msg = "Build giúp mình bộ PC chơi game Full HD tầm 20 triệu."
    def _plain_text_referencing_build(messages: list[Any]) -> AIMessage:
        sys_text = str(messages[0].content)
        marker = "Application context (data): "
        ctx_json = json.loads(sys_text.split(marker, 1)[1])
        names: list[str] = []

        def _collect_names(obj: Any) -> None:
            if isinstance(obj, dict):
                if isinstance(obj.get("name"), str):
                    names.append(obj["name"])
                for v in obj.values():
                    _collect_names(v)
            elif isinstance(obj, list):
                for item in obj:
                    _collect_names(item)

        _collect_names(ctx_json["build_result"])
        part_names = ", ".join(names[:3])
        return AIMessage(
            content=(
                f"Bộ PC đã được xây dựng trong ngân sách 20 triệu VND với các linh kiện "
                f"{part_names}, phù hợp nhu cầu chơi game Full HD ổn định."
            )
        )

    provider = _ScriptedProvider(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "prop_1",
                        "name": "propose_requirements",
                        "args": {
                            "items": [
                                {
                                    "operation": "SET",
                                    "subject": "SETUP",
                                    "predicate": "budget",
                                    "target": "GOAL",
                                    "operator": "LTE",
                                    "value": 20_000_000,
                                    "unit": "VND",
                                    "strength": "HARD",
                                    "quote": "20 triệu",
                                },
                                {
                                    "operation": "SET",
                                    "subject": "WORKLOAD",
                                    "predicate": "use_case",
                                    "target": "GOAL",
                                    "operator": "EQ",
                                    "value": "GAMING_1080P",
                                    "strength": "HARD",
                                    "quote": "chơi game Full HD",
                                },
                            ]
                        },
                    }
                ],
            ),
            # Step 2 (post-build): plain text referencing built parts -> triggers promote_plain_text()!
            _plain_text_referencing_build,
        ]
    )
    trusted = context().model_copy(update={"catalog": catalog, "catalog_ready": True})
    graph = build_flexible_graph(
        NativeFlexibleModel(provider),
        ToolDispatcher(store, PCBuildApplicationService()),
        trusted,
        [],
        Budget(),
        conversation_revision=0,
        publication=_publication(msg),
        task_catalog=store,
        router=_routed(("BUILD", msg)),
        action_policy=_llm_routing(),
    )
    result = await graph.ainvoke({"message": msg})
    assert result["phase"] == "READY_TO_PUBLISH"
    assert result["decision"]["action"]["kind"] == "FINAL_ANSWER"
    accepted = AcceptedConversationSnapshot.model_validate(result["accepted_snapshot"])
    assert accepted.public_build is not None
    assert accepted.flexible is not None and accepted.flexible.answer is not None
    assert accepted.flexible.answer.outcome == "BUILT"
    assert accepted.flexible.answer.build_ref is not None


@pytest.mark.asyncio
async def test_plain_text_promotion_on_empty_lookup_persists_final_decision_for_prepare_publish() -> None:
    """Covers the second promote_plain_text(missing_lookup=True) branch inside validate_action:
    after an empty research lookup + MISSING_EVIDENCE repair, plain text promotion must
    persist the promoted FinalAnswerAction so prepare_publish succeeds cleanly."""

    class _EmptyWebSearch:
        async def search(self, query: WebSearchQuery) -> WebSearchResult:
            return WebSearchResult(
                query=query.query, category=query.category, items=[], total_results=0
            )

    class _EmptyWebReader:
        async def read(self, url: str) -> WebPageReadResult:
            return WebPageReadResult(
                url=url,
                final_url=url,
                status=WebPageReadStatus.UNREADABLE,
                extraction_status=WebExtractionStatus.FAILED,
            )

    store = _MonitorCatalog()
    msg = "Tra cứu giúp mình review mới nhất của GPU RTX 9990 Ti."
    provider = _ScriptedProvider(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "empty_res1",
                        "name": "research_hardware",
                        "args": {"model": "RTX 9990 Ti", "question": "specs and review"},
                    }
                ],
            ),
            # Step 2: plain text -> triggers MISSING_EVIDENCE (submit_result.calls) repair
            AIMessage(content="Không tìm thấy nguồn dữ liệu đáng tin cậy cho RTX 9990 Ti."),
            # Step 3: plain text again under MISSING_EVIDENCE -> triggers promote_plain_text(missing_lookup=True)
            AIMessage(content="Hiện chưa có đủ nguồn xác minh về RTX 9990 Ti."),
        ]
    )
    trusted = context()
    graph = build_flexible_graph(
        NativeFlexibleModel(provider),
        ToolDispatcher(store, PCBuildApplicationService(), _EmptyWebSearch(), _EmptyWebReader()),
        trusted,
        [CompletionRequirement(kind="ANSWER")],
        Budget(),
        conversation_revision=0,
        publication=_publication(msg),
        action_policy=ActionPolicyConfig(routing_mode=RoutingMode.OFF),
    )
    result = await graph.ainvoke({"message": msg})
    assert result["phase"] == "READY_TO_PUBLISH"
    assert result["decision"]["action"]["kind"] == "FINAL_ANSWER"
    accepted = AcceptedConversationSnapshot.model_validate(result["accepted_snapshot"])
    assert accepted.flexible is not None and accepted.flexible.answer is not None
    assert accepted.flexible.answer.outcome == "INSUFFICIENT_EVIDENCE"


# ---------------------------------------------------------------------------
# Step 3: Mixed Evidence Catalog Binding (Catalog + Web, Build + Catalog)
# ---------------------------------------------------------------------------


class _MonitorWebSearch:
    url = "https://www.techpowerup.com/review/aoc-24g4e"

    async def search(self, query: WebSearchQuery) -> WebSearchResult:
        return WebSearchResult(
            query=query.query,
            category=query.category,
            items=[
                WebSearchItem(
                    title="AOC 24G4E Review",
                    url=self.url,
                    snippet="AOC 24G4E launch MSRP is $129 with Fast IPS panel.",
                )
            ],
            total_results=1,
        )


class _MonitorWebReader:
    content = (
        "AOC 24G4E launch MSRP is $129 with 23.8-inch Fast IPS panel "
        "and adaptive sync support."
    )
    content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
    evidence_ref = "web:" + canonical_hash(
        {"url": _MonitorWebSearch.url, "content_hash": content_hash}
    )

    async def read(self, url: str) -> WebPageReadResult:
        return WebPageReadResult(
            url=url,
            final_url=url,
            title="AOC 24G4E Review",
            status=WebPageReadStatus.READABLE,
            extraction_status=WebExtractionStatus.CONTENT_ONLY,
            content=self.content,
            content_hash=self.content_hash,
            retrieved_at=datetime(2026, 12, 15, 0, 0, tzinfo=UTC),
            evidence_ref=self.evidence_ref,
        )


@pytest.mark.asyncio
async def test_mixed_catalog_and_web_binding_renders_canonical_specs_and_preserves_explanation() -> None:
    """Catalog + Web mixed answer with catalog_bindings renders canonical catalog
    specs from the cited product while preserving grounded web explanation and quotes."""
    store = _MonitorCatalog()
    service = PCBuildApplicationService()
    dispatcher = ToolDispatcher(store, service, _MonitorWebSearch(), _MonitorWebReader())
    ctx = context().model_copy(
        update={
            "task_message": "Giá và tần số quét của AOC 24G4E tại shop là bao nhiêu, đồng thời review nước ngoài đánh giá thế nào?",
            "completion_requirements": [CompletionRequirement(kind="ANSWER")],
        }
    )

    cat_call = ToolCall(call_id="cat1", name="search_catalog", arguments={"query": "AOC 24G4E"})
    cat_res = await dispatcher.execute(cat_call, ctx)
    web_call = ToolCall(
        call_id="web1",
        name="research_hardware",
        arguments={"model": "AOC 24G4E", "question": "review and launch MSRP"},
    )
    web_res = await dispatcher.execute(web_call, ctx)

    product_ref = cat_res.evidence_refs[0]
    web_ref = next(ref for ref in web_res.evidence_refs if ref.startswith("web:"))
    explanation = "Theo bài đánh giá TechPowerUp, mức giá ra mắt (MSRP) của AOC 24G4E là $129; thông số và giá bán tại shop được niêm yết bên dưới."
    action = FinalAnswerAction(
        outcome="ANSWERED",
        supporting_tool_call_ids=["cat1", "web1"],
        answer=AnswerCandidate(
            text=explanation,
            evidence_refs=[product_ref, web_ref],
            catalog_bindings=[
                CatalogBinding(ref=product_ref, key="refresh_hz"),
                CatalogBinding(ref=product_ref, key="panel"),
            ],
            web_excerpts=[
                WebExcerpt(
                    evidence_ref=web_ref,
                    quote="AOC 24G4E launch MSRP is $129 with 23.8-inch Fast IPS panel",
                )
            ],
            explanation=ConsultationExplanation(
                text=explanation,
                evidence_refs=[product_ref, web_ref],
            ),
        ),
    )

    answer = validate_final_answer(action, [cat_res, web_res], ctx, ctx.completion_requirements, service)
    assert answer.status == "COMPLETED"
    assert answer.outcome == "ANSWERED"
    # Grounded web explanation is preserved (not dropped when catalog bindings render)
    assert "MSRP" in answer.text and "$129" in answer.text
    # Canonical catalog spec block is rendered from ProductEvidence
    assert "AOC 24G4E" in answer.text
    assert "refresh hz: 180" in answer.text
    assert "panel: IPS" in answer.text
    # Web quote & citation remain intact
    assert "Nguồn tham khảo:" in answer.text
    assert "https://www.techpowerup.com/review/aoc-24g4e" in answer.text


@pytest.mark.asyncio
async def test_mixed_build_and_catalog_binding_in_single_result_preserves_build_and_specs() -> None:
    """Build + Catalog mixed answer in one result binds catalog specs per ref while
    keeping build_ref, build grounding check, and build explanation intact."""
    catalog = _real_catalog_rows()
    store = _MonitorCatalog()
    service = PCBuildApplicationService()
    dispatcher = ToolDispatcher(store, service)
    rev1 = _state(25_000_000, UseCaseProfile.GAMING_1080P).model_copy(update={"revision": 1})
    ctx = context().model_copy(
        update={
            "requirements": rev1,
            "catalog": catalog,
            "catalog_ready": True,
            "task_message": "Build PC 25 triệu và kiểm tra tần số quét AOC 24G4E tại shop",
            "completion_requirements": [
                CompletionRequirement(kind="BUILD", constraints_revision=1)
            ],
        }
    )

    build_call = ToolCall(call_id="b1", name="build_pc", arguments={})
    build_res = await dispatcher.execute(build_call, ctx)
    cat_call = ToolCall(call_id="c1", name="search_catalog", arguments={"query": "AOC 24G4E"})
    cat_res = await dispatcher.execute(cat_call, ctx)

    assert build_res.status == "COMPLETED"
    build_payload = build_res.result
    assert build_payload is not None and getattr(build_payload, "build_ref", None) is not None
    build_ref = build_payload.build_ref
    build_evidence_ref = build_res.evidence_refs[0]
    monitor_ref = cat_res.evidence_refs[0]

    built_names = [part.name for part in list(build_payload.receipt.build.parts.values())[:2]]
    explanation = (
        f"Cấu hình PC 25 triệu đã tối ưu gồm {built_names[0]} và {built_names[1]}; "
        "kèm thông số màn hình AOC 24G4E từ catalog bên dưới."
    )
    action = FinalAnswerAction(
        outcome="BUILT",
        supporting_tool_call_ids=["b1", "c1"],
        answer=AnswerCandidate(
            text=explanation,
            build_ref=build_ref,
            evidence_refs=[build_evidence_ref, monitor_ref],
            catalog_bindings=[CatalogBinding(ref=monitor_ref, key="refresh_hz")],
            explanation=ConsultationExplanation(
                text=explanation,
                evidence_refs=[build_evidence_ref, monitor_ref],
            ),
        ),
    )

    answer = validate_final_answer(action, [build_res, cat_res], ctx, ctx.completion_requirements, service)
    assert answer.status == "COMPLETED"
    assert answer.outcome == "BUILT"
    assert answer.build_ref == build_ref
    assert built_names[0] in answer.text
    assert "refresh hz: 180" in answer.text

    # Negative check: binding targeting build_evidence_ref must be rejected
    bad_build_binding = action.model_copy(
        update={
            "answer": action.answer.model_copy(
                update={
                    "catalog_bindings": [
                        CatalogBinding(ref=build_evidence_ref, key="refresh_hz")
                    ]
                }
            )
        }
    )
    with pytest.raises(AnswerValidationError, match="Select catalog products") as exc_build:
        validate_final_answer(
            bad_build_binding, [build_res, cat_res], ctx, ctx.completion_requirements, service
        )
    assert exc_build.value.repair_code == "MISSING_EVIDENCE"


@pytest.mark.asyncio
async def test_mixed_evidence_rejects_binding_on_non_catalog_or_invalid_field() -> None:
    """catalog_bindings targeting a web:/build: ref, an uncited ref, a duplicate
    (ref, key), or a nonexistent spec key must be rejected with MISSING_EVIDENCE."""
    store = _MonitorCatalog()
    service = PCBuildApplicationService()
    dispatcher = ToolDispatcher(store, service, _MonitorWebSearch(), _MonitorWebReader())
    ctx = context().model_copy(
        update={
            "task_message": "Giá AOC 24G4E tại shop và review đánh giá",
            "completion_requirements": [CompletionRequirement(kind="ANSWER")],
        }
    )
    cat_res = await dispatcher.execute(
        ToolCall(call_id="cat1", name="search_catalog", arguments={"query": "AOC 24G4E"}), ctx
    )
    web_res = await dispatcher.execute(
        ToolCall(
            call_id="web1",
            name="research_hardware",
            arguments={"model": "AOC 24G4E", "question": "MSRP"},
        ),
        ctx,
    )
    product_ref = cat_res.evidence_refs[0]
    web_ref = next(ref for ref in web_res.evidence_refs if ref.startswith("web:"))

    def _make_action(bindings: list[CatalogBinding]) -> FinalAnswerAction:
        return FinalAnswerAction(
            outcome="ANSWERED",
            supporting_tool_call_ids=["cat1", "web1"],
            answer=AnswerCandidate(
                text="MSRP hãng là $129.",
                evidence_refs=[product_ref, web_ref],
                catalog_bindings=bindings,
                web_excerpts=[
                    WebExcerpt(
                        evidence_ref=web_ref,
                        quote="AOC 24G4E launch MSRP is $129 with 23.8-inch Fast IPS panel",
                    )
                ],
                explanation=ConsultationExplanation(
                    text="MSRP hãng là $129.", evidence_refs=[product_ref, web_ref]
                ),
            ),
        )

    # 1. Binding points to web: ref -> rejected
    with pytest.raises(AnswerValidationError, match="Select catalog products") as exc_web:
        validate_final_answer(
            _make_action([CatalogBinding(ref=web_ref, key="refresh_hz")]),
            [cat_res, web_res],
            ctx,
            ctx.completion_requirements,
            service,
        )
    assert exc_web.value.repair_code == "MISSING_EVIDENCE"

    # 2. Binding points to nonexistent field on catalog product -> rejected
    with pytest.raises(AnswerValidationError, match="snapshot") as exc_missing:
        validate_final_answer(
            _make_action([CatalogBinding(ref=product_ref, key="nonexistent_spec")]),
            [cat_res, web_res],
            ctx,
            ctx.completion_requirements,
            service,
        )
    assert exc_missing.value.repair_code == "MISSING_EVIDENCE"

    # 3. Binding points to uncited catalog ref -> rejected
    with pytest.raises(AnswerValidationError, match="Select unique fields") as exc_uncited:
        validate_final_answer(
            _make_action([CatalogBinding(ref="product:uncited", key="refresh_hz")]),
            [cat_res, web_res],
            ctx,
            ctx.completion_requirements,
            service,
        )
    assert exc_uncited.value.repair_code == "MISSING_EVIDENCE"

    # 4. Duplicate (ref, key) binding -> rejected
    with pytest.raises(AnswerValidationError, match="Select unique fields") as exc_dup:
        validate_final_answer(
            _make_action(
                [
                    CatalogBinding(ref=product_ref, key="refresh_hz"),
                    CatalogBinding(ref=product_ref, key="refresh_hz"),
                ]
            ),
            [cat_res, web_res],
            ctx,
            ctx.completion_requirements,
            service,
        )
    assert exc_dup.value.repair_code == "MISSING_EVIDENCE"


@pytest.mark.asyncio
async def test_mixed_catalog_and_web_missing_spec_binding_marks_unresolved_and_keeps_web_text() -> None:
    """When a mixed answer explicitly reports missing catalog specs (key=None),
    outcome becomes PRODUCT_FOUND_BUT_SPEC_MISSING while preserving web explanation."""
    store = _MonitorCatalog()
    service = PCBuildApplicationService()
    dispatcher = ToolDispatcher(store, service, _MonitorWebSearch(), _MonitorWebReader())
    ctx = context().model_copy(
        update={
            "task_message": "Giá, thông số kỹ thuật AOC 24G4E tại shop và review đánh giá",
            "completion_requirements": [CompletionRequirement(kind="ANSWER")],
        }
    )
    cat_res = await dispatcher.execute(
        ToolCall(call_id="cat1", name="search_catalog", arguments={"query": "AOC 24G4E"}), ctx
    )
    web_res = await dispatcher.execute(
        ToolCall(
            call_id="web1",
            name="research_hardware",
            arguments={"model": "AOC 24G4E", "question": "MSRP"},
        ),
        ctx,
    )
    product_ref = cat_res.evidence_refs[0]
    web_ref = next(ref for ref in web_res.evidence_refs if ref.startswith("web:"))

    action = FinalAnswerAction(
        outcome="ANSWERED",
        supporting_tool_call_ids=["cat1", "web1"],
        answer=AnswerCandidate(
            text="MSRP ra mắt là $129.",
            evidence_refs=[product_ref, web_ref],
            catalog_bindings=[
                CatalogBinding(ref=product_ref, key="refresh_hz"),
                CatalogBinding(ref=product_ref, key=None),
            ],
            web_excerpts=[
                WebExcerpt(
                    evidence_ref=web_ref,
                    quote="AOC 24G4E launch MSRP is $129 with 23.8-inch Fast IPS panel",
                )
            ],
            explanation=ConsultationExplanation(
                text="MSRP ra mắt là $129.", evidence_refs=[product_ref, web_ref]
            ),
        ),
    )

    answer = validate_final_answer(action, [cat_res, web_res], ctx, ctx.completion_requirements, service)
    assert answer.status == "UNRESOLVED"
    assert answer.reason == "PRODUCT_FOUND_BUT_SPEC_MISSING"
    assert "MSRP ra mắt là $129." in answer.text
    assert "refresh hz: 180" in answer.text
    assert "Catalog chưa đủ dữ liệu" in answer.text
    assert "https://www.techpowerup.com/review/aoc-24g4e" in answer.text


# ---------------------------------------------------------------------------
# Step 4: Negative Task Coverage Tests (Diagnostic Characterization)
# Document exactly which omitted-intent failures the current runtime catches
# vs misses before designing Step 6 Task Coverage (no planner/Task Registration).
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_task_coverage_negative_build_plus_lookup_model_drops_build_is_rejected() -> None:
    """Enforced by P0 Task Coverage: on Build + Lookup, if the model NEVER starts
    build_pc (only calls search_catalog and submits the monitor), runtime rejects
    the build-omitting submission with TASK_INCOMPLETE and requires propose_requirements."""
    catalog = _real_catalog_rows()
    monitor_ref = "catalog:product:01a119fe-8e6b-79fb-8c0f-23a755806fe9:drop_build"
    store = _MonitorCatalog(evidence_ref=monitor_ref)
    msg = "Build PC chơi game Full HD 20 triệu và báo giá màn hình AOC 24G4E ở shop."
    submit_cat_only = AIMessage(
        content="",
        tool_calls=[
            {
                "id": "sub_cat_only",
                "name": "submit_result",
                "args": {
                    "results": [
                        {
                            "explanation": "Màn hình AOC 24G4E hiện có giá 4.690.000 VND tại shop.",
                            "refs": [monitor_ref],
                        }
                    ]
                },
            }
        ],
    )
    provider = _ScriptedProvider(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "cat_only",
                        "name": "search_catalog",
                        "args": {"query": "AOC 24G4E"},
                    }
                ],
            ),
            submit_cat_only,
            submit_cat_only,
            submit_cat_only,
            submit_cat_only,
            submit_cat_only,
        ]
    )
    trusted = context().model_copy(update={"catalog": catalog, "catalog_ready": True})
    graph = build_flexible_graph(
        NativeFlexibleModel(provider),
        ToolDispatcher(store, PCBuildApplicationService()),
        trusted,
        [],
        Budget(),
        conversation_revision=0,
        publication=_publication(msg),
        task_catalog=store,
        router=_routed(
            ("BUILD", "Build PC chơi game Full HD 20 triệu"),
            ("SEARCH", "báo giá màn hình AOC 24G4E ở shop."),
            sources=("STORE",),
        ),
        action_policy=_llm_routing(),
    )
    with pytest.raises(ValueError, match="REACT_VALIDATION_EXHAUSTED"):
        await graph.ainvoke({"message": msg})
    # The registered BUILD task has no build to cite: the typed feedback names the missing
    # build_ref and keeps PROPOSE_REQUIREMENTS available so the model can still build.
    repair_msgs = [
        str(m.content)
        for inv in provider.model.invocations[2:]
        for m in inv["messages"]
        if '"code":"MISSING_EVIDENCE"' in str(m.content)
        and "submit_result.build_ref" in str(m.content)
        and "PROPOSE_REQUIREMENTS" in str(m.content)
    ]
    assert repair_msgs


@pytest.mark.asyncio
async def test_task_coverage_negative_build_plus_lookup_drops_shop_lookup_is_caught() -> None:
    """Enforced by P0 Task Coverage: request_clauses() splits 'Build PC ... và báo giá ...'
    so evidence_needs() detects the SEARCH_CATALOG obligation and rejects build-only
    submission with MISSING_EVIDENCE."""
    catalog = _real_catalog_rows()
    store = _MonitorCatalog()
    msg = "Build PC chơi game Full HD 20 triệu và báo giá màn hình AOC 24G4E ở shop."
    submit_build_only = AIMessage(
        content="",
        tool_calls=[
            {
                "id": "sub_build_only",
                "name": "submit_result",
                "args": {
                    "results": [
                        {
                            "explanation": "Đã hoàn thành cấu hình PC chơi game Full HD 20 triệu.",
                            "calls": ["build"],
                        }
                    ]
                },
            }
        ],
    )
    provider = _ScriptedProvider(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "prop1",
                        "name": "propose_requirements",
                        "args": {
                            "items": [
                                {
                                    "operation": "SET",
                                    "subject": "SETUP",
                                    "predicate": "budget",
                                    "target": "GOAL",
                                    "operator": "LTE",
                                    "value": 20_000_000,
                                    "unit": "VND",
                                    "strength": "HARD",
                                    "quote": "20 triệu",
                                },
                                {
                                    "operation": "SET",
                                    "subject": "WORKLOAD",
                                    "predicate": "use_case",
                                    "target": "GOAL",
                                    "operator": "EQ",
                                    "value": "GAMING_1080P",
                                    "strength": "HARD",
                                    "quote": "chơi game Full HD",
                                },
                            ]
                        },
                    }
                ],
            ),
            submit_build_only,
            submit_build_only,
            submit_build_only,
            submit_build_only,
            submit_build_only,
        ]
    )
    trusted = context().model_copy(update={"catalog": catalog, "catalog_ready": True})
    graph = build_flexible_graph(
        NativeFlexibleModel(provider),
        ToolDispatcher(store, PCBuildApplicationService()),
        trusted,
        [],
        Budget(),
        conversation_revision=0,
        publication=_publication(msg),
        task_catalog=store,
        router=_routed(
            ("BUILD", "Build PC chơi game Full HD 20 triệu"),
            ("SEARCH", "báo giá màn hình AOC 24G4E ở shop."),
            sources=("STORE",),
        ),
        action_policy=_llm_routing(),
    )
    with pytest.raises(ValueError, match="REACT_VALIDATION_EXHAUSTED"):
        await graph.ainvoke({"message": msg})
    # The routed lookup is a registered obligation: the build-only submission is rejected
    # with a typed TASK_INCOMPLETE and the lookup tool stays offered for the repair step.
    first = _feedback(provider)[2]
    assert first["code"] == "TASK_INCOMPLETE"
    assert first["missing_fields"] == ["submit_result.refs"]
    assert ToolName.SEARCH_CATALOG.value in provider.model.invocations[2]["tools"]


@pytest.mark.asyncio
async def test_task_coverage_negative_build_plus_driver_research_drops_driver_is_caught() -> None:
    """Caught by require_evidence(): on Build + Research Driver, request_clauses()
    splits the driver clause and evidence_needs() emits RESEARCH_DRIVER, so a
    build-only submission that omits driver research is rejected with MISSING_EVIDENCE."""
    catalog = _real_catalog_rows()
    store = _MonitorCatalog()
    msg = "Build PC chơi game Full HD 20 triệu và kiểm tra driver NVIDIA RTX 4070 mới nhất cho Windows 11."
    submit_build_only = AIMessage(
        content="",
        tool_calls=[
            {
                "id": "sub_build_only",
                "name": "submit_result",
                "args": {
                    "results": [
                        {
                            "explanation": "Đã hoàn thành cấu hình PC chơi game Full HD 20 triệu.",
                            "calls": ["build"],
                        }
                    ]
                },
            }
        ],
    )
    provider = _ScriptedProvider(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "prop1",
                        "name": "propose_requirements",
                        "args": {
                            "items": [
                                {
                                    "operation": "SET",
                                    "subject": "SETUP",
                                    "predicate": "budget",
                                    "target": "GOAL",
                                    "operator": "LTE",
                                    "value": 20_000_000,
                                    "unit": "VND",
                                    "strength": "HARD",
                                    "quote": "20 triệu",
                                },
                                {
                                    "operation": "SET",
                                    "subject": "WORKLOAD",
                                    "predicate": "use_case",
                                    "target": "GOAL",
                                    "operator": "EQ",
                                    "value": "GAMING_1080P",
                                    "strength": "HARD",
                                    "quote": "chơi game Full HD",
                                },
                            ]
                        },
                    }
                ],
            ),
            submit_build_only,
            submit_build_only,
            submit_build_only,
            submit_build_only,
            submit_build_only,
        ]
    )
    trusted = context().model_copy(update={"catalog": catalog, "catalog_ready": True})
    graph = build_flexible_graph(
        NativeFlexibleModel(provider),
        ToolDispatcher(store, PCBuildApplicationService()),
        trusted,
        [],
        Budget(),
        conversation_revision=0,
        publication=_publication(msg),
        task_catalog=store,
        router=_routed(
            ("BUILD", "Build PC chơi game Full HD 20 triệu"),
            ("DRIVER", "kiểm tra driver NVIDIA RTX 4070 mới nhất cho Windows 11."),
            sources=("MANUFACTURER",),
        ),
        action_policy=_llm_routing(),
    )
    with pytest.raises(ValueError, match="REACT_VALIDATION_EXHAUSTED"):
        await graph.ainvoke({"message": msg})
    first = _feedback(provider)[2]
    assert first["code"] == "TASK_INCOMPLETE"
    assert first["missing_fields"] == ["submit_result.refs"]
    assert ToolName.RESEARCH_DRIVER.value in provider.model.invocations[2]["tools"]


@pytest.mark.asyncio
async def test_task_coverage_negative_build_plus_lookup_without_shop_cue_drops_lookup() -> None:
    """Gap characterized: when the stored route names only the BUILD clause and the lookup
    ('xem thông số màn hình AOC 24G4E') has no explicit shop/price cue, a build-only submission
    is published as BUILT alone. The closed counterpart, where the route anchors the lookup
    clause, is the next test."""
    catalog = _real_catalog_rows()
    store = _MonitorCatalog()
    msg = "Build PC chơi game Full HD 20 triệu và cho mình xem thông số màn hình AOC 24G4E."
    provider = _ScriptedProvider(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "prop1",
                        "name": "propose_requirements",
                        "args": {
                            "items": [
                                {
                                    "operation": "SET",
                                    "subject": "SETUP",
                                    "predicate": "budget",
                                    "target": "GOAL",
                                    "operator": "LTE",
                                    "value": 20_000_000,
                                    "unit": "VND",
                                    "strength": "HARD",
                                    "quote": "20 triệu",
                                },
                                {
                                    "operation": "SET",
                                    "subject": "WORKLOAD",
                                    "predicate": "use_case",
                                    "target": "GOAL",
                                    "operator": "EQ",
                                    "value": "GAMING_1080P",
                                    "strength": "HARD",
                                    "quote": "chơi game Full HD",
                                },
                            ]
                        },
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "sub_build_only",
                        "name": "submit_result",
                        "args": {
                            "results": [
                                {
                                    "explanation": "Đã hoàn thành cấu hình PC chơi game Full HD 20 triệu.",
                                    "calls": ["build"],
                                }
                            ]
                        },
                    }
                ],
            ),
        ]
    )
    trusted = context().model_copy(update={"catalog": catalog, "catalog_ready": True})
    graph = build_flexible_graph(
        NativeFlexibleModel(provider),
        ToolDispatcher(store, PCBuildApplicationService()),
        trusted,
        [],
        Budget(),
        conversation_revision=0,
        publication=_publication(msg),
        task_catalog=store,
        router=_routed(("BUILD", "Build PC chơi game Full HD 20 triệu")),
        action_policy=_llm_routing(),
    )
    result = await graph.ainvoke({"message": msg})
    # Known gap: the route missed the lookup, so nothing registered it and nothing else flags it.
    assert result["phase"] == "READY_TO_PUBLISH"
    accepted = AcceptedConversationSnapshot.model_validate(result["accepted_snapshot"])
    assert accepted.flexible is not None and accepted.flexible.answer is not None
    assert accepted.flexible.answer.outcome == "BUILT"
    assert "AOC 24G4E" not in accepted.flexible.answer.text


@pytest.mark.asyncio
async def test_task_coverage_build_plus_lookup_without_shop_cue_is_caught_when_the_route_names_it() -> None:
    """The same message once the route anchors the lookup clause: no shop/price cue is needed,
    the registered lookup is an obligation and a build-only submission is rejected."""
    catalog = _real_catalog_rows()
    store = _MonitorCatalog()
    msg = "Build PC chơi game Full HD 20 triệu và cho mình xem thông số màn hình AOC 24G4E."
    provider = _ScriptedProvider(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "prop1",
                        "name": "propose_requirements",
                        "args": {
                            "items": [
                                {
                                    "operation": "SET",
                                    "subject": "SETUP",
                                    "predicate": "budget",
                                    "target": "GOAL",
                                    "operator": "LTE",
                                    "value": 20_000_000,
                                    "unit": "VND",
                                    "strength": "HARD",
                                    "quote": "20 triệu",
                                },
                                {
                                    "operation": "SET",
                                    "subject": "WORKLOAD",
                                    "predicate": "use_case",
                                    "target": "GOAL",
                                    "operator": "EQ",
                                    "value": "GAMING_1080P",
                                    "strength": "HARD",
                                    "quote": "chơi game Full HD",
                                },
                            ]
                        },
                    }
                ],
            ),
            *[AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "sub_build_only",
                        "name": "submit_result",
                        "args": {
                            "results": [
                                {
                                    "explanation": "Đã hoàn thành cấu hình PC chơi game Full HD 20 triệu.",
                                    "calls": ["build"],
                                }
                            ]
                        },
                    }
                ],
            ) for _ in range(5)],
        ]
    )
    trusted = context().model_copy(update={"catalog": catalog, "catalog_ready": True})
    graph = build_flexible_graph(
        NativeFlexibleModel(provider),
        ToolDispatcher(store, PCBuildApplicationService()),
        trusted,
        [],
        Budget(),
        conversation_revision=0,
        publication=_publication(msg),
        task_catalog=store,
        router=_routed(
            ("BUILD", "Build PC chơi game Full HD 20 triệu"),
            ("SEARCH", "cho mình xem thông số màn hình AOC 24G4E."),
            sources=("STORE",),
        ),
        action_policy=_llm_routing(),
    )
    with pytest.raises(ValueError, match="REACT_VALIDATION_EXHAUSTED"):
        await graph.ainvoke({"message": msg})
    first = _feedback(provider)[2]
    assert first["code"] == "TASK_INCOMPLETE"
    assert first["missing_fields"] == ["submit_result.refs"]



@pytest.mark.asyncio
async def test_task_coverage_negative_build_plus_research_workload_drops_research_is_caught() -> None:
    """Enforced by P0 Task Coverage: on Build + Research Workload (Steam MHW
    recommended requirements), evidence_needs() emits RESEARCH_WORKLOAD (not
    RESEARCH_HARDWARE) and rejects build-only submission omitting workload research."""
    catalog = _real_catalog_rows()
    store = _MonitorCatalog()
    msg = (
        "Build PC chơi game Full HD 20 triệu và kiểm tra cấu hình khuyến nghị "
        "Monster Hunter Wilds trên Steam."
    )
    submit_build_only = AIMessage(
        content="",
        tool_calls=[
            {
                "id": "sub_build_only",
                "name": "submit_result",
                "args": {
                    "results": [
                        {
                            "explanation": "Đã hoàn thành cấu hình PC chơi game Full HD 20 triệu.",
                            "calls": ["build"],
                        }
                    ]
                },
            }
        ],
    )
    provider = _ScriptedProvider(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "prop1",
                        "name": "propose_requirements",
                        "args": {
                            "items": [
                                {
                                    "operation": "SET",
                                    "subject": "SETUP",
                                    "predicate": "budget",
                                    "target": "GOAL",
                                    "operator": "LTE",
                                    "value": 20_000_000,
                                    "unit": "VND",
                                    "strength": "HARD",
                                    "quote": "20 triệu",
                                },
                                {
                                    "operation": "SET",
                                    "subject": "WORKLOAD",
                                    "predicate": "use_case",
                                    "target": "GOAL",
                                    "operator": "EQ",
                                    "value": "GAMING_1080P",
                                    "strength": "HARD",
                                    "quote": "chơi game Full HD",
                                },
                            ]
                        },
                    }
                ],
            ),
            submit_build_only,
            submit_build_only,
            submit_build_only,
            submit_build_only,
            submit_build_only,
        ]
    )
    trusted = context().model_copy(update={"catalog": catalog, "catalog_ready": True})
    graph = build_flexible_graph(
        NativeFlexibleModel(provider),
        ToolDispatcher(store, PCBuildApplicationService(), _SteamMhwSearch(), _SteamMhwReader()),
        trusted,
        [],
        Budget(),
        conversation_revision=0,
        publication=_publication(msg),
        task_catalog=store,
        router=_routed(
            ("BUILD", "Build PC chơi game Full HD 20 triệu"),
            ("WORKLOAD", "kiểm tra cấu hình khuyến nghị Monster Hunter Wilds trên Steam."),
            sources=("WEB",),
        ),
        action_policy=_llm_routing(),
    )
    with pytest.raises(ValueError, match="REACT_VALIDATION_EXHAUSTED"):
        await graph.ainvoke({"message": msg})
    first = _feedback(provider)[2]
    assert first["code"] == "TASK_INCOMPLETE"
    assert first["missing_fields"] == ["submit_result.refs"]
    assert ToolName.RESEARCH_WORKLOAD.value in provider.model.invocations[2]["tools"]


@pytest.mark.asyncio
async def test_task_coverage_negative_started_build_auto_attached_on_single_result_submission() -> None:
    """Protected by derive_final_action(): once build_pc has executed in this turn,
    submitting a single result with only search_catalog refs cannot silently drop
    the build — derive_final_action() attaches build_ref and build evidence so
    public_build is still published."""
    catalog = _real_catalog_rows()
    monitor_ref = "catalog:product:01a119fe-8e6b-79fb-8c0f-23a755806fe9:started_build"
    store = _MonitorCatalog(evidence_ref=monitor_ref)
    msg = "Build PC chơi game Full HD 20 triệu và báo giá màn hình AOC 24G4E ở shop."
    provider = _ScriptedProvider(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "prop1",
                        "name": "propose_requirements",
                        "args": {
                            "items": [
                                {
                                    "operation": "SET",
                                    "subject": "SETUP",
                                    "predicate": "budget",
                                    "target": "GOAL",
                                    "operator": "LTE",
                                    "value": 20_000_000,
                                    "unit": "VND",
                                    "strength": "HARD",
                                    "quote": "20 triệu",
                                },
                                {
                                    "operation": "SET",
                                    "subject": "WORKLOAD",
                                    "predicate": "use_case",
                                    "target": "GOAL",
                                    "operator": "EQ",
                                    "value": "GAMING_1080P",
                                    "strength": "HARD",
                                    "quote": "chơi game Full HD",
                                },
                            ]
                        },
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "cat1",
                        "name": "search_catalog",
                        "args": {"query": "AOC 24G4E"},
                    }
                ],
            ),
            # Model submits ONLY search_catalog ref (omitting build_ref and build call)
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "sub_cat_only_0",
                        "name": "submit_result",
                        "args": {
                            "results": [
                                {
                                    "explanation": "Màn hình AOC 24G4E có giá 4.690.000 VND.",
                                    "refs": [monitor_ref],
                                }
                            ]
                        },
                    }
                ],
            ),
        ]
    )
    trusted = context().model_copy(update={"catalog": catalog, "catalog_ready": True})
    graph = build_flexible_graph(
        NativeFlexibleModel(provider),
        ToolDispatcher(store, PCBuildApplicationService()),
        trusted,
        [],
        Budget(),
        conversation_revision=0,
        publication=_publication(msg),
        task_catalog=store,
        router=_routed(
            ("BUILD", "Build PC chơi game Full HD 20 triệu"),
            ("SEARCH", "báo giá màn hình AOC 24G4E ở shop."),
            sources=("STORE",),
        ),
        action_policy=_llm_routing(),
    )
    result = await graph.ainvoke({"message": msg})
    assert result["phase"] == "READY_TO_PUBLISH"
    accepted = AcceptedConversationSnapshot.model_validate(result["accepted_snapshot"])
    assert accepted.public_build is not None
    assert accepted.flexible is not None and accepted.flexible.answer is not None
    assert accepted.flexible.answer.outcome == "BUILT"
    assert accepted.flexible.answer.build_ref is not None
    assert monitor_ref in accepted.flexible.answer.evidence_refs


@pytest.mark.asyncio
async def test_task_coverage_negative_started_build_cannot_be_dropped_by_empty_lookup() -> None:
    """Enforced by P0 Task Coverage: once build_pc has succeeded in this turn,
    submitting ONLY an empty secondary lookup (INSUFFICIENT_EVIDENCE) is rejected
    with TASK_INCOMPLETE (submit_result.build_ref) so the completed build is never
    silently discarded."""
    catalog = _real_catalog_rows()

    class _EmptyMonitorCatalog(_MonitorCatalog):
        async def search(self, *args: Any, **kwargs: Any) -> list[ProductEvidence]:
            return []

    store = _EmptyMonitorCatalog()
    msg = "Build PC chơi game Full HD 20 triệu và tìm màn hình XYZ-9999 ở shop."
    submit_empty = AIMessage(
        content="",
        tool_calls=[
            {
                "id": "sub_empty",
                "name": "submit_result",
                "args": {
                    "results": [
                        {
                            "explanation": "Không tìm thấy màn hình XYZ-9999 tại shop.",
                            "calls": ["cat_empty"],
                        }
                    ]
                },
            }
        ],
    )
    provider = _ScriptedProvider(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "prop1",
                        "name": "propose_requirements",
                        "args": {
                            "items": [
                                {
                                    "operation": "SET",
                                    "subject": "SETUP",
                                    "predicate": "budget",
                                    "target": "GOAL",
                                    "operator": "LTE",
                                    "value": 20_000_000,
                                    "unit": "VND",
                                    "strength": "HARD",
                                    "quote": "20 triệu",
                                },
                                {
                                    "operation": "SET",
                                    "subject": "WORKLOAD",
                                    "predicate": "use_case",
                                    "target": "GOAL",
                                    "operator": "EQ",
                                    "value": "GAMING_1080P",
                                    "strength": "HARD",
                                    "quote": "chơi game Full HD",
                                },
                            ]
                        },
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "cat_empty",
                        "name": "search_catalog",
                        "args": {"query": "XYZ-9999"},
                    }
                ],
            ),
            submit_empty,
            submit_empty,
            submit_empty,
            submit_empty,
            submit_empty,
        ]
    )
    trusted = context().model_copy(update={"catalog": catalog, "catalog_ready": True})
    graph = build_flexible_graph(
        NativeFlexibleModel(provider),
        ToolDispatcher(store, PCBuildApplicationService()),
        trusted,
        [],
        Budget(),
        conversation_revision=0,
        publication=_publication(msg),
        task_catalog=store,
        router=_routed(
            ("BUILD", "Build PC chơi game Full HD 20 triệu"),
            ("SEARCH", "tìm màn hình XYZ-9999 ở shop."),
            sources=("STORE",),
        ),
        action_policy=_llm_routing(),
    )
    with pytest.raises(ValueError, match="REACT_VALIDATION_EXHAUSTED"):
        await graph.ainvoke({"message": msg})
    repair_msgs = [
        str(m.content)
        for inv in provider.model.invocations[3:]
        for m in inv["messages"]
        if "submit_result.build_ref" in str(m.content)
    ]
    assert repair_msgs


@pytest.mark.asyncio
async def test_mixed_control_batch_repair_narrows_to_controls_only_for_ollama_reliability() -> None:
    """When MIXED_CONTROL_TOOL_BATCH triggers repair, business tools are removed from
    that repair step's offered schema so providers that ignore parallel_tool_calls=False
    (like Ollama) cannot emit another mixed batch, then business tools reopen afterward."""
    catalog = _real_catalog_rows()
    store = _MonitorCatalog()
    msg = (
        "Build giúp mình bộ PC chơi game Full HD 20 triệu, đồng thời tra cứu "
        "cấu hình Recommended trên Steam của Monster Hunter Wilds."
    )
    def _submit_mixed_build_and_research(messages: list[Any]) -> AIMessage:
        tool_msg = next(
            m for m in reversed(messages) if isinstance(m, ToolMessage) and m.name == "research_workload"
        )
        payload = json.loads(tool_msg.content)

        def _find_web_ref(obj: Any) -> str | None:
            if isinstance(obj, str) and obj.startswith("web:"):
                return obj
            if isinstance(obj, dict):
                for val in obj.values():
                    hit = _find_web_ref(val)
                    if hit:
                        return hit
            if isinstance(obj, list):
                for val in obj:
                    hit = _find_web_ref(val)
                    if hit:
                        return hit
            return None

        web_ref = _find_web_ref(payload)
        assert web_ref is not None
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "sub_both",
                    "name": "submit_result",
                    "args": {
                        "results": [
                            {
                                "task_index": 0,
                                "explanation": "Cấu hình PC 20 triệu đã tối ưu xong.",
                                "calls": ["build"],
                            },
                            {
                                "task_index": 1,
                                "explanation": "Monster Hunter Wilds yêu cầu cấu hình Recommended như nguồn Steam.",
                                "refs": [web_ref],
                                "calls": ["res_clean"],
                                "quotes": [
                                    {
                                        "evidence_ref": web_ref,
                                        "quote": "CPU Intel Core i5-10400 or AMD Ryzen 5 3600, RAM 16GB, GPU RTX 2060 Super or RX 6600.",
                                    }
                                ],
                            },
                        ]
                    },
                }
            ],
        )

    provider = _ScriptedProvider(
        [
            # Step 1: invalid mixed batch (propose_requirements + research_workload)
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "mix_prop",
                        "name": "propose_requirements",
                        "args": {
                            "items": [
                                {
                                    "operation": "SET",
                                    "subject": "SETUP",
                                    "predicate": "budget",
                                    "target": "GOAL",
                                    "operator": "LTE",
                                    "value": 20_000_000,
                                    "unit": "VND",
                                    "strength": "HARD",
                                    "quote": "20 triệu",
                                },
                                {
                                    "operation": "SET",
                                    "subject": "WORKLOAD",
                                    "predicate": "use_case",
                                    "target": "GOAL",
                                    "operator": "EQ",
                                    "value": "GAMING_1080P",
                                    "strength": "HARD",
                                    "quote": "chơi game Full HD",
                                },
                            ]
                        },
                    },
                    {
                        "id": "mix_res",
                        "name": "research_workload",
                        "args": {
                            "mode": "REQUIREMENTS",
                            "workload": "Monster Hunter Wilds",
                            "benchmark_kind": "GAMING",
                            "resolution": "1080p",
                            "preset": "Recommended",
                        },
                    },
                ],
            ),
            # Step 2 (repair turn): ONLY control actions offered -> calls propose_requirements alone
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "prop_clean",
                        "name": "propose_requirements",
                        "args": {
                            "items": [
                                {
                                    "operation": "SET",
                                    "subject": "SETUP",
                                    "predicate": "budget",
                                    "target": "GOAL",
                                    "operator": "LTE",
                                    "value": 20_000_000,
                                    "unit": "VND",
                                    "strength": "HARD",
                                    "quote": "20 triệu",
                                },
                                {
                                    "operation": "SET",
                                    "subject": "WORKLOAD",
                                    "predicate": "use_case",
                                    "target": "GOAL",
                                    "operator": "EQ",
                                    "value": "GAMING_1080P",
                                    "strength": "HARD",
                                    "quote": "chơi game Full HD",
                                },
                            ]
                        },
                    }
                ],
            ),
            # Step 3 (post-build): business tools reopen -> calls research_workload
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "res_clean",
                        "name": "research_workload",
                        "args": {
                            "mode": "REQUIREMENTS",
                            "workload": "Monster Hunter Wilds",
                            "benchmark_kind": "GAMING",
                            "resolution": "1080p",
                            "preset": "Recommended",
                        },
                    }
                ],
            ),
            # Step 4: submit BOTH build and workload research
            _submit_mixed_build_and_research,
        ]
    )
    trusted = context().model_copy(update={"catalog": catalog, "catalog_ready": True})
    graph = build_flexible_graph(
        NativeFlexibleModel(provider),
        ToolDispatcher(store, PCBuildApplicationService(), _SteamMhwSearch(), _SteamMhwReader()),
        trusted,
        [],
        Budget(),
        conversation_revision=0,
        publication=_publication(msg),
        task_catalog=store,
        router=_routed(
            ("BUILD", "Build giúp mình bộ PC chơi game Full HD 20 triệu"),
            ("WORKLOAD", "tra cứu cấu hình Recommended trên Steam của Monster Hunter Wilds."),
            sources=("WEB",),
        ),
        action_policy=_llm_routing(),
    )
    result = await graph.ainvoke({"message": msg})
    assert result["phase"] == "READY_TO_PUBLISH"
    # Step 2 (repair turn) offered ONLY control actions (no research_workload / search_catalog)
    assert "propose_requirements" in provider.model.invocations[1]["tools"]
    assert "research_workload" not in provider.model.invocations[1]["tools"]
    assert "search_catalog" not in provider.model.invocations[1]["tools"]
    # Step 3 (after build_pc) reopened research_workload
    assert "research_workload" in provider.model.invocations[2]["tools"]


@pytest.mark.asyncio
async def test_unsupported_repair_allows_subject_fix_and_plain_text_falls_back_to_waiting_input() -> None:
    """Two live MI-BUILD-LOOKUP regressions fixed:
    (a) Repairing SETUP.use_case -> WORKLOAD.use_case (subject fix) succeeds and runs build_pc;
    (b) Replying plain text during unsupported_repair cleanly enters WAITING_INPUT instead of
        burning all repair retries until REACT_VALIDATION_EXHAUSTED."""
    catalog = _real_catalog_rows()
    store = _MonitorCatalog()
    msg = "Build PC chơi game Full HD 20 triệu."

    # (a) Model fixes SETUP.use_case -> WORKLOAD.use_case on repair
    p_fix = _ScriptedProvider(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "prop_bad_subj",
                        "name": "propose_requirements",
                        "args": {
                            "items": [
                                {
                                    "operation": "SET",
                                    "subject": "SETUP",
                                    "predicate": "budget",
                                    "target": "GOAL",
                                    "operator": "LTE",
                                    "value": 20_000_000,
                                    "unit": "VND",
                                    "strength": "HARD",
                                    "quote": "20 triệu",
                                },
                                {
                                    "operation": "SET",
                                    "subject": "SETUP",
                                    "predicate": "use_case",
                                    "target": "GOAL",
                                    "operator": "EQ",
                                    "value": "GAMING_1080P",
                                    "strength": "HARD",
                                    "quote": "chơi game Full HD",
                                },
                            ]
                        },
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "prop_fixed_subj",
                        "name": "propose_requirements",
                        "args": {
                            "items": [
                                {
                                    "operation": "SET",
                                    "subject": "SETUP",
                                    "predicate": "budget",
                                    "target": "GOAL",
                                    "operator": "LTE",
                                    "value": 20_000_000,
                                    "unit": "VND",
                                    "strength": "HARD",
                                    "quote": "20 triệu",
                                },
                                {
                                    "operation": "SET",
                                    "subject": "WORKLOAD",
                                    "predicate": "use_case",
                                    "target": "GOAL",
                                    "operator": "EQ",
                                    "value": "GAMING_1080P",
                                    "strength": "HARD",
                                    "quote": "chơi game Full HD",
                                },
                            ]
                        },
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "sub_ok",
                        "name": "submit_result",
                        "args": {
                            "results": [
                                {
                                    "explanation": "Đã hoàn thành bộ PC chơi game Full HD 20 triệu.",
                                    "calls": ["build"],
                                }
                            ]
                        },
                    }
                ],
            ),
        ]
    )
    g_fix = build_flexible_graph(
        NativeFlexibleModel(p_fix),
        ToolDispatcher(store, PCBuildApplicationService()),
        context().model_copy(update={"catalog": catalog, "catalog_ready": True}),
        [],
        Budget(),
        conversation_revision=0,
        publication=_publication(msg),
        task_catalog=store,
        router=_routed(("BUILD", msg)),
        action_policy=_llm_routing(),
    )
    res_fix = await g_fix.ainvoke({"message": msg})
    assert res_fix["phase"] == "READY_TO_PUBLISH"
    acc_fix = AcceptedConversationSnapshot.model_validate(res_fix["accepted_snapshot"])
    assert acc_fix.public_build is not None
    assert acc_fix.flexible is not None and acc_fix.flexible.answer is not None
    assert acc_fix.flexible.answer.outcome == "BUILT"

    # (b) Model replies plain text during unsupported_repair -> cleanly enters WAITING_INPUT in 2 calls
    p_plain = _ScriptedProvider(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "prop_bad_subj_2",
                        "name": "propose_requirements",
                        "args": {
                            "items": [
                                {
                                    "operation": "SET",
                                    "subject": "SETUP",
                                    "predicate": "budget",
                                    "target": "GOAL",
                                    "operator": "LTE",
                                    "value": 20_000_000,
                                    "unit": "VND",
                                    "strength": "HARD",
                                    "quote": "20 triệu",
                                },
                                {
                                    "operation": "SET",
                                    "subject": "SETUP",
                                    "predicate": "use_case",
                                    "target": "GOAL",
                                    "operator": "EQ",
                                    "value": "GAMING_1080P",
                                    "strength": "HARD",
                                    "quote": "chơi game Full HD",
                                },
                            ]
                        },
                    }
                ],
            ),
            AIMessage(content="Mình cần bạn xác nhận lại yêu cầu sử dụng để dựng cấu hình nhé."),
        ]
    )
    g_plain = build_flexible_graph(
        NativeFlexibleModel(p_plain),
        ToolDispatcher(store, PCBuildApplicationService()),
        context().model_copy(update={"catalog": catalog, "catalog_ready": True}),
        [],
        Budget(),
        conversation_revision=0,
        publication=_publication(msg),
        task_catalog=store,
        router=_routed(("BUILD", msg)),
        action_policy=_llm_routing(),
    )
    res_plain = await g_plain.ainvoke({"message": msg})
    assert res_plain["phase"] == "WAITING_INPUT"
    assert len(p_plain.model.invocations) == 2
