"""An unreachable web source is reported as such, never as an unreadable one (Phase 6F.2)."""

from __future__ import annotations

import pytest
from test_react_tools import context
from test_web_search_reliability import _Attempts, _blocked, _NoReader, _Scripted

from ai_service.capabilities.assistant.react.actions import FinalAnswerAction
from ai_service.capabilities.assistant.react.contracts import (
    CompletionRequirement,
    ResearchHardwareArgs,
    ToolCall,
    ToolName,
    ToolResult,
)
from ai_service.capabilities.assistant.react.outcomes import validate_negative_answer
from ai_service.capabilities.assistant.react.tools import call_hash
from ai_service.capabilities.assistant.react.web_research import research_sources
from ai_service.infrastructure.search.budgeted import BudgetedWebSearch


async def _unavailable_research(ctx):
    args = ResearchHardwareArgs(subjects=["NVIDIA RTX 4060"], query="official specifications")
    result = await research_sources(
        ToolName.RESEARCH_HARDWARE,
        args,
        BudgetedWebSearch(_Scripted(_blocked()), _Attempts()),  # type: ignore[arg-type]
        _NoReader(),  # type: ignore[arg-type]
    )
    call = ToolCall(call_id="research", name=ToolName.RESEARCH_HARDWARE, arguments=args.model_dump())
    return ToolResult(
        tool_call_id=call.call_id,
        tool=call.name,
        input_hash=call_hash(call, ctx),
        constraints_revision=0,
        status="COMPLETED",
        result=result.model_dump(mode="json"),
    )


@pytest.mark.asyncio
async def test_insufficient_evidence_over_unavailable_sources_says_unavailable_not_unreadable():
    ctx = context()
    research = await _unavailable_research(ctx)
    action = FinalAnswerAction(
        outcome="INSUFFICIENT_EVIDENCE",
        supporting_tool_call_ids=["research"],
        answer={"text": "no data"},
    )
    answer = validate_negative_answer(
        action, [research], ctx, [CompletionRequirement(kind="ANSWER")]
    )
    # The accepted outcome and reason code are unchanged; only the user-facing text is accurate.
    assert (answer.status, answer.outcome, answer.reason) == (
        "UNRESOLVED", "INSUFFICIENT_EVIDENCE", "SOURCE_UNAVAILABLE",
    )
    assert "không khả dụng" in answer.text and "thử lại sau" in answer.text
    assert "Chưa đọc được nội dung nguồn" not in answer.text
    assert "UNAVAILABLE" not in answer.text
    assert "NVIDIA RTX 4060: nguồn web không khả dụng." in answer.text


@pytest.mark.asyncio
async def test_unavailable_dependency_outcome_still_valid_without_enum_leak():
    ctx = context()
    research = await _unavailable_research(ctx)
    action = FinalAnswerAction(
        outcome="DEPENDENCY_UNAVAILABLE",
        supporting_tool_call_ids=["research"],
        answer={"text": "down"},
    )
    answer = validate_negative_answer(
        action, [research], ctx, [CompletionRequirement(kind="ANSWER")]
    )
    assert answer.reason == "DEPENDENCY_UNAVAILABLE"
    assert "UNAVAILABLE" not in answer.text
