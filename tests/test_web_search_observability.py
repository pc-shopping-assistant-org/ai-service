"""Telemetry separates a search/tool that ran from one that produced no evidence (Phase 6F.2)."""

from __future__ import annotations

import json

import pytest
from test_observability import telemetry  # noqa: F401  (fixture)
from test_web_search_reliability import QUERY, _Attempts, _blocked, _NoReader, _Scripted

from ai_service.application.ports.web_search import (
    WebSearchCategory,
    WebSearchItem,
    WebSearchResult,
)
from ai_service.capabilities.assistant.react.contracts import (
    ResearchHardwareArgs,
    ResearchSourceStatus,
    ToolName,
)
from ai_service.capabilities.assistant.react.web_research import research_sources
from ai_service.infrastructure.graph.tool_batches import research_evidence_status
from ai_service.infrastructure.observability import step
from ai_service.infrastructure.search.budgeted import BudgetedWebSearch


def _attrs(exporter, name):
    return [dict(span.attributes or {}) for span in exporter.get_finished_spans() if span.name == name]


@pytest.mark.asyncio
async def test_web_search_spans_report_availability_failure_and_short_circuit(telemetry):  # noqa: F811
    exporter, _ = telemetry
    search = BudgetedWebSearch(_Scripted(_blocked()), _Attempts())  # type: ignore[arg-type]
    await search.search(QUERY)
    await search.search(QUERY)
    first, second = _attrs(exporter, "web.search")
    # The call itself ran fine; the attributes say it yielded nothing, and why.
    assert first["ai.outcome"] == second["ai.outcome"] == "SUCCEEDED"
    assert (first["ai.result_status"], first["ai.web.failure"]) == ("BLOCKED", "BLOCKED")
    assert first["ai.web.availability"] == "UNAVAILABLE" and first["ai.web.provider"] == "duckduckgo"
    assert first["ai.web.short_circuited"] is False
    assert (second["ai.result_status"], second["ai.web.short_circuited"]) == ("CIRCUIT_OPEN", True)


@pytest.mark.asyncio
async def test_available_and_empty_searches_are_not_failures(telemetry):  # noqa: F811
    exporter, _ = telemetry
    hit = WebSearchResult(
        query="q", category=WebSearchCategory.GENERAL,
        items=[WebSearchItem(title="t", url="https://example.org", snippet="s")],
    )
    empty = WebSearchResult(query="q", category=WebSearchCategory.GENERAL, note="WEB_SEARCH_NO_RESULTS")
    search = BudgetedWebSearch(_Scripted(hit, empty), _Attempts())  # type: ignore[arg-type]
    await search.search(QUERY)
    await search.search(QUERY)
    ok, none = _attrs(exporter, "web.search")
    assert (ok["ai.web.availability"], ok["ai.result_status"]) == ("AVAILABLE", "AVAILABLE")
    assert (none["ai.web.availability"], none["ai.result_status"]) == ("NO_RESULTS", "NO_RESULTS")
    assert "ai.web.failure" not in ok and "ai.web.failure" not in none


@pytest.mark.asyncio
async def test_research_stage_log_has_provider_tier_availability_failure_and_recovery(telemetry):  # noqa: F811
    _, output = telemetry
    search = BudgetedWebSearch(_Scripted(_blocked()), _Attempts())  # type: ignore[arg-type]
    result = await research_sources(
        ToolName.RESEARCH_HARDWARE,
        ResearchHardwareArgs(subjects=["NVIDIA RTX 4060"], query="official specifications"),
        search,
        _NoReader(),  # type: ignore[arg-type]
    )
    assert result.sections[0].status == ResearchSourceStatus.UNAVAILABLE
    stages = [
        json.loads(line)
        for line in output.getvalue().splitlines()
        if "research.stage_unreadable" in line
    ]
    assert len(stages) >= 2
    assert {r["web_provider"] for r in stages} == {"duckduckgo"}
    assert {r["web_availability"] for r in stages} == {"UNAVAILABLE"}
    assert len({r["web_tier"] for r in stages}) == len(stages)
    assert [r["web_failure"] for r in stages] == ["BLOCKED"] + ["CIRCUIT_OPEN"] * (len(stages) - 1)
    assert [r["web_recovery"] for r in stages] == [False] + [True] * (len(stages) - 1)
    assert "NVIDIA RTX 4060" not in json.dumps([{k: v for k, v in r.items() if k.startswith("web_")} for r in stages])


@pytest.mark.asyncio
async def test_research_tool_step_reports_evidence_status_not_just_completion(telemetry):  # noqa: F811
    exporter, output = telemetry
    search = BudgetedWebSearch(_Scripted(_blocked()), _Attempts())  # type: ignore[arg-type]
    result = await research_sources(
        ToolName.RESEARCH_HARDWARE,
        ResearchHardwareArgs(subjects=["NVIDIA RTX 4060"], query="official specifications"),
        search,
        _NoReader(),  # type: ignore[arg-type]
    )
    assert research_evidence_status(result) == "UNAVAILABLE"
    with step("tool.research_hardware") as observation:
        observation.result_status = "COMPLETED"
        observation.evidence_status = research_evidence_status(result)
    attrs = _attrs(exporter, "tool.research_hardware")[0]
    assert (attrs["ai.result_status"], attrs["ai.evidence_status"]) == ("COMPLETED", "UNAVAILABLE")
    finished = [json.loads(line) for line in output.getvalue().splitlines() if "step.finished tool.research" in line]
    assert finished[0]["evidence_status"] == "UNAVAILABLE"
