"""A whole-build research result must fit the tool byte limit, and an oversize one must not kill the run."""

from __future__ import annotations

import random

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.func import entrypoint
from test_react_tools import context
from test_web_search_reliability import _Attempts, _NoReader

from ai_service.application.ports.hardware import ComponentCategory as C
from ai_service.application.ports.web_search import WebSearchItem, WebSearchResult
from ai_service.capabilities.assistant.react.contracts import (
    ReactLimits,
    ResearchPCBuildArgs,
    ToolCall,
    ToolError,
    ToolName,
    ToolRecord,
)
from ai_service.capabilities.assistant.react.web_research import research_sources
from ai_service.infrastructure.graph.tool_batches import execute_tool_batch

PARTS = {
    C.CPU: "CPU Intel Core i5 14400F TRAY",
    C.MAINBOARD: "ASUS PRIME B760M-F D4",
    C.RAM: "TeamGroup Elite Plus 16GB DDR4 3200",
    C.GPU: "NEO FORZA GeForce RTX 3080 10GB",
    C.PSU: "Nguồn GSK850 ATX3.1",
    C.CASE: "Vỏ case AIGO C218M WHITE",
    C.COOLER: "ID-Cooling SE-224-XT ARGB V3",
    C.STORAGE: "Samsung 980 PRO 2TB",
}
BRANDS = {C.CPU: "Intel", C.MAINBOARD: "ASUS", C.STORAGE: "Samsung"}
TAVILY_SNIPPET_CHARS = 1500  # the longest snippet seen in production ledgers (mean 1046)


class _Search:
    """Ten distinct, domain-matching hits per query with long snippets, like Tavily."""

    def __init__(self) -> None:
        self.n = 0

    async def search(self, query):
        domains = query.target_domains or ["shop.example", "review.example", "forum.example"]
        items = []
        for i in range(10):
            self.n += 1
            rnd = random.Random(self.n)
            words = " ".join(f"{rnd.choice('abcdefghij')}{rnd.randint(0, 99999)}" for _ in range(400))
            items.append(
                WebSearchItem(
                    title=f"{query.query[:40]} review {self.n} {rnd.randint(0, 99999)}",
                    url=f"https://{domains[i % len(domains)]}/p/{self.n}-{rnd.randint(0, 10**9)}",
                    snippet=words[:TAVILY_SNIPPET_CHARS],
                )
            )
        return WebSearchResult(
            query=query.query, category=query.category, items=items, total_results=10, provider="fake"
        )


async def _research():
    return await research_sources(
        ToolName.RESEARCH_PC_BUILD,
        ResearchPCBuildArgs(),
        _Search(),  # type: ignore[arg-type]
        _NoReader(),  # type: ignore[arg-type]
        parts=PARTS,
        build_source_ref="build:fixture",
        brands=BRANDS,
    )


@pytest.mark.asyncio
async def test_whole_build_research_with_unreadable_pages_fits_the_tool_limit():
    result = await _research()
    results = sum(len(section.results) for section in result.sections)
    assert results >= 100  # the regression only exists when many hits are kept
    assert len(result.model_dump_json().encode()) <= ReactLimits().max_tool_bytes


class _Dispatcher:
    def __init__(self, result):
        self.result = result

    async def execute(self, call, ctx, records=None):
        return self.result


async def _run_batch(result, *, byte_limit):
    ctx = context()
    call = ToolCall(call_id="research", name=ToolName.RESEARCH_PC_BUILD, arguments={})
    entry = ToolRecord(call=call, origin_run_id=ctx.run_id, model_step=1)
    limits = ReactLimits(max_tool_bytes=byte_limit)

    @entrypoint(checkpointer=InMemorySaver())
    async def flow(_: int) -> int:
        await execute_tool_batch(
            [entry], ctx, 1, _Dispatcher(result), _Attempts(), limits  # type: ignore[arg-type]
        )
        return 0

    await flow.ainvoke(0, {"configurable": {"thread_id": "t"}})
    return entry


def _completed(research):
    from ai_service.capabilities.assistant.react.contracts import (
        ToolResult,
        web_evidence_refs,
    )

    return ToolResult(
        tool_call_id="research",
        tool=ToolName.RESEARCH_PC_BUILD,
        input_hash="0" * 64,
        constraints_revision=0,
        status="COMPLETED",
        result=research,
        evidence_refs=web_evidence_refs([]),
    )


@pytest.mark.asyncio
async def test_oversize_research_becomes_a_failed_tool_result_not_a_dead_run():
    entry = await _run_batch(_completed(await _research()), byte_limit=1000)
    assert entry.result is not None
    assert entry.result.status == "FAILED"
    assert entry.result.error == ToolError.WEB_SEARCH_UNAVAILABLE
    assert entry.result.result is None and entry.result.evidence_refs == []


@pytest.mark.asyncio
async def test_research_within_the_limit_is_kept():
    entry = await _run_batch(_completed(await _research()), byte_limit=1_000_000)
    assert entry.result is not None and entry.result.status == "COMPLETED"
