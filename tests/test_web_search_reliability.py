"""Web search failure classification and the per-run provider circuit (Phase 6F.2)."""

from __future__ import annotations

import httpx
import pytest

from ai_service.application.ports.web_search import (
    WebSearchCategory,
    WebSearchFailure,
    WebSearchItem,
    WebSearchQuery,
    WebSearchResult,
)
from ai_service.infrastructure.search.budgeted import BudgetedWebSearch
from ai_service.infrastructure.search.duckduckgo_adapter import DuckDuckGoSearchAdapter

QUERY = WebSearchQuery(query="NVIDIA RTX 4060 specifications", category=WebSearchCategory.GENERAL)
OK_HTML = (
    '<h2 class="result__title"><a class="result__a" href="https://example.org/s">Spec</a></h2>'
    '<a class="result__snippet" href="https://example.org/s">8 GB GDDR6</a>'
)


async def _search(handler, **kwargs):
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = DuckDuckGoSearchAdapter(
            min_request_interval=0.0, client=client, max_pages=1,
            retry_backoff_seconds=0.0, **kwargs,
        )
        return await adapter.search(QUERY)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "failure"),
    [
        (202, WebSearchFailure.BLOCKED),
        (429, WebSearchFailure.BLOCKED),
        (403, WebSearchFailure.BLOCKED),
        (503, WebSearchFailure.UPSTREAM_ERROR),
    ],
)
async def test_unavailable_carries_its_failure_reason(status, failure):
    result = await _search(lambda request: httpx.Response(status, text="x", request=request))
    assert result.note == "WEB_SEARCH_UNAVAILABLE"
    assert result.failure == failure
    assert result.provider == "duckduckgo"
    assert result.items == []


@pytest.mark.asyncio
async def test_timeout_is_classified():
    def timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    result = await _search(timeout)
    assert result.note == "WEB_SEARCH_UNAVAILABLE"
    assert result.failure == WebSearchFailure.TIMEOUT


@pytest.mark.asyncio
async def test_unparseable_200_is_not_an_empty_answer():
    result = await _search(lambda request: httpx.Response(200, text="<p>?</p>", request=request))
    assert result.note == "WEB_SEARCH_UNAVAILABLE"
    assert result.failure == WebSearchFailure.UNPARSEABLE


@pytest.mark.asyncio
async def test_no_results_and_hits_have_no_failure():
    empty = await _search(
        lambda request: httpx.Response(200, text='<div class="no-results">none</div>', request=request)
    )
    assert (empty.note, empty.failure) == ("WEB_SEARCH_NO_RESULTS", None)
    hit = await _search(lambda request: httpx.Response(200, text=OK_HTML, request=request))
    assert (hit.note, hit.failure, len(hit.items)) == (None, None, 1)


class _Attempts:
    """Runs the factory directly: the ledger is not under test here."""

    async def invoke(self, kind, key, digest, factory):
        return await factory()


class _Scripted:
    def __init__(self, *results: WebSearchResult):
        self.results, self.calls = list(results), 0

    async def search(self, query: WebSearchQuery) -> WebSearchResult:
        self.calls += 1
        return self.results.pop(0)


def _blocked() -> WebSearchResult:
    return WebSearchResult(
        query="q", category=WebSearchCategory.GENERAL, note="WEB_SEARCH_UNAVAILABLE",
        failure=WebSearchFailure.BLOCKED, provider="duckduckgo",
    )


@pytest.mark.asyncio
async def test_blocked_provider_is_not_asked_again_in_the_same_run():
    client = _Scripted(_blocked())
    search = BudgetedWebSearch(client, _Attempts())  # type: ignore[arg-type]
    first = await search.search(QUERY)
    second = await search.search(QUERY.model_copy(update={"target_domains": ["nvidia.com"]}))
    third = await search.search(QUERY.model_copy(update={"query": "other"}))
    assert first.failure == WebSearchFailure.BLOCKED
    assert [second.failure, third.failure] == [WebSearchFailure.CIRCUIT_OPEN] * 2
    assert second.note == third.note == "WEB_SEARCH_UNAVAILABLE"
    assert second.provider == "duckduckgo"
    assert client.calls == 1


@pytest.mark.asyncio
async def test_healthy_provider_and_empty_answers_keep_the_circuit_closed():
    hit = WebSearchResult(
        query="q", category=WebSearchCategory.GENERAL,
        items=[WebSearchItem(title="t", url="https://example.org", snippet="s")],
    )
    empty = WebSearchResult(
        query="q", category=WebSearchCategory.GENERAL, note="WEB_SEARCH_NO_RESULTS"
    )
    client = _Scripted(hit, empty, hit)
    search = BudgetedWebSearch(client, _Attempts())  # type: ignore[arg-type]
    for _ in range(3):
        await search.search(QUERY)
    assert client.calls == 3


@pytest.mark.asyncio
async def test_each_run_starts_with_a_closed_circuit():
    first_run = BudgetedWebSearch(_Scripted(_blocked()), _Attempts())  # type: ignore[arg-type]
    await first_run.search(QUERY)
    client = _Scripted(
        WebSearchResult(query="q", category=WebSearchCategory.GENERAL, items=[
            WebSearchItem(title="t", url="https://example.org", snippet="s")
        ])
    )
    second_run = BudgetedWebSearch(client, _Attempts())  # type: ignore[arg-type]
    assert (await second_run.search(QUERY)).items
    assert client.calls == 1


class _NoReader:
    async def read(self, url: str):  # pragma: no cover - nothing is found, nothing is read
        raise AssertionError("no page should be read when search is unavailable")


@pytest.mark.asyncio
async def test_research_tiers_share_one_failed_search_and_stay_unavailable():
    from ai_service.capabilities.assistant.react.contracts import (
        ResearchHardwareArgs,
        ResearchSourceStatus,
        ToolName,
    )
    from ai_service.capabilities.assistant.react.web_research import research_sources

    client = _Scripted(_blocked())
    search = BudgetedWebSearch(client, _Attempts())  # type: ignore[arg-type]
    result = await research_sources(
        ToolName.RESEARCH_HARDWARE,
        ResearchHardwareArgs(subjects=["NVIDIA RTX 4060"], query="official specifications"),
        search,
        _NoReader(),  # type: ignore[arg-type]
    )
    section = result.sections[0]
    assert len(section.search_steps) >= 2  # several tiers were planned ...
    assert client.calls == 1  # ... but the blocked provider was asked once
    assert section.status == ResearchSourceStatus.UNAVAILABLE
    assert {step.status for step in section.search_steps} == {ResearchSourceStatus.UNAVAILABLE}
