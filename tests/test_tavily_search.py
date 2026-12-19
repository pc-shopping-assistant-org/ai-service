"""Tavily search adapter: typed failures, NO_RESULTS vs UNAVAILABLE, circuit and secret hygiene."""

from __future__ import annotations

import json
import logging

import httpx
import pytest
from pydantic import SecretStr

from ai_service.application.call_attempts import AttemptBoundary
from ai_service.application.ports.web_search import (
    WebSearchCategory,
    WebSearchFailure,
    WebSearchQuery,
)
from ai_service.config.settings import Settings
from ai_service.infrastructure.execution.build_runtime import open_build_runtime
from ai_service.infrastructure.search.budgeted import BudgetedWebSearch
from ai_service.infrastructure.search.tavily_adapter import (
    SEARCH_URL,
    TavilySearchAdapter,
)

KEY = "tvly-SECRET-0123456789"
QUERY = WebSearchQuery(query="  NVIDIA RTX 4060 specifications ", category=WebSearchCategory.GENERAL)


def hit(url, title="Spec", content="8 GB GDDR6"):
    return {"title": title, "url": url, "content": content, "score": 0.9}


async def search(handler, query=QUERY):
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        return await TavilySearchAdapter(SecretStr(KEY), client=client).search(query)


def answering(results):
    return lambda request: httpx.Response(200, json={"results": results}, request=request)


@pytest.mark.asyncio
async def test_hits_are_returned_with_the_provider_and_no_failure():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"results": [hit("https://example.org/a")]})

    result = await search(handler)
    assert [i.url for i in result.items] == ["https://example.org/a"]
    assert result.items[0].snippet == "8 GB GDDR6"
    assert (result.note, result.failure, result.provider) == (None, None, "tavily")
    assert result.total_results == 1
    assert seen["url"] == SEARCH_URL and seen["auth"] == f"Bearer {KEY}"
    # The query goes out as written (stripped), at basic depth, with no extras that cost credits.
    assert seen["body"]["query"] == "NVIDIA RTX 4060 specifications"
    assert seen["body"]["search_depth"] == "basic" and seen["body"]["auto_parameters"] is False
    assert seen["body"]["include_answer"] is False and seen["body"]["include_raw_content"] is False
    assert "include_domains" not in seen["body"]


@pytest.mark.asyncio
async def test_target_domains_become_the_provider_domain_filter():
    bodies = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"results": []})

    await search(handler, QUERY.model_copy(update={"target_domains": ["nvidia.com", "amd.com"]}))
    assert bodies[0]["include_domains"] == ["nvidia.com", "amd.com"]


@pytest.mark.asyncio
async def test_duplicates_unsafe_urls_and_malformed_entries_are_dropped():
    result = await search(answering([
        hit("https://example.org/a"),
        hit("https://example.org/a", title="again"),
        hit("http://127.0.0.1/admin"),
        hit("ftp://example.org/file"),
        {"title": "no url"},
        {"url": "https://example.org/no-title"},
        "garbage",
        {"title": "T", "url": "https://example.org/b", "content": None},
    ]))
    assert [(i.url, i.snippet) for i in result.items] == [
        ("https://example.org/a", "8 GB GDDR6"),
        ("https://example.org/b", ""),
    ]


@pytest.mark.asyncio
async def test_the_limit_caps_the_items():
    results = [hit(f"https://example.org/{n}") for n in range(8)]
    result = await search(answering(results), QUERY.model_copy(update={"limit": 3}))
    assert len(result.items) == 3 and result.total_results == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("results", [[], [hit("http://localhost/x")]])
async def test_an_answer_without_usable_hits_is_no_results_not_unavailable(results):
    result = await search(answering(results))
    assert result.note == "WEB_SEARCH_NO_RESULTS"
    assert result.failure is None and result.provider == "tavily" and result.items == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "failure"),
    [
        (401, WebSearchFailure.BLOCKED),
        (429, WebSearchFailure.BLOCKED),
        (432, WebSearchFailure.BLOCKED),
        (433, WebSearchFailure.BLOCKED),
        (400, WebSearchFailure.UPSTREAM_ERROR),
        (422, WebSearchFailure.UPSTREAM_ERROR),
        (500, WebSearchFailure.UPSTREAM_ERROR),
        (503, WebSearchFailure.UPSTREAM_ERROR),
    ],
)
async def test_http_errors_are_unavailable_with_a_typed_failure(status, failure):
    result = await search(
        lambda request: httpx.Response(status, json={"detail": "x"}, request=request)
    )
    assert result.note == "WEB_SEARCH_UNAVAILABLE"
    assert (result.failure, result.provider, result.items) == (failure, "tavily", [])


@pytest.mark.asyncio
async def test_timeout_and_connection_errors_are_classified():
    def timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    def refused(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    assert (await search(timeout)).failure == WebSearchFailure.TIMEOUT
    assert (await search(refused)).failure == WebSearchFailure.UPSTREAM_ERROR


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "handler",
    [
        lambda request: httpx.Response(200, text="<html>not json</html>", request=request),
        lambda request: httpx.Response(200, json=["not", "an", "object"], request=request),
        lambda request: httpx.Response(200, json={"results": "nope"}, request=request),
        lambda request: httpx.Response(200, json={"detail": "no results key"}, request=request),
    ],
)
async def test_a_malformed_200_is_unparseable_not_an_empty_answer(handler):
    result = await search(handler)
    assert result.note == "WEB_SEARCH_UNAVAILABLE"
    assert result.failure == WebSearchFailure.UNPARSEABLE and result.provider == "tavily"


@pytest.mark.asyncio
async def test_cancellation_is_not_swallowed():
    import asyncio

    def cancelled(request: httpx.Request) -> httpx.Response:
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await search(cancelled)


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [401, 429, 500])
async def test_the_api_key_never_reaches_the_logs_or_the_result(status, caplog):
    caplog.set_level(logging.DEBUG)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status, text=f"bad key {request.headers['authorization']}", request=request
        )

    result = await search(handler)
    assert KEY not in caplog.text and "tvly-" not in caplog.text
    assert KEY not in result.model_dump_json()


@pytest.mark.asyncio
async def test_a_transport_error_message_never_carries_the_key(caplog):
    caplog.set_level(logging.DEBUG)

    def broken(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"failed with {request.headers['authorization']}", request=request)

    await search(broken)
    assert KEY not in caplog.text


class Attempts(AttemptBoundary):
    def __init__(self) -> None:  # runs the call directly: the boundary is not under test
        pass

    async def invoke(self, kind, key, digest, call):
        return await call()


@pytest.mark.asyncio
async def test_a_failed_tavily_call_opens_the_run_circuit_and_is_reported_unavailable():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(429, request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        budgeted = BudgetedWebSearch(TavilySearchAdapter(SecretStr(KEY), client=client), Attempts())
        first = await budgeted.search(QUERY)
        second = await budgeted.search(QUERY)
    assert first.failure == WebSearchFailure.BLOCKED and first.provider == "tavily"
    assert second.failure == WebSearchFailure.CIRCUIT_OPEN and second.provider == "tavily"
    assert len(calls) == 1  # the provider is not asked again in this run


# --- configuration ---


def test_the_provider_defaults_to_duckduckgo_and_rejects_unknown_values():
    assert Settings(_env_file=None).web_search_provider == "duckduckgo"
    with pytest.raises(ValueError):
        Settings(_env_file=None, web_search_provider="bing")


@pytest.mark.asyncio
@pytest.mark.parametrize("key", [None, SecretStr(""), SecretStr("   ")])
async def test_tavily_without_an_api_key_fails_at_startup(key):
    settings = Settings(
        _env_file=None, web_search_provider="tavily", tavily_api_key=key,
        models_config_path="/nonexistent/models.yaml",
    )
    with pytest.raises(ValueError, match="AI_TAVILY_API_KEY"):
        async with open_build_runtime(settings, None, None, None):  # type: ignore[arg-type]
            pytest.fail("the runtime must not open without a key")


def test_the_key_is_a_secret_in_settings_repr():
    settings = Settings(_env_file=None, web_search_provider="tavily", tavily_api_key=SecretStr(KEY))
    assert KEY not in repr(settings) and KEY not in str(settings.model_dump())
