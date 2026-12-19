"""Tavily Search API adapter for web research discovery.

Discovery only: it returns titles, URLs and snippets. Reading, source policy and grounding stay
with the web reader and the research pipeline. A failed call is `WEB_SEARCH_UNAVAILABLE` with a
typed `failure`; an answered call with no usable hit is `WEB_SEARCH_NO_RESULTS`.
"""

from __future__ import annotations

import asyncio
import logging

import httpx
from pydantic import SecretStr

from ai_service.application.ports.web_search import (
    WebSearchClient,
    WebSearchFailure,
    WebSearchItem,
    WebSearchQuery,
    WebSearchResult,
)
from ai_service.infrastructure.search.http_safety import validate_public_http_url

LOGGER = logging.getLogger(__name__)
PROVIDER_NAME = "tavily"
SEARCH_URL = "https://api.tavily.com/search"
# Key, plan or pay-as-you-go limit exhausted, or throttled: the provider refuses us, not the query.
_REFUSED_STATUSES = frozenset({401, 403, 429, 432, 433, 434})


class TavilySearchAdapter(WebSearchClient):
    def __init__(self, api_key: SecretStr, *, client: httpx.AsyncClient) -> None:
        self._api_key = api_key
        self._client = client

    def _unavailable(self, query: WebSearchQuery, failure: WebSearchFailure) -> WebSearchResult:
        return WebSearchResult(
            query=query.query,
            category=query.category,
            note="WEB_SEARCH_UNAVAILABLE",
            failure=failure,
            provider=PROVIDER_NAME,
        )

    async def search(self, query: WebSearchQuery) -> WebSearchResult:
        # The query is sent as written; basic depth is one credit (auto_parameters could raise it).
        body: dict[str, object] = {
            "query": query.query.strip(),
            "search_depth": "basic",
            "auto_parameters": False,
            "max_results": query.limit,
            "include_answer": False,
            "include_raw_content": False,
        }
        if query.target_domains:
            body["include_domains"] = query.target_domains
        try:
            response = await self._client.post(
                SEARCH_URL,
                json=body,
                headers={
                    "Authorization": f"Bearer {self._api_key.get_secret_value().strip()}"
                },
                follow_redirects=False,
            )
            status = response.status_code
            if status != 200:
                # Only the status is logged: never the request headers or the response body.
                LOGGER.warning("Tavily search unavailable (HTTP %s)", status)
                return self._unavailable(
                    query,
                    WebSearchFailure.BLOCKED
                    if status in _REFUSED_STATUSES
                    else WebSearchFailure.UPSTREAM_ERROR,
                )
            payload = response.json()
        except asyncio.CancelledError:
            raise
        except httpx.TimeoutException:
            LOGGER.warning("Tavily search unavailable (timeout)")
            return self._unavailable(query, WebSearchFailure.TIMEOUT)
        except ValueError:
            LOGGER.warning("Tavily search returned a body that is not JSON")
            return self._unavailable(query, WebSearchFailure.UNPARSEABLE)
        except Exception as exc:  # noqa: BLE001 - a provider fault must not fail the research
            LOGGER.warning("Tavily search unavailable (%s)", type(exc).__name__)
            return self._unavailable(query, WebSearchFailure.UPSTREAM_ERROR)

        results = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(results, list):
            LOGGER.warning("Tavily search returned an invalid results payload")
            return self._unavailable(query, WebSearchFailure.UNPARSEABLE)

        items: list[WebSearchItem] = []
        seen_urls: set[str] = set()
        for entry in results:
            if not isinstance(entry, dict):
                continue
            title, url, content = (
                entry.get("title"),
                entry.get("url"),
                entry.get("content"),
            )
            if not isinstance(title, str) or not isinstance(url, str):
                continue
            try:
                url = await validate_public_http_url(url, resolve_dns=False)
            except ValueError:
                continue
            if url in seen_urls:
                continue
            seen_urls.add(url)
            items.append(
                WebSearchItem(
                    title=title.strip(),
                    url=url,
                    snippet=content.strip() if isinstance(content, str) else "",
                )
            )
            if len(items) >= query.limit:
                break

        return WebSearchResult(
            query=query.query,
            category=query.category,
            items=items,
            total_results=len(items),
            note=None if items else "WEB_SEARCH_NO_RESULTS",
            provider=PROVIDER_NAME,
        )
