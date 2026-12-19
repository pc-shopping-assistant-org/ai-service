"""Tavily Search API adapter for web research discovery."""

import logging

import httpx
from pydantic import SecretStr

from ai_service.application.ports.web_search import (
    WebSearchClient,
    WebSearchItem,
    WebSearchQuery,
    WebSearchResult,
)
from ai_service.infrastructure.search.http_safety import validate_public_http_url

LOGGER = logging.getLogger(__name__)
SEARCH_URL = "https://api.tavily.com/search"


class TavilySearchAdapter(WebSearchClient):
    def __init__(self, api_key: SecretStr, *, client: httpx.AsyncClient) -> None:
        self._api_key = api_key
        self._client = client

    async def search(self, query: WebSearchQuery) -> WebSearchResult:
        result = WebSearchResult(
            query=query.query,
            category=query.category,
            note="WEB_SEARCH_UNAVAILABLE",
        )
        request_body = {
            "query": query.query.strip(),
            "search_depth": "basic",
            "auto_parameters": False,
            "max_results": query.limit,
            "include_answer": False,
            "include_raw_content": False,
            "include_domains": query.target_domains,
        }
        try:
            response = await self._client.post(
                SEARCH_URL,
                json=request_body,
                headers={
                    "Authorization": f"Bearer {self._api_key.get_secret_value().strip()}"
                },
                follow_redirects=False,
            )
            response.raise_for_status()
            payload = response.json()
        except httpx.HTTPStatusError as exc:
            LOGGER.warning(
                "Tavily search unavailable (HTTP %s)", exc.response.status_code
            )
            return result
        except (httpx.RequestError, ValueError) as exc:
            LOGGER.warning("Tavily search unavailable (%s)", type(exc).__name__)
            return result

        results = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(results, list):
            LOGGER.warning("Tavily search returned an invalid results payload")
            return result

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
            result.items.append(
                WebSearchItem(
                    title=title.strip(),
                    url=url,
                    snippet=content.strip() if isinstance(content, str) else "",
                )
            )
            seen_urls.add(url)
            if len(result.items) >= query.limit:
                break

        result.total_results = len(result.items)
        result.note = None if result.items else "WEB_SEARCH_NO_RESULTS"
        return result
