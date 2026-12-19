"""Reserve each search/read before multi-source research dispatches external I/O."""

from ai_service.application.call_attempts import AttemptBoundary, AttemptKind
from ai_service.application.ports.web_search import (
    WebPageReader,
    WebPageReadResult,
    WebSearchClient,
    WebSearchFailure,
    WebSearchQuery,
    WebSearchResult,
)
from ai_service.capabilities.assistant.provenance import canonical_hash
from ai_service.infrastructure.observability import record_web_search, step

WEB_SEARCH_UNAVAILABLE = "WEB_SEARCH_UNAVAILABLE"


class BudgetedWebSearch:
    """One instance serves one run, so the provider's health is remembered per run only.

    A provider that failed (challenge, throttle, timeout, 5xx) after its own bounded retries is
    not asked again by the other research tiers of the same run: they would only repeat the same
    wait for the same answer. Nothing is persisted across runs, so a later run tries again.
    """

    def __init__(self, client: WebSearchClient, attempts: AttemptBoundary):
        self.client, self.attempts = client, attempts
        self._failed: WebSearchResult | None = None

    async def search(self, query: WebSearchQuery) -> WebSearchResult:
        digest = canonical_hash(query)
        with step("web.search") as observation:
            if self._failed is not None:
                result = WebSearchResult(
                    query=query.query,
                    category=query.category,
                    note=WEB_SEARCH_UNAVAILABLE,
                    failure=WebSearchFailure.CIRCUIT_OPEN,
                    provider=self._failed.provider,
                )
            else:
                result = await self.attempts.invoke(
                    AttemptKind.TOOL_IO,
                    "web:search:" + digest,
                    digest,
                    lambda: self.client.search(query),
                )
                if result.note == WEB_SEARCH_UNAVAILABLE:
                    self._failed = result
            availability = (
                "UNAVAILABLE"
                if result.failure is not None
                else "NO_RESULTS"
                if not result.items
                else "AVAILABLE"
            )
            failure = result.failure.value if result.failure is not None else None
            observation.result_status = failure or availability
            # The call itself ran (SUCCEEDED); these say whether it yielded an answer.
            observation.span.set_attribute("ai.web.provider", result.provider or "unknown")
            observation.span.set_attribute("ai.web.availability", availability)
            if failure:
                observation.span.set_attribute("ai.web.failure", failure)
            observation.span.set_attribute(
                "ai.web.short_circuited", result.failure == WebSearchFailure.CIRCUIT_OPEN
            )
            record_web_search(result.provider, availability, failure)
            return result


class BudgetedWebReader:
    def __init__(self, reader: WebPageReader, attempts: AttemptBoundary):
        self.reader, self.attempts = reader, attempts

    async def read(self, url: str) -> WebPageReadResult:
        digest = canonical_hash({"url": url})
        with step("web.read") as observation:
            result = await self.attempts.invoke(
                AttemptKind.TOOL_IO,
                "web:read:" + digest,
                digest,
                lambda: self.reader.read(url),
            )
            observation.result_status = result.status
            return result
