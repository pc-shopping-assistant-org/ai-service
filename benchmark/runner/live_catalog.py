"""Read-only production catalog for benchmark runs (``BENCHMARK_CATALOG_MODE=live``).

The benchmark keeps its frozen catalog as the default. In live mode the production
``BackendProductCatalog`` (catalog-service + search-service) is reached over HTTP GET
through the public gateway, so retrieval is the real one while nothing can be written:

* only GET is allowed and only on the configured gateway host;
* responses are recorded to / replayed from a JSON cache so two code revisions can be
  compared on byte-identical retrieval (``BENCHMARK_LIVE_CACHE``);
* every request is counted (logical, network, cache hit) for catalog I/O reporting.
"""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from ai_service.infrastructure.commerce.product_catalog import BackendProductCatalog

NETWORK_PACING_SECONDS = 0.1


class ReadOnlyViolation(RuntimeError):
    """A live benchmark request tried something other than a GET on the gateway."""


@dataclass
class CatalogIO:
    """Request counters; ``snapshot()`` before/after a turn gives that turn's I/O."""

    logical: int = 0
    network: int = 0
    cache_hits: int = 0
    by_route: Counter[str] = field(default_factory=Counter)

    def snapshot(self) -> dict[str, Any]:
        return {
            "logical": self.logical,
            "network": self.network,
            "cache_hits": self.cache_hits,
            "by_route": dict(self.by_route),
        }


def io_delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    routes = {
        route: after["by_route"].get(route, 0) - before["by_route"].get(route, 0)
        for route in after["by_route"]
    }
    return {
        "logical": after["logical"] - before["logical"],
        "network": after["network"] - before["network"],
        "cache_hits": after["cache_hits"] - before["cache_hits"],
        "by_route": {route: count for route, count in routes.items() if count},
    }


def _route(path: str) -> str:
    if path.endswith("/products/search"):
        return "search"
    return "product" if "/products/" in path else "other"


class _Transport(httpx.AsyncBaseTransport):
    def __init__(self, gateway: str, cache_path: Path | None, io: CatalogIO) -> None:
        self._host = urlsplit(gateway).netloc
        self._cache_path = cache_path
        self._io = io
        self._inner = httpx.AsyncHTTPTransport()
        self._cache: dict[str, dict[str, Any]] = {}
        if cache_path is not None and cache_path.is_file():
            self._cache = json.loads(cache_path.read_text(encoding="utf-8"))
        self._lock = asyncio.Lock()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.method != "GET" or request.url.host != self._host.split(":")[0]:
            raise ReadOnlyViolation(f"{request.method} {request.url.host} is not allowed")
        if "authorization" in request.headers:
            raise ReadOnlyViolation("live benchmark requests must be anonymous")
        key = str(request.url)
        self._io.logical += 1
        self._io.by_route[_route(request.url.path)] += 1
        cached = self._cache.get(key)
        if cached is not None:
            self._io.cache_hits += 1
            return httpx.Response(
                cached["status"],
                content=cached["body"].encode("utf-8"),
                headers={"content-type": "application/json"},
                request=request,
            )
        async with self._lock:
            self._io.network += 1
            await asyncio.sleep(NETWORK_PACING_SECONDS)
            response = await self._inner.handle_async_request(request)
            body = await response.aread()
        if response.status_code == 200 and self._cache_path is not None:
            self._cache[key] = {"status": 200, "body": body.decode("utf-8")}
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            self._cache_path.write_text(json.dumps(self._cache), encoding="utf-8")
        return httpx.Response(
            response.status_code,
            content=body,
            headers={"content-type": response.headers.get("content-type", "application/json")},
            request=request,
        )


class _PassThroughBudget:
    async def invoke(self, kind: str, key: str, digest: str, dispatch: Any) -> Any:
        return await dispatch()


class LiveCatalog:
    """One shared read-only client + production catalog for a benchmark process."""

    def __init__(self, gateway_url: str, cache_path: Path | None) -> None:
        gateway = gateway_url.rstrip("/")
        self.io = CatalogIO()
        self._client = httpx.AsyncClient(
            transport=_Transport(gateway, cache_path, self.io), timeout=30
        )
        self.catalog = BackendProductCatalog(
            self._client,
            f"{gateway}/catalog-service",
            _PassThroughBudget(),
            f"{gateway}/search-service",
        )

    async def aclose(self) -> None:
        await self._client.aclose()
