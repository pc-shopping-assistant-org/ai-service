"""Live benchmark catalog: GET-only, anonymous, cached for identical retrieval, counted."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from benchmark.runner import live_catalog
from benchmark.runner.config import BenchmarkConfig
from benchmark.runner.live_catalog import CatalogIO, ReadOnlyViolation, io_delta

GATEWAY = "https://gateway.example.test"


class _Origin(httpx.AsyncBaseTransport):
    def __init__(self) -> None:
        self.calls = 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        return httpx.Response(200, json={"data": {"ok": True}}, request=request)


def _transport(tmp_path: Path, io: CatalogIO, origin: _Origin) -> live_catalog._Transport:
    transport = live_catalog._Transport(GATEWAY, tmp_path / "cache.json", io)
    transport._inner = origin  # type: ignore[assignment]
    return transport


def _get(path: str) -> httpx.Request:
    return httpx.Request("GET", f"{GATEWAY}{path}")


def test_only_anonymous_gets_on_the_gateway_host_are_allowed(tmp_path: Path) -> None:
    transport = _transport(tmp_path, CatalogIO(), _Origin())

    async def attempt(request: httpx.Request) -> None:
        await transport.handle_async_request(request)

    for bad in (
        httpx.Request("POST", f"{GATEWAY}/catalog-service/products"),
        httpx.Request("DELETE", f"{GATEWAY}/catalog-service/products/1"),
        httpx.Request("GET", "https://elsewhere.example.test/x"),
        httpx.Request("GET", f"{GATEWAY}/x", headers={"Authorization": "Bearer t"}),
    ):
        with pytest.raises(ReadOnlyViolation):
            asyncio.run(attempt(bad))


def test_cache_replays_identical_retrieval_and_counts_io(tmp_path: Path) -> None:
    io, origin = CatalogIO(), _Origin()
    first = _transport(tmp_path, io, origin)

    async def fetch(transport: live_catalog._Transport) -> None:
        for path in ("/search-service/products/search?q=a", "/catalog-service/products/1", "/search-service/products/search?q=a"):
            response = await transport.handle_async_request(_get(path))
            assert json.loads(response.content)["data"]["ok"] is True

    before = io.snapshot()
    asyncio.run(fetch(first))
    delta = io_delta(before, io.snapshot())
    assert (delta["logical"], delta["network"], delta["cache_hits"]) == (3, 2, 1)
    assert delta["by_route"] == {"search": 2, "product": 1}

    # a second process (other code revision) reads the same file: zero network calls
    io2, origin2 = CatalogIO(), _Origin()
    asyncio.run(fetch(_transport(tmp_path, io2, origin2)))
    assert origin2.calls == 0 and io2.cache_hits == 3


def test_live_mode_requires_a_gateway() -> None:
    assert BenchmarkConfig(catalog_mode="live").validate() != []
    assert not any("LIVE_GATEWAY" in e for e in BenchmarkConfig(catalog_mode="live", live_gateway_url=GATEWAY).validate())
    assert any("CATALOG_MODE" in e for e in BenchmarkConfig(catalog_mode="x").validate())
