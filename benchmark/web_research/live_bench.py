"""Stage 0 Live Web Search & Concurrent Reader Benchmark (opt-in, real network).

Measures live DuckDuckGo search hit rate, HTTP block/timeout rate, sequential vs
bounded-concurrent HTTPX reading latency (p50/p95), HTTP request count, and table preservation.

Usage:
    UV_CACHE_DIR=/tmp/pc-shopping-uv-cache uv run python -m benchmark.web_research.live_bench
"""

from __future__ import annotations

import asyncio
import json
import math
import statistics
import time
from typing import Any
from urllib.parse import urlsplit

from ai_service.application.ports.web_search import (
    WebPageReadStatus,
    WebSearchCategory,
    WebSearchQuery,
)
from ai_service.infrastructure.search.duckduckgo_adapter import DuckDuckGoSearchAdapter
from ai_service.infrastructure.search.http_safety import create_external_web_client
from ai_service.infrastructure.search.trafilatura_reader import TrafilaturaReader

LIVE_QUERIES = [
    {"id": "LIVE-01", "query": "HyperX Cloud III wired review microphone sound quality", "category": WebSearchCategory.REVIEWS},
    {"id": "LIVE-02", "query": "Corsair RM850x ATX 3.1 PSU review ripple noise", "category": WebSearchCategory.REVIEWS},
    {"id": "LIVE-03", "query": "RTX 4070 Super vs RTX 5070 1440p benchmark review", "category": WebSearchCategory.REVIEWS},
    {"id": "LIVE-04", "query": "Keychron Q1 Max keyboard review latency switches", "category": WebSearchCategory.REVIEWS},
]


def _p95(vals: list[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, math.ceil(0.95 * len(s)) - 1))
    return round(s[idx], 1)


async def _run() -> dict[str, Any]:
    ddg = DuckDuckGoSearchAdapter()
    seq_reader = TrafilaturaReader()
    search_summary: list[dict[str, Any]] = []
    urls_to_read: list[str] = []

    for q in LIVE_QUERIES:
        t0 = time.perf_counter()
        res = await ddg.search(WebSearchQuery(query=q["query"], category=q["category"], limit=5))
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        search_summary.append(
            {
                "id": q["id"],
                "ms": dt_ms,
                "items": len(res.items),
                "note": res.note,
                "domains": [urlsplit(item.url).hostname for item in res.items[:5]],
            }
        )
        for item in res.items[:2]:
            if item.url not in urls_to_read:
                urls_to_read.append(item.url)

    # 1. Sequential baseline (current TrafilaturaReader: new AsyncClient per URL)
    seq_t0 = time.perf_counter()
    seq_lats: list[float] = []
    seq_readable = 0
    seq_tables = 0
    for url in urls_to_read[:6]:
        t0 = time.perf_counter()
        page = await seq_reader.read(url)
        seq_lats.append((time.perf_counter() - t0) * 1000.0)
        if page.status == WebPageReadStatus.READABLE:
            seq_readable += 1
            if page.content and "|" in page.content:
                seq_tables += 1
    seq_total_ms = round((time.perf_counter() - seq_t0) * 1000.0, 1)

    # 2. Bounded concurrent read with production shared external HTTPX client + TrafilaturaReader
    global_sem = asyncio.Semaphore(4)
    host_sems: dict[str, asyncio.Semaphore] = {}

    async def _read_one(reader: TrafilaturaReader, url: str) -> tuple[float, bool, bool]:
        host = urlsplit(url).hostname or ""
        hsem = host_sems.setdefault(host, asyncio.Semaphore(2))
        t0 = time.perf_counter()
        async with global_sem, hsem:
            page = await reader.read(url)
            dt = (time.perf_counter() - t0) * 1000.0
            ok = page.status == WebPageReadStatus.READABLE
            has_table = bool(ok and page.content and "|" in page.content)
            return dt, ok, has_table

    conc_t0 = time.perf_counter()
    shared_client = create_external_web_client(timeout_seconds=15.0)
    try:
        conc_reader = TrafilaturaReader(client=shared_client)
        conc_results = await asyncio.gather(
            *(_read_one(conc_reader, u) for u in urls_to_read[:6])
        )
    finally:
        await shared_client.aclose()
    conc_total_ms = round((time.perf_counter() - conc_t0) * 1000.0, 1)
    conc_lats = [r[0] for r in conc_results]

    return {
        "search": search_summary,
        "urls_tested": len(urls_to_read[:6]),
        "sequential_baseline": {
            "total_ms": seq_total_ms,
            "p50_ms": round(statistics.median(seq_lats), 1) if seq_lats else 0.0,
            "p95_ms": _p95(seq_lats),
            "readable": seq_readable,
            "with_tables": seq_tables,
        },
        "concurrent_prod_reader": {
            "total_ms": conc_total_ms,
            "p50_ms": round(statistics.median(conc_lats), 1) if conc_lats else 0.0,
            "p95_ms": _p95(conc_lats),
            "readable": sum(1 for r in conc_results if r[1]),
            "with_tables": sum(1 for r in conc_results if r[2]),
        },
    }


def main() -> None:
    print(json.dumps(asyncio.run(_run()), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
