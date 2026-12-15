"""Empirical diagnostics for Web Research v2:
1. Per-research-call telemetry & checkpoint footprint (Item 4) + 16,000-char truncation audit (Item 3).
2. Multi-trial interleaved concurrency benchmark (c = 1, 2, 4) on the same fixed live URL set (Item 5).

Usage:
    UV_CACHE_DIR=/tmp/pc-shopping-uv-cache uv run python -m benchmark.web_research.telemetry_and_concurrency_bench \
        --rounds 3 --out benchmark/results/web_research_v2_telemetry_concurrency.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from ai_service.application.ports.web_search import (
    WebPageReader,
    WebPageReadResult,
    WebPageReadStatus,
    WebSearchCategory,
    WebSearchClient,
    WebSearchQuery,
    WebSearchResult,
)
from ai_service.capabilities.assistant.react.contracts import (
    ToolCall,
    ToolName,
    ToolResult,
)
from ai_service.capabilities.assistant.react.web_research import (
    research_sources,
    web_page_passages,
)
from ai_service.capabilities.web_search.research_contracts import (
    RESEARCH_PAGE_CHARS,
    ResearchHardwareArgs,
)
from ai_service.capabilities.web_search.source_policy import ResearchSourcePolicy
from ai_service.infrastructure.providers.tool_projection import observation_json
from ai_service.infrastructure.search.duckduckgo_adapter import DuckDuckGoSearchAdapter
from ai_service.infrastructure.search.http_safety import create_external_web_client
from ai_service.infrastructure.search.trafilatura_reader import TrafilaturaReader

CALL_SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "CALL-01-HEADSET",
        "subjects": ["HyperX Cloud III Wired"],
        "query": "overall review sound quality microphone comfort",
        "source_preference": "REVIEWS",
    },
    {
        "id": "CALL-02-PSU",
        "subjects": ["Corsair RM850e"],
        "query": "ATX 3.1 ripple hold up time noise review",
        "source_preference": "REVIEWS",
    },
    {
        "id": "CALL-03-COMPARE-GPU",
        "subjects": ["RTX 5070", "RTX 4070 Super"],
        "query": "1440p gaming performance comparison benchmark",
        "source_preference": "REVIEWS",
    },
    {
        "id": "CALL-04-KEYBOARD",
        "subjects": ["Keychron Q1 Max"],
        "query": "review switches typing feel wireless latency",
        "source_preference": "REVIEWS",
    },
]


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(0.95 * len(ordered)) - 1))
    return round(ordered[idx], 1)


class _CountingSearch(WebSearchClient):
    def __init__(self, inner: WebSearchClient) -> None:
        self._inner = inner
        self.queries_issued = 0
        self.raw_candidates = 0
        self.unique_urls: set[str] = set()

    async def search(self, query: WebSearchQuery) -> WebSearchResult:
        self.queries_issued += 1
        res = await self._inner.search(query)
        self.raw_candidates += len(res.items)
        for item in res.items:
            self.unique_urls.add(item.url)
        return res


class _CountingReader(WebPageReader):
    def __init__(self, inner: WebPageReader) -> None:
        self._inner = inner
        self.fetches_attempted = 0
        self.raw_chars_by_url: dict[str, int] = {}

    async def read(self, url: str) -> WebPageReadResult:
        self.fetches_attempted += 1
        res = await self._inner.read(url)
        if res.content:
            self.raw_chars_by_url[url] = len(res.content)
        return res


async def measure_research_calls() -> tuple[list[dict[str, Any]], list[str]]:
    client = create_external_web_client(timeout_seconds=15.0)
    policy = ResearchSourcePolicy(allow_general_fallback=True)
    call_reports: list[dict[str, Any]] = []
    discovered_urls: list[str] = []
    try:
        base_search = DuckDuckGoSearchAdapter(client=client, max_pages=2)
        base_reader = TrafilaturaReader(client=client)
        for scenario in CALL_SCENARIOS:
            c_search = _CountingSearch(base_search)
            c_reader = _CountingReader(base_reader)
            args = ResearchHardwareArgs(
                subjects=scenario["subjects"],
                query=scenario["query"],
                source_preference=scenario["source_preference"],
                max_sources=3,
            )
            t0 = time.perf_counter()
            res = await research_sources(
                ToolName.RESEARCH_HARDWARE,
                args,
                c_search,
                c_reader,
                policy=policy,
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            tool_call = ToolCall(
                call_id=f"call_{scenario['id']}",
                name=ToolName.RESEARCH_HARDWARE,
                arguments=args.model_dump(mode="json"),
            )
            tool_result = ToolResult(
                tool_call_id=tool_call.call_id,
                tool=ToolName.RESEARCH_HARDWARE,
                status="COMPLETED",
                input_hash="0" * 64,
                constraints_revision=0,
                result=res,
                evidence_refs=[
                    p.evidence_ref
                    for s in res.sections
                    for p in s.pages
                    if p.evidence_ref
                ],
            )
            checkpoint_json = tool_result.model_dump_json()
            projected_str = observation_json(tool_result, 32_000, call=tool_call)
            projected_obj = json.loads(projected_str)

            pages = [p for s in res.sections for p in s.pages]
            readable_pages = [p for p in pages if p.status == WebPageReadStatus.READABLE]
            truncated_pages = 0
            raw_chars_list: list[int] = []
            stored_chars_list: list[int] = []
            total_passages = 0
            for p in readable_pages:
                raw_len = c_reader.raw_chars_by_url.get(p.url, p.total_chars or len(p.content or ""))
                stored_len = len(p.content or "")
                raw_chars_list.append(raw_len)
                stored_chars_list.append(stored_len)
                if raw_len > RESEARCH_PAGE_CHARS:
                    truncated_pages += 1
                total_passages += len(web_page_passages(p.content))
                if p.url not in discovered_urls:
                    discovered_urls.append(p.url)

            projected_passages = 0
            for sec in (projected_obj.get("result") or {}).get("sections") or []:
                for src in sec.get("sources") or []:
                    if isinstance(src.get("passages"), list):
                        projected_passages += len(src["passages"])
                    elif src.get("content"):
                        projected_passages += 1

            call_reports.append(
                {
                    "id": scenario["id"],
                    "subjects": scenario["subjects"],
                    "elapsed_ms": elapsed_ms,
                    "queries_issued": c_search.queries_issued,
                    "candidate_urls_raw": c_search.raw_candidates,
                    "candidate_urls_unique": len(c_search.unique_urls),
                    "pages_fetched": c_reader.fetches_attempted,
                    "pages_kept": len(pages),
                    "pages_readable": len(readable_pages),
                    "pages_truncated_at_16k": truncated_pages,
                    "raw_extracted_chars": raw_chars_list,
                    "stored_ledger_chars": stored_chars_list,
                    "total_passages": total_passages,
                    "projected_passages": projected_passages,
                    "projected_context_bytes": len(projected_str.encode("utf-8")),
                    "projected_context_tokens_est": round(len(projected_str) / 4),
                    "checkpoint_ledger_bytes": len(checkpoint_json.encode("utf-8")),
                }
            )
    finally:
        await client.aclose()
    return call_reports, discovered_urls


async def benchmark_concurrency_trials(
    urls: list[str], *, rounds: int = 3, cooldown_s: float = 3.0
) -> dict[str, Any]:
    """Run interleaved multi-trial benchmark for concurrency 1, 2, 4 on the exact same URL set."""
    target_urls = urls[:6]
    if len(target_urls) < 6:
        # Backfill from a fresh live DDG query if fewer than 6 readable URLs were discovered
        client = create_external_web_client(timeout_seconds=15.0)
        try:
            search = DuckDuckGoSearchAdapter(client=client, max_pages=1)
            res = await search.search(
                WebSearchQuery(
                    query="RTX 5070 review 1440p benchmark",
                    category=WebSearchCategory.GENERAL,
                    limit=10,
                )
            )
            for item in res.items:
                if item.url not in target_urls:
                    target_urls.append(item.url)
                if len(target_urls) >= 6:
                    break
        finally:
            await client.aclose()

    orders = [[1, 2, 4], [2, 4, 1], [4, 1, 2]]
    trials_by_c: dict[int, list[dict[str, Any]]] = {1: [], 2: [], 4: []}

    for r_idx in range(rounds):
        order = orders[r_idx % len(orders)]
        for conc in order:
            per_host = min(conc, 2)
            client = create_external_web_client(timeout_seconds=15.0)
            reader = TrafilaturaReader(client=client)
            global_sem = asyncio.Semaphore(conc)
            host_sems: dict[str, asyncio.Semaphore] = {}

            async def _fetch(
                url: str,
                *,
                _reader: TrafilaturaReader = reader,
                _global_sem: asyncio.Semaphore = global_sem,
                _host_sems: dict[str, asyncio.Semaphore] = host_sems,
                _per_host: int = per_host,
            ) -> tuple[float, WebPageReadStatus, int, bool]:
                host = (urlsplit(url).hostname or "").casefold()
                hsem = _host_sems.setdefault(host, asyncio.Semaphore(_per_host))
                t0 = time.perf_counter()
                async with _global_sem, hsem:
                    page = await _reader.read(url)
                    dt = (time.perf_counter() - t0) * 1000.0
                    chars = len(page.content or "")
                    has_table = bool(page.content and "|" in page.content)
                    return dt, page.status, chars, has_table

            t_start = time.perf_counter()
            try:
                results = await asyncio.gather(*(_fetch(u) for u in target_urls))
            finally:
                await client.aclose()
            wall_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
            per_url_ms = [row[0] for row in results]
            readable = sum(1 for row in results if row[1] == WebPageReadStatus.READABLE)
            tables = sum(1 for row in results if row[3])
            chars = [row[2] for row in results if row[1] == WebPageReadStatus.READABLE]
            gt_16k = sum(1 for ch in chars if ch > RESEARCH_PAGE_CHARS)
            trials_by_c[conc].append(
                {
                    "round": r_idx + 1,
                    "wall_ms": wall_ms,
                    "p50_url_ms": round(statistics.median(per_url_ms), 1),
                    "p95_url_ms": _p95(per_url_ms),
                    "readable": readable,
                    "failed_or_blocked": len(target_urls) - readable,
                    "with_tables": tables,
                    "extracted_chars": chars,
                    "pages_over_16k": gt_16k,
                }
            )
            await asyncio.sleep(cooldown_s)

    summary: dict[str, Any] = {}
    for conc in (1, 2, 4):
        ts = trials_by_c[conc]
        walls = [t["wall_ms"] for t in ts]
        summary[f"c={conc}"] = {
            "concurrency": conc,
            "per_host_cap": min(conc, 2),
            "rounds": len(ts),
            "wall_median_ms": round(statistics.median(walls), 1),
            "wall_mean_ms": round(statistics.mean(walls), 1),
            "wall_min_ms": min(walls),
            "wall_max_ms": max(walls),
            "readable_total": sum(t["readable"] for t in ts),
            "attempts_total": len(target_urls) * len(ts),
            "failed_or_blocked_total": sum(t["failed_or_blocked"] for t in ts),
            "trials": ts,
        }

    return {
        "urls": target_urls,
        "rounds": rounds,
        "cooldown_seconds": cooldown_s,
        "results": summary,
    }


async def _run_all(rounds: int) -> dict[str, Any]:
    calls, urls = await measure_research_calls()
    concurrency = await benchmark_concurrency_trials(urls, rounds=rounds)
    return {
        "research_page_chars_cap": RESEARCH_PAGE_CHARS,
        "research_calls": calls,
        "concurrency_benchmark": concurrency,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    report = asyncio.run(_run_all(args.rounds))
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
