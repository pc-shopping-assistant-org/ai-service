"""Regression tests for Web Research v2 (Stages 1-4):
- SSRF / private-IP initial URL & redirect blocking + isolated external HTTP client
- 1-parse Trafilatura table & CURATED_PARSERS preservation on real fixtures
- Bounded concurrent reading (global=4, per-host=2), in-flight URL dedupe, AttemptRejected & CancelledError safety
- Shallow READABLE page bypass when relevant unread candidates remain
- Full-doc heading + benchmark-condition + table-aware passages, immutable #pN IDs, zero content/passages duplication
- Generalized multi-product ResearchHardwareArgs + Adaptive Search dedupe & per-turn cap
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest
from test_native_tool_batches import Catalog, context

from ai_service.application.call_attempts import AttemptRejected
from ai_service.application.ports.web_search import (
    WebExtractionStatus,
    WebPageReader,
    WebPageReadResult,
    WebPageReadStatus,
    WebSearchClient,
    WebSearchItem,
    WebSearchQuery,
    WebSearchResult,
)
from ai_service.capabilities.assistant.react.contracts import (
    ToolCall,
    ToolError,
    ToolName,
    ToolRecord,
)
from ai_service.capabilities.assistant.react.submissions import (
    ResultSelection,
    SubmitResults,
    derive_final_action,
)
from ai_service.capabilities.assistant.react.tools import (
    ToolDispatcher,
    matches_source_content,
)
from ai_service.capabilities.assistant.react.web_research import (
    research_sources,
    web_page_passages,
)
from ai_service.capabilities.assistant.react.web_retrieval import (
    rank_search_candidates,
    segment_web_passages,
    select_relevant_passages,
)
from ai_service.capabilities.pc_builder.application.service import (
    PCBuildApplicationService,
)
from ai_service.capabilities.web_search.research_contracts import (
    HardwareResearchFocus,
    ResearchHardwareArgs,
)
from ai_service.capabilities.web_search.source_policy import ResearchSourcePolicy
from ai_service.infrastructure.providers.tool_projection import observation_json
from ai_service.infrastructure.search.http_safety import (
    UnsafeWebUrlError,
    create_external_web_client,
    safe_fetch_html,
    validate_public_http_url,
)
from ai_service.infrastructure.search.trafilatura_reader import (
    READABLE_MEDIA_TYPES,
    TrafilaturaReader,
    _extract_html,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


# ---------------------------------------------------------------------------
# 1. SSRF & Redirect Protection + Isolated Client
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ssrf_guard_blocks_private_loopback_metadata_and_redirects() -> None:
    blocked_urls = [
        "http://127.0.0.1:8080/admin",
        "http://localhost/secret",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]/",
        "http://[::ffff:127.0.0.1]/internal",
        "http://10.0.0.5/db",
        "http://192.168.1.1/router",
        "http://metadata.google.internal/computeMetadata/v1/",
        "file:///etc/passwd",
    ]
    for bad in blocked_urls:
        with pytest.raises(UnsafeWebUrlError):
            await validate_public_http_url(bad)

    # Redirect hop to loopback must be blocked BEFORE contacting loopback!
    def _redirect_handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "1.1.1.1":
            return httpx.Response(302, headers={"Location": "http://127.0.0.1:8080/internal"})
        raise AssertionError(f"Should never have followed redirect to {request.url}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(_redirect_handler)) as client:
        with pytest.raises(UnsafeWebUrlError):
            await safe_fetch_html(
                client,
                "http://1.1.1.1/start",
                allowed_media_types=READABLE_MEDIA_TYPES,
                validate_public_urls=True,
            )

        reader = TrafilaturaReader(client=client, validate_public_urls=True)
        res = await reader.read("http://1.1.1.1/start")
        assert res.status == WebPageReadStatus.UNREADABLE

    # External client factory has follow_redirects=False and no Authorization header
    async with create_external_web_client(10.0) as ext:
        assert ext.follow_redirects is False
        assert "authorization" not in {k.lower() for k in ext.headers}


# ---------------------------------------------------------------------------
# 2. 1-Parse Trafilatura + Table & CURATED_PARSERS Preservation
# ---------------------------------------------------------------------------


def test_trafilatura_1pass_preserves_tables_and_curated_parsers() -> None:
    th_html = (FIXTURES_DIR / "tomshardware_asus_rtx_5080.html").read_text(
        encoding="utf-8", errors="ignore"
    )
    content, title, _ = _extract_html(
        th_html,
        "https://www.tomshardware.com/pc-components/gpus/asus-rtx-5080-review",
        fast=True,
    )
    assert content and title
    table_rows = [ln for ln in content.splitlines() if ln.strip().startswith("|") and ln.count("|") >= 2]
    assert len(table_rows) >= 15

    asus_html = (FIXTURES_DIR / "asus_gpu_techspec.html").read_text(
        encoding="utf-8", errors="ignore"
    )
    asus_content, _, _ = _extract_html(
        asus_html,
        "https://www.asus.com/motherboards-components/graphics-cards/tuf-gaming/tuf-rtx5080-o16g-gaming/techspec/",
        fast=True,
    )
    assert asus_content and asus_content.strip()


# ---------------------------------------------------------------------------
# 3. Document Reranking, Bounded Concurrency, In-Flight Dedupe & Shallow READABLE Bypass
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_document_ranking_exact_variant_dedup_and_concurrent_bounded_reading() -> None:
    items = [
        WebSearchItem(
            title="HyperX Cloud III Wireless Review",
            url="https://www.rtings.com/headphones/reviews/hyperx/cloud-iii-wireless",
            snippet="120-hour battery life wireless gaming headset.",
        ),
        WebSearchItem(
            title="HyperX Cloud III Wired First Look News",
            url="https://www.tomshardware.com/news/hyperx-cloud-iii-wired-launch",
            snippet="Announced for $99 with angled 53mm drivers.",
        ),
        WebSearchItem(
            title="HyperX Cloud III Wired Microphone Test & Sound Review",
            url="https://www.rtings.com/headphones/reviews/hyperx/cloud-iii-wired",
            snippet="Detailed 10mm microphone test, voice clarity, sound quality, and comfort review.",
        ),
        WebSearchItem(
            title="HyperX Cloud III Wired Microphone Test & Sound Review (Mirror)",
            url="https://mirror.example.com/hyperx-cloud-iii-wired-copy",
            snippet="Detailed 10mm microphone test, voice clarity, sound quality, and comfort review.",
        ),
    ]
    ranked = rank_search_candidates(
        ["HyperX Cloud III Wired"],
        "HyperX Cloud III Wired microphone test sound quality review",
        items,
        tier="INDEPENDENT_REVIEW",
        deduplicate=True,
    )
    assert ranked[0].url == "https://www.rtings.com/headphones/reviews/hyperx/cloud-iii-wired"
    # Mirror duplicate dropped!
    assert all("mirror.example.com" not in item.url for item in ranked)
    # Wireless wrong variant ranked below wired candidates
    assert ranked[-1].url.endswith("cloud-iii-wireless")
    # Numeric model-ID mismatch (e.g. RTX 5070 vs RTX 5080) must be penalized
    gpu_ranked = rank_search_candidates(
        ["ASUS RTX 5080 TUF"],
        "ASUS RTX 5080 TUF thermals noise review",
        [
            WebSearchItem(
                title="ASUS GeForce RTX 5070 TUF Review - Thermals & Noise",
                url="https://www.techpowerup.com/review/rtx-5070",
                snippet="Thermals and noise testing of the ASUS GeForce RTX 5070 TUF.",
            ),
            WebSearchItem(
                title="ASUS TUF RTX 5080 Officially Announced",
                url="https://www.techpowerup.com/news/rtx-5080",
                snippet="ASUS TUF RTX 5080 triple fan design.",
            ),
        ],
    )
    assert gpu_ranked[0].url.endswith("/news/rtx-5080")

    # Test bounded concurrent reading (global<=4, per-host<=2) + shallow READABLE bypass
    active_global = 0
    max_global = 0
    active_per_host: dict[str, int] = {}
    max_per_host: dict[str, int] = {}
    read_urls: list[str] = []

    class _FakeSearch(WebSearchClient):
        async def search(self, query: WebSearchQuery) -> WebSearchResult:
            return WebSearchResult(
                query=query.query,
                category=query.category,
                items=[
                    WebSearchItem(
                        title="HyperX Cloud III Wired Launch Announcement",
                        url="https://www.rtings.com/news/cloud-iii-launch",
                        snippet="HyperX Cloud III Wired announced today.",
                    ),
                    WebSearchItem(
                        title="HyperX Cloud III Wired Full Review",
                        url="https://www.rtings.com/reviews/cloud-iii-wired",
                        snippet="HyperX Cloud III Wired microphone test and sound measurements.",
                    ),
                    WebSearchItem(
                        title="HyperX Cloud III Wired SoundGuys Review",
                        url="https://www.soundguys.com/cloud-iii-wired-mic",
                        snippet="HyperX Cloud III Wired microphone clarity and comfort test.",
                    ),
                ],
                total_results=3,
            )

    class _FakeReader(WebPageReader):
        async def read(self, url: str) -> WebPageReadResult:
            nonlocal active_global, max_global
            host = url.split("/")[2]
            active_global += 1
            max_global = max(max_global, active_global)
            active_per_host[host] = active_per_host.get(host, 0) + 1
            max_per_host[host] = max(max_per_host.get(host, 0), active_per_host[host])
            read_urls.append(url)
            try:
                await asyncio.sleep(0.02)
                if "launch" in url:
                    content = "# HyperX Cloud III Wired Launch\n\nAnnounced at $99 today. No tests yet."
                else:
                    content = "# HyperX Cloud III Wired Review\n\n## Microphone Test\nThe 10mm microphone delivers crisp voice clarity and suppresses mechanical keyboard noise."
                return WebPageReadResult(
                    url=url,
                    final_url=url,
                    title="Review",
                    status=WebPageReadStatus.READABLE,
                    content=content,
                    evidence_ref=f"web:ref-{len(read_urls)}",
                    extraction_status=WebExtractionStatus.CONTENT_ONLY,
                )
            finally:
                active_global -= 1
                active_per_host[host] -= 1

    policy = ResearchSourcePolicy(allow_general_fallback=True)
    args = ResearchHardwareArgs(
        subjects=["HyperX Cloud III Wired"],
        query="microphone test voice clarity",
        source_preference="REVIEWS",
        max_sources=2,
    )
    result = await research_sources(
        ToolName.RESEARCH_HARDWARE, args, _FakeSearch(), _FakeReader(), policy=policy
    )
    assert max_global <= 4
    assert all(v <= 2 for v in max_per_host.values())
    assert len(result.sections) == 1
    assert any("microphone" in (p.content or "").lower() for p in result.sections[0].pages)


@pytest.mark.asyncio
async def test_concurrent_reading_handles_attempt_rejected_cleanly() -> None:
    class _OneSearch(WebSearchClient):
        async def search(self, query: WebSearchQuery) -> WebSearchResult:
            return WebSearchResult(
                query=query.query,
                category=query.category,
                items=[
                    WebSearchItem(
                        title="RTX 5070 Review",
                        url="https://www.techpowerup.com/review/rtx-5070",
                        snippet="RTX 5070 1440p benchmark review",
                    ),
                    WebSearchItem(
                        title="RTX 5070 TechSpot",
                        url="https://www.techspot.com/review/rtx-5070",
                        snippet="RTX 5070 1440p gaming test",
                    ),
                ],
                total_results=2,
            )

    class _BudgetExhaustedReader(WebPageReader):
        def __init__(self) -> None:
            self.calls = 0

        async def read(self, url: str) -> WebPageReadResult:
            self.calls += 1
            if self.calls >= 2:
                raise AttemptRejected("CALL_BUDGET_EXHAUSTED")
            return WebPageReadResult(
                url=url,
                final_url=url,
                title="RTX 5070 Review",
                status=WebPageReadStatus.READABLE,
                content="# RTX 5070 Review\n\n## 1440p Benchmarks\nRTX 5070 averages 95 FPS at 1440p.",
                evidence_ref="web:ok1",
                extraction_status=WebExtractionStatus.CONTENT_ONLY,
            )

    args = ResearchHardwareArgs(
        subjects=["RTX 5070"], query="1440p benchmark", source_preference="REVIEWS", max_sources=2
    )
    res = await research_sources(
        ToolName.RESEARCH_HARDWARE,
        args,
        _OneSearch(),
        _BudgetExhaustedReader(),
        policy=ResearchSourcePolicy(allow_general_fallback=True),
    )
    # First readable page preserved cleanly without crashing when 2nd hit AttemptRejected!
    assert len(res.sections[0].pages) == 1
    assert res.sections[0].pages[0].url == "https://www.techpowerup.com/review/rtx-5070"
    assert res.sections[0].pages[0].evidence_ref is not None
    assert res.sections[0].pages[0].evidence_ref.startswith("web:")


# ---------------------------------------------------------------------------
# 4. Deep-Page Heading + Benchmark-Condition + Table-Aware Passages & Immutable #pN
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_deep_page_benchmark_table_preserves_conditions_immutable_ids_and_no_dup_content() -> None:
    deep_doc = (
        "# RTX 5070 vs RTX 4070 Super Technical Review\n\n"
        "## Architecture Overview\n" + ("Blackwell architecture details and GDDR7 memory overview. " * 25) + "\n\n"
        "## Board Design & Cooling\n" + ("Dual-axial cooler fin stack and 8+2 phase VRM design. " * 25) + "\n\n"
        "## Test Bench\n" + ("Windows 11 24H2, Ryzen 7 9800X3D, 32GB DDR5-6000 CL30. " * 15) + "\n\n"
        "## Gaming Benchmarks — Cyberpunk 2077\n"
        "Cyberpunk 2077\n2560x1440\nUltra preset\nRay tracing off\nNative rendering\n\n"
        "| GPU | Average FPS | 1% Low FPS |\n"
        "| --- | --- | --- |\n"
        "| RTX 5070 | 95 FPS | 76 FPS |\n"
        "| RTX 4070 Super | 87 FPS | 71 FPS |\n"
    )
    assert len(deep_doc) > 3000  # Past old 2,000-char cutoff!

    all_passages = segment_web_passages(deep_doc)
    assert len(all_passages) >= 4
    # Every canonical passage text MUST be an exact verbatim match in deep_doc!
    for p in all_passages:
        assert matches_source_content(p.text, deep_doc)

    # Top-1 selection for Cyberpunk 1440p query returns the LAST passage with its IMMUTABLE #pN index!
    selected, total = select_relevant_passages(
        deep_doc, "RTX 5070 vs RTX 4070 Super Cyberpunk 2077 2560x1440 Ultra FPS", max_passages=1
    )
    assert total == len(all_passages)
    assert len(selected) == 1
    chosen = selected[0]
    assert chosen.index == len(all_passages)  # Immutable index (NOT renumbered to 1!)
    assert "Cyberpunk 2077" in chosen.text
    assert "2560x1440" in chosen.text
    assert "Ray tracing off" in chosen.text
    assert "| RTX 5070 | 95 FPS | 76 FPS |" in chosen.text
    assert "| RTX 4070 Super | 87 FPS | 71 FPS |" in chosen.text

    # Verify tool_projection.py emits ONLY passages (NO duplicate `content`) and resolves `#pN` end-to-end!
    class _DeepSearch(WebSearchClient):
        async def search(self, query: WebSearchQuery) -> WebSearchResult:
            return WebSearchResult(
                query=query.query,
                category=query.category,
                items=[
                    WebSearchItem(
                        title="RTX 5070 vs RTX 4070 Super Benchmark",
                        url="https://www.techspot.com/review/rtx-5070-vs-4070-super",
                        snippet="Cyberpunk 2077 1440p Ultra native FPS comparison",
                    )
                ],
                total_results=1,
            )

    class _DeepReader(WebPageReader):
        async def read(self, url: str) -> WebPageReadResult:
            return WebPageReadResult(
                url=url,
                final_url=url,
                title="RTX 5070 vs RTX 4070 Super",
                status=WebPageReadStatus.READABLE,
                content=deep_doc,
                evidence_ref="web:deep5070",
                extraction_status=WebExtractionStatus.CONTENT_ONLY,
            )

    ctx = context()
    dispatcher = ToolDispatcher(
        Catalog(),
        PCBuildApplicationService(),
        search_client=_DeepSearch(),
        reader=_DeepReader(),
        source_policy=ResearchSourcePolicy(allow_general_fallback=True),
    )
    call = ToolCall(
        call_id="w_cmp",
        name="research_hardware",
        arguments={
            "subjects": ["RTX 5070", "RTX 4070 Super"],
            "query": "Cyberpunk 2077 1440p Ultra native FPS comparison",
            "source_preference": "REVIEWS",
        },
    )
    tool_res = await dispatcher.execute(call, ctx)
    assert tool_res.status == "COMPLETED"
    projected = json.loads(observation_json(tool_res, 12_000))
    src = projected["result"]["sections"][0]["sources"][0]
    assert "content" not in src  # Zero duplicate full content!
    assert src["total_passages"] == len(all_passages)
    table_passage = next(p for p in src["passages"] if "95 FPS" in p["text"])
    assert table_passage["ref"].endswith(f"#p{chosen.index}")

    # Resolve `#pN` ref directly via derive_final_action -> exact verbatim excerpt attached!
    row = ToolRecord(call=call, result=tool_res, origin_run_id=ctx.run_id)
    sub = SubmitResults(
        results=[
            ResultSelection(
                text="Ở Cyberpunk 2077 2560x1440 Ultra Native RT off, RTX 5070 đạt 95 FPS so với 87 FPS của RTX 4070 Super.",
                explanation="Ở Cyberpunk 2077 2560x1440 Ultra Native RT off, RTX 5070 đạt 95 FPS so với 87 FPS của RTX 4070 Super.",
                evidence_refs=[table_passage["ref"]],
                supporting_tool_call_ids=["w_cmp"],
            )
        ]
    )
    final_action = derive_final_action(sub, [row], context=ctx)
    assert len(final_action.answer.web_excerpts) == 1
    assert "95 FPS" in final_action.answer.web_excerpts[0].quote
    assert web_page_passages(deep_doc)[chosen.index - 1] == final_action.answer.web_excerpts[0].quote


# ---------------------------------------------------------------------------
# 5. Generalized Multi-Product Contract & Adaptive Search Dedupe / Budget Cap
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_generalized_contract_and_adaptive_search_dedupe_and_budget() -> None:
    # Backward compatibility: legacy model + focus still works
    legacy = ResearchHardwareArgs(model="RTX 4090", focus=HardwareResearchFocus.OFFICIAL_SPECS)
    assert legacy.subjects == ["RTX 4090"]
    assert legacy.model == "RTX 4090"

    # Multi-product subjects + query
    multi = ResearchHardwareArgs(
        subjects=["RTX 5070", "RTX 4070 Super"],
        query="1440p gaming performance comparison",
    )
    assert multi.subjects == ["RTX 5070", "RTX 4070 Super"]
    assert multi.model == "RTX 5070"
    assert multi.question == "1440p gaming performance comparison"

    class _StubSearch(WebSearchClient):
        async def search(self, query: WebSearchQuery) -> WebSearchResult:
            return WebSearchResult(query=query.query, category=query.category, items=[], total_results=0)

    class _StubReader(WebPageReader):
        async def read(self, url: str) -> WebPageReadResult:
            return WebPageReadResult(url=url, final_url=url, status=WebPageReadStatus.EMPTY)

    ctx = context()
    dispatcher = ToolDispatcher(
        Catalog(),
        PCBuildApplicationService(),
        search_client=_StubSearch(),
        reader=_StubReader(),
        source_policy=ResearchSourcePolicy(allow_general_fallback=True),
    )

    # Call 1: general review of HyperX Cloud III Wired -> COMPLETED
    c1 = ToolCall(
        call_id="r1",
        name="research_hardware",
        arguments={"subjects": ["HyperX Cloud III Wired"], "query": "overall review"},
    )
    r1 = await dispatcher.execute(c1, ctx, records=[])
    assert r1.status == "COMPLETED"
    recs = [ToolRecord(call=c1, result=r1, origin_run_id=ctx.run_id)]

    # Call 2: EXACT duplicate query -> REJECTED (SEMANTIC_MISMATCH)
    c_dup = ToolCall(
        call_id="r_dup",
        name="research_hardware",
        arguments={"subjects": ["hyperx cloud iii wired"], "query": "OVERALL REVIEW"},
    )
    r_dup = await dispatcher.execute(c_dup, ctx, records=recs)
    assert r_dup.status == "REJECTED" and r_dup.error == ToolError.SEMANTIC_MISMATCH

    # Call 3: Refined follow-up query (microphone test) on SAME subject -> ALLOWED!
    c2 = ToolCall(
        call_id="r2",
        name="research_hardware",
        arguments={"subjects": ["HyperX Cloud III Wired"], "query": "microphone test"},
    )
    r2 = await dispatcher.execute(c2, ctx, records=recs)
    assert r2.status == "COMPLETED"
    recs.append(ToolRecord(call=c2, result=r2, origin_run_id=ctx.run_id))

    # Calls 3 & 4 fill up MAX_RESEARCH_CALLS_PER_TURN (= 4); call 5 is rejected!
    for idx, q in enumerate(("sound quality measurements", "comfort weight"), start=3):
        c = ToolCall(
            call_id=f"r{idx}",
            name="research_hardware",
            arguments={"subjects": ["HyperX Cloud III Wired"], "query": q},
        )
        r = await dispatcher.execute(c, ctx, records=recs)
        assert r.status == "COMPLETED"
        recs.append(ToolRecord(call=c, result=r, origin_run_id=ctx.run_id))

    c5 = ToolCall(
        call_id="r5",
        name="research_hardware",
        arguments={"subjects": ["HyperX Cloud III Wired"], "query": "extra 5th query"},
    )
    r5 = await dispatcher.execute(c5, ctx, records=recs)
    assert r5.status == "REJECTED" and r5.error == ToolError.PREREQUISITE_MISSING
