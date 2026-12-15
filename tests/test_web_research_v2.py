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
from typing import Any
from uuid import uuid4

import httpx
import pytest
from pydantic import ValidationError
from test_native_tool_batches import Catalog, context

from ai_service.application.call_attempts import AttemptRejected
from ai_service.application.ports.web_search import (
    WebExtractionStatus,
    WebPageReader,
    WebPageReadResult,
    WebPageReadStatus,
    WebSearchCategory,
    WebSearchClient,
    WebSearchItem,
    WebSearchQuery,
    WebSearchResult,
)
from ai_service.capabilities.assistant.react.contracts import (
    AnswerCandidate,
    ResearchResult,
    ResearchSection,
    SearchWebItem,
    ToolCall,
    ToolError,
    ToolName,
    ToolRecord,
    ToolResult,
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
    ResearchSourceStatus,
)
from ai_service.capabilities.web_search.source_policy import (
    OfficialSourceStatus,
    ResearchSourcePolicy,
    SourceTier,
)
from ai_service.infrastructure.providers.tool_projection import observation_json
from ai_service.infrastructure.search.duckduckgo_adapter import DuckDuckGoSearchAdapter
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


# ---------------------------------------------------------------------------
# Integrity & Correctness Fixes (Post-0eaa7f4 Review)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_dns_rebinding_toctou_pinned_connect_and_proxy_tls_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fix 1: SafeAsyncNetworkBackend resolves DNS ONCE and connects TCP directly to the
    verified public IP (eliminating DNS rebinding TOCTOU), keeps strict TLS verification,
    and ignores ambient HTTP_PROXY/HTTPS_PROXY environment variables."""
    import ssl

    import httpcore

    from ai_service.infrastructure.search import http_safety
    from ai_service.infrastructure.search.http_safety import (
        SafeAsyncHTTPTransport,
        SafeAsyncNetworkBackend,
        create_external_web_client,
    )

    # 1. Ambient proxies MUST be ignored (trust_env=False) and TLS verification MUST stay strict.
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9999")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9999")
    client = create_external_web_client(timeout_seconds=5.0)
    try:
        assert client._trust_env is False
        assert client.follow_redirects is False
        assert isinstance(client._transport, SafeAsyncHTTPTransport)
        pool = client._transport._pool
        assert isinstance(pool, httpcore.AsyncConnectionPool)
        assert isinstance(pool._network_backend, SafeAsyncNetworkBackend)
        ssl_ctx = pool._ssl_context
        assert ssl_ctx is not None
        assert ssl_ctx.verify_mode == ssl.CERT_REQUIRED
        assert ssl_ctx.check_hostname is True
    finally:
        await client.aclose()

    # 2. DNS pinning: attacker flips DNS from public -> 127.0.0.1 on a 2nd lookup,
    #    but SafeAsyncNetworkBackend resolves ONCE and connects directly to the verified IP.
    resolve_calls = 0

    def _flipping_dns(hostname: str, port: int) -> list[str]:
        nonlocal resolve_calls
        resolve_calls += 1
        return ["93.184.216.34"] if resolve_calls == 1 else ["127.0.0.1"]

    connected_targets: list[tuple[str, int]] = []

    async def _fake_super_connect(
        self: httpcore.AnyIOBackend,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: object = None,
    ) -> object:
        connected_targets.append((host, port))
        return object()

    monkeypatch.setattr(http_safety, "_resolve_host_ips", _flipping_dns)
    monkeypatch.setattr(httpcore.AnyIOBackend, "connect_tcp", _fake_super_connect)
    backend = SafeAsyncNetworkBackend()
    await backend.connect_tcp("rebind.example.com", 443)
    assert resolve_calls == 1
    assert connected_targets == [("93.184.216.34", 443)]

    # 3. Rebound/mixed DNS answer containing ANY private IP is rejected BEFORE opening a socket.
    monkeypatch.setattr(
        http_safety,
        "_resolve_host_ips",
        lambda host, port: ["93.184.216.34", "169.254.169.254"],
    )
    connected_targets.clear()
    with pytest.raises(UnsafeWebUrlError):
        await backend.connect_tcp("dual-rebind.example.com", 443)
    assert connected_targets == []


@pytest.mark.asyncio
async def test_full_doc_retrieval_beyond_16k_chars_and_48_passages_with_compact_ledger() -> None:
    """Fix 3: Evidence sitting AFTER char 16,000 AND AFTER passage #48 MUST be retrieved with
    its immutable passage_id (> p48), table + benchmark conditions intact, and compact Ledger."""
    filler_sections = [
        f"## Filler Section {i}\n"
        + (f"General unboxing and aesthetics commentary paragraph {i}. " * 12)
        for i in range(1, 56)
    ]
    target_section = (
        "## Cyberpunk 2077 1440p Ultra Benchmark\n"
        "Test conditions: 2560x1440, Ultra preset, Ray Tracing Off, Native rendering.\n\n"
        "| GPU | Average FPS | 1% Low FPS |\n"
        "|---|---|---|\n"
        "| RTX 5070 | 95 FPS | 78 FPS |\n"
        "| RTX 4070 Super | 87 FPS | 71 FPS |\n"
    )
    long_doc = "# RTX 5070 vs RTX 4070 Super Review\n\n" + "\n\n".join(filler_sections) + "\n\n" + target_section
    assert len(long_doc) > 25_000  # Well beyond old 16,000-char prefix cap!

    class _LongSearch(WebSearchClient):
        async def search(self, query: WebSearchQuery) -> WebSearchResult:
            return WebSearchResult(
                query=query.query,
                category=query.category,
                items=[
                    WebSearchItem(
                        title="RTX 5070 vs RTX 4070 Super 1440p Review",
                        url="https://www.techpowerup.com/review/rtx-5070-vs-4070-super",
                        snippet="RTX 5070 vs RTX 4070 Super 1440p Cyberpunk 2077 Ultra benchmark.",
                    )
                ],
                total_results=1,
            )

    class _LongReader(WebPageReader):
        async def read(self, url: str) -> WebPageReadResult:
            return WebPageReadResult(
                url=url,
                final_url=url,
                title="RTX 5070 vs RTX 4070 Super Review",
                status=WebPageReadStatus.READABLE,
                content=long_doc,
                content_hash="a" * 64,
                document_hash="b" * 64,
                evidence_ref="web:longsource",
                extraction_status=WebExtractionStatus.CONTENT_ONLY,
            )

    args = ResearchHardwareArgs(
        subjects=["RTX 5070", "RTX 4070 Super"],
        query="Cyberpunk 2077 1440p Ultra FPS benchmark",
        source_preference="REVIEWS",
        max_sources=1,
    )
    res = await research_sources(
        ToolName.RESEARCH_HARDWARE,
        args,
        _LongSearch(),
        _LongReader(),
        policy=ResearchSourcePolicy(allow_general_fallback=True),
    )
    page = res.sections[0].pages[0]
    assert page.total_chars == len(long_doc)
    assert page.total_passages is not None and page.total_passages > 48
    # Ledger stores ONLY selected canonical passages (much smaller than raw 25k+ doc!)
    assert page.content is not None and len(page.content) < 10_000
    assert page.passages
    target_passages = [p for p in page.passages if "95 FPS" in p.text and "2560x1440" in p.text]
    assert len(target_passages) == 1
    target_p = target_passages[0]
    # Immutable passage ID is beyond p48!
    assert int(target_p.passage_id[1:]) > 48
    assert "| RTX 5070 | 95 FPS | 78 FPS |" in target_p.text
    assert target_p.evidence_ref == f"{page.evidence_ref}#{target_p.passage_id}"


def test_immutable_passages_never_rechunked_and_version_mismatch_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fix 2: Submission resolution uses stored immutable WebPassageRecord entries directly
    without re-chunking, and rejects incompatible segmentation versions explicitly."""
    from ai_service.capabilities.assistant.react.contracts import (
        WEB_PASSAGE_SEGMENTATION_VERSION,
        ReadWebPageResult,
        WebPassageRecord,
    )

    doc_hash = "c" * 64
    base_ref = "web:imm123"
    p_text = "Cyberpunk 2077 1440p Ultra: RTX 5070 averages 95 FPS."
    page = ReadWebPageResult(
        url="https://www.techpowerup.com/review/rtx-5070",
        final_url="https://www.techpowerup.com/review/rtx-5070",
        title="RTX 5070 Review",
        status=WebPageReadStatus.READABLE,
        content=p_text,
        evidence_ref=base_ref,
        document_hash=doc_hash,
        segmentation_version=WEB_PASSAGE_SEGMENTATION_VERSION,
        total_passages=60,
        passages=[
            WebPassageRecord(
                passage_id="p58",
                evidence_ref=f"{base_ref}#p58",
                source_url="https://www.techpowerup.com/review/rtx-5070",
                document_hash=doc_hash,
                segmentation_version=WEB_PASSAGE_SEGMENTATION_VERSION,
                heading="Benchmarks > 1440p",
                text=p_text,
                relevance_score=9.2,
            )
        ],
    )
    record = ToolRecord(
        call=ToolCall(call_id="r1", name=ToolName.RESEARCH_HARDWARE, arguments={"subjects": ["RTX 5070"]}),
        result=ToolResult(
            tool_call_id="r1",
            tool=ToolName.RESEARCH_HARDWARE,
            status="COMPLETED",
            input_hash="0" * 64,
            constraints_revision=0,
            result=ResearchResult(
                tool=ToolName.RESEARCH_HARDWARE,
                source_policy_version="test-v1",
                source_policy_hash="0" * 64,
                sections=[
                    ResearchSection(
                        subjects=["RTX 5070"],
                        focus="PERFORMANCE",
                        query="RTX 5070 1440p",
                        status=ResearchSourceStatus.READABLE,
                        official_source_status=OfficialSourceStatus.UNKNOWN,
                        results=[
                            SearchWebItem(
                                title="RTX 5070 Review",
                                url="https://www.techpowerup.com/review/rtx-5070",
                                snippet="RTX 5070 1440p review",
                            )
                        ],
                        pages=[page],
                    )
                ],
            ),
            evidence_refs=[base_ref],
        ),
        origin_run_id=uuid4(),
    )

    # Prove chunker is NEVER invoked for stored immutable passages!
    from ai_service.capabilities.assistant.react import web_retrieval as retrieval_mod

    def _boom(*_args: Any, **_kwargs: Any) -> list[Any]:
        raise AssertionError("Chunker must NOT be called when immutable passages are stored!")

    monkeypatch.setattr(retrieval_mod, "segment_web_passages", _boom)

    submission = SubmitResults(
        results=[
            ResultSelection(
                task_index=0,
                text="RTX 5070 achieves 95 FPS at 1440p Ultra.",
                evidence_refs=[f"{base_ref}#p58"],
                supporting_tool_call_ids=["r1"],
            )
        ]
    )
    action = derive_final_action(submission, [record])
    assert action.answer.evidence_refs == [base_ref]
    assert action.answer.web_excerpts[0].quote == p_text

    # Incompatible segmentation version MUST be rejected explicitly!
    old_page = page.model_copy(
        update={
            "segmentation_version": "web-passage-v1-legacy",
            "passages": [
                page.passages[0].model_copy(update={"segmentation_version": "web-passage-v1-legacy"})
            ],
        }
    )
    old_record = record.model_copy(
        update={
            "result": record.result.model_copy(
                update={
                    "result": ResearchResult(
                        tool=ToolName.RESEARCH_HARDWARE,
                        source_policy_version="test-v1",
                        source_policy_hash="0" * 64,
                        sections=[
                            ResearchSection(
                                subjects=["RTX 5070"],
                                focus="PERFORMANCE",
                                query="RTX 5070 1440p",
                                status=ResearchSourceStatus.READABLE,
                                official_source_status=OfficialSourceStatus.UNKNOWN,
                                results=[
                                    SearchWebItem(
                                        title="RTX 5070 Review",
                                        url="https://www.techpowerup.com/review/rtx-5070",
                                        snippet="RTX 5070 1440p review",
                                    )
                                ],
                                pages=[old_page],
                            )
                        ],
                    )
                }
            )
        }
    )
    with pytest.raises(ValueError, match="Incompatible web passage segmentation version"):
        derive_final_action(submission, [old_record])


def test_mixed_catalog_and_multiple_passage_refs_preserves_n_key_positions() -> None:
    """Fix 2: Deduplicating multiple #pN refs from the same web page MUST NOT shift 1-based
    N:key catalog bindings onto the wrong product or fail with out-of-range position."""
    from datetime import UTC, datetime

    from ai_service.capabilities.assistant.react.contracts import (
        WEB_PASSAGE_SEGMENTATION_VERSION,
        CatalogResult,
        ProductEvidence,
        ReadWebPageResult,
        WebPassageRecord,
    )

    doc_hash = "d" * 64
    web_ref = "web:rtx5070rev"
    p1_text = "RTX 5070 reaches 95 FPS at 1440p Ultra."
    p2_text = "Peak power draw measured at 245W under load."
    web_page = ReadWebPageResult(
        url="https://www.techpowerup.com/review/rtx-5070",
        final_url="https://www.techpowerup.com/review/rtx-5070",
        title="RTX 5070 Review",
        status=WebPageReadStatus.READABLE,
        content=f"{p1_text}\n\n{p2_text}",
        evidence_ref=web_ref,
        document_hash=doc_hash,
        segmentation_version=WEB_PASSAGE_SEGMENTATION_VERSION,
        total_passages=20,
        passages=[
            WebPassageRecord(
                passage_id="p5",
                evidence_ref=f"{web_ref}#p5",
                source_url="https://www.techpowerup.com/review/rtx-5070",
                document_hash=doc_hash,
                segmentation_version=WEB_PASSAGE_SEGMENTATION_VERSION,
                text=p1_text,
                relevance_score=5.0,
            ),
            WebPassageRecord(
                passage_id="p14",
                evidence_ref=f"{web_ref}#p14",
                source_url="https://www.techpowerup.com/review/rtx-5070",
                document_hash=doc_hash,
                segmentation_version=WEB_PASSAGE_SEGMENTATION_VERSION,
                text=p2_text,
                relevance_score=4.5,
            ),
        ],
    )
    gpu1 = ProductEvidence(
        product_id=uuid4(),
        name="ASUS RTX 5070 Prime 12GB",
        price_vnd=18_500_000,
        in_stock=True,
        specifications={"vram_gb": 12, "tdp_watts": 250},
        evidence_ref="catalog:product:gpu1:aaaa",
        retrieved_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    gpu2 = ProductEvidence(
        product_id=uuid4(),
        name="MSI RTX 4070 Super Ventus 12GB",
        price_vnd=17_200_000,
        in_stock=True,
        specifications={"vram_gb": 12, "tdp_watts": 220},
        evidence_ref="catalog:product:gpu2:bbbb",
        retrieved_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    run_id = uuid4()
    web_rec = ToolRecord(
        call=ToolCall(call_id="w1", name=ToolName.RESEARCH_HARDWARE, arguments={"subjects": ["RTX 5070"]}),
        result=ToolResult(
            tool_call_id="w1",
            tool=ToolName.RESEARCH_HARDWARE,
            status="COMPLETED",
            input_hash="0" * 64,
            constraints_revision=0,
            result=ResearchResult(
                tool=ToolName.RESEARCH_HARDWARE,
                source_policy_version="test-v1",
                source_policy_hash="0" * 64,
                sections=[
                    ResearchSection(
                        subjects=["RTX 5070"],
                        focus="PERFORMANCE",
                        query="RTX 5070 review",
                        status=ResearchSourceStatus.READABLE,
                        official_source_status=OfficialSourceStatus.UNKNOWN,
                        results=[
                            SearchWebItem(
                                title="RTX 5070 Review",
                                url="https://www.techpowerup.com/review/rtx-5070",
                                snippet="RTX 5070 review",
                            )
                        ],
                        pages=[web_page],
                    )
                ],
            ),
            evidence_refs=[web_ref],
        ),
        origin_run_id=run_id,
    )
    cat_rec = ToolRecord(
        call=ToolCall(call_id="c1", name=ToolName.SEARCH_CATALOG, arguments={"query": "RTX 5070"}),
        result=ToolResult(
            tool_call_id="c1",
            tool=ToolName.SEARCH_CATALOG,
            status="COMPLETED",
            input_hash="1" * 64,
            constraints_revision=0,
            result=CatalogResult(products=[gpu1, gpu2]),
            evidence_refs=[gpu1.evidence_ref, gpu2.evidence_ref],
        ),
        origin_run_id=run_id,
    )

    # Model cites TWO passage refs from the SAME page BEFORE gpu1 (pos 3) and gpu2 (pos 4)!
    submission = SubmitResults(
        results=[
            ResultSelection(
                task_index=0,
                text="RTX 5070 đạt 95 FPS ở 1440p; giá và thông số từ shop.",
                evidence_refs=[
                    f"{web_ref}#p5",
                    f"{web_ref}#p14",
                    gpu1.evidence_ref,
                    gpu2.evidence_ref,
                ],
                specs=["3:vram_gb", "4:tdp_watts"],
                supporting_tool_call_ids=["w1", "c1"],
            )
        ]
    )
    action = derive_final_action(submission, [web_rec, cat_rec])
    # Deduplicated refs has length 3, YET bindings MUST accurately point to gpu1 and gpu2!
    assert action.answer.evidence_refs == [web_ref, gpu1.evidence_ref, gpu2.evidence_ref]
    assert len(action.answer.web_excerpts) == 2
    bindings = {(b.ref, b.key) for b in action.answer.catalog_bindings}
    assert bindings == {(gpu1.evidence_ref, "vram_gb"), (gpu2.evidence_ref, "tdp_watts")}

    # Out-of-range position against original refs MUST still fail!
    bad_sub = SubmitResults(
        results=[
            ResultSelection(
                task_index=0,
                text="Bad pos",
                evidence_refs=[f"{web_ref}#p5", f"{web_ref}#p14", gpu1.evidence_ref],
                specs=["4:vram_gb"],
                supporting_tool_call_ids=["w1", "c1"],
            )
        ]
    )
    with pytest.raises(ValueError, match="1-based position"):
        derive_final_action(bad_sub, [web_rec, cat_rec])


def test_tight_context_pruning_keeps_highest_relevance_passage_and_refs() -> None:
    """Fix 3: Under a tight byte_limit, projection MUST drop lowest-relevance passages first,
    retain the highest-relevance passage even if it is last in document order, and NEVER
    fall back to prefix clipping that deletes passage refs."""
    from ai_service.capabilities.assistant.react.contracts import (
        WEB_PASSAGE_SEGMENTATION_VERSION,
        ReadWebPageResult,
        WebPassageRecord,
    )

    doc_hash = "e" * 64
    web_ref = "web:prune99"
    filler1 = "Unrelated introduction filler text. " * 25
    filler2 = "Secondary packaging discussion filler. " * 25
    gold = "KEY BENCHMARK: RTX 5070 averages 95 FPS at 1440p Ultra with 245W draw."
    page = ReadWebPageResult(
        url="https://www.techpowerup.com/review/rtx-5070",
        final_url="https://www.techpowerup.com/review/rtx-5070",
        title="RTX 5070 Review",
        status=WebPageReadStatus.READABLE,
        content=f"{filler1}\n\n{filler2}\n\n{gold}",
        evidence_ref=web_ref,
        document_hash=doc_hash,
        segmentation_version=WEB_PASSAGE_SEGMENTATION_VERSION,
        total_passages=40,
        passages=[
            WebPassageRecord(
                passage_id="p2",
                evidence_ref=f"{web_ref}#p2",
                source_url="https://www.techpowerup.com/review/rtx-5070",
                document_hash=doc_hash,
                segmentation_version=WEB_PASSAGE_SEGMENTATION_VERSION,
                text=filler1,
                relevance_score=0.3,
            ),
            WebPassageRecord(
                passage_id="p10",
                evidence_ref=f"{web_ref}#p10",
                source_url="https://www.techpowerup.com/review/rtx-5070",
                document_hash=doc_hash,
                segmentation_version=WEB_PASSAGE_SEGMENTATION_VERSION,
                text=filler2,
                relevance_score=0.5,
            ),
            WebPassageRecord(
                passage_id="p38",
                evidence_ref=f"{web_ref}#p38",
                source_url="https://www.techpowerup.com/review/rtx-5070",
                document_hash=doc_hash,
                segmentation_version=WEB_PASSAGE_SEGMENTATION_VERSION,
                heading="Benchmarks > 1440p",
                text=gold,
                relevance_score=9.4,
            ),
        ],
    )
    tool_res = ToolResult(
        tool_call_id="w_prune",
        tool=ToolName.RESEARCH_HARDWARE,
        status="COMPLETED",
        input_hash="0" * 64,
        constraints_revision=0,
        result=ResearchResult(
            tool=ToolName.RESEARCH_HARDWARE,
            source_policy_version="test-v1",
            source_policy_hash="0" * 64,
            sections=[
                ResearchSection(
                    subjects=["RTX 5070"],
                    focus="PERFORMANCE",
                    query="RTX 5070 1440p FPS",
                    status=ResearchSourceStatus.READABLE,
                    official_source_status=OfficialSourceStatus.UNKNOWN,
                    results=[
                        SearchWebItem(
                            title="RTX 5070 Review",
                            url="https://www.techpowerup.com/review/rtx-5070",
                            snippet="RTX 5070 1440p FPS",
                        )
                    ],
                    pages=[page],
                )
            ],
        ),
        evidence_refs=[web_ref],
    )
    # Tight limit that cannot fit all 3 passages, forcing relevance-first pruning!
    projected_str = observation_json(tool_res, byte_limit=900)
    assert len(projected_str.encode("utf-8")) <= 900
    projected = json.loads(projected_str)
    src = projected["result"]["sections"][0]["sources"][0]
    assert "passages" in src and len(src["passages"]) == 1
    assert src["passages"][0]["ref"] == f"{web_ref}#p38"
    assert "95 FPS" in src["passages"][0]["text"]
    assert "content" not in src


@pytest.mark.asyncio
async def test_wrong_sku_readable_does_not_block_general_web_fallback_and_comparison_allowed() -> None:
    """Fix 4: A READABLE wrong-SKU page (RM750e for RM850e) in INDEPENDENT_REVIEW must NOT
    suppress GENERAL_WEB fallback, while a valid multi-SKU comparison mentioning RM850e IS accepted."""
    from ai_service.capabilities.assistant.react.web_retrieval import (
        page_matches_subjects,
    )

    # Valid comparison article mentioning BOTH requested subject and another SKU is NOT filtered!
    assert page_matches_subjects(
        ["Corsair RM850e"],
        "Corsair RM850e vs Corsair RM850x Comparison",
        "https://hwbusters.com/psus/corsair-rm850e-vs-rm850x",
        "Both Corsair RM850e and Corsair RM850x pass ATX 3.1 hold-up time tests.",
    )
    # Wrong SKU article (RM750e only, no RM850e) is rejected as non-aligned!
    assert not page_matches_subjects(
        ["Corsair RM850e"],
        "Corsair RM750e ATX 3.1 Review",
        "https://www.tomshardware.com/psus/corsair-rm750e-review",
        "The Corsair RM750e achieves 18ms hold-up time and low ripple.",
    )

    tiers_queried: list[bool] = []

    class _TieredSearch(WebSearchClient):
        async def search(self, query: WebSearchQuery) -> WebSearchResult:
            is_general = not query.target_domains
            tiers_queried.append(is_general)
            if not is_general:
                # INDEPENDENT_REVIEW only returns a wrong-SKU READABLE article (RM750e)!
                return WebSearchResult(
                    query=query.query,
                    category=query.category,
                    items=[
                        WebSearchItem(
                            title="Corsair RM750e ATX 3.1 PSU Review",
                            url="https://www.tomshardware.com/psus/corsair-rm750e-review",
                            snippet="Corsair RM750e ripple, hold-up time and noise test.",
                        )
                    ],
                    total_results=1,
                )
            # GENERAL_WEB returns the actual Corsair RM850e review!
            return WebSearchResult(
                query=query.query,
                category=query.category,
                items=[
                    WebSearchItem(
                        title="Corsair RM850e ATX 3.1 Review - Ripple & Noise",
                        url="https://hwbusters.com/psus/corsair-rm850e-atx-31-review",
                        snippet="Corsair RM850e ATX 3.1 ripple suppression, hold-up time and Cybenetics noise.",
                    )
                ],
                total_results=1,
            )

    class _TieredReader(WebPageReader):
        async def read(self, url: str) -> WebPageReadResult:
            if "rm750e" in url:
                return WebPageReadResult(
                    url=url,
                    final_url=url,
                    title="Corsair RM750e ATX 3.1 PSU Review",
                    status=WebPageReadStatus.READABLE,
                    content="# Corsair RM750e Review\n\nThe RM750e PSU delivers 19ms hold-up time and 15mV ripple with low fan noise across load tests.",
                    evidence_ref="web:rm750e",
                    extraction_status=WebExtractionStatus.CONTENT_ONLY,
                )
            return WebPageReadResult(
                url=url,
                final_url=url,
                title="Corsair RM850e ATX 3.1 Review",
                status=WebPageReadStatus.READABLE,
                content="# Corsair RM850e ATX 3.1 Review\n\n## Ripple & Hold-up Time\nThe Corsair RM850e delivers 21ms hold-up time, under 18mV 12V ripple, and Cybenetics A- noise rating.",
                evidence_ref="web:rm850e",
                extraction_status=WebExtractionStatus.CONTENT_ONLY,
            )

    args = ResearchHardwareArgs(
        subjects=["Corsair RM850e"],
        query="ATX 3.1 ripple hold up time noise review",
        source_preference="REVIEWS",
        max_sources=1,
    )
    res = await research_sources(
        ToolName.RESEARCH_HARDWARE,
        args,
        _TieredSearch(),
        _TieredReader(),
        policy=ResearchSourcePolicy(allow_general_fallback=True),
    )
    # GENERAL_WEB fallback MUST have been queried despite RM750e being READABLE!
    assert True in tiers_queried
    assert res.sections[0].pages[0].url == "https://hwbusters.com/psus/corsair-rm850e-atx-31-review"


@pytest.mark.asyncio
async def test_duckduckgo_bounded_retry_recovers_from_transient_throttle() -> None:
    """Fix 4: DuckDuckGoSearchAdapter performs bounded retry/backoff on HTTP 202/429
    throttling and fails cleanly after max_retries without infinite looping."""
    attempts = 0
    ok_html = """
    <html><body>
      <h2 class="result__title"><a class="result__a" href="https://rtings.com/cloud-iii">HyperX Cloud III Review</a></h2>
      <a class="result__snippet">Detailed sound and mic test.</a>
    </body></html>
    """

    def _recover_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(202, text="<html>challenge</html>")
        if attempts == 2:
            return httpx.Response(429, text="rate limited")
        return httpx.Response(200, text=ok_html)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_recover_handler)) as client:
        adapter = DuckDuckGoSearchAdapter(
            min_request_interval=0.0,
            client=client,
            max_pages=1,
            max_retries=2,
            retry_backoff_seconds=0.01,
        )
        res = await adapter.search(
            WebSearchQuery(query="HyperX Cloud III review", category=WebSearchCategory.REVIEWS, limit=5)
        )
    assert attempts == 3
    assert len(res.items) == 1
    assert res.note is None

    # Always 429 -> stops after max_retries + 1 = 3 attempts and returns WEB_SEARCH_UNAVAILABLE!
    fail_attempts = 0

    def _always_429(request: httpx.Request) -> httpx.Response:
        nonlocal fail_attempts
        fail_attempts += 1
        return httpx.Response(429, text="rate limited")

    async with httpx.AsyncClient(transport=httpx.MockTransport(_always_429)) as client:
        adapter2 = DuckDuckGoSearchAdapter(
            min_request_interval=0.0,
            client=client,
            max_pages=1,
            max_retries=2,
            retry_backoff_seconds=0.01,
        )
        res2 = await adapter2.search(
            WebSearchQuery(query="Keychron Q1 Max review", category=WebSearchCategory.REVIEWS, limit=5)
        )
    assert fail_attempts == 3
    assert res2.note == "WEB_SEARCH_UNAVAILABLE"


# ---------------------------------------------------------------------------
# Post-e3eef08 P0/P1 regression tests (P0 #1, P0 #2, P0 #3, P1 #4)
# ---------------------------------------------------------------------------


def test_p0_1_long_passage_matches_web_excerpt_limit_without_validation_error() -> None:
    """P0 #1: WebPassageRecord.text and WebExcerpt.quote share MAX_WEB_PASSAGE_CHARS (2000),
    so selecting any stored #pN passage ref never raises ValidationError on quote length."""
    from ai_service.capabilities.assistant.react.contracts import (
        MAX_WEB_PASSAGE_CHARS,
        WEB_PASSAGE_SEGMENTATION_VERSION,
        WebPassageRecord,
    )
    from ai_service.capabilities.assistant.react.web_research import (
        build_research_page_evidence,
    )

    # Create a large Markdown table (>2,500 chars) that previously produced a >2,000-char passage.
    rows = [
        f"| Game {i:02d} 1440p Ultra Benchmark Test | RTX 5070: {80 + i} FPS | RTX 4070 Super: {72 + i} FPS | Delta +{i}% |"
        for i in range(40)
    ]
    long_doc = "# RTX 5070 1440p Gaming Benchmarks\n\n" + "\n".join(rows)
    assert len(long_doc) > 3_500

    raw = WebPageReadResult(
        url="https://www.techpowerup.com/review/rtx-5070-long-table",
        final_url="https://www.techpowerup.com/review/rtx-5070-long-table",
        title="RTX 5070 1440p Gaming Benchmarks",
        status=WebPageReadStatus.READABLE,
        content_hash="f" * 64,
        content=long_doc,
        evidence_ref="web:longtable1",
        document_hash="f" * 64,
    )
    page, covered, relevant = build_research_page_evidence(
        raw.url,
        raw,
        query="RTX 5070 1440p gaming benchmarks FPS",
        subjects=["RTX 5070"],
    )
    assert covered == {"RTX 5070"}
    assert relevant is True
    assert page.passages
    assert all(len(p.text) <= MAX_WEB_PASSAGE_CHARS for p in page.passages)
    assert page.segmentation_version == WEB_PASSAGE_SEGMENTATION_VERSION

    # Also verify WebPassageRecord itself enforces the unified 2,000-char limit.
    with pytest.raises(ValidationError):
        WebPassageRecord(
            passage_id="p1",
            evidence_ref="web:longtable1#p1",
            source_url=raw.url,
            document_hash="f" * 64,
            segmentation_version=WEB_PASSAGE_SEGMENTATION_VERSION,
            text="x" * (MAX_WEB_PASSAGE_CHARS + 1),
        )

    # Selecting every stored passage via derive_final_action must succeed cleanly.
    record = ToolRecord(
        call=ToolCall(call_id="r1", name=ToolName.RESEARCH_HARDWARE, arguments={"subjects": ["RTX 5070"]}),
        result=ToolResult(
            tool_call_id="r1",
            tool=ToolName.RESEARCH_HARDWARE,
            status="COMPLETED",
            input_hash="0" * 64,
            constraints_revision=0,
            result=ResearchResult(
                tool=ToolName.RESEARCH_HARDWARE,
                source_policy_version="test-v1",
                source_policy_hash="0" * 64,
                sections=[
                    ResearchSection(
                        subjects=["RTX 5070"],
                        focus="PERFORMANCE",
                        query="RTX 5070 1440p gaming benchmarks",
                        status=ResearchSourceStatus.READABLE,
                        official_source_status=OfficialSourceStatus.UNKNOWN,
                        results=[
                            SearchWebItem(
                                title="RTX 5070 1440p Gaming Benchmarks",
                                url=raw.url,
                                snippet="1440p benchmarks",
                            )
                        ],
                        pages=[page],
                    )
                ],
            ),
            evidence_refs=[page.evidence_ref],
        ),
        origin_run_id=uuid4(),
    )
    submission = SubmitResults(
        results=[
            ResultSelection(
                task_index=0,
                text="RTX 5070 đạt hiệu năng 1440p tốt hơn RTX 4070 Super.",
                evidence_refs=[p.evidence_ref for p in page.passages[:3]],
                supporting_tool_call_ids=["r1"],
            )
        ]
    )
    action = derive_final_action(submission, [record])
    assert action.answer.web_excerpts
    assert all(len(e.quote) <= MAX_WEB_PASSAGE_CHARS for e in action.answer.web_excerpts)


@pytest.mark.asyncio
async def test_p0_2_official_tier_does_not_exhaust_independent_review_quota() -> None:
    """P0 #2: max_sources is enforced per-tier, so 1 sufficient OFFICIAL page must NEVER
    prevent INDEPENDENT_REVIEW from fetching its own max_sources=1 review page."""

    class _DualTierSearch(WebSearchClient):
        async def search(self, query: WebSearchQuery) -> WebSearchResult:
            domains = query.target_domains or []
            if "corsair.com" in domains:
                return WebSearchResult(
                    query=query.query,
                    category=query.category,
                    items=[
                        WebSearchItem(
                            title="Corsair RM850x Official Specifications",
                            url="https://www.corsair.com/rm850x-specs",
                            snippet="Corsair RM850x official ATX 3.1 PSU specifications and wattage.",
                        )
                    ],
                )
            if any("hwbusters.com" in d or "techpowerup.com" in d for d in domains):
                return WebSearchResult(
                    query=query.query,
                    category=query.category,
                    items=[
                        WebSearchItem(
                            title="Corsair RM850x PSU Quality Review - HWBusters",
                            url="https://hwbusters.com/psus/corsair-rm850x-review/",
                            snippet="Corsair RM850x ripple, transient response, noise, efficiency review.",
                        )
                    ],
                )
            return WebSearchResult(query=query.query, category=query.category, items=[])

    class _DualTierReader(WebPageReader):
        def __init__(self) -> None:
            self.urls: list[str] = []

        async def read(self, url: str) -> WebPageReadResult:
            self.urls.append(url)
            if "corsair.com" in url:
                body = "Corsair RM850x official specifications: 850W ATX 3.1, 80 Plus Gold, zero RPM fan mode."
                title = "Corsair RM850x Official Specifications"
            else:
                body = (
                    "Corsair RM850x independent PSU quality review: ripple stays under 20mV on 12V rail, "
                    "transient response passes ATX 3.1, Cybenetics A- noise rating, OCP/OTP protection verified."
                )
                title = "Corsair RM850x PSU Quality Review"
            h = "a" * 64 if "corsair.com" in url else "b" * 64
            return WebPageReadResult(
                url=url,
                final_url=url,
                title=title,
                status=WebPageReadStatus.READABLE,
                content_hash=h,
                content=body,
                evidence_ref=f"web:{h[:16]}",
                document_hash=h,
            )

    reader = _DualTierReader()
    res = await research_sources(
        ToolName.RESEARCH_HARDWARE,
        ResearchHardwareArgs(
            subjects=["Corsair RM850x"],
            focus=HardwareResearchFocus.PSU_QUALITY,
            max_sources=1,
        ),
        _DualTierSearch(),
        reader,
        policy=ResearchSourcePolicy(allow_general_fallback=False),
    )
    section = res.sections[0]
    assert "https://www.corsair.com/rm850x-specs" in reader.urls
    assert "https://hwbusters.com/psus/corsair-rm850x-review/" in reader.urls
    step_map = {step.tier: step.status for step in section.search_steps}
    assert step_map[SourceTier.OFFICIAL] == ResearchSourceStatus.READABLE
    assert step_map[SourceTier.INDEPENDENT_REVIEW] == ResearchSourceStatus.READABLE
    kept_urls = {p.url for p in section.pages}
    assert "https://www.corsair.com/rm850x-specs" in kept_urls
    assert "https://hwbusters.com/psus/corsair-rm850x-review/" in kept_urls


def test_p0_3_legacy_page_without_passages_rejects_passage_ref_and_omits_projection_refs() -> None:
    """P0 #3: Legacy ReadWebPageResult without stored WebPassageRecord must NOT be re-chunked;
    #pN refs are explicitly rejected, projection omits passage_refs, and verbatim quotes still work."""
    from ai_service.capabilities.assistant.react.contracts import (
        CompletionRequirement,
        ReadWebPageResult,
        WebExcerpt,
    )
    from ai_service.capabilities.assistant.react.tools import (
        AnswerValidationError,
        validate_answer,
    )
    from ai_service.infrastructure.providers.tool_projection import observation_json

    base_ref = "web:legacy001"
    legacy_content = "Legacy cached article: Corsair RM850x has 15mV 12V ripple under full load."
    legacy_page = ReadWebPageResult(
        url="https://hwbusters.com/psus/rm850x-legacy",
        final_url="https://hwbusters.com/psus/rm850x-legacy",
        title="Legacy RM850x Review",
        status=WebPageReadStatus.READABLE,
        content_hash="e" * 64,
        content=legacy_content,
        evidence_ref=base_ref,
        # Intentionally NO passages & NO segmentation_version (legacy checkpoint).
    )
    record = ToolRecord(
        call=ToolCall(call_id="r_leg", name=ToolName.RESEARCH_HARDWARE, arguments={"subjects": ["Corsair RM850x"]}),
        result=ToolResult(
            tool_call_id="r_leg",
            tool=ToolName.RESEARCH_HARDWARE,
            status="COMPLETED",
            input_hash="0" * 64,
            constraints_revision=0,
            result=ResearchResult(
                tool=ToolName.RESEARCH_HARDWARE,
                source_policy_version="legacy-v0",
                source_policy_hash="0" * 64,
                sections=[
                    ResearchSection(
                        subjects=["Corsair RM850x"],
                        focus="PSU_QUALITY",
                        query="Corsair RM850x ripple",
                        status=ResearchSourceStatus.READABLE,
                        official_source_status=OfficialSourceStatus.UNKNOWN,
                        results=[
                            SearchWebItem(
                                title="Legacy RM850x Review",
                                url=legacy_page.url,
                                snippet="Legacy snippet",
                            )
                        ],
                        pages=[legacy_page],
                    )
                ],
            ),
            evidence_refs=[base_ref],
        ),
        origin_run_id=uuid4(),
    )

    # 1. Tool projection must NOT fabricate passage_refs for legacy pages.
    projected = json.loads(observation_json(record.result, 12_000))
    source_proj = projected["result"]["sections"][0]["sources"][0]
    assert "passage_refs" not in source_proj
    assert source_proj["content"] == legacy_content

    # 2. Selecting #p1 on a legacy page MUST raise an explicit error (no re-chunking!).
    bad_sub = SubmitResults(
        results=[
            ResultSelection(
                task_index=0,
                text="RM850x has 15mV ripple.",
                evidence_refs=[f"{base_ref}#p1"],
                supporting_tool_call_ids=["r_leg"],
            )
        ]
    )
    with pytest.raises(ValueError, match="Legacy web page lacks immutable passage records"):
        derive_final_action(bad_sub, [record])

    # 3. Missing-evidence hint from validate_answer must NOT suggest #p1 for legacy pages.
    with pytest.raises(AnswerValidationError) as exc_info:
        validate_answer(
            AnswerCandidate(
                text="RM850x has 15mV ripple.",
                evidence_refs=[base_ref],
            ),
            [record.result],
            context(),
            [CompletionRequirement(kind="ANSWER")],
        )
    assert "#p1" not in " ".join(exc_info.value.missing_fields or [])
    assert "submit_result.quotes" in (exc_info.value.missing_fields or [])

    # 4. Verbatim quote citation still passes cleanly for legacy pages.
    good_sub = SubmitResults(
        results=[
            ResultSelection(
                task_index=0,
                text="Corsair RM850x has 15mV 12V ripple under full load.",
                evidence_refs=[base_ref],
                supporting_tool_call_ids=["r_leg"],
                web_excerpts=[
                    WebExcerpt(
                        evidence_ref=base_ref,
                        quote="Corsair RM850x has 15mV 12V ripple under full load.",
                    )
                ],
            )
        ]
    )
    action = derive_final_action(good_sub, [record])
    assert action.answer.evidence_refs == [base_ref]
    assert len(action.answer.web_excerpts) == 1


@pytest.mark.asyncio
async def test_p1_4_multiproduct_coverage_and_no_domain_only_bypass() -> None:
    """P1 #4: (a) Multi-product research must NOT stop early when only 1 of 2 subjects is covered;
    (b) OFFICIAL domain pages for a wrong SKU must NOT bypass subject_aligned."""

    # --- (a) Multi-product coverage: INDEPENDENT_REVIEW only covers RTX 5070 -> must run GENERAL_WEB for RTX 4070 Super ---
    class _PartialCompareSearch(WebSearchClient):
        def __init__(self) -> None:
            self.tiers_seen: list[list[str]] = []

        async def search(self, query: WebSearchQuery) -> WebSearchResult:
            domains = list(query.target_domains or [])
            self.tiers_seen.append(domains)
            if domains:
                # Review tier only has an RTX 5070 article (missing RTX 4070 Super!)
                return WebSearchResult(
                    query=query.query,
                    category=query.category,
                    items=[
                        WebSearchItem(
                            title="RTX 5070 1440p Gaming Benchmark Review",
                            url="https://www.techpowerup.com/review/rtx-5070-only",
                            snippet="RTX 5070 1440p gaming performance review.",
                        )
                    ],
                )
            # GENERAL_WEB provides the missing RTX 4070 Super benchmark!
            return WebSearchResult(
                query=query.query,
                category=query.category,
                items=[
                    WebSearchItem(
                        title="RTX 5070 vs RTX 4070 Super 1440p Benchmark Comparison",
                        url="https://www.pcgamer.com/rtx-5070-vs-rtx-4070-super-1440p",
                        snippet="Direct 1440p gaming performance comparison between RTX 5070 and RTX 4070 Super.",
                    )
                ],
            )

    class _PartialCompareReader(WebPageReader):
        async def read(self, url: str) -> WebPageReadResult:
            if "rtx-5070-only" in url:
                body = "RTX 5070 1440p gaming performance averages 95 FPS across 20 games."
                title = "RTX 5070 1440p Gaming Benchmark Review"
                h = "1" * 64
            else:
                body = (
                    "RTX 5070 vs RTX 4070 Super 1440p gaming comparison: RTX 5070 averages 95 FPS "
                    "while RTX 4070 Super averages 87 FPS at 1440p Ultra."
                )
                title = "RTX 5070 vs RTX 4070 Super 1440p Comparison"
                h = "2" * 64
            return WebPageReadResult(
                url=url,
                final_url=url,
                title=title,
                status=WebPageReadStatus.READABLE,
                content_hash=h,
                content=body,
                evidence_ref=f"web:{h[:16]}",
                document_hash=h,
            )

    cmp_search = _PartialCompareSearch()
    res = await research_sources(
        ToolName.RESEARCH_HARDWARE,
        ResearchHardwareArgs(
            subjects=["RTX 5070", "RTX 4070 Super"],
            query="1440p gaming performance comparison",
            focus=HardwareResearchFocus.PERFORMANCE,
            source_preference="REVIEWS",
            max_sources=1,
        ),
        cmp_search,
        _PartialCompareReader(),
        policy=ResearchSourcePolicy(allow_general_fallback=True),
    )
    section = res.sections[0]
    tiers = [step.tier for step in section.search_steps]
    assert SourceTier.GENERAL_WEB in tiers, "Must fall back to GENERAL_WEB when second subject is uncovered"
    assert any("rtx-4070-super" in p.url for p in section.pages)

    # --- (b) Wrong SKU on OFFICIAL domain must NOT bypass subject_aligned ---
    class _WrongSkuOfficialSearch(WebSearchClient):
        async def search(self, query: WebSearchQuery) -> WebSearchResult:
            domains = list(query.target_domains or [])
            if "corsair.com" in domains:
                return WebSearchResult(
                    query=query.query,
                    category=query.category,
                    items=[
                        WebSearchItem(
                            title="Corsair RM750e Official Specifications",
                            url="https://www.corsair.com/p/rm750e",
                            snippet="Corsair RM750e 750W ATX 3.1 power supply specifications.",
                        )
                    ],
                )
            return WebSearchResult(
                query=query.query,
                category=query.category,
                items=[
                    WebSearchItem(
                        title="Corsair RM850e Official Spec Breakdown",
                        url="https://www.tomshardware.com/corsair-rm850e-specs",
                        snippet="Corsair RM850e 850W PSU full specifications.",
                    )
                ],
            )

    class _WrongSkuOfficialReader(WebPageReader):
        async def read(self, url: str) -> WebPageReadResult:
            if "rm750e" in url:
                body = "Corsair RM750e is a 750W fully modular ATX 3.1 PSU."
                title = "Corsair RM750e Official Specifications"
                h = "3" * 64
            else:
                body = "Corsair RM850e official specifications: 850W ATX 3.1 PSU, 140mm dimensions, 12V-2x6 cable."
                title = "Corsair RM850e Official Spec Breakdown"
                h = "4" * 64
            return WebPageReadResult(
                url=url,
                final_url=url,
                title=title,
                status=WebPageReadStatus.READABLE,
                content_hash=h,
                content=body,
                evidence_ref=f"web:{h[:16]}",
                document_hash=h,
            )

    res_sku = await research_sources(
        ToolName.RESEARCH_HARDWARE,
        ResearchHardwareArgs(
            subjects=["Corsair RM850e"],
            focus=HardwareResearchFocus.OFFICIAL_SPECS,
            max_sources=1,
        ),
        _WrongSkuOfficialSearch(),
        _WrongSkuOfficialReader(),
        policy=ResearchSourcePolicy(allow_general_fallback=True),
    )
    sku_section = res_sku.sections[0]
    # Wrong-SKU OFFICIAL page (RM750e) must NOT short-circuit; research continues to INDEPENDENT_REVIEW.
    assert SourceTier.INDEPENDENT_REVIEW in [step.tier for step in sku_section.search_steps]
    # The subject-aligned RM850e page must rank ahead of the wrong-SKU RM750e official page!
    assert sku_section.pages[0].url == "https://www.tomshardware.com/corsair-rm850e-specs"


@pytest.mark.asyncio
async def test_safe_network_backend_sequential_fallback_all_fail_timeout_and_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live E2E P0 fix: SafeAsyncNetworkBackend tries verified public IPs sequentially,
    catches (OSError, httpcore.ConnectError, httpcore.ConnectTimeout), preserves total
    connection timeout and cancellation, and never re-resolves DNS or falls back to
    unverified hostnames."""
    import httpcore

    from ai_service.infrastructure.search import http_safety as safety_mod

    resolve_calls = 0
    attempted: list[tuple[str, float | None]] = []
    now = [100.0]

    def _fake_monotonic() -> float:
        return now[0]

    async def _fake_resolve(hostname: str, port: int) -> list[str]:
        nonlocal resolve_calls
        resolve_calls += 1
        if hostname == "dualstack.example":
            return ["2606:4700::6812:1f29", "104.18.31.41"]
        if hostname == "allfail.example":
            return ["2606:4700::1", "104.18.31.42"]
        if hostname == "timeout.example":
            return ["2606:4700::1", "2606:4700::2", "104.18.31.43"]
        if hostname == "cancel.example":
            return ["2606:4700::1", "104.18.31.44"]
        raise AssertionError(f"Unexpected host: {hostname}")

    async def _fake_super_connect(
        self: Any,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Any = None,
    ) -> Any:
        attempted.append((host, timeout))
        if host == "2606:4700::6812:1f29":
            now[0] += 1.0
            raise httpcore.ConnectError("IPv6 unreachable")
        if host == "104.18.31.41":
            return {"connected_ip": host, "port": port}
        if host == "2606:4700::1":
            # Used for allfail, timeout, and cancel scenarios via sentinel port.
            if port == 444:
                raise asyncio.CancelledError()
            if port == 445:
                # Simulate exhausting the entire 4.0s total deadline during attempt 1.
                now[0] += 4.5
                raise httpcore.ConnectTimeout("IPv6 timed out")
            raise OSError("IPv6 OS error")
        if host == "104.18.31.42":
            raise httpcore.ConnectError("IPv4 also refused")
        raise AssertionError(f"Should not have attempted {host}:{port}")

    monkeypatch.setattr(safety_mod.time, "monotonic", _fake_monotonic)
    monkeypatch.setattr(safety_mod, "resolve_verified_public_ips", _fake_resolve)
    monkeypatch.setattr(httpcore.AnyIOBackend, "connect_tcp", _fake_super_connect)

    backend = safety_mod.SafeAsyncNetworkBackend()

    # 1. IPv6 fail (httpcore.ConnectError) -> IPv4 success; single DNS resolve; total timeout shared.
    stream = await backend.connect_tcp("dualstack.example", 443, timeout=10.0)
    assert stream == {"connected_ip": "104.18.31.41", "port": 443}
    assert resolve_calls == 1
    assert [ip for ip, _ in attempted] == ["2606:4700::6812:1f29", "104.18.31.41"]
    assert attempted[0][1] == pytest.approx(5.0)
    assert attempted[1][1] == pytest.approx(9.0)
    assert backend.connect_successes == 1
    assert backend.connect_failures == 0
    assert backend.ipv6_to_ipv4_fallbacks == 1

    # 2. All IPs fail -> tries every verified IP once, raises last ConnectError, increments failures.
    attempted.clear()
    with pytest.raises(httpcore.ConnectError, match="IPv4 also refused"):
        await backend.connect_tcp("allfail.example", 443, timeout=10.0)
    assert [ip for ip, _ in attempted] == ["2606:4700::1", "104.18.31.42"]
    assert backend.connect_failures == 1

    # 3. Total connection timeout preserved -> once deadline is exceeded, remaining IPs are NOT tried.
    attempted.clear()
    with pytest.raises(httpcore.ConnectTimeout):
        await backend.connect_tcp("timeout.example", 445, timeout=4.0)
    assert [ip for ip, _ in attempted] == ["2606:4700::1"]
    assert attempted[0][1] == pytest.approx(4.0 / 3.0)
    assert backend.connect_failures == 2

    # 4. Cancellation propagates immediately without falling back to the next IP.
    attempted.clear()
    with pytest.raises(asyncio.CancelledError):
        await backend.connect_tcp("cancel.example", 444, timeout=10.0)
    assert [ip for ip, _ in attempted] == ["2606:4700::1"]
