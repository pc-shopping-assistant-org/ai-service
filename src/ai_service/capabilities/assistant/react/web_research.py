"""Bounded search/read workflows. Readability is not benchmark verification."""

import asyncio
import logging
from dataclasses import dataclass
from urllib.parse import urlsplit

from ai_service.application.call_attempts import AttemptRejected
from ai_service.application.ports.hardware import ComponentCategory
from ai_service.application.ports.web_search import (
    WebPageReader,
    WebPageReadStatus,
    WebSearchCategory,
    WebSearchClient,
    WebSearchFailure,
    WebSearchQuery,
)
from ai_service.application.ports.web_search import (
    WebPageReadResult as PortWebPageReadResult,
)
from ai_service.capabilities.assistant.provenance import canonical_hash
from ai_service.capabilities.assistant.requirements.build import verify_receipt
from ai_service.capabilities.web_search.presets import (
    HARDWARE_SEARCH_FOCUS,
    WebSearchPresets,
)
from ai_service.capabilities.web_search.research_contracts import (
    MAX_CONCURRENT_WEB_READS,
    MAX_PAGES_PER_RESEARCH_CALL,
    MAX_PER_HOST_WEB_READS,
    MAX_RESEARCH_SEARCH_RESULTS,
    MAX_RESEARCH_SOURCE_TIERS,
    MAX_RESEARCH_SOURCES,
    RESEARCH_STORED_SNIPPET_CHARS,
    BenchmarkCondition,
    HardwareResearchFocus,
    ResearchCompatibilityArgs,
    ResearchDriverArgs,
    ResearchHardwareArgs,
    ResearchMode,
    ResearchPCBuildArgs,
    ResearchSourceStatus,
    ResearchWorkloadArgs,
    WorkloadBenchmarkKind,
)
from ai_service.capabilities.web_search.source_policy import (
    OfficialSourceStatus,
    ResearchSourcePolicy,
    SourceTier,
    normalized,
    within_domains,
)

from .contracts import (
    WEB_PASSAGE_SEGMENTATION_VERSION,
    BuildResult,
    ReadWebPageArgs,
    ReadWebPageResult,
    ResearchResult,
    ResearchSearchStep,
    ResearchSection,
    SearchWebItem,
    ToolContext,
    ToolError,
    ToolName,
    WebFactEvidence,
    WebPassageRecord,
)
from .web_retrieval import (
    MAX_LEDGER_PASSAGE_TOTAL_CHARS,
    MAX_LEDGER_PASSAGES_PER_PAGE,
    matched_subjects,
    page_has_query_relevance,
    rank_search_candidates,
    segment_web_passages,
    select_relevant_passages,
)

logger = logging.getLogger(__name__)

COMPONENT_RESEARCH_FOCUS: dict[ComponentCategory, HardwareResearchFocus] = {
    ComponentCategory.CPU: HardwareResearchFocus.PERFORMANCE,
    ComponentCategory.GPU: HardwareResearchFocus.PERFORMANCE,
    ComponentCategory.MAINBOARD: HardwareResearchFocus.MOTHERBOARD,
    ComponentCategory.RAM: HardwareResearchFocus.MEMORY,
    ComponentCategory.STORAGE: HardwareResearchFocus.STORAGE,
    ComponentCategory.PSU: HardwareResearchFocus.PSU_QUALITY,
    ComponentCategory.COOLER: HardwareResearchFocus.THERMAL_NOISE,
    ComponentCategory.CASE: HardwareResearchFocus.CASE_AIRFLOW,
}

WORKLOAD_RESEARCH_FOCUS = {
    WorkloadBenchmarkKind.GAMING: HardwareResearchFocus.PERFORMANCE,
    WorkloadBenchmarkKind.PRODUCTIVITY: HardwareResearchFocus.PRODUCTIVITY,
}

type ResearchArgs = (
    ResearchHardwareArgs
    | ResearchCompatibilityArgs
    | ResearchWorkloadArgs
    | ResearchPCBuildArgs
    | ResearchDriverArgs
)


class PageOffsetError(ValueError):
    pass


class ResearchArgumentsError(ValueError):
    pass


class ResearchPrerequisiteError(ValueError):
    pass


def research_build_subjects(
    args: ResearchPCBuildArgs, context: ToolContext, builds: list[BuildResult]
) -> tuple[dict[ComponentCategory, str], str, dict[ComponentCategory, str | None]]:
    selected: BuildResult | None = None
    if args.build_ref is None:
        if context.saved_build is not None:
            return (
                {
                    part.slot: part.name
                    for part in context.saved_build.snapshot.parts
                    if isinstance(part.slot, ComponentCategory)
                },
                context.saved_build.evidence_ref,
                {},  # Saved names are immutable; never infer brand from today's catalog.
            )
        if len(builds) != 1:
            raise ResearchPrerequisiteError("Saved build is required")
        selected = builds[0]
    else:
        selected = next(
            (build for build in builds if build.build_ref == args.build_ref), None
        )
    if selected is None or selected.receipt.build is None:
        raise ResearchPrerequisiteError("Current build is required")
    report = verify_receipt(context.requirements, selected.receipt, context.catalog)
    if report is None or report != selected.satisfaction or not report.hard_satisfied:
        raise ResearchPrerequisiteError("Verified build is required")
    return (
        {slot: part.name for slot, part in selected.receipt.build.parts.items()},
        f"build:{selected.build_ref}",
        {slot: part.brand for slot, part in selected.receipt.build.parts.items()},
    )


@dataclass(frozen=True)
class ResearchRequest:
    subjects: list[str]
    focus: str
    query: WebSearchQuery
    max_sources: int
    brand: str | None = None
    official_subjects: list[str] | None = None
    review_focus: HardwareResearchFocus | None = None
    source_preference: str = "AUTO"


def web_page_passages(content: str | None) -> list[str]:
    """Deterministically segment canonical page content into verbatim substrings
    addressable by immutable '#p1', '#p2', ... (keeping headings, benchmark conditions,
    and Markdown tables intact)."""
    return [passage.text for passage in segment_web_passages(content)]


def build_research_page_evidence(
    url: str,
    page: PortWebPageReadResult,
    *,
    query: str,
    subjects: list[str],
) -> tuple[ReadWebPageResult, set[str], bool]:
    """Run full-document segmentation & BM25 ranking BEFORE truncating to Ledger size,
    storing ONLY immutable selected canonical passages to keep checkpoint footprint small.

    Returns `(ReadWebPageResult, covered_subjects, query_relevant)`.
    """
    full_content = page.content
    total_chars = len(full_content) if full_content is not None else None
    evidence_ref: str | None = None
    canonical_content: str | None = None
    passage_records: list[WebPassageRecord] = []
    total_passages: int | None = None
    segmentation_version: str | None = None
    covered: set[str] = set()
    query_relevant = False

    if page.status == WebPageReadStatus.READABLE and full_content:
        selected, total_passages = select_relevant_passages(
            full_content,
            query,
            subjects=subjects,
            top_k=MAX_LEDGER_PASSAGES_PER_PAGE,
            max_total_chars=MAX_LEDGER_PASSAGE_TOTAL_CHARS,
        )
        if selected:
            canonical_content = "\n\n".join(p.text for p in selected)[:16_000]
            segmentation_version = WEB_PASSAGE_SEGMENTATION_VERSION
            if page.evidence_ref:
                evidence_ref = "web:" + canonical_hash(
                    {
                        "source_ref": page.evidence_ref,
                        "segmentation_version": segmentation_version,
                        "passages": [[p.index, p.text] for p in selected],
                    }
                )
            for p in selected:
                pid = f"p{p.index}"
                passage_records.append(
                    WebPassageRecord(
                        passage_id=pid,
                        evidence_ref=f"{evidence_ref}#{pid}" if evidence_ref else pid,
                        source_url=page.final_url,
                        document_hash=page.document_hash,
                        segmentation_version=segmentation_version,
                        heading=p.heading[:300],
                        text=p.text,
                        relevance_score=round(p.score, 4),
                    )
                )
        covered = matched_subjects(
            subjects, page.title, page.final_url, canonical_content or full_content
        )
        query_relevant = page_has_query_relevance(
            canonical_content or full_content, query, subjects
        )

    result = ReadWebPageResult(
        url=url,
        final_url=page.final_url,
        title=page.title[:500] if page.title else None,
        status=page.status,
        content_hash=page.content_hash,
        content=canonical_content,
        evidence_ref=evidence_ref,
        offset=0,
        next_offset=None,
        total_chars=total_chars,
        extraction_status=page.extraction_status,
        document_hash=page.document_hash,
        segmentation_version=segmentation_version,
        total_passages=total_passages,
        passages=passage_records,
        facts=[
            WebFactEvidence(evidence_ref="fact:" + canonical_hash(fact), fact=fact)
            for fact in page.facts
        ],
    )
    return result, covered, query_relevant


async def read_page_evidence(
    reader: WebPageReader, args: ReadWebPageArgs
) -> ReadWebPageResult:
    page = await reader.read(args.url)
    content = page.content
    next_offset = None
    total_chars = len(content) if content is not None else None
    evidence_ref = None
    passage_records: list[WebPassageRecord] = []
    segmentation_version: str | None = None
    total_passages: int | None = None
    if page.status == WebPageReadStatus.READABLE and content:
        if args.offset >= len(content):
            raise PageOffsetError("WEB_PAGE_OFFSET_OUT_OF_RANGE")
        end = min(args.offset + args.max_chars, len(content))
        content = content[args.offset : end]
        next_offset = end if end < len(page.content or "") else None
        if page.evidence_ref:
            evidence_ref = "web:" + canonical_hash(
                {
                    "source_ref": page.evidence_ref,
                    "offset": args.offset,
                    "content": content,
                }
            )
        segmented = segment_web_passages(content)
        total_passages = len(segmented)
        segmentation_version = WEB_PASSAGE_SEGMENTATION_VERSION
        for p in segmented[:12]:
            pid = f"p{p.index}"
            passage_records.append(
                WebPassageRecord(
                    passage_id=pid,
                    evidence_ref=f"{evidence_ref}#{pid}" if evidence_ref else pid,
                    source_url=page.final_url,
                    document_hash=page.document_hash,
                    segmentation_version=segmentation_version,
                    heading=p.heading[:300],
                    text=p.text,
                    relevance_score=0.0,
                )
            )
    return ReadWebPageResult(
        url=args.url,
        final_url=page.final_url,
        title=page.title[:500] if page.title else None,
        status=page.status,
        content_hash=page.content_hash,
        content=content,
        evidence_ref=evidence_ref,
        offset=args.offset,
        next_offset=next_offset,
        total_chars=total_chars,
        extraction_status=page.extraction_status,
        document_hash=page.document_hash,
        segmentation_version=segmentation_version,
        total_passages=total_passages,
        passages=passage_records,
        facts=[
            WebFactEvidence(evidence_ref="fact:" + canonical_hash(fact), fact=fact)
            for fact in page.facts
        ],
    )


def hardware_request(
    args: ResearchHardwareArgs, brand: str | None = None
) -> ResearchRequest:
    subjects = list(args.subjects)
    effective_focus = (
        args.focus
        if args.source_preference == "OFFICIAL"
        and args.focus == HardwareResearchFocus.KNOWN_ISSUES
        else HardwareResearchFocus.OFFICIAL_SPECS
        if args.source_preference == "OFFICIAL"
        else args.focus
    )
    category = HARDWARE_SEARCH_FOCUS[effective_focus][0]
    subject_phrase = " vs ".join(subjects)
    user_query = args.query or args.question
    if user_query:
        # Avoid duplicating subject names when the model already included them in query.
        folded_q = normalized(user_query)
        missing_subjects = [
            s for s in subjects if normalized(s) and normalized(s) not in folded_q
        ]
        query = (
            f"{' vs '.join(missing_subjects)} {user_query}".strip()
            if missing_subjects
            else user_query.strip()
        )
    else:
        query = WebSearchPresets.research_hardware(subject_phrase, effective_focus, None)
    return ResearchRequest(
        subjects,
        effective_focus.value,
        WebSearchQuery(
            query=query, category=category, limit=MAX_RESEARCH_SEARCH_RESULTS
        ),
        args.max_sources,
        brand=brand,
        source_preference=args.source_preference,
    )


def research_requests(
    args: ResearchArgs,
    parts: dict[ComponentCategory, str],
    brands: dict[ComponentCategory, str | None],
) -> list[ResearchRequest]:
    if isinstance(args, ResearchHardwareArgs):
        return [hardware_request(args)]
    if isinstance(args, ResearchDriverArgs):
        query = " ".join(
            value
            for value in (
                WebSearchPresets.driver_and_software(
                    args.component_name, args.software_type, args.version
                ),
                args.operating_system,
            )
            if value
        )
        return [
            ResearchRequest(
                [args.component_name],
                WebSearchCategory.DRIVER_SOFTWARE.value,
                WebSearchQuery(
                    query=query,
                    category=WebSearchCategory.DRIVER_SOFTWARE,
                    limit=MAX_RESEARCH_SEARCH_RESULTS,
                ),
                args.max_sources,
            )
        ]
    if isinstance(args, ResearchCompatibilityArgs):
        query = WebSearchPresets.compatibility(args.part_a, args.part_b, args.concern)
        return [
            ResearchRequest(
                [args.part_a, args.part_b],
                WebSearchCategory.COMPATIBILITY.value,
                WebSearchQuery(
                    query=query,
                    category=WebSearchCategory.COMPATIBILITY,
                    limit=MAX_RESEARCH_SEARCH_RESULTS,
                ),
                args.max_sources,
            )
        ]
    if isinstance(args, ResearchWorkloadArgs):
        review_focus = WORKLOAD_RESEARCH_FOCUS[args.benchmark_kind]
        keywords = (
            WebSearchPresets.game_requirements(args.workload)
            if args.mode == ResearchMode.REQUIREMENTS
            else HARDWARE_SEARCH_FOCUS[review_focus][1]
        )
        query = " ".join(
            value
            for value in (
                None if args.mode == ResearchMode.REQUIREMENTS else args.workload,
                *args.hardware,
                keywords,
                args.resolution,
                args.preset,
                f"upscaling {args.upscaling}" if args.upscaling else None,
            )
            if value
        )
        category = (
            WebSearchCategory.GAME_REQUIREMENTS
            if args.mode == ResearchMode.REQUIREMENTS
            else WebSearchCategory.REVIEWS
        )
        return [
            ResearchRequest(
                [args.workload, *args.hardware],
                args.mode.value,
                WebSearchQuery(
                    query=query, category=category, limit=MAX_RESEARCH_SEARCH_RESULTS
                ),
                args.max_sources,
                official_subjects=[args.workload],
                review_focus=review_focus
                if args.mode == ResearchMode.BENCHMARK
                else None,
            )
        ]
    selected = args.slots or list(parts)
    if not selected or not set(selected) <= set(parts):
        raise ResearchArgumentsError("Research slots must exist in the selected build")
    return [
        hardware_request(
            ResearchHardwareArgs(
                model=parts[slot],
                focus=COMPONENT_RESEARCH_FOCUS[slot],
                question=args.question,
                max_sources=1,
            ),
            brand=brands.get(slot),
        )
        for slot in selected
    ]


def source_plan(
    request: ResearchRequest,
    policy: ResearchSourcePolicy,
) -> tuple[OfficialSourceStatus, list[tuple[SourceTier, WebSearchQuery]]]:
    subjects = request.official_subjects or request.subjects
    is_requirements = request.focus == ResearchMode.REQUIREMENTS.value
    is_driver = request.focus == WebSearchCategory.DRIVER_SOFTWARE.value
    resolved = [
        policy.publisher_domains(subject)
        if is_requirements
        else policy.official_domains(subject, request.brand)
        for subject in subjects
    ]
    official_domains = list(
        dict.fromkeys(domain for group in resolved for domain in group)
    )
    status = (
        OfficialSourceStatus.RESOLVED
        if all(resolved)
        else OfficialSourceStatus.PARTIAL
        if any(resolved)
        else OfficialSourceStatus.UNKNOWN
    )
    stages = []
    if official_domains and request.source_preference != "REVIEWS":
        official_query = (
            " ".join(filter(None, [request.brand, *subjects]))
            + " official product specifications support"
        )
        if request.focus in {
            WebSearchCategory.COMPATIBILITY.value,
            ResearchMode.REQUIREMENTS.value,
            HardwareResearchFocus.KNOWN_ISSUES.value,
            HardwareResearchFocus.OFFICIAL_SPECS.value,
            WebSearchCategory.DRIVER_SOFTWARE.value,
        }:
            official_query = request.query.query
        stages.append(
            (
                SourceTier.OFFICIAL,
                request.query.model_copy(
                    update={
                        "query": official_query,
                        "category": request.query.category
                        if is_requirements or is_driver
                        else WebSearchCategory.VENDOR_SPECS,
                        "target_domains": official_domains,
                    }
                ),
            )
        )
    if request.source_preference == "OFFICIAL":
        if policy.allow_general_fallback and not official_domains:
            stages.append((SourceTier.GENERAL_WEB, request.query))
        return status, stages
    if is_driver:
        if policy.allow_general_fallback:
            stages.append((SourceTier.GENERAL_WEB, request.query))
        return status, stages
    if is_requirements:
        if policy.requirement_stores:
            stages.append(
                (
                    SourceTier.STORE_LISTING,
                    request.query.model_copy(
                        update={
                            "target_domains": policy.requirement_stores,
                        }
                    ),
                )
            )
        if policy.allow_general_fallback:
            stages.append((SourceTier.GENERAL_WEB, request.query))
        return status, stages
    review_domains = policy.review_domains(request.review_focus or request.focus)
    if review_domains:
        stages.append(
            (
                SourceTier.INDEPENDENT_REVIEW,
                request.query.model_copy(
                    update={
                        "target_domains": review_domains,
                    }
                ),
            )
        )
    if policy.allow_general_fallback:
        stages.append((SourceTier.GENERAL_WEB, request.query))
    return status, stages


def _subjects_covered(
    required: set[str], covered: set[str], extra: set[str] | None = None
) -> bool:
    if not required:
        return True
    return required.issubset(covered | (extra or set()))


def _per_subject_query(subject: str, request: ResearchRequest) -> str:
    """Build a focused query for one uncovered subject without sibling subject tokens."""
    other_tokens: set[str] = set()
    subj_tokens = set(normalized(subject).split())
    for sibling in request.subjects:
        if sibling != subject:
            other_tokens.update(normalized(sibling).split())
    other_only = other_tokens - subj_tokens
    kept_words = [
        word
        for word in request.query.query.split()
        if normalized(word) not in other_only and normalized(word) != "vs"
    ]
    remainder = " ".join(kept_words).strip()
    if normalized(subject) in normalized(remainder):
        return remainder
    return f"{subject} {remainder}".strip() if remainder else f"{subject} review"


def _record_page_coverage(
    page: ReadWebPageResult,
    tier: SourceTier,
    page_covered: set[str],
    ordered_subjects: list[str],
    page_subjects: dict[str, list[str]],
    page_tiers: dict[str, str],
    subject_tiers: dict[str, list[str]],
) -> None:
    if page.status != WebPageReadStatus.READABLE or not page.evidence_ref:
        return
    ordered = [s for s in ordered_subjects if s in page_covered]
    page_tiers.setdefault(page.evidence_ref, tier.value)
    existing = page_subjects.get(page.evidence_ref, [])
    merged = list(dict.fromkeys([*existing, *ordered]))
    page_subjects[page.evidence_ref] = merged
    for subj in ordered:
        tiers_for_subj = subject_tiers.setdefault(subj, [])
        if tier.value not in tiers_for_subj:
            tiers_for_subj.append(tier.value)


async def research_sources(
    name: ToolName,
    args: ResearchArgs,
    search: WebSearchClient,
    reader: WebPageReader,
    *,
    parts: dict[ComponentCategory, str] | None = None,
    build_source_ref: str | None = None,
    brands: dict[ComponentCategory, str | None] | None = None,
    policy: ResearchSourcePolicy | None = None,
) -> ResearchResult:
    policy = policy or ResearchSourcePolicy()
    sections = []
    # Reuse one fetched raw page (and deduplicate in-flight tasks) across requests in this call,
    # while running full-document passage ranking per request without 16k prefix clipping.
    raw_pages: dict[str, PortWebPageReadResult] = {}
    in_flight: dict[str, asyncio.Task[PortWebPageReadResult]] = {}
    global_sem = asyncio.Semaphore(MAX_CONCURRENT_WEB_READS)
    host_sems: dict[str, asyncio.Semaphore] = {}
    pages_fetched_count = 0

    async def _read_bounded(url: str) -> PortWebPageReadResult:
        nonlocal pages_fetched_count
        if url in raw_pages:
            return raw_pages[url]
        existing = in_flight.get(url)
        if existing is not None:
            return await existing
        host = (urlsplit(url).hostname or "").casefold()
        host_sem = host_sems.setdefault(host, asyncio.Semaphore(MAX_PER_HOST_WEB_READS))

        async def _do_read() -> PortWebPageReadResult:
            nonlocal pages_fetched_count
            async with global_sem, host_sem:
                if url in raw_pages:
                    return raw_pages[url]
                pages_fetched_count += 1
                res = await reader.read(url)
                raw_pages[url] = res
                return res

        task = asyncio.create_task(_do_read())
        in_flight[url] = task
        try:
            return await task
        finally:
            if in_flight.get(url) is task:
                in_flight.pop(url, None)

    for request in research_requests(args, parts or {}, brands or {}):
        official_status, stages = source_plan(request, policy)
        results = []
        seen_urls: set[str] = set()
        sufficient_pages: list[ReadWebPageResult] = []
        subject_aligned_urls: set[str] = set()
        covered_subjects: set[str] = set()
        subject_tiers: dict[str, list[str]] = {}
        page_subjects: dict[str, list[str]] = {}
        page_tiers: dict[str, str] = {}
        fallback_readable_pages: list[ReadWebPageResult] = []
        unreadable_seen: list[ReadWebPageResult] = []
        all_stage_pages: list[ReadWebPageResult] = []
        steps = []
        required_subjects = set(request.subjects)
        single_authority_focus = (
            name == ToolName.RESEARCH_DRIVER
            or request.focus
            in {
                HardwareResearchFocus.OFFICIAL_SPECS.value,
                ResearchMode.REQUIREMENTS.value,
            }
        )

        for tier, query in stages:
            # Never skip GENERAL_WEB fallback merely because an earlier tier had a READABLE
            # page (wrong SKU, shallow blurb, or missing one product in multi-product research).
            if (
                tier == SourceTier.GENERAL_WEB
                and _subjects_covered(required_subjects, covered_subjects)
                and (
                    len(sufficient_pages) >= request.max_sources
                    or (single_authority_focus and len(sufficient_pages) >= 1)
                )
            ):
                continue
            found = await search.search(query)
            candidates = [
                item
                for item in found.items
                if found.note != ToolError.WEB_SEARCH_UNAVAILABLE
                and (
                    tier == SourceTier.GENERAL_WEB
                    or within_domains(item.url, query.target_domains)
                )
            ]
            # Rank candidates by BM25(query, title+snippet) * exact variant alignment * tier weight,
            # deduplicating near-identical reposts while preserving the top-ranked source.
            candidates = rank_search_candidates(
                request.subjects,
                query.query,
                candidates,
                tier=tier.value,
                deduplicate=True,
            )
            stage_results = []
            stage_pages: list[ReadWebPageResult] = []
            stage_sufficient: list[ReadWebPageResult] = []
            stage_covered: set[str] = set()
            stage_fallback: list[ReadWebPageResult] = []
            stage_unreadable: list[ReadWebPageResult] = []
            for item in candidates:
                if item.url not in seen_urls:
                    stage_results.append(
                        SearchWebItem(
                            title=item.title[:500],
                            url=item.url[:2000],
                            snippet=item.snippet[:RESEARCH_STORED_SNIPPET_CHARS],
                        )
                    )
                    seen_urls.add(item.url)
                if len(stage_results) == MAX_RESEARCH_SEARCH_RESULTS:
                    break
            if found.note != ToolError.WEB_SEARCH_UNAVAILABLE and stage_results:
                cursor = 0
                # P0 #2 & P1 #4: max_sources is a PER-TIER quota (OFFICIAL never consumes
                # INDEPENDENT_REVIEW's quota), and multi-product research keeps reading
                # within execution budget until all requested subjects are covered.
                while cursor < len(stage_results) and (
                    len(stage_sufficient) < request.max_sources
                    or (
                        len(required_subjects) > 1
                        and not _subjects_covered(
                            required_subjects, covered_subjects, stage_covered
                        )
                    )
                ):
                    remaining_budget = MAX_PAGES_PER_RESEARCH_CALL - pages_fetched_count
                    if remaining_budget <= 0:
                        break
                    needed = max(request.max_sources - len(stage_sufficient), 1)
                    batch_size = min(
                        needed,
                        MAX_CONCURRENT_WEB_READS,
                        remaining_budget,
                        len(stage_results) - cursor,
                    )
                    batch = stage_results[cursor : cursor + batch_size]
                    cursor += batch_size
                    tasks = [
                        asyncio.create_task(_read_bounded(source.url))
                        for source in batch
                    ]
                    try:
                        fetched_batch = await asyncio.gather(*tasks, return_exceptions=True)
                    except asyncio.CancelledError:
                        for t in tasks:
                            t.cancel()
                        raise
                    budget_hit = False
                    for source_item, outcome in zip(batch, fetched_batch):
                        if isinstance(outcome, asyncio.CancelledError):
                            raise outcome
                        if isinstance(outcome, AttemptRejected):
                            budget_hit = True
                            continue
                        if isinstance(outcome, BaseException):
                            continue
                        raw_page = outcome
                        if tier != SourceTier.GENERAL_WEB and not within_domains(
                            raw_page.final_url, query.target_domains
                        ):
                            # A redirect outside the tier is not that tier's evidence.
                            continue
                        page, page_covered, query_relevant = build_research_page_evidence(
                            source_item.url,
                            raw_page,
                            query=query.query,
                            subjects=request.subjects,
                        )
                        subject_aligned = (not required_subjects) or bool(page_covered)
                        if subject_aligned:
                            subject_aligned_urls.add(page.url)
                        if page.status == WebPageReadStatus.READABLE:
                            # Never bypass subject validation solely because a domain is authoritative.
                            authoritative_spec_hit = subject_aligned and (
                                tier == SourceTier.OFFICIAL
                                or (
                                    tier == SourceTier.STORE_LISTING
                                    and single_authority_focus
                                )
                            )
                            if (subject_aligned and query_relevant) or authoritative_spec_hit:
                                stage_sufficient.append(page)
                                stage_covered.update(page_covered)
                                _record_page_coverage(
                                    page,
                                    tier,
                                    page_covered,
                                    request.subjects,
                                    page_subjects,
                                    page_tiers,
                                    subject_tiers,
                                )
                            else:
                                stage_fallback.append(page)
                                _record_page_coverage(
                                    page,
                                    tier,
                                    page_covered,
                                    request.subjects,
                                    page_subjects,
                                    page_tiers,
                                    subject_tiers,
                                )
                        else:
                            stage_unreadable.append(page)
                    if budget_hit:
                        break
                # Keep all sufficient pages needed for subject coverage (at least max_sources)
                keep_cap = max(request.max_sources, len(stage_sufficient))
                readable_stage = (stage_sufficient + stage_fallback)[:keep_cap]
                stage_pages = (
                    readable_stage
                    if readable_stage
                    else stage_unreadable[: request.max_sources]
                )
            status = source_status(
                stage_results,
                stage_pages,
                unavailable=found.note == ToolError.WEB_SEARCH_UNAVAILABLE,
            )
            if status != ResearchSourceStatus.READABLE:
                logger.warning(
                    "research.stage_unreadable tool=%s tier=%s status=%s note=%s raw=%s matched=%s pages=%s domains=%s query=%s",
                    name.value,
                    tier.value,
                    status.value,
                    found.note,
                    len(found.items),
                    len(candidates),
                    len(stage_pages),
                    query.target_domains[:6],
                    query.query[:120],
                    extra={
                        "web_provider": found.provider or "unknown",
                        "web_tier": tier.value,
                        "web_availability": status.value,
                        "web_failure": found.failure.value if found.failure else "NONE",
                        "web_recovery": found.failure == WebSearchFailure.CIRCUIT_OPEN,
                    },
                )
            steps.append(
                ResearchSearchStep(
                    tier=tier,
                    query=query.query,
                    target_domains=query.target_domains,
                    status=status,
                    result_urls=[item.url for item in stage_results],
                )
            )
            results.extend(stage_results)
            sufficient_pages.extend(stage_sufficient)
            covered_subjects.update(stage_covered)
            fallback_readable_pages.extend(stage_fallback)
            unreadable_seen.extend(stage_unreadable)
            all_stage_pages.extend(
                page for page in stage_pages if page.status == WebPageReadStatus.READABLE
            )
            if (
                tier == SourceTier.OFFICIAL
                and stage_sufficient
                and _subjects_covered(required_subjects, covered_subjects)
                and single_authority_focus
            ):
                break

        # Phase 3: If a multi-subject combined query left uncovered subjects, run bounded
        # per-subject fallback searches strictly within the remaining page-fetch budget.
        if (
            len(required_subjects) > 1
            and not _subjects_covered(required_subjects, covered_subjects)
            and pages_fetched_count < MAX_PAGES_PER_RESEARCH_CALL
            and request.source_preference != "OFFICIAL"
        ):
            review_domains = policy.review_domains(request.review_focus or request.focus)
            for subject in request.subjects:
                if subject in covered_subjects:
                    continue
                if pages_fetched_count >= MAX_PAGES_PER_RESEARCH_CALL:
                    break
                sub_query_text = _per_subject_query(subject, request)
                fallback_tiers: list[tuple[SourceTier, WebSearchQuery]] = []
                if review_domains and not single_authority_focus:
                    fallback_tiers.append(
                        (
                            SourceTier.INDEPENDENT_REVIEW,
                            request.query.model_copy(
                                update={
                                    "query": sub_query_text,
                                    "target_domains": review_domains,
                                }
                            ),
                        )
                    )
                if policy.allow_general_fallback:
                    fallback_tiers.append(
                        (
                            SourceTier.GENERAL_WEB,
                            request.query.model_copy(
                                update={
                                    "query": sub_query_text,
                                    "target_domains": [],
                                }
                            ),
                        )
                    )
                sub_official_domains = (
                    policy.official_domains(subject, request.brand)
                    if request.official_subjects is None
                    else []
                )
                if sub_official_domains and request.source_preference != "REVIEWS":
                    fallback_tiers.append(
                        (
                            SourceTier.OFFICIAL,
                            request.query.model_copy(
                                update={
                                    "query": f"{subject} official product specifications support",
                                    "category": WebSearchCategory.VENDOR_SPECS,
                                    "target_domains": sub_official_domains,
                                }
                            ),
                        )
                    )
                for fb_tier, fb_query in fallback_tiers:
                    if subject in covered_subjects:
                        break
                    if pages_fetched_count >= MAX_PAGES_PER_RESEARCH_CALL:
                        break
                    found = await search.search(fb_query)
                    fb_candidates = [
                        item
                        for item in found.items
                        if found.note != ToolError.WEB_SEARCH_UNAVAILABLE
                        and (
                            fb_tier == SourceTier.GENERAL_WEB
                            or within_domains(item.url, fb_query.target_domains)
                        )
                    ]
                    fb_candidates = rank_search_candidates(
                        [subject],
                        fb_query.query,
                        fb_candidates,
                        tier=fb_tier.value,
                        deduplicate=True,
                    )
                    fb_results: list[SearchWebItem] = []
                    for item in fb_candidates:
                        if item.url not in seen_urls:
                            fb_results.append(
                                SearchWebItem(
                                    title=item.title[:500],
                                    url=item.url[:2000],
                                    snippet=item.snippet[:RESEARCH_STORED_SNIPPET_CHARS],
                                )
                            )
                            seen_urls.add(item.url)
                        if len(fb_results) >= 3:
                            break
                    fb_pages: list[ReadWebPageResult] = []
                    if found.note != ToolError.WEB_SEARCH_UNAVAILABLE and fb_results:
                        for source_item in fb_results:
                            if subject in covered_subjects:
                                break
                            if pages_fetched_count >= MAX_PAGES_PER_RESEARCH_CALL:
                                break
                            (outcome,) = await asyncio.gather(
                                _read_bounded(source_item.url),
                                return_exceptions=True,
                            )
                            if isinstance(outcome, asyncio.CancelledError):
                                raise outcome
                            if isinstance(outcome, AttemptRejected):
                                break
                            if isinstance(outcome, BaseException):
                                logger.debug(
                                    "research.fallback_read_failed url=%s error=%s",
                                    source_item.url,
                                    type(outcome).__name__,
                                )
                                continue
                            raw_page = outcome
                            if fb_tier != SourceTier.GENERAL_WEB and not within_domains(
                                raw_page.final_url, fb_query.target_domains
                            ):
                                continue
                            page, page_covered, query_relevant = (
                                build_research_page_evidence(
                                    source_item.url,
                                    raw_page,
                                    query=fb_query.query,
                                    subjects=request.subjects,
                                )
                            )
                            if page.status == WebPageReadStatus.READABLE:
                                if page_covered:
                                    subject_aligned_urls.add(page.url)
                                _record_page_coverage(
                                    page,
                                    fb_tier,
                                    page_covered,
                                    request.subjects,
                                    page_subjects,
                                    page_tiers,
                                    subject_tiers,
                                )
                                fb_pages.append(page)
                                all_stage_pages.append(page)
                                if subject in page_covered and (
                                    query_relevant or fb_tier == SourceTier.OFFICIAL
                                ):
                                    sufficient_pages.append(page)
                                    covered_subjects.update(page_covered)
                                else:
                                    fallback_readable_pages.append(page)
                            else:
                                unreadable_seen.append(page)
                    fb_status = source_status(
                        fb_results,
                        fb_pages,
                        unavailable=found.note == ToolError.WEB_SEARCH_UNAVAILABLE,
                    )
                    steps.append(
                        ResearchSearchStep(
                            tier=fb_tier,
                            query=fb_query.query,
                            target_domains=fb_query.target_domains,
                            status=fb_status,
                            result_urls=[item.url for item in fb_results],
                        )
                    )
                    results.extend(fb_results)

        # Keep every tier's selected pages (e.g. OFFICIAL + INDEPENDENT_REVIEW); within each
        # tier, subject-aligned & query-relevant pages were already ranked first.
        sufficient_urls = {page.url for page in sufficient_pages}
        dedup_pages: list[ReadWebPageResult] = []
        seen_page_urls: set[str] = set()
        for page in all_stage_pages:
            if page.url not in seen_page_urls:
                seen_page_urls.add(page.url)
                dedup_pages.append(page)
        ranked_pages = sorted(
            dedup_pages,
            key=lambda page: (
                page.url not in sufficient_urls,
                page.url not in subject_aligned_urls,
            ),
        )  # stable: sufficient first, then subject-aligned ahead of wrong-SKU pages
        max_pages = MAX_RESEARCH_SOURCES * MAX_RESEARCH_SOURCE_TIERS
        selected_pages = (
            ranked_pages[:max_pages]
            if ranked_pages
            else unreadable_seen[: request.max_sources]
        )
        # Bound results to contract capacity while guaranteeing every selected page URL is retained.
        max_results = MAX_RESEARCH_SEARCH_RESULTS * MAX_RESEARCH_SOURCE_TIERS
        if len(results) > max_results:
            kept_page_urls = {page.url for page in selected_pages}
            pinned = [item for item in results if item.url in kept_page_urls]
            extras = [item for item in results if item.url not in kept_page_urls]
            results = (pinned + extras)[:max_results]
        status = source_status(
            results,
            selected_pages,
            unavailable=bool(steps)
            and all(step.status == ResearchSourceStatus.UNAVAILABLE for step in steps),
        )
        if not stages:
            status = ResearchSourceStatus.SOURCE_UNRESOLVED
        selected_refs = {
            page.evidence_ref for page in selected_pages if page.evidence_ref
        }
        ordered_covered = [s for s in request.subjects if s in covered_subjects]
        ordered_missing = [s for s in request.subjects if s not in covered_subjects]
        section_page_subjects = {
            ref: subs
            for ref, subs in page_subjects.items()
            if ref in selected_refs
        }
        section_page_tiers = {
            ref: tier_name
            for ref, tier_name in page_tiers.items()
            if ref in selected_refs
        }
        sections.append(
            ResearchSection(
                subjects=request.subjects,
                focus=request.focus,
                query=request.query.query,
                status=status,
                official_source_status=official_status,
                search_steps=steps,
                results=results,
                pages=selected_pages,
                covered_subjects=ordered_covered,
                missing_subjects=ordered_missing,
                covered_tiers={
                    s: subject_tiers[s] for s in ordered_covered if s in subject_tiers
                },
                page_subjects=section_page_subjects,
                page_tiers=section_page_tiers,
            )
        )
    missing = []
    if isinstance(args, ResearchWorkloadArgs) and args.mode == ResearchMode.BENCHMARK:
        required_conditions = (
            list(BenchmarkCondition)
            if args.benchmark_kind == WorkloadBenchmarkKind.GAMING
            else [BenchmarkCondition.HARDWARE]
        )
        missing = [
            condition
            for condition in required_conditions
            if not getattr(args, condition.value)
        ]
    return ResearchResult.model_validate(
        {
            "tool": name,
            "sections": sections,
            "build_source_ref": build_source_ref,
            "source_policy_version": policy.version,
            "source_policy_hash": policy.digest,
            "missing_conditions": missing,
        }
    )


def source_status(
    results: list[SearchWebItem],
    pages: list[ReadWebPageResult],
    *,
    unavailable: bool = False,
) -> ResearchSourceStatus:
    if any(page.status == WebPageReadStatus.READABLE for page in pages):
        return ResearchSourceStatus.READABLE
    if results:
        return ResearchSourceStatus.UNREADABLE
    return (
        ResearchSourceStatus.UNAVAILABLE
        if unavailable
        else ResearchSourceStatus.NO_RESULTS
    )
