"""Phase 3 regression tests: Web Research coverage, per-subject fallback,
selected-evidence vs retrieved coverage, partial-answer honesty, and zero internal ref leakage.

Reproduces Case C from the Architecture & Answer Quality Audit:
- 3 headsets (Logitech G435, Logitech G733, Corsair HS55 Wireless).
- Only G435 official manufacturer page is readable; INDEPENDENT_REVIEW & GENERAL_WEB
  return unreadable/unavailable.
- Persists covered_subjects, missing_subjects, covered_tiers, page_subjects, page_tiers.
- Runs bounded per-subject fallback within existing MAX_PAGES_PER_RESEARCH_CALL budget.
- Distinguishes: readable page, retrieved coverage, selected-evidence coverage,
  research-goal fit (official specs != independent review), and task completion.
- Publishes grounded partial answer as UNRESOLVED / INSUFFICIENT_EVIDENCE instead of
  false COMPLETED when subjects or independent reviews are missing.
- Rejects internal web:... / web:...#pN leakage in prose WITHOUT new regexes.
- Legacy ResearchSection without coverage metadata deserializes cleanly (coverage unknown).
"""

from __future__ import annotations

from uuid import uuid4

import pytest

from ai_service.application.ports.web_search import (
    WebPageReader,
    WebPageReadResult,
    WebPageReadStatus,
    WebSearchClient,
    WebSearchItem,
    WebSearchQuery,
    WebSearchResult,
)
from ai_service.capabilities.assistant.react.actions import FinalAnswerAction
from ai_service.capabilities.assistant.react.contracts import (
    AnswerCandidate,
    CompletionRequirement,
    ConsultationExplanation,
    ProductReview,
    ReadWebPageResult,
    ResearchResult,
    ResearchSearchStep,
    ResearchSection,
    SearchWebItem,
    ToolContext,
    ToolName,
    ToolResult,
    WebExcerpt,
    WebPassageRecord,
)
from ai_service.capabilities.assistant.react.outcomes import (
    AnswerValidationError,
    validate_final_answer,
)
from ai_service.capabilities.assistant.react.tools import validate_answer
from ai_service.capabilities.assistant.react.web_research import research_sources
from ai_service.capabilities.assistant.requirements.contracts import (
    CanonicalRequirementState,
)
from ai_service.capabilities.pc_builder.application.service import (
    PCBuildApplicationService,
)
from ai_service.capabilities.web_search.research_contracts import (
    MAX_PAGES_PER_RESEARCH_CALL,
    HardwareResearchFocus,
    ResearchHardwareArgs,
    ResearchSourceStatus,
)
from ai_service.capabilities.web_search.source_policy import (
    OfficialSourceStatus,
    ResearchSourcePolicy,
    SourceTier,
)
from ai_service.infrastructure.providers.react_model import REACT_SYSTEM_PROMPT
from ai_service.infrastructure.providers.tool_projection import observation_json


def _ctx(message: str = "Review 3 tai nghe Logitech G435, Logitech G733 và Corsair HS55 Wireless") -> ToolContext:
    return ToolContext(
        account_id=uuid4(),
        conversation_id=uuid4(),
        run_id=uuid4(),
        requirements=CanonicalRequirementState(),
        read_catalog_allowed=True,
        execution_allowed=False,
        task_message=message,
    )


def _make_passage(ref: str, url: str, doc_hash: str, idx: int, text: str) -> WebPassageRecord:
    return WebPassageRecord(
        passage_id=f"p{idx}",
        evidence_ref=f"{ref}#p{idx}",
        source_url=url,
        document_hash=doc_hash,
        text=text,
        relevance_score=1.0,
    )


@pytest.mark.asyncio
async def test_case_c_persists_coverage_and_runs_bounded_per_subject_fallback():
    """Combined 'A vs B vs C' query only covers G435 (OFFICIAL).
    Runtime MUST:
    1. Attempt bounded per-subject fallback for uncovered G733 and HS55 within
       existing MAX_PAGES_PER_RESEARCH_CALL (8) budget.
    2. Persist covered_subjects, missing_subjects, covered_tiers, page_subjects, page_tiers.
    3. Project coverage metadata to model via tool_projection.observation_json."""
    queries_seen: list[tuple[list[str], str]] = []
    reads_seen: list[str] = []

    class _CaseCSearch(WebSearchClient):
        async def search(self, query: WebSearchQuery) -> WebSearchResult:
            domains = list(query.target_domains or [])
            queries_seen.append((domains, query.query))
            q_low = query.query.casefold()
            # Combined query or G435 official: returns G435 official page
            if "logitech" in " ".join(domains) and "g435" in q_low:
                return WebSearchResult(
                    query=query.query,
                    category=query.category,
                    items=[
                        WebSearchItem(
                            title="Logitech G435 Lightspeed Wireless Gaming Headset Specs",
                            url="https://www.logitechg.com/en-us/products/gaming-audio/g435-wireless-gaming-headset.html",
                            snippet="Logitech G435 official specs: 165g lightweight, Lightspeed + Bluetooth, 18h battery.",
                        )
                    ],
                )
            # Per-subject fallback for G733 finds an independent review!
            if "g733" in q_low and "g435" not in q_low and not domains:
                return WebSearchResult(
                    query=query.query,
                    category=query.category,
                    items=[
                        WebSearchItem(
                            title="Logitech G733 Lightspeed Review - RTINGS",
                            url="https://www.rtings.com/headphones/reviews/logitech/g733-lightspeed-wireless",
                            snippet="Logitech G733 wireless review: comfortable suspension headband, 29h battery, fair mic.",
                        )
                    ],
                )
            # HS55 has no readable results anywhere
            return WebSearchResult(query=query.query, category=query.category, items=[])

    class _CaseCReader(WebPageReader):
        async def read(self, url: str) -> WebPageReadResult:
            reads_seen.append(url)
            if "g435" in url:
                h = "a" * 64
                return WebPageReadResult(
                    url=url,
                    final_url=url,
                    title="Logitech G435 Official Specs",
                    status=WebPageReadStatus.READABLE,
                    content_hash=h,
                    document_hash=h,
                    evidence_ref=f"web:{h}",
                    content=(
                        "Logitech G435 Lightspeed Wireless Gaming Headset weighs 165g, "
                        "supports Lightspeed wireless and low-latency Bluetooth, with 18 hours battery life."
                    ),
                )
            if "g733" in url:
                h = "b" * 64
                return WebPageReadResult(
                    url=url,
                    final_url=url,
                    title="Logitech G733 Review",
                    status=WebPageReadStatus.READABLE,
                    content_hash=h,
                    document_hash=h,
                    evidence_ref=f"web:{h}",
                    content=(
                        "Logitech G733 Lightspeed review: strong comfort with suspension headband, "
                        "balanced sound quality for gaming, 29-hour battery life, and detachable "
                        "boom microphone with average recording clarity."
                    ),
                )
            return WebPageReadResult(
                url=url, final_url=url, status=WebPageReadStatus.FETCH_ERROR
            )

    subjects = ["Logitech G435", "Logitech G733", "Corsair HS55 Wireless"]
    result = await research_sources(
        ToolName.RESEARCH_HARDWARE,
        ResearchHardwareArgs(
            subjects=subjects,
            query="review sound quality comfort microphone",
            focus=HardwareResearchFocus.GENERAL,
            max_sources=1,
        ),
        _CaseCSearch(),
        _CaseCReader(),
        policy=ResearchSourcePolicy(allow_general_fallback=True),
    )

    assert len(reads_seen) <= MAX_PAGES_PER_RESEARCH_CALL
    section = result.sections[0]
    assert section.covered_subjects == ["Logitech G435", "Logitech G733"]
    assert section.missing_subjects == ["Corsair HS55 Wireless"]
    assert section.covered_tiers is not None
    assert "OFFICIAL" in section.covered_tiers["Logitech G435"]
    assert "GENERAL_WEB" in section.covered_tiers["Logitech G733"]
    assert section.page_subjects is not None
    assert section.page_tiers is not None
    assert any("g733" in p.url for p in section.pages)

    # Tool projection exposes covered_subjects, missing_subjects, covered_tiers, and per-source tier
    tool_result = ToolResult(
        tool_call_id="res1",
        tool=ToolName.RESEARCH_HARDWARE,
        status="COMPLETED",
        input_hash="0" * 64,
        constraints_revision=0,
        result=result,
        evidence_refs=[p.evidence_ref for p in section.pages if p.evidence_ref],
    )
    projected = observation_json(tool_result, 24_000)
    assert '"covered_subjects":["Logitech G435","Logitech G733"]' in projected
    assert '"missing_subjects":["Corsair HS55 Wireless"]' in projected
    assert '"tier":"OFFICIAL"' in projected
    assert '"tier":"GENERAL_WEB"' in projected


def test_partial_retrieval_publishes_honest_unresolved_with_missing_subjects():
    """Case C exact scenario: only G435 OFFICIAL is readable; G733 & HS55 uncovered.
    Submission citing G435 MUST NOT be marked COMPLETED — it publishes grounded partial
    answer as UNRESOLVED / INSUFFICIENT_EVIDENCE naming uncovered G733 & HS55."""
    ctx = _ctx()
    service = PCBuildApplicationService()
    h = "c" * 64
    ref_g435 = f"web:{h}"
    url_g435 = "https://www.logitechg.com/en-us/products/gaming-audio/g435.html"
    quote_g435 = "Logitech G435 weighs 165g with Lightspeed wireless and 18h battery."
    page_g435 = ReadWebPageResult(
        url=url_g435,
        final_url=url_g435,
        title="Logitech G435 Official Specs",
        status=WebPageReadStatus.READABLE,
        content=quote_g435,
        evidence_ref=ref_g435,
        document_hash=h,
        passages=[_make_passage(ref_g435, url_g435, h, 1, quote_g435)],
        total_passages=1,
    )
    section = ResearchSection(
        subjects=["Logitech G435", "Logitech G733", "Corsair HS55 Wireless"],
        focus=HardwareResearchFocus.GENERAL.value,
        query="Logitech G435 vs Logitech G733 vs Corsair HS55 Wireless review",
        status=ResearchSourceStatus.READABLE,
        official_source_status=OfficialSourceStatus.RESOLVED,
        search_steps=[
            ResearchSearchStep(
                tier=SourceTier.OFFICIAL,
                query="official",
                target_domains=["logitechg.com"],
                status=ResearchSourceStatus.READABLE,
                result_urls=[url_g435],
            ),
            ResearchSearchStep(
                tier=SourceTier.INDEPENDENT_REVIEW,
                query="review",
                target_domains=["rtings.com"],
                status=ResearchSourceStatus.NO_RESULTS,
                result_urls=[],
            ),
            ResearchSearchStep(
                tier=SourceTier.GENERAL_WEB,
                query="general",
                target_domains=[],
                status=ResearchSourceStatus.UNREADABLE,
                result_urls=[],
            ),
        ],
        results=[SearchWebItem(title="G435", url=url_g435, snippet=quote_g435)],
        pages=[page_g435],
        covered_subjects=["Logitech G435"],
        missing_subjects=["Logitech G733", "Corsair HS55 Wireless"],
        covered_tiers={"Logitech G435": ["OFFICIAL"]},
        page_subjects={ref_g435: ["Logitech G435"]},
        page_tiers={ref_g435: "OFFICIAL"},
    )
    research_res = ToolResult(
        tool_call_id="r1",
        tool=ToolName.RESEARCH_HARDWARE,
        status="COMPLETED",
        input_hash="1" * 64,
        constraints_revision=0,
        result=ResearchResult(
            tool=ToolName.RESEARCH_HARDWARE,
            sections=[section],
            source_policy_version="v1",
            source_policy_hash="2" * 64,
        ),
        evidence_refs=[ref_g435],
    )

    action = FinalAnswerAction(
        outcome="ANSWERED",
        answer=AnswerCandidate(
            text="Theo thông số hãng, Logitech G435 nặng 165g và pin 18 giờ.",
            explanation=ConsultationExplanation(
                text=(
                    "Theo trang thông số chính hãng, Logitech G435 nhẹ 165g, hỗ trợ Lightspeed "
                    "và thời lượng pin công bố 18 giờ. Hiện chưa tìm thấy đủ nguồn đánh giá đọc "
                    "được cho Logitech G733 và Corsair HS55 Wireless."
                ),
                evidence_refs=[ref_g435],
            ),
            evidence_refs=[ref_g435],
            web_excerpts=[WebExcerpt(evidence_ref=ref_g435, quote=quote_g435)],
        ),
    )

    answer = validate_final_answer(
        action, [research_res], ctx, [CompletionRequirement(kind="ANSWER")], service
    )
    assert answer.status == "UNRESOLVED"
    assert answer.outcome == "INSUFFICIENT_EVIDENCE"
    assert answer.reason == "SOURCE_UNAVAILABLE"
    # Grounded partial G435 content + citation preserved AND uncovered subjects reported clearly
    assert "Logitech G435" in answer.text
    assert "Logitech G733" in answer.text
    assert "Corsair HS55 Wireless" in answer.text
    assert url_g435 in answer.text


def test_selected_evidence_omission_rejected_even_when_retrieval_covered_all_subjects():
    """Never use whole-retrieved coverage to certify a submission that only cited 1
    product when retrieval actually covered all 2 requested products."""
    ctx = _ctx("So sánh review RTX 5070 và RTX 4070 Super")
    h1, h2 = "d" * 64, "e" * 64
    ref1, ref2 = f"web:{h1}", f"web:{h2}"
    url1 = "https://www.techpowerup.com/review/rtx-5070"
    url2 = "https://www.techpowerup.com/review/rtx-4070-super"
    q1 = "RTX 5070 averages 95 FPS at 1440p Ultra."
    q2 = "RTX 4070 Super averages 87 FPS at 1440p Ultra."
    p1 = ReadWebPageResult(
        url=url1,
        final_url=url1,
        title="RTX 5070 Review",
        status=WebPageReadStatus.READABLE,
        content=q1,
        evidence_ref=ref1,
        document_hash=h1,
        passages=[_make_passage(ref1, url1, h1, 1, q1)],
        total_passages=1,
    )
    p2 = ReadWebPageResult(
        url=url2,
        final_url=url2,
        title="RTX 4070 Super Review",
        status=WebPageReadStatus.READABLE,
        content=q2,
        evidence_ref=ref2,
        document_hash=h2,
        passages=[_make_passage(ref2, url2, h2, 1, q2)],
        total_passages=1,
    )
    section = ResearchSection(
        subjects=["RTX 5070", "RTX 4070 Super"],
        focus=HardwareResearchFocus.PERFORMANCE.value,
        query="RTX 5070 vs RTX 4070 Super 1440p",
        status=ResearchSourceStatus.READABLE,
        official_source_status=OfficialSourceStatus.UNKNOWN,
        search_steps=[
            ResearchSearchStep(
                tier=SourceTier.INDEPENDENT_REVIEW,
                query="review",
                target_domains=["techpowerup.com"],
                status=ResearchSourceStatus.READABLE,
                result_urls=[url1, url2],
            )
        ],
        results=[
            SearchWebItem(title="5070", url=url1, snippet=q1),
            SearchWebItem(title="4070S", url=url2, snippet=q2),
        ],
        pages=[p1, p2],
        covered_subjects=["RTX 5070", "RTX 4070 Super"],
        missing_subjects=[],
        covered_tiers={
            "RTX 5070": ["INDEPENDENT_REVIEW"],
            "RTX 4070 Super": ["INDEPENDENT_REVIEW"],
        },
        page_subjects={ref1: ["RTX 5070"], ref2: ["RTX 4070 Super"]},
        page_tiers={ref1: "INDEPENDENT_REVIEW", ref2: "INDEPENDENT_REVIEW"},
    )
    tool_res = ToolResult(
        tool_call_id="r2",
        tool=ToolName.RESEARCH_HARDWARE,
        status="COMPLETED",
        input_hash="3" * 64,
        constraints_revision=0,
        result=ResearchResult(
            tool=ToolName.RESEARCH_HARDWARE,
            sections=[section],
            source_policy_version="v1",
            source_policy_hash="4" * 64,
        ),
        evidence_refs=[ref1, ref2],
    )

    # Model only cites ref1 (RTX 5070) even though ref2 (RTX 4070 Super) is available in ledger!
    with pytest.raises(AnswerValidationError, match="RTX 4070 Super") as exc_info:
        validate_answer(
            AnswerCandidate(
                text="RTX 5070 đạt 95 FPS ở 1440p.",
                explanation=ConsultationExplanation(
                    text="RTX 5070 đạt 95 FPS ở 1440p Ultra.",
                    evidence_refs=[ref1],
                ),
                evidence_refs=[ref1],
                web_excerpts=[WebExcerpt(evidence_ref=ref1, quote=q1)],
            ),
            [tool_res],
            ctx,
            [CompletionRequirement(kind="ANSWER")],
        )
    assert exc_info.value.repair_code == "MISSING_EVIDENCE"

    # Citing BOTH ref1 and ref2 passes cleanly as COMPLETED!
    full = validate_answer(
        AnswerCandidate(
            text="So sánh hiệu năng 1440p giữa RTX 5070 và RTX 4070 Super.",
            explanation=ConsultationExplanation(
                text="Ở 1440p Ultra, RTX 5070 đạt 95 FPS trong khi RTX 4070 Super đạt 87 FPS.",
                evidence_refs=[ref1, ref2],
            ),
            evidence_refs=[ref1, ref2],
            web_excerpts=[
                WebExcerpt(evidence_ref=ref1, quote=q1),
                WebExcerpt(evidence_ref=ref2, quote=q2),
            ],
        ),
        [tool_res],
        ctx,
        [CompletionRequirement(kind="ANSWER")],
    )
    assert full.status == "COMPLETED"
    assert not full.partial_research


def test_official_only_for_independent_review_request_is_marked_partial():
    """Official manufacturer specs != independent practical review.
    When review focus requested and INDEPENDENT_REVIEW/GENERAL_WEB failed leaving ONLY
    OFFICIAL tier, publish grounded official specs as UNRESOLVED/INSUFFICIENT_EVIDENCE."""
    ctx = _ctx("Review thực tế tai nghe Logitech G435")
    service = PCBuildApplicationService()
    h = "f" * 64
    ref = f"web:{h}"
    url = "https://www.logitechg.com/g435"
    quote = "Logitech G435 weighs 165g and offers 18-hour battery life."
    page = ReadWebPageResult(
        url=url,
        final_url=url,
        title="Logitech G435 Official",
        status=WebPageReadStatus.READABLE,
        content=quote,
        evidence_ref=ref,
        document_hash=h,
        passages=[_make_passage(ref, url, h, 1, quote)],
        total_passages=1,
    )
    section = ResearchSection(
        subjects=["Logitech G435"],
        focus=HardwareResearchFocus.GENERAL.value,
        query="Logitech G435 review",
        status=ResearchSourceStatus.READABLE,
        official_source_status=OfficialSourceStatus.RESOLVED,
        search_steps=[
            ResearchSearchStep(
                tier=SourceTier.OFFICIAL,
                query="official",
                target_domains=["logitechg.com"],
                status=ResearchSourceStatus.READABLE,
                result_urls=[url],
            ),
            ResearchSearchStep(
                tier=SourceTier.INDEPENDENT_REVIEW,
                query="review",
                target_domains=["rtings.com"],
                status=ResearchSourceStatus.NO_RESULTS,
                result_urls=[],
            ),
            ResearchSearchStep(
                tier=SourceTier.GENERAL_WEB,
                query="general",
                target_domains=[],
                status=ResearchSourceStatus.NO_RESULTS,
                result_urls=[],
            ),
        ],
        results=[SearchWebItem(title="G435 Official", url=url, snippet=quote)],
        pages=[page],
        covered_subjects=["Logitech G435"],
        missing_subjects=[],
        covered_tiers={"Logitech G435": ["OFFICIAL"]},
        page_subjects={ref: ["Logitech G435"]},
        page_tiers={ref: "OFFICIAL"},
    )
    tool_res = ToolResult(
        tool_call_id="r3",
        tool=ToolName.RESEARCH_HARDWARE,
        status="COMPLETED",
        input_hash="5" * 64,
        constraints_revision=0,
        result=ResearchResult(
            tool=ToolName.RESEARCH_HARDWARE,
            sections=[section],
            source_policy_version="v1",
            source_policy_hash="6" * 64,
        ),
        evidence_refs=[ref],
    )

    action = FinalAnswerAction(
        outcome="ANSWERED",
        answer=AnswerCandidate(
            text="Thông số công bố của Logitech G435.",
            explanation=ConsultationExplanation(
                text="Theo công bố từ Logitech, G435 nặng 165g và pin 18 giờ.",
                evidence_refs=[ref],
            ),
            evidence_refs=[ref],
            web_excerpts=[WebExcerpt(evidence_ref=ref, quote=quote)],
        ),
    )
    answer = validate_final_answer(
        action, [tool_res], ctx, [CompletionRequirement(kind="ANSWER")], service
    )
    assert answer.status == "UNRESOLVED"
    assert answer.outcome == "INSUFFICIENT_EVIDENCE"
    assert answer.reason == "SOURCE_UNAVAILABLE"
    assert "chính hãng" in answer.text.casefold() or "độc lập" in answer.text.casefold()


def test_internal_passage_ref_in_explanation_or_review_is_rejected_without_regex():
    """Leaking canonical internal refs like web:<hash>#p1 or web:<hash> into user-facing
    explanation or review prose must be rejected cleanly."""
    ctx = _ctx("Review RTX 5070")
    h = "9" * 64
    ref = f"web:{h}"
    url = "https://www.techpowerup.com/review/rtx-5070"
    quote = "RTX 5070 averages 95 FPS at 1440p Ultra."
    page = ReadWebPageResult(
        url=url,
        final_url=url,
        title="RTX 5070 Review",
        status=WebPageReadStatus.READABLE,
        content=quote,
        evidence_ref=ref,
        document_hash=h,
        passages=[_make_passage(ref, url, h, 1, quote)],
        total_passages=1,
    )
    tool_res = ToolResult(
        tool_call_id="r4",
        tool=ToolName.RESEARCH_HARDWARE,
        status="COMPLETED",
        input_hash="7" * 64,
        constraints_revision=0,
        result=ResearchResult(
            tool=ToolName.RESEARCH_HARDWARE,
            sections=[
                ResearchSection(
                    subjects=["RTX 5070"],
                    focus=HardwareResearchFocus.PERFORMANCE.value,
                    query="RTX 5070 review",
                    status=ResearchSourceStatus.READABLE,
                    search_steps=[
                        ResearchSearchStep(
                            tier=SourceTier.INDEPENDENT_REVIEW,
                            query="review",
                            target_domains=["techpowerup.com"],
                            status=ResearchSourceStatus.READABLE,
                            result_urls=[url],
                        )
                    ],
                    results=[SearchWebItem(title="5070", url=url, snippet=quote)],
                    pages=[page],
                    covered_subjects=["RTX 5070"],
                    missing_subjects=[],
                    covered_tiers={"RTX 5070": ["INDEPENDENT_REVIEW"]},
                    page_subjects={ref: ["RTX 5070"]},
                    page_tiers={ref: "INDEPENDENT_REVIEW"},
                )
            ],
            source_policy_version="v1",
            source_policy_hash="8" * 64,
        ),
        evidence_refs=[ref],
    )

    # 1. Leak in explanation
    with pytest.raises(AnswerValidationError, match="internal") as exc1:
        validate_answer(
            AnswerCandidate(
                text="RTX 5070 review.",
                explanation=ConsultationExplanation(
                    text=f"Theo nguồn {ref}#p1, RTX 5070 đạt 95 FPS.",
                    evidence_refs=[ref],
                ),
                evidence_refs=[ref],
                web_excerpts=[WebExcerpt(evidence_ref=ref, quote=quote)],
            ),
            [tool_res],
            ctx,
            [CompletionRequirement(kind="ANSWER")],
        )
    assert exc1.value.repair_code == "INVALID_ACTION"

    # 2. Leak in structured ProductReview
    with pytest.raises(AnswerValidationError, match="internal") as exc2:
        validate_answer(
            AnswerCandidate(
                text="RTX 5070 review.",
                evidence_refs=[ref],
                web_excerpts=[WebExcerpt(evidence_ref=ref, quote=quote)],
                review=ProductReview(
                    product_name="RTX 5070",
                    summary=f"Dựa trên {ref}, hiệu năng 1440p rất ổn.",
                    pros=["95 FPS ở 1440p Ultra"],
                    cons=[],
                    verdict="Đáng cân nhắc.",
                ),
            ),
            [tool_res],
            ctx,
            [CompletionRequirement(kind="ANSWER")],
        )
    assert exc2.value.repair_code == "INVALID_ACTION"


def test_legacy_research_section_without_coverage_fields_deserializes_as_unknown():
    """Backward compatibility: legacy checkpoints lack covered_subjects/missing_subjects.
    They must deserialize cleanly with None (unknown coverage), never treated as full."""
    h = "a" * 64
    ref = f"web:{h}"
    url = "https://www.techpowerup.com/review/legacy"
    legacy_payload = {
        "subjects": ["RTX 4070", "RTX 4070 Super"],
        "focus": "PERFORMANCE",
        "query": "RTX 4070 vs RTX 4070 Super",
        "status": "READABLE",
        "official_source_status": "UNKNOWN",
        "search_steps": [],
        "results": [{"title": "Legacy", "url": url, "snippet": "Legacy snippet"}],
        "pages": [
            {
                "url": url,
                "final_url": url,
                "title": "Legacy",
                "status": "READABLE",
                "content": "RTX 4070 review content",
                "evidence_ref": ref,
            }
        ],
    }
    section = ResearchSection.model_validate(legacy_payload)
    assert section.covered_subjects is None
    assert section.missing_subjects is None
    assert section.covered_tiers is None
    assert section.page_subjects is None
    assert section.page_tiers is None
    dumped = section.model_dump(mode="json")
    assert "covered_subjects" not in dumped
    assert "missing_subjects" not in dumped


def test_system_prompt_enforces_persona_honesty_and_forbids_internal_refs():
    """System prompt must clearly state: no personal hands-on experience, distinguish
    official claims vs independent reviews vs interpretation, keep user's language
    even for foreign-language sources, and forbid internal web refs."""
    low = REACT_SYSTEM_PROMPT.casefold()
    assert "hands-on" in low or "personal" in low
    assert "manufacturer" in low or "official" in low
    assert "independent" in low
    assert "web:" in low or "#p" in low or "internal" in low
    assert "another language" in low or "conversation language" in low
