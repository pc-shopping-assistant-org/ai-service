"""Typed read/build tools; model narration never becomes financial/catalog truth."""

import logging
import re
from collections import Counter
from collections.abc import Sequence
from decimal import Decimal, InvalidOperation
from typing import TypedDict
from uuid import UUID, uuid5

from pydantic import ValidationError

from ai_service.application.cpu_work import run_cpu
from ai_service.application.errors import (
    BackendUnavailableError,
    CatalogCategoryUnresolvedError,
)
from ai_service.application.ports.hardware import (
    ComponentCategory,
    ComponentSpec,
    HardwareRuleEngine,
    is_catalog_part,
)
from ai_service.application.ports.web_search import (
    WebFactStatus,
    WebPageReader,
    WebPageReadStatus,
    WebSearchClient,
    WebSearchQuery,
)
from ai_service.capabilities.assistant.limits import MAX_PUBLIC_PRODUCTS
from ai_service.capabilities.assistant.provenance import canonical_hash
from ai_service.capabilities.assistant.requirements.build import (
    grounded_summary,
    optimize_requirements,
    verify_receipt,
)
from ai_service.capabilities.assistant.requirements.compiler import compile_requirements
from ai_service.capabilities.assistant.requirements.search_report import search_report
from ai_service.capabilities.assistant.stateful_contracts import AnswerPresentationV1
from ai_service.capabilities.pc_builder.application.service import (
    PCBuildApplicationService,
)
from ai_service.capabilities.web_search.research_contracts import (
    MAX_RESEARCH_CALLS_PER_TURN,
    ResearchCompatibilityArgs,
    ResearchDriverArgs,
    ResearchHardwareArgs,
    ResearchPCBuildArgs,
    ResearchSourceStatus,
    ResearchWorkloadArgs,
)
from ai_service.capabilities.web_search.source_policy import (
    ResearchSourcePolicy,
    SourceTier,
)

from .actions import SubmissionReason
from .contracts import (
    MAX_SELECTED_PRODUCTS,
    TOOL_SCHEMAS,
    TOP_LEVEL_CATALOG_KEYS,
    AnswerCandidate,
    BuildResult,
    CatalogResult,
    CompareProductsArgs,
    ComparisonResult,
    CompletionRequirement,
    DetailsResult,
    ProductCatalog,
    ProductDetailsArgs,
    ProductEvidence,
    ReadWebPageArgs,
    ReadWebPageResult,
    ResearchResult,
    SearchCatalogArgs,
    SearchWebArgs,
    SearchWebItem,
    SearchWebResult,
    ToolCall,
    ToolContext,
    ToolError,
    ToolName,
    ToolRecord,
    ToolResult,
    ValidatedAnswer,
    require_tool_results,
    result_web_pages,
    web_evidence_refs,
)
from .outcomes import AnswerValidationError
from .web_research import (
    PageOffsetError,
    ResearchArgumentsError,
    ResearchPrerequisiteError,
    read_page_evidence,
    research_build_subjects,
    research_sources,
)

logger = logging.getLogger(__name__)


class _ResultIdentity(TypedDict):
    tool_call_id: str
    tool: str
    input_hash: str
    constraints_revision: int


def allowed_tools(
    context: ToolContext, records: list[ToolRecord] | None = None
) -> tuple[ToolName, ...]:
    if not context.execution_allowed or not context.read_catalog_allowed:
        return ()
    names: tuple[ToolName, ...] = (
        ToolName.SEARCH_CATALOG,
        ToolName.GET_PRODUCT_DETAILS,
        ToolName.COMPARE_PRODUCTS,
        ToolName.RESEARCH_HARDWARE,
        ToolName.RESEARCH_COMPATIBILITY,
        ToolName.RESEARCH_WORKLOAD,
        ToolName.RESEARCH_DRIVER,
    )
    if context.saved_build or any(
        item.result
        and isinstance(item.result.result, BuildResult)
        and item.result.result.receipt.outcome == "BUILT"
        for item in project_current_tools(records or [], context)
    ):
        names += (ToolName.RESEARCH_PC_BUILD,)
    return names


def call_hash(call: ToolCall, context: ToolContext) -> str:
    return canonical_hash(
        {
            "tool_version": "v1",
            "call": call.model_dump(mode="json"),
            "requirements": context.requirements.model_dump(mode="json"),
            "catalog": [row.model_dump(mode="json") for row in context.catalog],
        }
    )


def project_current_tools(
    records: list[ToolRecord], context: ToolContext
) -> list[ToolRecord]:
    """Select complete current evidence without rewriting the canonical ledger."""
    require_tool_results(records)
    return [
        record
        for record in records
        if record.origin_run_id == context.run_id
        and record.result
        and record.result.input_hash == call_hash(record.call, context)
    ]


class ToolDispatcher:
    def __init__(
        self,
        catalog: ProductCatalog,
        service: PCBuildApplicationService,
        search_client: WebSearchClient | None = None,
        reader: WebPageReader | None = None,
        source_policy: ResearchSourcePolicy | None = None,
        rule_engine: HardwareRuleEngine | None = None,
    ):
        self.catalog = catalog
        self.service = service
        self._search_client = search_client
        self._reader = reader
        self.source_policy = source_policy or ResearchSourcePolicy()
        self._rule_engine = rule_engine

    @property
    def search_client(self) -> WebSearchClient:
        if self._search_client is None:
            raise ValueError("Web search adapter is not configured")
        return self._search_client

    @property
    def reader(self) -> WebPageReader:
        if self._reader is None:
            raise ValueError("Web reader adapter is not configured")
        return self._reader

    async def execute(
        self,
        call: ToolCall,
        context: ToolContext,
        *,
        records: list[ToolRecord] | None = None,
    ) -> ToolResult:
        call = ToolCall.model_validate(call.model_dump())
        context = ToolContext.model_validate(context.model_dump())
        base: _ResultIdentity = {
            "tool_call_id": call.call_id,
            "tool": call.name,
            "input_hash": call_hash(call, context),
            "constraints_revision": context.requirements.revision,
        }

        def rejected(error: ToolError) -> ToolResult:
            return ToolResult(**base, status="REJECTED", error=error)

        try:
            name = ToolName(call.name)
        except ValueError:
            return rejected(ToolError.UNKNOWN_TOOL)
        if not context.execution_allowed or not context.read_catalog_allowed:
            return rejected(ToolError.PREREQUISITE_MISSING)
        if name == ToolName.BUILD_PC:
            if not (
                not context.read_only_turn
                and context.catalog_ready
                and compile_requirements(context.requirements, context.catalog).ready
            ):
                return rejected(ToolError.PREREQUISITE_MISSING)
        elif name not in allowed_tools(context, records) and name not in {
            ToolName.SEARCH_WEB,
            ToolName.READ_WEB_PAGE,
        }:
            return rejected(ToolError.PREREQUISITE_MISSING)
        research_tools = {
            ToolName.RESEARCH_HARDWARE,
            ToolName.RESEARCH_COMPATIBILITY,
            ToolName.RESEARCH_WORKLOAD,
            ToolName.RESEARCH_PC_BUILD,
            ToolName.RESEARCH_DRIVER,
        }
        if name in research_tools and records:
            prior_research = [
                row
                for row in records
                if row.origin_run_id == context.run_id
                and row.call.name in {t.value for t in research_tools}
                and row.result is not None
                and row.result.status == "COMPLETED"
                and row.result.constraints_revision == context.requirements.revision
            ]
            if len(prior_research) >= MAX_RESEARCH_CALLS_PER_TURN:
                return rejected(ToolError.PREREQUISITE_MISSING)
            if name == ToolName.RESEARCH_HARDWARE:
                try:
                    cur_args = ResearchHardwareArgs.model_validate(call.arguments)
                    cur_sig = (
                        tuple(s.casefold().strip() for s in cur_args.subjects),
                        (cur_args.query or cur_args.question or "").casefold().strip(),
                        cur_args.focus.value,
                        cur_args.source_preference,
                    )
                    for row in prior_research:
                        if row.call.name != ToolName.RESEARCH_HARDWARE.value:
                            continue
                        prev_args = ResearchHardwareArgs.model_validate(row.call.arguments)
                        prev_sig = (
                            tuple(s.casefold().strip() for s in prev_args.subjects),
                            (prev_args.query or prev_args.question or "").casefold().strip(),
                            prev_args.focus.value,
                            prev_args.source_preference,
                        )
                        if cur_sig == prev_sig:
                            return rejected(ToolError.SEMANTIC_MISMATCH)
                except ValidationError:
                    pass
        try:
            args = TOOL_SCHEMAS[name].model_validate(call.arguments)
        except ValidationError:
            return rejected(ToolError.BAD_ARGUMENTS)
        try:
            payload: (
                CatalogResult
                | DetailsResult
                | ComparisonResult
                | BuildResult
                | SearchWebResult
                | ReadWebPageResult
                | ResearchResult
            )
            if isinstance(args, SearchCatalogArgs):
                has_extra_filters = any(
                    (
                        args.semantic_query is not None,
                        args.brand is not None,
                        args.category is not None,
                        args.min_price is not None,
                        args.max_price is not None,
                        args.in_stock_only,
                    )
                )
                if has_extra_filters:
                    products = await self.catalog.search(
                        args.query or "",
                        args.limit,
                        semantic_query=args.semantic_query,
                        brand=args.brand,
                        category=args.category,
                        min_price=args.min_price,
                        max_price=args.max_price,
                        in_stock_only=args.in_stock_only,
                    )
                else:
                    products = await self.catalog.search(
                        args.query or args.semantic_query or "*", args.limit
                    )
                products = [
                    ProductEvidence.model_validate(p.model_dump()) for p in products
                ]
                if len(products) > args.limit or len(
                    {p.product_id for p in products}
                ) != len(products):
                    raise ValueError("Invalid canonical search projection")
                payload = CatalogResult(products=products)
            elif isinstance(args, ProductDetailsArgs):
                product = await self.catalog.get(args.product_id)
                if product is None:
                    return rejected(ToolError.PRODUCT_NOT_FOUND)
                product = ProductEvidence.model_validate(product.model_dump())
                if product.product_id != args.product_id:
                    raise ValueError("Canonical product identity mismatch")
                payload = DetailsResult(product=product)
                products = [product]
            elif isinstance(args, CompareProductsArgs):
                products = []
                seen_ids: set[UUID] = set()
                for identifier in args.product_ids:
                    found = await self.catalog.get(identifier)
                    if found is None:
                        return rejected(ToolError.PRODUCT_NOT_FOUND)
                    found = ProductEvidence.model_validate(found.model_dump())
                    if found.product_id != identifier:
                        raise ValueError("Canonical product identity mismatch")
                    products.append(found)
                    seen_ids.add(found.product_id)
                pools: list[list[ProductEvidence]] = []
                for query in args.queries:
                    matches = await self.catalog.search(query, MAX_SELECTED_PRODUCTS)
                    matches = [
                        ProductEvidence.model_validate(p.model_dump()) for p in matches
                    ]
                    if len(matches) > MAX_SELECTED_PRODUCTS or len(
                        {p.product_id for p in matches}
                    ) != len(matches):
                        raise ValueError("Invalid canonical search projection")
                    pools.append(
                        [p for p in matches if _matches_requested_model(query, p.name)]
                    )
                # A part named by model is not the prebuilt PC that merely lists it. Typed
                # catalog identity prefers parts; once any compared product is a part, a
                # candidate the catalog types as another kind is no stand-in for a subject.
                parts_compared = any(
                    is_catalog_part(p.hardware_type) is True
                    for p in [*products, *(c for pool in pools for c in pool)]
                )
                for pool in pools:
                    preferred = [p for p in pool if is_catalog_part(p.hardware_type) is True]
                    if preferred:
                        pool[:] = preferred
                    elif parts_compared:
                        pool[:] = [
                            p for p in pool if is_catalog_part(p.hardware_type) is not False
                        ]
                for pool in pools:
                    chosen = next((p for p in pool if p.product_id not in seen_ids), None)
                    if chosen is None:
                        return rejected(ToolError.PRODUCT_NOT_FOUND)
                    if not chosen.specifications:
                        detail = await self.catalog.get(chosen.product_id)
                        if detail is not None:
                            detail = ProductEvidence.model_validate(detail.model_dump())
                            if detail.product_id == chosen.product_id:
                                chosen = detail
                    products.append(chosen)
                    seen_ids.add(chosen.product_id)
                payload = ComparisonResult(products=products)
            elif isinstance(args, SearchWebArgs):
                raw = await self.search_client.search(
                    WebSearchQuery(query=args.query, limit=args.limit)
                )
                if raw.note == ToolError.WEB_SEARCH_UNAVAILABLE:
                    return ToolResult(
                        **base, status="FAILED", error=ToolError.WEB_SEARCH_UNAVAILABLE
                    )
                items = [
                    SearchWebItem(
                        title=it.title[:500],
                        url=it.url[:2000],
                        snippet=it.snippet[:2000],
                    )
                    for it in raw.items
                ]
                payload = SearchWebResult(query=args.query, results=items)
                return ToolResult(
                    **base,
                    status="COMPLETED",
                    result=payload,
                    evidence_refs=[],
                )
            elif isinstance(args, ReadWebPageArgs):
                try:
                    payload = await read_page_evidence(self.reader, args)
                except PageOffsetError:
                    return rejected(ToolError.BAD_ARGUMENTS)
                return ToolResult(
                    **base,
                    status="COMPLETED",
                    result=payload,
                    evidence_refs=web_evidence_refs([payload]),
                )
            elif isinstance(
                args,
                (
                    ResearchHardwareArgs,
                    ResearchCompatibilityArgs,
                    ResearchWorkloadArgs,
                    ResearchPCBuildArgs,
                    ResearchDriverArgs,
                ),
            ):
                parts: dict[ComponentCategory, str] = {}
                brands: dict[ComponentCategory, str | None] = {}
                source_ref = None
                if isinstance(args, ResearchPCBuildArgs):
                    builds = [
                        item.result.result
                        for item in project_current_tools(records or [], context)
                        if item.result and isinstance(item.result.result, BuildResult)
                    ]
                    try:
                        parts, source_ref, brands = research_build_subjects(
                            args, context, builds
                        )
                    except ResearchPrerequisiteError:
                        return rejected(ToolError.PREREQUISITE_MISSING)
                try:
                    payload = await research_sources(
                        name,
                        args,
                        self.search_client,
                        self.reader,
                        parts=parts,
                        build_source_ref=source_ref,
                        brands=brands,
                        policy=self.source_policy,
                    )
                except ResearchArgumentsError:
                    return rejected(ToolError.BAD_ARGUMENTS)
                return ToolResult(
                    **base,
                    status="COMPLETED",
                    result=payload,
                    evidence_refs=web_evidence_refs(result_web_pages(payload)),
                )
            else:
                keep_ids = (
                    {
                        part.variant_id
                        for part in context.saved_build.snapshot.parts
                        if part.variant_id is not None
                    }
                    if context.saved_build is not None
                    else set()
                )
                receipt = await run_cpu(
                    lambda: optimize_requirements(
                        context.requirements,
                        context.catalog,
                        self.service,
                        preferred_variant_ids=keep_ids or None,
                    )
                )
                report = verify_receipt(context.requirements, receipt, context.catalog)
                ref = uuid5(context.run_id, canonical_hash(receipt))
                payload = BuildResult(
                    build_ref=ref,
                    receipt=receipt,
                    satisfaction=report,
                    search_evidence=search_report(
                        context.requirements,
                        context.catalog,
                        self.service,
                        receipt,
                        build_ref=ref,
                        preferred_variant_ids=keep_ids or None,
                    ),
                )
                return ToolResult(
                    **base,
                    status="COMPLETED",
                    result=payload,
                    evidence_refs=[f"build:{ref}"],
                )
        except CatalogCategoryUnresolvedError:
            return rejected(ToolError.CATEGORY_UNRESOLVED)
        except BackendUnavailableError:
            return ToolResult(
                **base, status="FAILED", error=ToolError.CATALOG_UNAVAILABLE
            )
        return ToolResult(
            **base,
            status="COMPLETED",
            result=payload,
            evidence_refs=[p.evidence_ref for p in products],
        )


def _format_product_fallback_lines(products: list[ProductEvidence]) -> str:
    return "\n".join(
        f"- **{product.name}** — "
        + (
            f"{product.price_vnd:,} VND"
            if product.price_vnd is not None
            else "chưa có giá xác thực"
        )
        + ("" if product.in_stock is None else " · Còn hàng" if product.in_stock else " · Hết hàng")
        for product in products
    )


MIN_ELLIPSIS_QUOTE_SEGMENT_CHARS = 15
_ELLIPSIS_SPLIT_PATTERN = re.compile(r"(?:\s*(?:\.{3,}|…)\s*)+")
_BUILD_SLOT_MODEL_PATTERNS: tuple[tuple[ComponentCategory, re.Pattern[str]], ...] = (
    (
        ComponentCategory.GPU,
        re.compile(
            r"\b(?:(?:rtx|gtx|rx)\s*[0-9]{4}(?:\s*(?:ti|super|xt|xtx|gre))?|"
            r"arc\s*[ab][0-9]{3})\b",
            re.IGNORECASE,
        ),
    ),
    (
        ComponentCategory.CPU,
        re.compile(
            r"\b(?:ryzen\s*[3579]\s*[0-9]{4}[a-z0-9]*|"
            r"i[3579][-\s]*[0-9]{4,5}[a-z]{0,2}|"
            r"core\s+ultra\s*[579]\s*[0-9]{3}[a-z]{0,2})\b",
            re.IGNORECASE,
        ),
    ),
    (
        ComponentCategory.MAINBOARD,
        re.compile(r"\b([abhxz][4-8][125679]0)(?:[mei])?\b", re.IGNORECASE),
    ),
)


def _normalize_hardware_text(text: str) -> str:
    spaced = re.sub(r"([0-9])(ti|super|xt|xtx|gre)\b", r"\1 \2", text.casefold())
    cleaned = re.sub(r"[^a-z0-9]+", " ", spaced)
    return f" {cleaned.strip()} " if cleaned.strip() else " "


def _extract_slot_model_tokens(
    text: str, pattern: re.Pattern[str]
) -> set[str]:
    tokens: set[str] = set()
    for match in pattern.finditer(text):
        raw = match.group(1) if match.lastindex else match.group(0)
        token = _normalize_hardware_text(raw).strip()
        if token:
            tokens.add(token)
    return tokens


def catalog_model_ids(text: str) -> set[str]:
    return {
        model.replace(" ", "")
        for category, pattern in _BUILD_SLOT_MODEL_PATTERNS
        if category in {ComponentCategory.CPU, ComponentCategory.GPU}
        for model in _extract_slot_model_tokens(text, pattern)
    }


def _matches_requested_model(query: str, product_name: str, *, candidate: bool = False) -> bool:
    """A search candidate can cover one target. A comparison query names one whole target."""
    wanted, found = catalog_model_ids(query), catalog_model_ids(product_name)
    return not wanted or (bool(wanted & found) if candidate else wanted <= found)


def _part_grounding_text(part: ComponentSpec) -> str:
    return " ".join(
        str(v)
        for v in (
            part.name,
            part.brand,
            part.socket,
            part.extra_specs.get("chipset") if part.extra_specs else None,
        )
        if v
    )


def _verify_build_explanation_grounding(
    explanation_text: str,
    build: BuildResult,
    selected_results: Sequence[object],
    saved: object | None,
) -> None:
    """Reject build explanations that contradict a build slot (CPU/GPU/MAINBOARD).

    Comparative prose (e.g. naming an alternative alongside the actual selected
    part for that slot, or referencing a part present in verified evidence) is
    allowed; naming only a foreign model for a slot while omitting the actual
    selected part is rejected.
    """
    selected_build = build.receipt.build
    if selected_build is None or not explanation_text:
        return
    verified_parts: list[str] = [
        _part_grounding_text(part) for part in selected_build.parts.values()
    ]
    if saved is not None and hasattr(saved, "snapshot"):
        verified_parts.extend(part.name for part in saved.snapshot.parts)
    for payload in selected_results:
        if isinstance(payload, DetailsResult):
            verified_parts.append(payload.product.name)
        elif isinstance(payload, (CatalogResult, ComparisonResult)):
            verified_parts.extend(product.name for product in payload.products)
    verified_text = " ".join(verified_parts)
    normalized_verified = _normalize_hardware_text(verified_text)

    for slot, pattern in _BUILD_SLOT_MODEL_PATTERNS:
        mentioned = _extract_slot_model_tokens(explanation_text, pattern)
        if not mentioned:
            continue
        slot_part = selected_build.parts.get(slot)
        slot_text = _part_grounding_text(slot_part) if slot_part is not None else ""
        normalized_slot = _normalize_hardware_text(slot_text)
        slot_tokens = _extract_slot_model_tokens(slot_text, pattern)
        if any(
            token in slot_tokens or f" {token} " in normalized_slot
            for token in mentioned
        ):
            continue
        verified_tokens = _extract_slot_model_tokens(verified_text, pattern)
        foreign = [
            token
            for token in mentioned
            if token not in verified_tokens and f" {token} " not in normalized_verified
        ]
        if foreign:
            logger.warning(
                "validate.build_explanation_mismatch slot=%s foreign=%s mentioned=%s actual=%s",
                slot.value,
                sorted(foreign)[:6],
                sorted(mentioned)[:6],
                slot_part.name if slot_part is not None else None,
            )
            raise AnswerValidationError(
                "Build explanation references hardware not present in verified build",
                repair_code="INVALID_ACTION",
                missing_fields=["submit_result.explanation_must_match_build_parts"],
            )


_PRICE_VND_RE = re.compile(
    r"(?<!\d)(\d{1,3}(?:[.,]\d{3})+|\d+)\s*(?:vnd|vnđ|đồng|đ)\b",
    re.IGNORECASE,
)
_PRICE_BUDGET_PREFIX_RE = re.compile(
    r"(?:dưới|duoi|trên|tren|tầm|tam|khoảng|khoang|tối đa|toi da|ngân sách|ngan sach|"
    r"under|below|above|over|around|budget|max|<=|>=|<|>)\s*$",
    re.IGNORECASE,
)
_CATALOG_ATTR_SPEC_KEYS: dict[str, tuple[str, ...]] = {
    "cores": ("cores", "core_count", "cpu_cores"),
    "threads": ("threads", "thread_count", "cpu_threads"),
    "tdp": ("tdp", "tdp_watts", "tdp_w"),
    "vram": ("vram", "vram_gb", "memory_size_gb"),
    "refresh_hz": ("refresh_hz", "refresh_rate", "refresh_rate_hz"),
}
_CATALOG_ATTR_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "cores": (
        re.compile(r"\b(\d+)\s*(?:nhân|nhan|cores?)(?!\s*(?:i[3579]|ultra))\b", re.IGNORECASE),
        re.compile(r"(?<!xác )(?<!xac )\b(?:số nhân|so nhan|nhân|nhan|cores?)\s*[:=]\s*(\d+)\b", re.IGNORECASE),
    ),
    "threads": (
        re.compile(r"\b(\d+)\s*(?:luồng|luong|threads?)\b", re.IGNORECASE),
        re.compile(r"\b(?:số luồng|so luong|luồng|luong|threads?)\s*[:=]\s*(\d+)\b", re.IGNORECASE),
    ),
    "tdp": (
        re.compile(r"\b(?:tdp|công suất nhiệt|cong suat nhiet)\s*[:=]?\s*(\d+(?:[.,]\d+)?)\s*w\b", re.IGNORECASE),
        re.compile(r"\b(\d+(?:[.,]\d+)?)\s*w\s*\(?\s*tdp\b", re.IGNORECASE),
    ),
    "vram": (
        re.compile(r"\b(?:vram|bộ nhớ đồ họa|bo nho do hoa)\s*[:=]?\s*(\d+(?:[.,]\d+)?)\s*gb\b", re.IGNORECASE),
        re.compile(r"\b(\d+(?:[.,]\d+)?)\s*gb\s*vram\b", re.IGNORECASE),
    ),
    "refresh_hz": (
        re.compile(r"\b(\d+(?:[.,]\d+)?)\s*hz\b", re.IGNORECASE),
    ),
}
_MODEL_DIGIT_TOKEN_RE = re.compile(r"\b[a-z0-9]*\d[a-z0-9]*\b")
_SPEC_UNIT_TOKEN_RE = re.compile(
    r"^\d+(?:gb|tb|mb|kb|hz|mhz|ghz|w|mm|cm|ms|inch|in|v|a|x|rpm|db|dba|nm)$"
)
_LEADING_NUMBER_RE = re.compile(r"^\s*(\d+(?:[.,]\d+)?)")


def _parse_decimal(raw: str) -> Decimal | None:
    try:
        return Decimal(raw.replace(",", ".").strip())
    except InvalidOperation:
        return None


REPAIR_FIGURES_SHOWN = 4


def _figure_list(values: Sequence[Decimal | int] | set[Decimal] | set[int]) -> str:
    """A few figures for repair feedback, smallest first (bounded, never a whole spec table)."""
    ordered = sorted(values)
    shown = ", ".join(f"{v:,}" if isinstance(v, int) else f"{v.normalize():f}" for v in ordered[:REPAIR_FIGURES_SHOWN])
    return shown + (f" (+{len(ordered) - REPAIR_FIGURES_SHOWN} more)" if len(ordered) > REPAIR_FIGURES_SHOWN else "")


def _canonical_attr_values(product: ProductEvidence, attr: str) -> set[Decimal]:
    values: set[Decimal] = set()
    keys = _CATALOG_ATTR_SPEC_KEYS[attr]
    for key, raw in product.specifications.items():
        if key.casefold() not in keys:
            continue
        if isinstance(raw, bool):
            continue
        if isinstance(raw, (int, float)):
            values.add(Decimal(str(raw)))
        elif isinstance(raw, str):
            match = _LEADING_NUMBER_RE.match(raw)
            if match:
                parsed = _parse_decimal(match.group(1))
                if parsed is not None:
                    values.add(parsed)
    return values


def _figures(text: str) -> set[str]:
    """Number-with-unit tokens in `text` ("1000hz", "16000dpi"), spaces between them ignored."""
    packed = "".join(text.casefold().replace(",", ".").split())
    return {
        token
        for token in _MODEL_DIGIT_TOKEN_RE.findall(packed)
        if any(c.isdigit() for c in token) and any(c.isalpha() for c in token)
    }


def _typed_figures(product: ProductEvidence) -> set[str]:
    """Every number-with-unit figure any typed specification of the product carries.

    "1000Hz" in an explanation is a polling rate when the product's own typed spec says so; it
    is a refresh-rate claim only when nothing typed explains the figure.
    """
    found: set[str] = set()
    for raw in product.specifications.values():
        for item in raw if isinstance(raw, (list, tuple)) else [raw]:
            if isinstance(item, str):
                found |= _figures(item)
    return found


def _match_segment_products(
    segment: str,
    products: Sequence[ProductEvidence],
    normalized_names: list[str],
    unique_tokens: list[set[str]],
) -> list[ProductEvidence]:
    norm_seg = _normalize_hardware_text(segment)
    # 1. Exact full product name match takes precedence
    exact = [
        product
        for product, name in zip(products, normalized_names, strict=True)
        if name and name in norm_seg
    ]
    if exact:
        return exact
    # 2. Unique distinguishing model tokens (tokens with digits unique to one product)
    seg_tokens = set(_MODEL_DIGIT_TOKEN_RE.findall(norm_seg))
    # 3. The typed brand, when exactly one cited product carries it (a mention such as "Razer
    # Basilisk V3 X" names the product although its catalog name is longer).
    brands = [_normalize_hardware_text(product.brand_name or "").strip() for product in products]
    padded = f" {norm_seg} "
    return [
        product
        for product, tokens, brand in zip(products, unique_tokens, brands, strict=True)
        if (tokens and seg_tokens.intersection(tokens))
        or (brand and brands.count(brand) == 1 and f" {brand} " in padded)
    ]


def _verify_catalog_explanation_grounding(
    explanation_text: str,
    products: Sequence[ProductEvidence],
    *,
    catalog_only: bool = False,
    user_message: str = "",
) -> None:
    """Reject catalog explanations that contradict verified prices/specs or state
    unsupported numeric technical/FPS claims on catalog-only data.

    An FPS figure the user wrote is a target to restate, not a benchmark claim."""
    from ai_service.capabilities.assistant.requirements.units import (
        MEASUREMENT,
        UNIT_ALIASES,
    )

    if not explanation_text or not products:
        return
    if catalog_only:
        user_fps = {
            m.group(1).replace(",", ".")
            for m in MEASUREMENT.finditer(user_message.casefold())
            if UNIT_ALIASES.get(m.group(2).casefold(), (None, 0))[0] == "FPS"
        }
        for match in MEASUREMENT.finditer(explanation_text.casefold()):
            if (
                UNIT_ALIASES.get(match.group(2).casefold(), (None, 0))[0] == "FPS"
                and match.group(1).replace(",", ".") not in user_fps
            ):
                raise AnswerValidationError(
                    "Catalog-only explanation cannot assert unsupported FPS measurements",
                    repair_code="MISSING_EVIDENCE",
                    missing_fields=["submit_result.explanation"],
                    reason=SubmissionReason.SPEC,
                )
    normalized_names = [_normalize_hardware_text(p.name) for p in products]
    token_sets = [set(_MODEL_DIGIT_TOKEN_RE.findall(name)) for name in normalized_names]
    # A model token names a product, or the colour variants of one model; a token every cited
    # product carries (a shared series) names none of them.
    unique_tokens = [
        {
            tok
            for tok in tokens
            if len(tok) >= 3
            and not _SPEC_UNIT_TOKEN_RE.fullmatch(tok)
            and (carriers := sum(1 for other in token_sets if tok in other)) >= 1
            and (carriers < len(token_sets) or len(token_sets) == 1)
        }
        for tokens in token_sets
    ]

    # Split into lines and sentence clauses while tracking the active product heading.
    segments: list[tuple[str, list[ProductEvidence]]] = []
    active_targets: list[ProductEvidence] = list(products)
    for raw_line in explanation_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        clauses = [c.strip() for c in re.split(r"(?<=[.;!?])\s+(?!\d)", line) if c.strip()]
        names_subject = False
        for clause in clauses:
            matched = _match_segment_products(clause, products, normalized_names, unique_tokens)
            if matched:
                # The first product a line names is its subject and the heading of the lines
                # that follow; a later mention in the same line is a comparison ("similar to
                # X"), checked against its own product but not a new heading.
                if not names_subject:
                    active_targets = matched
                    names_subject = True
                segments.append((clause, matched))
            else:
                segments.append((clause, active_targets))

    for clause, targets in segments:
        # 1. Price check (only explicit VND amounts, excluding budget thresholds)
        allowed_prices = {p.price_vnd for p in targets if p.price_vnd is not None}
        for match in _PRICE_VND_RE.finditer(clause):
            prefix = clause[max(0, match.start() - 24) : match.start()]
            if _PRICE_BUDGET_PREFIX_RE.search(prefix):
                continue
            stated_price = int(match.group(1).replace(".", "").replace(",", ""))
            if stated_price not in allowed_prices:
                raise AnswerValidationError(
                    "Catalog explanation states a price that does not match the cited product",
                    repair_code="MISSING_EVIDENCE",
                    missing_fields=[
                        "submit_result.explanation",
                        (
                            f"Stated price {stated_price:,} is not a verified price of the "
                            f"cited product(s); verified: {_figure_list(allowed_prices)}"
                        ),
                    ],
                    reason=SubmissionReason.PRICE,
                )
        # 2. Labeled attribute checks (cores, threads, tdp, vram, refresh_hz). A product's own
        # name is a label, not a claim (names carry spec words such as "100Hz").
        claims = clause
        for product in products:
            claims = claims.replace(product.name, " ")
        for attr, patterns in _CATALOG_ATTR_PATTERNS.items():
            per_target = [_canonical_attr_values(p, attr) for p in targets]
            matches = [m for pattern in patterns for m in pattern.finditer(claims)]
            if all(per_target):
                allowed_vals = set().union(*per_target)
                stated_vals = {
                    value for m in matches if (value := _parse_decimal(m.group(1))) is not None
                }
                # A clause that also states the product's own value mentions other things too (a
                # class of products, a rival); who owns the other figure is not determined here.
                if stated_vals and stated_vals.isdisjoint(allowed_vals):
                    raise AnswerValidationError(
                        f"Catalog explanation states {attr}={min(stated_vals)} contradicting verified product specifications",
                        repair_code="MISSING_EVIDENCE",
                        missing_fields=[
                            "submit_result.explanation",
                            (
                                f"A sentence states {attr} {_figure_list(stated_vals)}, which "
                                "is not a verified value of the cited product(s); verified: "
                                f"{_figure_list(allowed_vals)}. State each product's own "
                                "verified value; a figure from the request is not a product "
                                "value."
                            ),
                        ],
                        reason=SubmissionReason.SPEC,
                    )
            elif catalog_only and not any(per_target):
                typed = set().union(*(_typed_figures(p) for p in targets))
                if any(
                    not (_figures(m.group(0)) & typed) for m in matches
                ):
                    raise AnswerValidationError(
                        f"Catalog explanation states unsupported {attr} not present in product specifications",
                        repair_code="MISSING_EVIDENCE",
                        missing_fields=["submit_result.explanation"],
                        reason=SubmissionReason.SPEC,
                    )


def matches_source_content(quote: str, content: str) -> bool:
    """Verify a web excerpt is verbatim in source content, allowing ordered ellipsis splits."""
    stripped = quote.strip()
    if not stripped or not content:
        return False
    if quote in content or stripped in content:
        return True
    folded_content = " ".join(content.split()).casefold()
    folded_quote = " ".join(stripped.split()).casefold()
    if folded_quote in folded_content:
        return True
    if "..." not in stripped and "…" not in stripped:
        return False
    segments = [
        " ".join(part.split()).casefold()
        for part in _ELLIPSIS_SPLIT_PATTERN.split(stripped)
        if part.strip()
    ]
    if not segments or any(
        len(segment) < MIN_ELLIPSIS_QUOTE_SEGMENT_CHARS for segment in segments
    ):
        return False
    cursor = 0
    for segment in segments:
        pos = folded_content.find(segment, cursor)
        if pos < 0:
            return False
        cursor = pos + len(segment)
    return True


EVIDENCE_REF_HINT_ITEMS = 3
EVIDENCE_REF_HINT_VALID_REFS = 6


def _evidence_ref_hints(candidate: AnswerCandidate, known: set[str]) -> list[str]:
    """Which submitted refs were refused, and the refs the ledger actually holds.

    Bounded (a few refs, never the ledger). A refused ref is paired with the valid refs of the
    same catalog item when there are any, so a wrong digest points at the right ref; refs for
    items the ledger does not hold are answered with a short sample of what it does hold.
    """
    submitted = candidate.evidence_refs
    duplicated = [ref for ref, count in Counter(submitted).items() if count > 1]
    unknown = [ref for ref in dict.fromkeys(submitted) if ref not in known]
    by_item: dict[str, list[str]] = {}
    for ref in sorted(known):
        item = ":".join(ref.split(":")[:3])
        by_item.setdefault(item, []).append(ref)
    hints = [
        f"Repeated reference, cite it once: {ref}"
        for ref in duplicated[:EVIDENCE_REF_HINT_ITEMS]
    ]
    unmatched = False
    for ref in unknown[:EVIDENCE_REF_HINT_ITEMS]:
        valid = by_item.get(":".join(ref.split(":")[:3]), []) if ref.startswith("catalog:") else []
        if valid:
            hints.append(
                f"Not current evidence: {ref}. Valid ref for this item: {'; '.join(valid[:2])}"
            )
        else:
            unmatched = True
            hints.append(f"Not current evidence: {ref}")
    if unmatched:
        sample = sorted(known)[:EVIDENCE_REF_HINT_VALID_REFS]
        hints.append(
            "Cite only refs returned by this turn's tools, copied exactly. "
            f"Current refs ({len(sample)} of {len(known)}): {'; '.join(sample)}"
            if sample
            else "No evidence is current for this request: call a tool before citing refs."
        )
    return hints


def validate_answer(
    candidate: AnswerCandidate,
    ledger: list[ToolResult],
    context: ToolContext,
    required: list[CompletionRequirement],
) -> ValidatedAnswer:
    """Complete every trusted task. Render facts from DTOs, omit unverified prose.

    A caller must supply application-validated completion requirements, not a
    replacement task selected by the model. Clarification does not complete BUILD.
    """
    candidate = AnswerCandidate.model_validate(candidate.model_dump())
    context = ToolContext.model_validate(context.model_dump())
    ledger = [ToolResult.model_validate(item.model_dump()) for item in ledger]
    if not required or candidate.clarification_fields:
        raise ValueError("Unvalidated completion/clarification requirements")
    if len({item.tool_call_id for item in ledger}) != len(ledger):
        raise ValueError("Duplicate tool ledger identity")
    if any(
        item.constraints_revision != context.requirements.revision for item in ledger
    ):
        raise ValueError("Tool result constraints revision mismatch")
    results = [item for item in ledger if item.status == "COMPLETED"]
    known = {ref for item in results for ref in item.evidence_refs}
    if context.saved_build:
        known.add(context.saved_build.evidence_ref)
    selected = set(candidate.evidence_refs)
    saved = (
        context.saved_build
        if context.saved_build and context.saved_build.evidence_ref in selected
        else None
    )
    if not selected <= known or len(selected) != len(candidate.evidence_refs):
        raise AnswerValidationError(
            "Unknown or duplicate evidence reference",
            repair_code="MISSING_EVIDENCE",
            missing_fields=["submit_result.refs", *_evidence_ref_hints(candidate, known)],
        )
    selected_entries = [
        item for item in results if selected.intersection(item.evidence_refs)
    ]
    selected_results = [item.result for item in selected_entries]
    builds = [p for p in selected_results if isinstance(p, BuildResult)]
    build = next((p for p in builds if p.build_ref == candidate.build_ref), None)
    if candidate.build_ref is not None and build is None:
        raise AnswerValidationError(
            "Unknown build evidence reference",
            reason=SubmissionReason.BUILD_REF,
            repair_code="MISSING_EVIDENCE",
            missing_fields=(
                ["call_build_pc_first_then_submit_its_build_ref"]
                if not builds
                else ["submit_result.build_ref"]
            ),
        )
    if candidate.build_ref is not None and any(
        isinstance(p, ResearchResult)
        and p.tool == ToolName.RESEARCH_PC_BUILD
        and p.build_source_ref != f"build:{candidate.build_ref}"
        for p in selected_results
    ):
        # research_pc_build defaults to the saved build when build_ref is omitted.
        # A part that presents build X must not cite a review of a different build;
        # reviewing the saved build belongs to a part without this build_ref.
        raise AnswerValidationError(
            "Build research does not belong to the submitted build",
            reason=SubmissionReason.BUILD_REF,
            repair_code="MISSING_EVIDENCE",
            missing_fields=["research_pc_build.build_ref"],
        )
    from .evidence_requirements import comparison_gaps

    for task in required:
        task = CompletionRequirement.model_validate(task.model_dump())
        if task.kind == "BUILD":
            if (
                build is None
                or task.constraints_revision != context.requirements.revision
                or build.receipt.outcome not in {"BUILT", "INFEASIBLE"}
            ):
                raise AnswerValidationError(
                    "Build completion requires a verified optimizer outcome",
                    reason=SubmissionReason.BUILD_REF,
                    repair_code="MISSING_EVIDENCE",
                    missing_fields=["submit_result.build_ref"],
                )
            if build.receipt.compilation.state_hash != canonical_hash(
                context.requirements
            ):
                raise ValueError("Build completion refers to different requirements")
        elif task.kind == "COMPARE" and task.subjects:
            if gaps := comparison_gaps(task.subjects, results, selected):
                raise AnswerValidationError(
                    "Comparison completion requires a product for every requested subject",
                    repair_code="TASK_INCOMPLETE",
                    missing_fields=gaps,
                    reason=SubmissionReason.COMPARISON,
                )
        elif task.kind == "COMPARE":
            if not any(
                isinstance(p, ComparisonResult)
                and set(task.product_ids)
                == {product.product_id for product in p.products}
                and all(product.evidence_ref in selected for product in p.products)
                for p in selected_results
            ):
                raise AnswerValidationError(
                    "Comparison completion requires all requested canonical products",
                    repair_code="TASK_INCOMPLETE",
                    missing_fields=["submit_result.refs"],
                    reason=SubmissionReason.COMPARISON,
                )
        elif task.kind == "EXPLAIN_SAVED_BUILD":
            if saved is None or task.saved_build_ref != saved.evidence_ref:
                raise ValueError(
                    "Saved build completion requires the exact authorized snapshot"
                )
        elif task.product_ids:
            products = [
                product
                for payload in selected_results
                for product in (
                    [payload.product]
                    if isinstance(payload, DetailsResult)
                    else payload.products
                    if isinstance(
                        payload,
                        (CatalogResult, ComparisonResult),
                    )
                    else []
                )
                if product.evidence_ref in selected
            ]
            if not set(task.product_ids) <= {
                product.product_id for product in products
            }:
                raise AnswerValidationError(
                    "Answer must cover the selected canonical products",
                    repair_code="TASK_INCOMPLETE",
                    missing_fields=["submit_result.refs"],
                )
        elif task.kind == "ANSWER":
            has_non_build = any(
                not isinstance(p, BuildResult) for p in selected_results
            )
            has_build_research = any(
                entry.tool == ToolName.RESEARCH_PC_BUILD for entry in selected_entries
            )
            has_build_task = any(other.kind == "BUILD" for other in required)
            if not selected_results and saved is None:
                raise AnswerValidationError(
                    "Answer completion requires typed evidence",
                    repair_code="MISSING_EVIDENCE",
                    missing_fields=["submit_result.refs"],
                )
            if builds and saved is None and not has_non_build:
                raise AnswerValidationError(
                    "ANSWER task cannot be completed using only BuildResult evidence",
                    repair_code="TASK_INCOMPLETE",
                    missing_fields=["submit_result.refs"],
                )
            if (
                not has_build_task
                and (builds or candidate.build_ref is not None)
                and saved is None
                and not has_build_research
            ):
                raise AnswerValidationError(
                    "Standalone ANSWER task cannot cite unrelated BuildResult evidence",
                    repair_code="TASK_INCOMPLETE",
                    missing_fields=["submit_result.refs"],
                )
        elif not selected_results and saved is None:
            raise AnswerValidationError(
                "Answer completion requires typed evidence",
                repair_code="MISSING_EVIDENCE",
                missing_fields=["submit_result.refs"],
            )
    explanation_text = ""
    if candidate.explanation is not None:
        refs = candidate.explanation.evidence_refs
        if len(set(refs)) != len(refs) or not set(refs) <= selected:
            raise AnswerValidationError(
                "Explanation must cite selected canonical evidence",
                repair_code="MISSING_EVIDENCE",
                missing_fields=["submit_result.refs"],
            )
        if re.search(r"https?://|www\.", candidate.explanation.text, re.IGNORECASE):
            raise AnswerValidationError(
                "Server owns web citation links",
                repair_code="INVALID_ACTION",
                missing_fields=["remove_urls_from_text"],
            )
        explanation_text = candidate.explanation.text.strip()

    canonical_blocks: list[str] = []
    # Blocks the published structured fields (product cards) already carry in full.
    structured_blocks: list[str] = []
    # Canonical block -> the same facts without what that product's card already shows.
    detail_forms: dict[str, str] = {}
    has_verified_evidence = False
    if saved:
        snapshot = saved.snapshot
        saved_lines = [
            "### Cấu hình đã lưu"
            + (" (STALE)" if snapshot.stale else "")
            + "\n*chi phí lịch sử, không phải báo giá hiện tại.*",
            *(
                f"- **{part.slot}**: {part.name} — {part.spending_vnd:,} VND"
                + (
                    " *(đã có)*"
                    if part.is_owned
                    else " *(pinned)*"
                    if part.is_pinned
                    else ""
                )
                for part in snapshot.parts
            ),
            f"**Tổng chi phí đã lưu:** {snapshot.total_spending_vnd:,} VND.",
        ]
        canonical_blocks.append("\n".join(saved_lines))
        has_verified_evidence = True
    rendered: set[str] = set()
    web_pages = list(
        {
            page.evidence_ref: page
            for payload in selected_results
            for page in result_web_pages(payload)
            if page.status == WebPageReadStatus.READABLE
            and (
                page.evidence_ref in selected
                or any(fact.evidence_ref in selected for fact in page.facts)
            )
        }.values()
    )
    pages_by_ref = {page.evidence_ref: page for page in web_pages}
    for excerpt in candidate.web_excerpts:
        page = pages_by_ref.get(excerpt.evidence_ref)
        content = (page.content or "") if page is not None else ""
        matched = matches_source_content(excerpt.quote, content)
        if page is None or excerpt.evidence_ref not in selected or not matched:
            raise AnswerValidationError(
                "Web excerpt must match selected source content",
                reason=SubmissionReason.QUOTE,
                repair_code="MISSING_EVIDENCE",
                missing_fields=["submit_result.quotes_must_be_verbatim"],
            )

    excerpt_refs = {excerpt.evidence_ref for excerpt in candidate.web_excerpts}
    for payload in selected_results:
        if isinstance(payload, ResearchResult) and not any(
            page.evidence_ref in excerpt_refs
            or any(fact.evidence_ref in selected for fact in page.facts)
            for page in result_web_pages(payload)
        ):
            readable_passage_ref = next(
                (
                    page.passages[0].evidence_ref
                    for page in result_web_pages(payload)
                    if page.status == WebPageReadStatus.READABLE
                    and page.evidence_ref
                    and page.passages
                ),
                None,
            )
            hint = (
                f"submit_result.refs (use passage ref '{readable_passage_ref}') or submit_result.quotes"
                if readable_passage_ref
                else "submit_result.quotes"
            )
            raise AnswerValidationError(
                "Research answer requires selected source excerpts, passage refs (#p1), or typed facts",
                repair_code="MISSING_EVIDENCE",
                missing_fields=[hint],
            )

    if candidate.review is not None:
        if not web_pages:
            raise AnswerValidationError(
                "Product review requires read web page evidence",
                repair_code="MISSING_EVIDENCE",
                reason=SubmissionReason.REVIEW,
                missing_fields=["submit_result.refs", "submit_result.quotes"],
            )
        if not candidate.web_excerpts:
            raise AnswerValidationError(
                "Product review requires source excerpts",
                repair_code="MISSING_EVIDENCE",
                reason=SubmissionReason.REVIEW,
                missing_fields=["submit_result.quotes"],
            )
        review_fields = [
            candidate.review.product_name,
            candidate.review.summary,
            *candidate.review.pros,
            *candidate.review.cons,
            candidate.review.verdict,
        ]
        if any(
            re.search(r"https?://|www\.", text, re.IGNORECASE) for text in review_fields
        ):
            raise AnswerValidationError(
                "Server owns web citation links",
                repair_code="INVALID_ACTION",
                missing_fields=["remove_urls_from_text"],
            )

    fact_lines: list[str] = []
    for page in web_pages:
        for evidence in page.facts:
            if (
                evidence.evidence_ref not in selected
                or evidence.evidence_ref in rendered
            ):
                continue
            fact = evidence.fact
            if fact.fact_status == WebFactStatus.SUPPORTED:
                assert fact.value is not None
                dimensions = " × ".join(f"{value:g}" for value in fact.value)
                fact_lines.append(
                    f"- **{fact.model}** — kích thước công bố: {dimensions} {fact.unit} (theo nguồn, chưa kết luận fit/compatibility)."
                )
            elif fact.fact_status == WebFactStatus.UNKNOWN:
                fact_lines.append(
                    f"- **{fact.model}** — UNKNOWN: nguồn chưa cung cấp kích thước mm theo template hỗ trợ."
                )
            else:
                fact_lines.append(
                    f"- **{fact.model}** — CONFLICT: các giá trị kích thước trong nguồn mâu thuẫn; chưa kết luận."
                )
            rendered.add(evidence.evidence_ref)
    if fact_lines:
        canonical_blocks.append("\n".join(fact_lines))
        has_verified_evidence = True

    fallback_catalog_products: list[ProductEvidence] = []
    for payload in selected_results:
        if isinstance(payload, BuildResult):
            report = verify_receipt(
                context.requirements, payload.receipt, context.catalog
            )
            if report != payload.satisfaction:
                raise ValueError("Saved satisfaction evidence mismatch")
            key = str(payload.build_ref)
            if key not in rendered:
                canonical_blocks.append(
                    grounded_summary(
                        payload.receipt,
                        report,
                        include_parts=not explanation_text,
                    )
                )
                rendered.add(key)
                has_verified_evidence = True
        elif isinstance(payload, (DetailsResult, CatalogResult, ComparisonResult)):
            products = (
                [payload.product]
                if isinstance(payload, DetailsResult)
                else payload.products
            )
            for product in products:
                if (
                    product.evidence_ref not in selected
                    or product.evidence_ref in rendered
                ):
                    continue
                rendered.add(product.evidence_ref)
                fallback_catalog_products.append(product)
                has_verified_evidence = True
        elif isinstance(payload, (ReadWebPageResult, SearchWebResult, ResearchResult)):
            continue

    from .evidence_requirements import (
        catalog_fields,
        requests_general_catalog_specs,
    )

    missing_specs = False
    catalog_refs = {product.evidence_ref for product in fallback_catalog_products}
    catalog_only = (
        bool(catalog_refs)
        and selected == catalog_refs
        and all(
            isinstance(item, (CatalogResult, DetailsResult, ComparisonResult))
            for item in selected_results
        )
    )
    bindings = candidate.catalog_bindings
    if bindings and (
        candidate.specs
        or {b.ref for b in bindings} - selected
        or len({(b.ref, b.key) for b in bindings}) != len(bindings)
    ):
        raise AnswerValidationError(
            "Select unique fields on the cited products",
            repair_code="MISSING_EVIDENCE",
            missing_fields=["submit_result.specs"],
        )
    if (bindings and ({b.ref for b in bindings} - catalog_refs)) or (
        candidate.specs and not catalog_refs
    ):
        raise AnswerValidationError(
            "Select catalog products for specification fields",
            repair_code="MISSING_EVIDENCE",
            missing_fields=["submit_result.refs"],
        )
    rendered_specs = False
    rendered_product_refs: set[str] = set()
    is_compare_task = any(task.kind == "COMPARE" for task in required)
    is_compare = is_compare_task or any(
        isinstance(item, ComparisonResult) for item in selected_results
    )
    task_message = context.task_message or ""
    general_spec_request = requests_general_catalog_specs(task_message)
    slots = context.route.attributes_for(None) if context.route is not None else []
    if fallback_catalog_products and (catalog_only or bindings or candidate.specs):
        targets = {pid for task in required for pid in task.product_ids}
        for product in fallback_catalog_products:
            present_fields, incomplete = catalog_fields(
                task_message, candidate, product,
                catalog_only=catalog_only, general_spec_request=general_spec_request,
                asked=bool(slots), scope=fallback_catalog_products,
            )
            if not present_fields and not incomplete:
                continue
            rendered_specs = True
            rendered_product_refs.add(product.evidence_ref)
            if targets and product.product_id not in targets:
                raise AnswerValidationError(
                    "Specification evidence outside the selected products",
                    repair_code="MISSING_EVIDENCE",
                    missing_fields=["submit_result.refs"],
                )
            # Render verified canonical values directly from the catalog snapshot.
            lines = [_format_product_fallback_lines([product])]
            field_lines: list[str] = []
            for field, value in present_fields.items():
                if field not in TOP_LEVEL_CATALOG_KEYS:
                    field_lines.append(f"  - {field.replace('_', ' ')}: {value}")
            if incomplete:
                missing_specs = True
                field_lines.append(
                    "  - Catalog chưa đủ dữ liệu để xác nhận toàn bộ thông số yêu cầu."
                )
            block = "\n".join([*lines, *field_lines])
            canonical_blocks.append(block)
            if len({p.product_id for p in fallback_catalog_products}) <= MAX_PUBLIC_PRODUCTS:
                # The card shows this product's name, price and stock; keep only the asked fields.
                if field_lines:
                    detail_forms[block] = "\n".join([f"- **{product.name}**", *field_lines])
                else:
                    structured_blocks.append(block)
    if fallback_catalog_products:
        unrendered_products = [
            product
            for product in fallback_catalog_products
            if product.evidence_ref not in rendered_product_refs
        ]
        if unrendered_products and (
            rendered_specs or is_compare or not explanation_text
        ):
            listing = _format_product_fallback_lines(unrendered_products)
            canonical_blocks.append(listing)
            if len({p.product_id for p in fallback_catalog_products}) <= MAX_PUBLIC_PRODUCTS:
                # Name, price and stock are exactly what the published card shows.
                structured_blocks.append(listing)
        if is_compare:
            products_without_specs = [
                product.name
                for product in fallback_catalog_products
                if not product.specifications
            ]
            if len(products_without_specs) == len(fallback_catalog_products):
                canonical_blocks.append(
                    "*Lưu ý: Catalog hiện chưa có thông số kỹ thuật chi tiết cho các sản phẩm trên; so sánh dựa trên giá bán và tình trạng tồn kho hiện có.*"
                )
            elif products_without_specs:
                canonical_blocks.append(
                    "*Lưu ý: Catalog hiện chưa có thông số kỹ thuật chi tiết cho: "
                    + ", ".join(products_without_specs)
                    + ".*"
                )

    if web_pages:
        citations: list[str] = []
        for page in web_pages:
            citation_key = "source:" + page.final_url
            if (
                page.evidence_ref in selected
                or any(fact.evidence_ref in selected for fact in page.facts)
            ) and citation_key not in rendered:
                title_display = page.title or page.final_url
                citations.append(f"- [{title_display}]({page.final_url})")
                rendered.add(citation_key)
        # Catalog/build output stays canonical even when web sources are selected.
        candidate_body = ""
        if re.search(r"https?://|www\.", candidate.text, re.IGNORECASE):
            raise AnswerValidationError(
                "Server owns web citation links",
                repair_code="INVALID_ACTION",
                missing_fields=["remove_urls_from_text"],
            )
        if not has_verified_evidence and not canonical_blocks:
            if not candidate.text.strip():
                raise AnswerValidationError(
                    "Web answer candidate must provide synthesized text",
                    repair_code="TASK_INCOMPLETE",
                    missing_fields=["submit_result.explanation"],
                )
            if not candidate.web_excerpts:
                raise AnswerValidationError(
                    "Web answer requires source excerpts",
                    repair_code="MISSING_EVIDENCE",
                    missing_fields=["submit_result.quotes"],
                )
        if candidate.review is not None:
            review_parts = [
                f"### Đánh giá: {candidate.review.product_name}",
                candidate.review.summary,
            ]
            if candidate.review.pros:
                review_parts.append(
                    "**Ưu điểm:**\n"
                    + "\n".join(f"- {pro}" for pro in candidate.review.pros)
                )
            if candidate.review.cons:
                review_parts.append(
                    "**Nhược điểm:**\n"
                    + "\n".join(f"- {con}" for con in candidate.review.cons)
                )
            review_parts.append(f"**Tổng kết:**\n{candidate.review.verdict}")
            candidate_body = "\n\n".join(review_parts)
            candidate_body += (
                "\n\nNội dung nguồn tham khảo (chưa xác thực thông số/điều kiện đo):\n"
            )
            candidate_body += "\n\n".join(
                "\n".join("> " + line for line in excerpt.quote.splitlines())
                for excerpt in candidate.web_excerpts
            )
        elif candidate.web_excerpts:
            # Render exact quotes for both web-only and mixed answers, never
            # unrestricted model narration. Attribution is not verification.
            candidate_body = (
                "Nội dung nguồn tham khảo (chưa xác thực thông số/điều kiện đo):\n"
            )
            candidate_body += "\n\n".join(
                "\n".join("> " + line for line in excerpt.quote.splitlines())
                for excerpt in candidate.web_excerpts
            )
        if citations:
            citation_block = "Nguồn tham khảo:\n" + "\n".join(citations)
            candidate_body = f"{candidate_body}\n\n{citation_block}".strip()
        if candidate_body:
            canonical_blocks.append(candidate_body)
            has_verified_evidence = True

    # Prevent internal web evidence/passage references from leaking into user-facing prose
    # using exact canonical ledger refs (no regex heuristics).
    internal_web_refs: set[str] = set()
    for item in ledger:
        for page in result_web_pages(item.result):
            if page.evidence_ref:
                internal_web_refs.add(page.evidence_ref)
            for passage in page.passages:
                internal_web_refs.add(passage.evidence_ref)
            for page_fact in page.facts:
                internal_web_refs.add(page_fact.evidence_ref)
    if internal_web_refs:
        prose_to_check: list[str] = []
        if explanation_text:
            prose_to_check.append(explanation_text)
        if candidate.review is not None:
            prose_to_check.extend(
                [
                    candidate.review.summary,
                    candidate.review.verdict,
                    *candidate.review.pros,
                    *candidate.review.cons,
                ]
            )
        if any(
            ref in text for text in prose_to_check for ref in internal_web_refs
        ):
            raise AnswerValidationError(
                "User-facing prose must not expose internal web evidence or passage references",
                repair_code="INVALID_ACTION",
                missing_fields=["remove_internal_refs_from_text"],
            )

    partial_research = False
    is_built_answer = build is not None and build.receipt.outcome == "BUILT"
    selected_web_refs = selected | {ex.evidence_ref for ex in candidate.web_excerpts}
    for payload in selected_results:
        if isinstance(payload, ResearchResult):
            research_lines = [
                "Nguồn nghiên cứu đã tra (READABLE chỉ xác nhận đọc được nguồn):",
                *(
                    f"- {', '.join(section.subjects)}: {section.status.value}; "
                    f"official domain: {section.official_source_status.value}; "
                    + "; ".join(
                        f"{step.tier.value}: {step.status.value}"
                        for step in section.search_steps
                    )
                    for section in payload.sections
                ),
            ]
            for section in payload.sections:
                if section.page_subjects is None:
                    continue
                cited_page_refs = {
                    page.evidence_ref
                    for page in section.pages
                    if page.evidence_ref
                    and (
                        page.evidence_ref in selected_web_refs
                        or any(fact.evidence_ref in selected for fact in page.facts)
                    )
                }
                if not cited_page_refs:
                    continue
                missing_from_retrieval = list(section.missing_subjects or [])
                missing_set = set(missing_from_retrieval)
                cited_subjects = {
                    subj
                    for ref in cited_page_refs
                    for subj in section.page_subjects.get(ref, [])
                }
                omitted_from_selection = [
                    subj
                    for subj in section.subjects
                    if subj not in cited_subjects and subj not in missing_set
                ]
                if omitted_from_selection:
                    missing_desc = (
                        "Selected web evidence does not cover all researched subjects: "
                        + ", ".join(omitted_from_selection)
                    )
                    raise AnswerValidationError(
                        missing_desc,
                        repair_code="MISSING_EVIDENCE",
                        missing_fields=["submit_result.refs", missing_desc],
                    )
                if missing_from_retrieval:
                    if not is_built_answer:
                        partial_research = True
                    research_lines.append(
                        "Chưa có đủ nguồn bằng chứng đọc được cho: "
                        + ", ".join(missing_from_retrieval)
                        + "."
                    )
                review_unavailable = any(
                    step.tier == SourceTier.INDEPENDENT_REVIEW
                    for step in section.search_steps
                ) and not any(
                    step.tier
                    in {SourceTier.INDEPENDENT_REVIEW, SourceTier.GENERAL_WEB}
                    and step.status == ResearchSourceStatus.READABLE
                    for step in section.search_steps
                )
                cited_tiers = {
                    section.page_tiers[ref]
                    for ref in cited_page_refs
                    if section.page_tiers and ref in section.page_tiers
                }
                if review_unavailable and cited_tiers == {SourceTier.OFFICIAL.value}:
                    if not is_built_answer:
                        partial_research = True
                    research_lines.append(
                        "Lưu ý: Chỉ truy xuất được nguồn chính hãng/thông số nhà sản xuất, "
                        "chưa có bài đánh giá độc lập thực tế cho yêu cầu này."
                    )
            if payload.missing_conditions:
                research_lines.append(
                    "Điều kiện benchmark chưa được cung cấp: "
                    + ", ".join(
                        condition.value for condition in payload.missing_conditions
                    )
                    + ". Không suy ra FPS cho điều kiện chưa rõ."
                )
            canonical_blocks.append("\n".join(research_lines))
            has_verified_evidence = True

    if not has_verified_evidence and not canonical_blocks:
        raise ValueError("Answer completion has no renderable evidence")
    if is_compare_task:
        bare_listing = _format_product_fallback_lines(fallback_catalog_products).strip()
        if not explanation_text or explanation_text.strip() == bare_listing:
            raise AnswerValidationError(
                "Comparison completion requires a grounded consultation comparing the selected products, not only a bare product listing",
                repair_code="TASK_INCOMPLETE",
                missing_fields=["submit_result.explanation"],
                reason=SubmissionReason.COMPARISON,
            )
    if (
        explanation_text
        and build is not None
        and build.receipt.outcome == "BUILT"
        and build.receipt.build is not None
    ):
        _verify_build_explanation_grounding(
            explanation_text, build, selected_results, saved
        )
    if explanation_text and fallback_catalog_products:
        _verify_catalog_explanation_grounding(
            explanation_text, fallback_catalog_products, catalog_only=catalog_only,
            user_message=task_message,
        )
    sections: list[str] = []
    if explanation_text:
        # Preserve grounded consultation prose consistently alongside canonical
        # product/spec/build/web evidence blocks across all tasks.
        sections.append(explanation_text)
    sections.extend(block for block in canonical_blocks if block.strip())
    if not sections:
        raise ValueError("Answer completion has no renderable evidence")
    presentation = (
        AnswerPresentationV1(
            narrative=explanation_text,
            details=[
                detail_forms.get(block, block)
                for block in canonical_blocks
                if block.strip() and block not in structured_blocks
            ],
        )
        if explanation_text
        else None
    )
    return ValidatedAnswer(
        presentation=presentation,
        text="\n\n".join(sections),
        missing_specs=missing_specs,
        partial_research=partial_research,
        status="COMPLETED",
        evidence_refs=candidate.evidence_refs,
        build_ref=candidate.build_ref,
    )
