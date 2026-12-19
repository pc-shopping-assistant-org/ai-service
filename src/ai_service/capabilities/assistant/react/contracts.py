"""Tool schemas contain no owner, revision, candidate price or execution authority."""

from enum import StrEnum
from typing import Annotated, Literal, Protocol
from uuid import UUID

from pydantic import (
    AwareDatetime,
    Field,
    JsonValue,
    StrictBool,
    StrictInt,
    model_validator,
)

from ai_service.application.ports.user_memory import MAX_MEMORIES, MemoryEntry
from ai_service.application.ports.web_search import (
    ExtractedWebFact,
    WebExtractionStatus,
    WebPageReadStatus,
)
from ai_service.capabilities.assistant.limits import (
    MAX_BUILD_RESULT_BYTES,
    MAX_CLARIFICATION_FIELDS,
    MAX_DIALOGUE_CHARS,
    MAX_DIALOGUE_TURNS,
    MAX_HARDWARE_CATALOG_ROWS,
    MAX_PUBLIC_PRODUCTS,
    MAX_REACT_STATE_BYTES,
    MAX_SELECTED_PRODUCTS,
    MAX_TURN_MESSAGE_CHARS,
    MIN_COMPARISON_PRODUCTS,
)
from ai_service.capabilities.assistant.provenance import CatalogRowV1, canonical_hash
from ai_service.capabilities.assistant.public_contracts import (
    PublicBuildV1,
    PublicClarificationV1,
    PublicTaskClarificationV1,
)
from ai_service.capabilities.assistant.requirements.build import BuildReceipt
from ai_service.capabilities.assistant.requirements.contracts import (
    CanonicalRequirementState,
    RequirementPatch,
)
from ai_service.capabilities.assistant.requirements.diagnostics import CompilationReason
from ai_service.capabilities.assistant.requirements.tasks import TaskDraftBatch
from ai_service.capabilities.assistant.requirements.verifier import SatisfactionReport
from ai_service.capabilities.assistant.stateful_contracts import (
    AnswerPresentationV1,
    CheckpointRefV1,
    Contract,
    NonNegativeInt,
    Text,
)
from ai_service.capabilities.web_search.research_contracts import (
    MAX_BUILD_RESEARCH_PARTS,
    MAX_RESEARCH_SEARCH_RESULTS,
    MAX_RESEARCH_SOURCE_TIERS,
    MAX_RESEARCH_SOURCES,
    MAX_RESEARCH_SUBJECTS,
    BenchmarkCondition,
    ResearchCompatibilityArgs,
    ResearchDriverArgs,
    ResearchHardwareArgs,
    ResearchPCBuildArgs,
    ResearchSourceStatus,
    ResearchWorkloadArgs,
)
from ai_service.capabilities.web_search.source_policy import (
    OfficialSourceStatus,
    SourceTier,
)

MAX_NATIVE_TOOL_CALLS = 16
MAX_CATALOG_KEYWORD_CHARS = 200


class ReactLimits(Contract):
    max_model_calls: StrictInt = Field(default=12, ge=1, le=100)
    max_tool_calls: StrictInt = Field(default=8, ge=1, le=50)
    max_tool_calls_per_batch: StrictInt = Field(
        default=4, ge=1, le=MAX_NATIVE_TOOL_CALLS
    )
    max_model_input_bytes: StrictInt = Field(default=128_000, ge=1024)
    max_tool_context_bytes: StrictInt = Field(default=12_000, ge=512)
    max_catalog_field_handles: StrictInt = Field(default=160, ge=1)
    max_repairs: StrictInt = Field(default=3, ge=0, le=10)
    max_state_bytes: StrictInt = Field(default=MAX_REACT_STATE_BYTES, ge=1)
    max_tool_bytes: StrictInt = Field(default=128_000, ge=1)
    max_build_result_bytes: StrictInt = Field(default=MAX_BUILD_RESULT_BYTES, ge=1)


from .search_evidence import BuildSearchEvidence


class ToolName(StrEnum):
    SEARCH_CATALOG = "search_catalog"
    GET_PRODUCT_DETAILS = "get_product_details"
    COMPARE_PRODUCTS = "compare_products"
    BUILD_PC = "build_pc"
    SEARCH_WEB = "search_web"
    READ_WEB_PAGE = "read_web_page"
    RESEARCH_HARDWARE = "research_hardware"
    RESEARCH_COMPATIBILITY = "research_compatibility"
    RESEARCH_WORKLOAD = "research_workload"
    RESEARCH_PC_BUILD = "research_pc_build"
    RESEARCH_DRIVER = "research_driver"


class SearchCatalogArgs(Contract):
    """Find shop products (identity, specifications, price, stock). Filters narrow results. One call per product. Verify requirements against results or details."""

    query: Text | None = Field(
        default=None,
        max_length=MAX_CATALOG_KEYWORD_CHARS,
        description=(
            "Concise product or category keywords in the user's/catalog language "
            "(avoid long descriptive phrases; extra terms narrow matches; '*' lists products)."
        ),
    )
    semantic_query: Text | None = Field(
        default=None,
        max_length=1000,
        description=(
            "Natural-language needs for discovery; pair with concise keywords or category "
            "when browsing available stock. Relevance does not guarantee a spec match."
        ),
    )
    brand: Text | None = Field(
        default=None,
        max_length=100,
        description="One brand filter, not a list or Boolean expression.",
    )
    category: Text | None = Field(
        default=None,
        max_length=100,
        description="Exact catalog category name in the catalog's language; omit if unsure (prefer concise keywords in query).",
    )
    min_price: NonNegativeInt | None = Field(
        default=None,
        description="Minimum price in VND.",
    )
    max_price: NonNegativeInt | None = Field(
        default=None,
        description="Maximum price in VND.",
    )
    in_stock_only: StrictBool = Field(
        default=False,
        description="Filter only products currently available in stock.",
    )
    limit: StrictInt = Field(
        default=10,
        ge=1,
        le=20,
        description="Maximum number of products to return (1-20).",
    )

    @model_validator(mode="after")
    def validate_search_args(self) -> "SearchCatalogArgs":
        if (
            self.query is None
            and self.semantic_query is None
            and self.brand is None
            and self.category is None
            and self.min_price is None
            and self.max_price is None
            and not self.in_stock_only
        ):
            raise ValueError(
                "At least one search query or filter criterion is required"
            )
        if (
            self.min_price is not None
            and self.max_price is not None
            and self.min_price > self.max_price
        ):
            raise ValueError("min_price cannot exceed max_price")
        return self


class ProductDetailsArgs(Contract):
    """Get full store catalog details, current price, stock status, and specifications for one known store product_id (use compare_products for 2–5 products)."""

    product_id: UUID = Field(description="Single store product UUID in catalog.")


class CompareProductsArgs(Contract):
    """Compare 2 to 5 store catalog products side-by-side by product names/keywords (queries) or known store UUIDs (product_ids) without calling search_catalog first."""

    product_ids: list[UUID] = Field(
        default_factory=list,
        max_length=MAX_SELECTED_PRODUCTS,
        description="Known store product UUIDs when attached, in context, or returned by search_catalog earlier in this turn.",
    )
    queries: list[Text] = Field(
        default_factory=list,
        max_length=MAX_SELECTED_PRODUCTS,
        description="Concise product names or keywords to look up and compare directly (2 to 5 items).",
    )
    question: Text | None = Field(
        default=None,
        max_length=1000,
        description="Specific comparison aspect or evaluation criterion.",
    )

    @model_validator(mode="after")
    def distinct_products(self) -> "CompareProductsArgs":
        total = len(self.product_ids) + len(self.queries)
        if total < MIN_COMPARISON_PRODUCTS or total > MAX_SELECTED_PRODUCTS:
            raise ValueError(
                f"Comparison requires between {MIN_COMPARISON_PRODUCTS} and {MAX_SELECTED_PRODUCTS} products"
            )
        if len(set(self.product_ids)) != len(self.product_ids):
            raise ValueError("Product IDs must be distinct")
        normalized_queries = [query.strip().casefold() for query in self.queries]
        if any(
            not query or len(query) > MAX_CATALOG_KEYWORD_CHARS
            for query in normalized_queries
        ):
            raise ValueError("Comparison queries must be non-empty concise keywords")
        if len(set(normalized_queries)) != len(normalized_queries):
            raise ValueError("Comparison queries must be distinct")
        return self


class BuildPCArgs(Contract):
    """Build from admitted requirements using the full canonical hardware catalog.

    Loads candidates automatically; do not search individual parts first.
    Application policy selects compatible parts and the recommendation objective.
    """


class SearchWebArgs(Contract):
    query: Text = Field(max_length=1000)
    limit: StrictInt = Field(default=5, ge=1, le=10)


class ReadWebPageArgs(Contract):
    url: Text = Field(max_length=2000)
    offset: NonNegativeInt = 0
    max_chars: StrictInt = Field(default=12_000, ge=1, le=16_000)


TOOL_SCHEMAS: dict[ToolName, type[Contract]] = {
    ToolName.SEARCH_CATALOG: SearchCatalogArgs,
    ToolName.GET_PRODUCT_DETAILS: ProductDetailsArgs,
    ToolName.COMPARE_PRODUCTS: CompareProductsArgs,
    ToolName.BUILD_PC: BuildPCArgs,
    ToolName.SEARCH_WEB: SearchWebArgs,
    ToolName.READ_WEB_PAGE: ReadWebPageArgs,
    ToolName.RESEARCH_HARDWARE: ResearchHardwareArgs,
    ToolName.RESEARCH_COMPATIBILITY: ResearchCompatibilityArgs,
    ToolName.RESEARCH_WORKLOAD: ResearchWorkloadArgs,
    ToolName.RESEARCH_PC_BUILD: ResearchPCBuildArgs,
    ToolName.RESEARCH_DRIVER: ResearchDriverArgs,
}


class ProductEvidence(Contract):
    product_id: UUID
    name: Text = Field(max_length=500)
    status: Literal["ACTIVE"] = "ACTIVE"
    price_vnd: NonNegativeInt | None = None
    in_stock: StrictBool | None = Field(default=None, exclude_if=lambda value: value is None)
    seo_name: Text | None = Field(
        default=None, max_length=500, exclude_if=lambda value: value is None
    )
    image_url: Text | None = Field(
        default=None, max_length=2000, exclude_if=lambda value: value is None
    )
    # Typed catalog identity taken from the backend DTO as read; never derived from the name.
    brand_name: Text | None = Field(
        default=None, max_length=200, exclude_if=lambda value: value is None
    )
    category_id: UUID | None = Field(default=None, exclude_if=lambda value: value is None)
    category_name: Text | None = Field(
        default=None, max_length=200, exclude_if=lambda value: value is None
    )
    hardware_type: Text | None = Field(
        default=None, max_length=100, exclude_if=lambda value: value is None
    )
    # Set only when the product has exactly one candidate variant, like price_vnd.
    sku: Text | None = Field(
        default=None, max_length=200, exclude_if=lambda value: value is None
    )
    specifications: dict[str, JsonValue] = Field(default_factory=dict, max_length=100)
    evidence_ref: Text
    retrieved_at: AwareDatetime

    @staticmethod
    def _scalar(value: JsonValue) -> str | None:
        if isinstance(value, bool):
            return "Có" if value else "Không"
        if isinstance(value, (str, int, float)):
            return str(value).strip() or None
        return None

    def display_spec(self, key: str) -> str | None:
        """Render a whole field from this snapshot, never a partial list."""
        if key == "price_vnd":
            return f"{self.price_vnd:,} VND" if self.price_vnd is not None else None
        if key == "in_stock":
            if self.in_stock is None:
                return None
            return "Còn hàng" if self.in_stock else "Hết hàng"
        value = self.specifications.get(key)
        if isinstance(value, list):
            parts = [self._scalar(item) for item in value]
            if not parts or None in parts:
                return None
            return ", ".join(str(part) for part in parts)
        return self._scalar(value)

    def selectable_catalog_keys(self) -> tuple[str, ...]:
        """Authorized, non-empty canonical keys for field-level evidence binding."""
        spec_keys = tuple(
            sorted(
                key
                for key in self.specifications
                if key not in TOP_LEVEL_CATALOG_KEYS
                and key.strip() == key
                and 0 < len(key) <= MAX_CATALOG_KEY_LENGTH
                and self.display_spec(key) is not None
            )
        )
        top_keys = tuple(
            key for key in TOP_LEVEL_CATALOG_KEYS if self.display_spec(key) is not None
        )
        return spec_keys + top_keys


class ProductCatalog(Protocol):
    async def search(
        self,
        query: str,
        limit: int,
        *,
        semantic_query: str | None = None,
        brand: str | None = None,
        category: str | None = None,
        min_price: int | None = None,
        max_price: int | None = None,
        in_stock_only: bool = False,
    ) -> list[ProductEvidence]: ...
    async def get(self, product_id: UUID) -> ProductEvidence | None: ...


class CatalogResult(Contract):
    tool: Literal["search_catalog"] = "search_catalog"
    products: list[ProductEvidence] = Field(max_length=20)


class DetailsResult(Contract):
    tool: Literal["get_product_details"] = "get_product_details"
    product: ProductEvidence


class ComparisonResult(Contract):
    tool: Literal["compare_products"] = "compare_products"
    products: list[ProductEvidence] = Field(
        min_length=MIN_COMPARISON_PRODUCTS, max_length=MAX_SELECTED_PRODUCTS
    )

    @model_validator(mode="after")
    def distinct_products(self) -> "ComparisonResult":
        if len({p.product_id for p in self.products}) != len(self.products):
            raise ValueError("Comparison evidence must cover distinct products")
        return self


class BuildResult(Contract):
    tool: Literal["build_pc"] = "build_pc"
    build_ref: UUID
    receipt: BuildReceipt
    satisfaction: SatisfactionReport | None
    search_evidence: BuildSearchEvidence | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class SearchWebItem(Contract):
    title: Text = Field(max_length=500)
    url: Text = Field(max_length=2000)
    snippet: str = Field(strict=True, max_length=2000)


class SearchWebResult(Contract):
    tool: Literal["search_web"] = "search_web"
    query: Text = Field(max_length=1000)
    results: list[SearchWebItem] = Field(default_factory=list, max_length=10)


class WebFactEvidence(Contract):
    evidence_ref: Text
    fact: ExtractedWebFact

    @model_validator(mode="after")
    def fact_identity(self) -> "WebFactEvidence":
        if self.evidence_ref != "fact:" + canonical_hash(self.fact):
            raise ValueError("Web fact identity does not match source/value")
        return self


WEB_PASSAGE_SEGMENTATION_VERSION = "web-passage-v2"
MAX_WEB_PASSAGE_CHARS = 2_000


class WebPassageRecord(Contract):
    """Immutable selected canonical passage persisted in the Ledger."""

    passage_id: Annotated[str, Field(pattern=r"^p[1-9]\d*$")]
    evidence_ref: Text = Field(max_length=256)
    source_url: Text = Field(max_length=2000)
    document_hash: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")] | None = None
    segmentation_version: Text = Field(
        default=WEB_PASSAGE_SEGMENTATION_VERSION, max_length=64
    )
    heading: str = Field(default="", max_length=300)
    text: Annotated[str, Field(strict=True, min_length=1, max_length=MAX_WEB_PASSAGE_CHARS)]
    relevance_score: float = 0.0


class ReadWebPageResult(Contract):
    tool: Literal["read_web_page"] = "read_web_page"
    url: Text = Field(max_length=2000)
    final_url: Text = Field(max_length=2000)
    title: Text | None = Field(default=None, max_length=500)
    status: WebPageReadStatus
    content_hash: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")] | None = None
    # Preserve exact source offsets and segment hashes, including whitespace.
    content: (
        Annotated[str, Field(strict=True, min_length=1, max_length=16_000)] | None
    ) = None
    evidence_ref: Text | None = None
    offset: NonNegativeInt = 0
    next_offset: NonNegativeInt | None = None
    total_chars: NonNegativeInt | None = None
    extraction_status: WebExtractionStatus | None = None
    document_hash: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")] | None = None
    segmentation_version: Text | None = Field(default=None, max_length=64)
    total_passages: NonNegativeInt | None = None
    passages: list[WebPassageRecord] = Field(default_factory=list, max_length=12)
    facts: list[WebFactEvidence] = Field(default_factory=list, max_length=20)

    @model_validator(mode="after")
    def fact_boundary(self) -> "ReadWebPageResult":
        if self.extraction_status is None:
            self.extraction_status = (
                WebExtractionStatus.CONTENT_ONLY
                if self.status == WebPageReadStatus.READABLE
                else WebExtractionStatus.FAILED
            )
        if self.extraction_status == WebExtractionStatus.STRUCTURED:
            if not self.facts or self.status != WebPageReadStatus.READABLE:
                raise ValueError("Structured page requires readable facts")
        elif self.facts:
            raise ValueError("Non-structured page cannot contain facts")
        if any(
            f.fact.source_url != self.final_url
            or f.fact.document_hash != self.document_hash
            for f in self.facts
        ):
            raise ValueError("Web fact belongs to a different source document")
        if self.passages:
            if self.status != WebPageReadStatus.READABLE:
                raise ValueError("Non-readable page cannot contain passages")
            seen_ids: set[str] = set()
            for passage in self.passages:
                if passage.passage_id in seen_ids:
                    raise ValueError("Duplicate passage_id on web page")
                seen_ids.add(passage.passage_id)
                if (
                    passage.source_url != self.final_url
                    or passage.document_hash != self.document_hash
                ):
                    raise ValueError("Web passage belongs to a different source document")
                if self.evidence_ref and passage.evidence_ref != f"{self.evidence_ref}#{passage.passage_id}":
                    raise ValueError("Web passage evidence_ref does not match page evidence_ref")
                if (
                    self.segmentation_version is not None
                    and passage.segmentation_version != self.segmentation_version
                ):
                    raise ValueError("Web passage segmentation_version mismatch")
        return self


class ResearchSearchStep(Contract):
    tier: SourceTier
    query: Text
    target_domains: list[Text]
    status: ResearchSourceStatus
    result_urls: list[Text] = Field(default_factory=list)


class ResearchSection(Contract):
    subjects: list[Text] = Field(min_length=1, max_length=MAX_RESEARCH_SUBJECTS)
    focus: Text
    query: Text = Field(max_length=2000)
    status: ResearchSourceStatus
    official_source_status: OfficialSourceStatus = OfficialSourceStatus.UNKNOWN
    search_steps: list[ResearchSearchStep] = Field(
        default_factory=list,
        max_length=MAX_RESEARCH_SOURCE_TIERS * (MAX_RESEARCH_SUBJECTS + 1),
    )
    results: list[SearchWebItem] = Field(
        default_factory=list,
        max_length=MAX_RESEARCH_SEARCH_RESULTS * MAX_RESEARCH_SOURCE_TIERS,
    )
    pages: list[ReadWebPageResult] = Field(
        default_factory=list,
        max_length=MAX_RESEARCH_SOURCES * MAX_RESEARCH_SOURCE_TIERS,
    )
    covered_subjects: list[Text] | None = Field(
        default=None,
        max_length=MAX_RESEARCH_SUBJECTS,
        exclude_if=lambda value: value is None,
    )
    missing_subjects: list[Text] | None = Field(
        default=None,
        max_length=MAX_RESEARCH_SUBJECTS,
        exclude_if=lambda value: value is None,
    )
    covered_tiers: dict[Text, list[Text]] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    page_subjects: dict[Text, list[Text]] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    page_tiers: dict[Text, Text] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )

    @model_validator(mode="after")
    def source_status(self) -> "ResearchSection":
        readable = any(page.status == WebPageReadStatus.READABLE for page in self.pages)
        if readable != (self.status == ResearchSourceStatus.READABLE):
            raise ValueError("Research source status does not match its pages")
        if self.status in {
            ResearchSourceStatus.NO_RESULTS,
            ResearchSourceStatus.UNAVAILABLE,
            ResearchSourceStatus.SOURCE_UNRESOLVED,
        } and (self.results or self.pages):
            raise ValueError("Unavailable/empty research has no source results")
        urls = {item.url for item in self.results}
        if len(urls) != len(self.results) or any(
            page.url not in urls for page in self.pages
        ):
            raise ValueError("Research pages must belong to distinct search results")
        return self


class ResearchResult(Contract):
    tool: Literal[
        ToolName.RESEARCH_HARDWARE,
        ToolName.RESEARCH_COMPATIBILITY,
        ToolName.RESEARCH_WORKLOAD,
        ToolName.RESEARCH_PC_BUILD,
        ToolName.RESEARCH_DRIVER,
    ]
    sections: list[ResearchSection] = Field(
        min_length=1, max_length=MAX_BUILD_RESEARCH_PARTS
    )
    build_source_ref: Text | None = None
    source_policy_version: Text
    source_policy_hash: Text = Field(pattern=r"^[0-9a-f]{64}$")
    missing_conditions: list[BenchmarkCondition] = Field(
        default_factory=list, max_length=len(BenchmarkCondition)
    )

    @model_validator(mode="after")
    def build_binding(self) -> "ResearchResult":
        if (self.tool == ToolName.RESEARCH_PC_BUILD) != (
            self.build_source_ref is not None
        ):
            raise ValueError("Build research requires its canonical source reference")
        return self


ToolPayload = Annotated[
    CatalogResult
    | DetailsResult
    | ComparisonResult
    | BuildResult
    | SearchWebResult
    | ReadWebPageResult
    | ResearchResult,
    Field(discriminator="tool"),
]


def result_web_pages(payload: ToolPayload | None) -> list[ReadWebPageResult]:
    if isinstance(payload, ReadWebPageResult):
        return [payload]
    if isinstance(payload, ResearchResult):
        return [page for section in payload.sections for page in section.pages]
    return []


def web_evidence_refs(pages: list[ReadWebPageResult]) -> list[str]:
    return list(
        dict.fromkeys(
            ref
            for page in pages
            for ref in ([page.evidence_ref] if page.evidence_ref else [])
            + [item.evidence_ref for item in page.facts]
        )
    )


class ToolError(StrEnum):
    BAD_ARGUMENTS = "BAD_ARGUMENTS"
    SEMANTIC_MISMATCH = "SEMANTIC_MISMATCH"
    UNKNOWN_TOOL = "UNKNOWN_TOOL"
    PREREQUISITE_MISSING = "PREREQUISITE_MISSING"
    PRODUCT_NOT_FOUND = "PRODUCT_NOT_FOUND"
    CATEGORY_UNRESOLVED = "CATEGORY_UNRESOLVED"
    CATALOG_UNAVAILABLE = "CATALOG_UNAVAILABLE"
    WEB_SEARCH_UNAVAILABLE = "WEB_SEARCH_UNAVAILABLE"


class ToolCall(Contract):
    call_id: Text = Field(max_length=200)
    name: Text = Field(max_length=100)
    arguments: dict[str, JsonValue]
    # Opaque native Gemini protocol data, not model arguments/business authority.
    provider_signature: Text | None = Field(default=None, max_length=16384)


class ToolResult(Contract):
    schema_version: Literal[1] = 1
    tool_call_id: Text
    tool: Text
    status: Literal["COMPLETED", "REJECTED", "FAILED"]
    input_hash: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    constraints_revision: NonNegativeInt
    result: ToolPayload | None = None
    error: ToolError | None = None
    evidence_refs: list[Text] = Field(default_factory=list, max_length=100)

    @model_validator(mode="after")
    def outcome_matches_status(self) -> "ToolResult":
        if self.status == "COMPLETED":
            if (
                self.result is None
                or self.error is not None
                or self.result.tool != self.tool
            ):
                raise ValueError("Completed tool outcome is inconsistent")
        elif self.result is not None or self.error is None or self.evidence_refs:
            raise ValueError("Failed/rejected tool has no successful evidence")
        if len(set(self.evidence_refs)) != len(self.evidence_refs):
            raise ValueError("Evidence references must be unique")
        if isinstance(
            self.result, ResearchResult
        ) and self.evidence_refs != web_evidence_refs(result_web_pages(self.result)):
            raise ValueError("Research evidence must match its actual read pages")
        return self


class ToolRecord(Contract):
    call: ToolCall
    result: ToolResult | None = None
    # Application provenance, never a model-controlled argument. Missing legacy
    # origin is not silently interpreted as evidence from the current V2 run.
    origin_run_id: UUID | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    model_step: NonNegativeInt | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def matched_pair(self) -> "ToolRecord":
        if self.result and (
            self.call.call_id != self.result.tool_call_id
            or self.call.name != self.result.tool
        ):
            raise ValueError("Tool ledger pair mismatch")
        return self


class UnresolvedToolCallError(ValueError):
    """The transcript is being read before all tool calls have results."""


def require_tool_results(records: list[ToolRecord]) -> None:
    if any(record.result is None for record in records):
        raise UnresolvedToolCallError("Tool call has no recorded result")


class SavedBuildEvidence(Contract):
    source_ref: CheckpointRefV1
    snapshot: PublicBuildV1

    @property
    def evidence_ref(self) -> str:
        return f"saved-build:{self.source_ref.thread_id}:{self.source_ref.checkpoint_id}:{canonical_hash(self.snapshot)}"


class CompletionRequirement(Contract):
    kind: Literal["BUILD", "COMPARE", "ANSWER", "EXPLAIN_SAVED_BUILD"]
    constraints_revision: NonNegativeInt | None = None
    product_ids: list[UUID] = Field(
        default_factory=list, max_length=MAX_SELECTED_PRODUCTS
    )
    saved_build_ref: Text | None = None
    # A comparison named in words: the products are read by the agent, then checked
    # against these mentions at submit. Mutually exclusive with product_ids.
    subjects: list[Text] = Field(default_factory=list, max_length=MAX_SELECTED_PRODUCTS)

    @model_validator(mode="after")
    def required_subjects(self) -> "CompletionRequirement":
        if self.kind == "BUILD" and self.constraints_revision is None:
            raise ValueError("Build completion requires trusted constraints revision")
        if self.kind == "EXPLAIN_SAVED_BUILD" and self.saved_build_ref is None:
            raise ValueError(
                "Saved build completion requires an authorized snapshot ref"
            )
        if self.subjects and (self.kind != "COMPARE" or self.product_ids):
            raise ValueError("Only a comparison named in words carries subjects")
        named = len(self.subjects) if self.subjects else len(set(self.product_ids))
        listed = len(self.subjects) if self.subjects else len(self.product_ids)
        if self.kind == "COMPARE" and not (
            MIN_COMPARISON_PRODUCTS <= named == listed <= MAX_SELECTED_PRODUCTS
        ):
            raise ValueError("Comparison completion requires 2..5 distinct products")
        return self


class DialogueProductRef(Contract):
    """Canonical product identity surfaced in a prior published turn (never live price/stock)."""

    product_id: UUID
    name: Text = Field(max_length=500)


def dialogue_product_refs(raw_products: object) -> list[DialogueProductRef]:
    """Extract deduplicated (product_id, name) references from published product cards."""
    if not isinstance(raw_products, list):
        return []
    refs: list[DialogueProductRef] = []
    seen: set[UUID] = set()
    for item in raw_products:
        if not isinstance(item, dict):
            continue
        raw_id = item.get("product_id") or item.get("id")
        raw_name = item.get("name")
        if not raw_id or not isinstance(raw_name, str) or not raw_name.strip():
            continue
        try:
            pid = UUID(str(raw_id))
        except ValueError:
            continue
        if pid in seen:
            continue
        seen.add(pid)
        refs.append(DialogueProductRef(product_id=pid, name=raw_name.strip()[:500]))
        if len(refs) >= MAX_PUBLIC_PRODUCTS:
            break
    return refs


class DialogueTurn(Contract):
    user_text: Text
    assistant_text: Text
    products: list[DialogueProductRef] = Field(
        default_factory=list,
        max_length=MAX_PUBLIC_PRODUCTS,
        exclude_if=lambda value: not value,
    )


class ControlRecord(Contract):
    """Checkpointed graph-transition acknowledgement, separate from tool outcomes."""

    call: ToolCall
    code: Text
    model_step: NonNegativeInt


class PendingConversationContext(Contract):
    """Model-facing pending data; never a confirmation or mutation command."""

    task_message_id: UUID | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    task_message: Text | None = Field(
        default=None,
        max_length=MAX_TURN_MESSAGE_CHARS,
        exclude_if=lambda value: value is None,
    )
    question: Text
    missing_fields: list[CompilationReason] = Field(
        default_factory=list,
        max_length=MAX_CLARIFICATION_FIELDS,
        exclude_if=lambda value: not value,
    )
    proposal: RequirementPatch | None = None
    proposal_sources: list[Text] = Field(default_factory=list, max_length=8)
    resolution: PublicClarificationV1 | None = None
    task_selection: PublicTaskClarificationV1 | None = None


class RoutedClause(Contract):
    """A clause the route anchored to a registered task (never an unanchored or merged one)."""

    kind: Text = Field(max_length=32)
    quote: Text = Field(max_length=200)
    start: int = Field(default=0, ge=0)
    end: int = Field(default=0, ge=0)
    task: int | None = Field(default=None, ge=0, exclude_if=lambda value: value is None)
    sources: list[Text] = Field(default_factory=list, max_length=3, exclude_if=lambda v: not v)
    # ATTRIBUTE slot quotes the user wrote inside this clause: the scope the router already gave.
    attributes: list[Text] = Field(default_factory=list, max_length=16, exclude_if=lambda v: not v)


class RouteProjection(Contract):
    """Semantic facts of the validated turn route that validators may not recover from wording.

    The route is advisory for what to offer, but once validated its clauses are the user's
    tasks. Kinds are RequestIntent values. `intents` are route intents no clause covers (older
    routes), which apply to the whole message. `products` are verbatim PRODUCT slot quotes: what a
    reference such as "that one" or "the saved GPU" resolves to.
    """

    clauses: list[RoutedClause] = Field(default_factory=list, max_length=8)
    intents: list[Text] = Field(default_factory=list, max_length=10)
    products: list[Text] = Field(default_factory=list, max_length=16)
    # ATTRIBUTE slot quotes that lie inside no task clause (or on a route with no clauses).
    attributes: list[Text] = Field(default_factory=list, max_length=16)
    sources: list[Text] = Field(default_factory=list, max_length=3)

    def attributes_for(self, task: int | None) -> list[str]:
        """What the user asked to know in one task, from the scope the route anchored.

        A slot belongs to the task clause that contains it. With a single task clause the whole
        turn is that task. With several, a slot outside every clause belongs to no task in
        particular and is not enforced on any of them: an attribute is never assumed to apply to
        every task or every product.
        """
        if len(self.clauses) <= 1:
            if any(c.task not in (None, task) and task is not None for c in self.clauses):
                return []
            pool = [*self.attributes, *(a for c in self.clauses for a in c.attributes)]
        elif task is None:
            return []
        else:
            pool = [a for c in self.clauses if c.task == task for a in c.attributes]
        return pool

    def for_task(self, task: int) -> "RouteProjection":
        """This projection as one registered task sees it (its own clauses and attributes)."""
        if len(self.clauses) <= 1 and all(c.task in (None, task) for c in self.clauses):
            return self
        return self.model_copy(
            update={
                "clauses": [c for c in self.clauses if c.task == task],
                "attributes": [],
            }
        )


class ToolContext(Contract):
    account_id: UUID
    conversation_id: UUID
    run_id: UUID
    requirements: CanonicalRequirementState
    memories: list[MemoryEntry] = Field(
        default_factory=list,
        max_length=MAX_MEMORIES,
        exclude_if=lambda value: not value,
    )
    catalog: list[CatalogRowV1] = Field(
        default_factory=list, max_length=MAX_HARDWARE_CATALOG_ROWS
    )
    read_catalog_allowed: bool
    execution_allowed: bool
    read_only_turn: bool = Field(default=False, exclude_if=lambda value: not value)
    build_mutation_allowed: bool = Field(
        default=False, exclude_if=lambda value: not value
    )
    # The route did not rule out a build, so a proposal may be offered. Not authority:
    # without build_mutation_allowed the proposal is only staged for confirmation.
    build_proposal_allowed: bool = Field(
        default=False, exclude_if=lambda value: not value
    )
    pending_build_continuation_available: bool = Field(
        default=False, exclude_if=lambda value: not value
    )
    catalog_ready: bool = True
    saved_build: SavedBuildEvidence | None = None
    history: list[DialogueTurn] = Field(
        default_factory=list,
        max_length=MAX_DIALOGUE_TURNS,
        exclude_if=lambda value: not value,
    )
    task_message: Text | None = Field(default=None, max_length=MAX_TURN_MESSAGE_CHARS)
    requested_tasks: TaskDraftBatch | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    # (dependent, source) task indexes from route ``uses``; checked, never scheduled.
    task_dependencies: list[tuple[StrictInt, StrictInt]] = Field(
        default_factory=list, max_length=28, exclude_if=lambda value: not value
    )
    task_registration_open: bool = Field(
        default=False, exclude_if=lambda value: not value
    )
    # What the validated turn route says about this request (see RouteProjection).
    route: RouteProjection | None = Field(default=None, exclude_if=lambda value: value is None)
    completion_requirements: list[CompletionRequirement] = Field(
        default_factory=list, max_length=8
    )
    pending: PendingConversationContext | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    control_history: list[ControlRecord] = Field(
        default_factory=list,
        max_length=100,
        exclude_if=lambda value: not value,
    )
    # Ephemeral provider projection of the checkpointed offer.
    offered_controls: tuple[str, ...] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def saved_snapshot_scope(self) -> "ToolContext":
        if (
            sum(len(turn.user_text) + len(turn.assistant_text) for turn in self.history)
            > MAX_DIALOGUE_CHARS
        ):
            raise ValueError("Dialogue context exceeds its bound")
        if self.saved_build and (
            self.saved_build.source_ref.thread_id != self.conversation_id
            or self.saved_build.source_ref.checkpoint_ns
        ):
            raise ValueError("Saved build belongs to another conversation or namespace")
        return self


class WebExcerpt(Contract):
    evidence_ref: Text
    quote: Annotated[str, Field(strict=True, min_length=1, max_length=MAX_WEB_PASSAGE_CHARS)]


class ProductReview(Contract):
    product_name: Text = Field(max_length=200)
    summary: Text = Field(max_length=2000)
    pros: list[Text] = Field(default_factory=list, max_length=20)
    cons: list[Text] = Field(default_factory=list, max_length=20)
    verdict: Text = Field(max_length=2000)


class ConsultationExplanation(Contract):
    """Evidence-linked interpretation, not a new machine-verified fact source."""

    text: Text = Field(max_length=4000)
    evidence_refs: list[Text] = Field(min_length=1, max_length=100)


# A binding is one (cited product, specification key) pair. Sixteen keys per product is the
# most a product card shows; a result may cite up to MAX_PUBLIC_PRODUCTS products.
MAX_CATALOG_FIELDS_PER_PRODUCT = 16
MAX_CATALOG_BINDINGS = MAX_PUBLIC_PRODUCTS * MAX_CATALOG_FIELDS_PER_PRODUCT
MAX_CATALOG_KEY_LENGTH = 120
TOP_LEVEL_CATALOG_KEYS: tuple[str, ...] = ("price_vnd", "in_stock")
CatalogKey = Annotated[Text, Field(max_length=MAX_CATALOG_KEY_LENGTH)]
CatalogFields = Annotated[list[CatalogKey], Field(max_length=MAX_CATALOG_BINDINGS)]


class CatalogBinding(Contract):
    """Resolved at inference. A null key explicitly reports missing data."""

    ref: Text
    key: CatalogKey | None


class AnswerCandidate(Contract):
    schema_version: Literal[1] = 1
    catalog_bindings: list[CatalogBinding] = Field(
        default_factory=list, max_length=MAX_CATALOG_BINDINGS, exclude_if=lambda items: not items
    )
    specs: CatalogFields = Field(default_factory=list, exclude_if=lambda fields: not fields)
    text: Text = Field(max_length=8000)
    evidence_refs: list[Text] = Field(default_factory=list, max_length=100)
    build_ref: UUID | None = None
    clarification_fields: list[Text] = Field(default_factory=list, max_length=100)
    web_excerpts: list[WebExcerpt] = Field(default_factory=list, max_length=8)
    review: ProductReview | None = None
    explanation: ConsultationExplanation | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class ConversationResponse(Contract):
    """Response to this turn, independent of business-task completion."""

    text: Text = Field(max_length=8000)
    evidence_refs: list[Text] = Field(default_factory=list, max_length=100)


class ValidatedAnswer(Contract):
    missing_specs: bool = False
    partial_research: bool = False
    text: Text
    presentation: AnswerPresentationV1 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    status: Literal["COMPLETED", "WAITING_INPUT"]
    evidence_refs: list[Text]
    build_ref: UUID | None = None
