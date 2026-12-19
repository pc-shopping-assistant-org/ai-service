"""Benchmark bridge into the production managed ReAct graph.

This module intentionally imports the real ``ai_service`` graph, contracts,
model boundary and tool dispatcher.  The only benchmark-specific adapters are
the frozen catalog/web ports and the OpenAI-compatible HTTP transport.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import re
import time
from collections import Counter
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from uuid import UUID, uuid4

import httpx
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    convert_to_messages,
)
from langchain_core.runnables import RunnableLambda
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel

from ai_service.application.ports.hardware import ComponentCategory, ComponentSpec
from ai_service.application.ports.stateful_conversation import (
    AcceptedConversationSnapshot,
)
from ai_service.application.ports.web_search import (
    WebExtractionStatus,
    WebPageReadResult,
    WebPageReadStatus,
    WebSearchItem,
    WebSearchQuery,
    WebSearchResult,
)
from ai_service.capabilities.assistant.conversation_core import ConsultationStateV1
from ai_service.capabilities.assistant.limits import MAX_DIALOGUE_TURNS
from ai_service.capabilities.assistant.provenance import CatalogRowV1, canonical_hash
from ai_service.capabilities.assistant.react.contracts import (
    CompletionRequirement,
    DialogueTurn,
    ProductEvidence,
    ReactLimits,
    SavedBuildEvidence,
    ToolContext,
    ToolRecord,
    dialogue_product_refs,
)
from ai_service.capabilities.assistant.react.public_views import public_tool_products
from ai_service.capabilities.assistant.react.snapshot_publication import (
    FlexiblePublicationInput,
)
from ai_service.capabilities.assistant.react.tools import ToolDispatcher
from ai_service.capabilities.assistant.react.turn_contracts import TurnRequestV2
from ai_service.capabilities.assistant.requirements.contracts import (
    CanonicalRequirementState,
)
from ai_service.capabilities.assistant.stateful_contracts import CheckpointRefV1
from ai_service.capabilities.pc_builder.application.service import (
    PCBuildApplicationService,
)
from ai_service.capabilities.web_search.source_policy import ResearchSourcePolicy
from ai_service.infrastructure.action_observability import capture_actions
from ai_service.infrastructure.execution.supervisor import ExecutionFailed
from ai_service.infrastructure.graph.flexible import (
    FLEXIBLE_GRAPH_VERSION,
    build_flexible_graph,
)
from ai_service.infrastructure.hardware import LocalHardwareRuleEngine
from ai_service.infrastructure.providers.react_model import (
    GEMINI_SIGNATURES_KEY,
    NativeFlexibleModel,
)
from ai_service.infrastructure.providers.requirement_extractor import (
    NativeRequirementExtractor,
)

from .action_policy_metrics import action_turn_measurement
from .adapters.base import AdapterResponse, ModelToolCall
from .adapters.gemini_adapter import GeminiAdapter, GeminiKeyPool
from .adapters.openai_compatible import OpenAICompatibleAdapter
from .live_catalog import io_delta
from .mock_engine import MockToolEngine
from .production_contract import canonical_tool_name
from .structured_assertions import extract_published_facts


def extract_published_product_cards(
    ledger: list[dict[str, Any]],
    accepted: AcceptedConversationSnapshot,
    *,
    answer_text: str,
    run_id: UUID | None,
) -> list[dict[str, Any]]:
    """Derive published ProductCards via the exact production TurnResultV2 publication path.

    Mirrors ``lifecycle_events.emit_terminal``: calls ``public_tool_products()``
    with validated ``ToolRecord`` rows and the accepted flexible evidence refs
    instead of inferring cards from raw tool observations.
    """
    flexible = accepted.flexible
    if flexible is None:
        return []
    selected = flexible.response or flexible.answer
    evidence_refs: list[str] = (
        list(selected.evidence_refs) if selected is not None else []
    )
    records = [ToolRecord.model_validate(row) for row in ledger]
    cards = public_tool_products(
        records,
        evidence_refs,
        answer_text=answer_text,
        run_id=run_id,
    )
    published: list[dict[str, Any]] = []
    for card in cards:
        dumped = card.model_dump(mode="json")
        dumped["product_id"] = str(card.id)
        published.append(dumped)
    return published


_FIXED_RETRIEVED_AT = datetime(2025, 1, 1, tzinfo=UTC)
_STANDARD_TOOL_CHOICES = {"auto", "none", "required", "validated"}


def _openai_tool_choice(value: Any) -> Any:
    """Return a standards-compliant wire value for named tool forcing."""
    if isinstance(value, str) and value not in _STANDARD_TOOL_CHOICES:
        return {"type": "function", "function": {"name": value}}
    return value


def _tools_for_choice(
    tools: list[dict[str, Any]], tool_choice: Any
) -> list[dict[str, Any]]:
    """Avoid sending irrelevant schemas when a single function is forced."""
    if not isinstance(tool_choice, dict) or tool_choice.get("type") != "function":
        return tools
    function = tool_choice.get("function") or {}
    name = function.get("name")
    selected = [tool for tool in tools if tool.get("name") == name]
    return selected or tools


_GOOGLE_UNSUPPORTED_SCHEMA_KEYS = {
    "description",
    "format",
    "maxItems",
    "maxLength",
    "maximum",
    "minItems",
    "minLength",
    "minimum",
    "pattern",
}


def _google_constrained_schema(value: Any) -> Any:
    """Reduce JSON Schema state space; runtime validation remains authoritative."""
    if isinstance(value, list):
        return [_google_constrained_schema(item) for item in value]
    if isinstance(value, dict):
        return {
            key: _google_constrained_schema(item)
            for key, item in value.items()
            if key not in _GOOGLE_UNSUPPORTED_SCHEMA_KEYS
        }
    return value
_CATEGORY_MAP = {
    "CPU": ComponentCategory.CPU,
    "Mainboard": ComponentCategory.MAINBOARD,
    "RAM": ComponentCategory.RAM,
    "Card đồ họa": ComponentCategory.GPU,
    "Nguồn máy tính": ComponentCategory.PSU,
    "Vỏ case": ComponentCategory.CASE,
    "Tản nhiệt nước AIO": ComponentCategory.COOLER,
    "Tản nhiệt khí": ComponentCategory.COOLER,
    "Ổ cứng SSD": ComponentCategory.STORAGE,
    "Ổ cứng HDD": ComponentCategory.STORAGE,
}


# Backend category -> hardware type code (catalog_db categories.hardware_type_id). The frozen
# snapshot predates the code, so the controlled catalog reports the same typed identity.
_HARDWARE_TYPE_BY_CATEGORY = {
    "CPU": "CPU",
    "Mainboard": "MAINBOARD",
    "RAM": "RAM",
    "Card đồ họa": "GPU",
    "Nguồn máy tính": "PSU",
    "Vỏ case": "CASE",
    "Tản nhiệt": "COOLER",
    "Tản nhiệt khí": "COOLER",
    "Tản nhiệt nước AIO": "COOLER",
    "Ổ cứng SSD": "SSD",
    "Ổ cứng HDD": "HDD",
    "Màn hình": "MONITOR",
    "Chuột": "MOUSE",
    "Bàn phím": "KEYBOARD",
    "Tai nghe": "HEADSET",
    "PC Gaming": "PC_GAMING",
    "PC Mini": "PC_MINI",
    "PC Văn phòng": "PC_OFFICE",
    "PC Workstation": "PC_WORKSTATION",
    "PC AI": "PC_AI",
    "Máy tính để bàn": "PREBUILT_PC",
    "Khác": "OTHER",
}


def _redact_provider_text(value: Any, *, limit: int = 500) -> str:
    """Keep diagnostic text while removing common credential representations."""
    detail = " ".join(str(value).split())
    detail = re.sub(
        r"(?i)\bauthorization\s*[:=]\s*bearer\s+\S+",
        "Authorization=[REDACTED]",
        detail,
    )
    detail = re.sub(r"(?i)bearer\s+\S+", "Bearer [REDACTED]", detail)
    detail = re.sub(r"\bsk-[A-Za-z0-9_-]{8,}\b", "[REDACTED_API_KEY]", detail)
    detail = re.sub(r"\bAIza[A-Za-z0-9_-]{20,}\b", "[REDACTED_API_KEY]", detail)
    detail = re.sub(
        r"(?i)\b(api[_ -]?key|authorization|access[_ -]?token|refresh[_ -]?token|secret)"
        r"\s*[:=]\s*['\"]?[^\s,'\"}]+",
        r"\1=[REDACTED]",
        detail,
    )
    detail = re.sub(
        r"(?i)([?&](?:key|api_key|access_token)=)[^&\s]+",
        r"\1[REDACTED]",
        detail,
    )
    return detail[:limit]


def _safe_exception_detail(exc: Exception) -> str:
    """Return an actionable error detail without persisting credentials or payloads."""
    if hasattr(exc, "errors"):
        entries = []
        for error in exc.errors():
            location = ".".join(str(item) for item in error.get("loc", ())) or "root"
            entries.append(f"{location}:{error.get('type', 'validation_error')}")
        if entries:
            return ", ".join(entries[:20])
    return _redact_provider_text(str(exc) or type(exc).__name__)


def _exception_chain(exc: BaseException):
    seen: set[int] = set()
    current: BaseException | None = exc
    for _ in range(8):
        if current is None or id(current) in seen:
            break
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def _safe_identifier(value: Any, *, limit: int = 200) -> str | None:
    if value is None:
        return None
    identifier = str(value).strip()
    if not identifier or len(identifier) > limit:
        return None
    if not re.fullmatch(r"[A-Za-z0-9._:/-]+", identifier):
        return None
    return identifier


def _provider_error_metadata(exc: BaseException) -> dict[str, Any]:
    """Extract allowlisted provider diagnostics from wrapped SDK/HTTP failures."""
    metadata: dict[str, Any] = {}
    for current in _exception_chain(exc):
        response = getattr(current, "response", None)
        status_code = getattr(current, "status_code", None)
        if status_code is None and response is not None:
            status_code = getattr(response, "status_code", None)
        if "http_status" not in metadata and isinstance(status_code, int):
            metadata["http_status"] = status_code
            metadata["provider_exception_type"] = type(current).__name__

        request_id = _safe_identifier(getattr(current, "request_id", None))
        headers = getattr(response, "headers", None)
        if request_id is None and headers is not None:
            for header in ("x-request-id", "request-id", "x-goog-request-id"):
                request_id = _safe_identifier(headers.get(header))
                if request_id:
                    break
        if request_id and "provider_request_id" not in metadata:
            metadata["provider_request_id"] = request_id

        body = getattr(current, "body", None)
        if not isinstance(body, dict) and response is not None:
            parse_json = getattr(response, "json", None)
            if callable(parse_json):
                try:
                    body = parse_json()
                except (TypeError, ValueError):
                    body = None
        error_body = body.get("error", body) if isinstance(body, dict) else {}
        if isinstance(error_body, dict):
            code = _safe_identifier(
                error_body.get("code")
                or error_body.get("type")
                or error_body.get("status"),
                limit=120,
            )
            if code and "provider_error_code" not in metadata:
                metadata["provider_error_code"] = code
            message = error_body.get("message")
            if message and "provider_error_message" not in metadata:
                metadata["provider_error_message"] = _redact_provider_text(message)
        if response is not None and "provider_error_message" not in metadata:
            response_text = getattr(response, "text", None)
            if response_text:
                metadata["provider_error_message"] = _redact_provider_text(
                    response_text
                )

    return metadata


def _retryable_provider_failure(exc: BaseException) -> tuple[bool, str]:
    """Classify only transient HTTP/provider failures as safe to retry."""
    if isinstance(exc, httpx.TimeoutException):
        return True, "timeout"
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        if status == 429:
            return True, "rate_limit"
        if 500 <= status <= 599:
            return True, "http_5xx"
    return False, "non_retryable"


def _retry_delay_seconds(exc: BaseException, retry_number: int) -> float:
    """Use a bounded Retry-After value, otherwise exponential 1s/2s backoff."""
    if isinstance(exc, httpx.HTTPStatusError):
        raw_retry_after = exc.response.headers.get("retry-after")
        if raw_retry_after:
            try:
                return min(max(float(raw_retry_after), 0.0), 60.0)
            except ValueError:
                pass
    return float(2 ** (retry_number - 1))


async def _post_with_transient_retries(
    client: httpx.AsyncClient,
    url: str,
    *,
    payload: dict[str, Any],
    headers: dict[str, str],
    events: list[dict[str, Any]],
    max_retries: int = 2,
    key_pool: GeminiKeyPool | None = None,
    model_chain: list[str] | None = None,
) -> httpx.Response:
    """POST with two automatic retries for 429, 5xx and timeouts."""
    retry_number = 0
    while True:
        rejected = None
        if model_chain:
            payload = {**payload, "model": model_chain[0]}
        if key_pool:
            key = key_pool.current()
            if key is None:
                raise httpx.RequestError("No available Gemini credentials")
            headers = {**headers, "Authorization": f"Bearer {key}"}
        try:
            response = await client.post(url, json=payload, headers=headers)
            if key_pool and response.is_error:
                rejected = key_pool.reject(response)
                # A proxy may echo credentials in its error body or request ID.
                response = httpx.Response(
                    response.status_code,
                    request=response.request,
                    headers={"retry-after": response.headers.get("retry-after", "")},
                )
            response.raise_for_status()
            return response
        except (httpx.TimeoutException, httpx.HTTPStatusError) as exc:
            retryable, reason = _retryable_provider_failure(exc)
            switched = False
            if (
                model_chain and len(model_chain) > 1
                and isinstance(exc, httpx.HTTPStatusError)
                and exc.response.status_code == 503
            ):
                previous = model_chain.pop(0)
                events.append({
                    "event": "model_failover",
                    "http_status": 503,
                    "from_model": previous,
                    "to_model": model_chain[0],
                    "retry_current_call": retry_number < max_retries,
                })
                reason = "model_unavailable"
            if key_pool and rejected:
                if key_pool.current() is None:
                    raise
                retryable, reason, switched = True, rejected, True
            if not retryable or retry_number >= max_retries:
                raise
            retry_number += 1
            delay = (
                0.0 if switched or reason == "model_unavailable"
                else _retry_delay_seconds(exc, retry_number)
            )
            events.append(
                {
                    "event": "provider_retry",
                    "retry_number": retry_number,
                    "max_retries": max_retries,
                    "reason": reason,
                    **({"key_switched": True} if switched else {}),
                    "delay_seconds": delay,
                    **_provider_error_metadata(exc),
                }
            )
            await asyncio.sleep(delay)


class InMemoryAttemptBoundary:
    """Production graph port with bounded, process-local benchmark accounting."""

    def __init__(self) -> None:
        self.calls = 0

    async def invoke(self, kind, operation_key, request_hash, dispatch):
        self.calls += 1
        return await dispatch()


class FrozenProductCatalog:
    """Frozen fixture projected into production ProductCatalog/CatalogRow contracts."""

    def __init__(self, path: Path) -> None:
        self.engine = MockToolEngine(path)
        self.source = json.loads(path.read_text(encoding="utf-8"))
        self.by_product_id = {
            str(product["product_id"]): product for product in self.source
        }
        self.rows = self._catalog_rows()

    @staticmethod
    def _evidence(source: dict[str, Any], variant: dict[str, Any]) -> str:
        digest = canonical_hash(
            {
                "product_id": source["product_id"],
                "product_name": source.get("product_name"),
                "brand_name": source.get("brand_name"),
                "category_name": source.get("category_name"),
                "specifications": source.get("specifications") or {},
                "variant": variant,
            }
        )[:8]
        return f"catalog:variant:{variant['variant_id']}:{digest}"

    def _catalog_rows(self) -> list[CatalogRowV1]:
        rows: list[CatalogRowV1] = []
        for source in self.source:
            category = _CATEGORY_MAP.get(source.get("category_name"))
            if source.get("product_status") != "ACTIVE" or category is None:
                continue
            for variant in source.get("variants") or []:
                if (
                    variant.get("status") != "ACTIVE"
                    or (variant.get("quantity") or 0) <= 0
                    or (variant.get("price") or 0) <= 0
                ):
                    continue
                specifications = dict(source.get("specifications") or {})
                component = ComponentSpec.model_validate(
                    {
                        **specifications,
                        "id": variant["variant_id"],
                        "name": variant.get("model") or source["product_name"],
                        "category": category,
                        "price": variant["price"],
                        "brand": source.get("brand_name"),
                        "extra_specs": specifications,
                    }
                )
                rows.append(
                    CatalogRowV1(
                        variant_id=UUID(variant["variant_id"]),
                        sku=variant["sku"],
                        product_status="ACTIVE",
                        variant_status="ACTIVE",
                        quantity=variant["quantity"],
                        component=component,
                        retrieved_at=_FIXED_RETRIEVED_AT,
                        evidence_refs=[self._evidence(source, variant)],
                    )
                )
        return rows

    @staticmethod
    def _product_evidence_ref(source: dict[str, Any], variant: dict[str, Any]) -> str:
        digest = canonical_hash(
            {
                "product_id": source["product_id"],
                "product_name": source.get("product_name"),
                "brand_name": source.get("brand_name"),
                "category_name": source.get("category_name"),
                "specifications": source.get("specifications") or {},
                "variant": variant,
            }
        )[:8]
        return f"catalog:product:{source['product_id']}:{digest}"

    def _product_evidence(self, public: dict[str, Any]) -> ProductEvidence:
        source = self.by_product_id[public["product_id"]]
        variant = next(
            item
            for item in source.get("variants") or []
            if str(item.get("variant_id")) == str(public.get("variant_id"))
        )
        variant_in_stock = (
            int(variant.get("quantity") or 0) > 0
            and str(variant.get("status") or "ACTIVE").upper() == "ACTIVE"
        )
        return ProductEvidence(
            product_id=UUID(public["product_id"]),
            name=public["name"],
            price_vnd=public["price"],
            in_stock=variant_in_stock,
            brand_name=source.get("brand_name"),
            category_name=source.get("category_name"),
            hardware_type=_HARDWARE_TYPE_BY_CATEGORY.get(source.get("category_name") or ""),
            sku=variant.get("sku"),
            specifications=public.get("specifications") or {},
            evidence_ref=self._product_evidence_ref(source, variant),
            retrieved_at=_FIXED_RETRIEVED_AT,
        )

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
    ) -> list[ProductEvidence]:
        result = self.engine.search_catalog(
            {
                "query": query,
                "semantic_query": semantic_query,
                "brand": brand,
                "category": category,
                "min_price": min_price,
                "max_price": max_price,
                "in_stock_only": in_stock_only,
                "limit": limit,
            }
        )
        return [self._product_evidence(item) for item in result["products"]]

    async def get(self, product_id: UUID) -> ProductEvidence | None:
        key = str(product_id)
        if key not in self.by_product_id:
            return None
        result = self.engine.get_product_details({"product_id": key})
        product = result.get("product")
        if not product or str(product.get("product_id")) != key:
            return None
        return self._product_evidence(product)

    async def resolve(self, mention: str) -> list[ProductEvidence]:
        normalized = " ".join(mention.casefold().split())
        if not normalized:
            return []
        candidates = [
            await self.get(UUID(product_id))
            for product_id, item in self.by_product_id.items()
            if normalized in " ".join(item["product_name"].casefold().split())
        ]
        return [product for product in candidates if product is not None]


@lru_cache(maxsize=4)
def _frozen_catalog(path: str) -> FrozenProductCatalog:
    return FrozenProductCatalog(Path(path))


class UnavailableWebSearch:
    async def search(self, query: WebSearchQuery) -> WebSearchResult:
        return WebSearchResult(
            query=query.query,
            category=query.category,
            note="WEB_SEARCH_UNAVAILABLE",
        )


class UnavailableWebReader:
    async def read(self, url: str) -> WebPageReadResult:
        return WebPageReadResult(
            url=url,
            final_url=url,
            status=WebPageReadStatus.UNREADABLE,
        )


class FixedWebEvidence:
    """Approved, scenario-scoped web evidence used instead of the live internet."""

    def __init__(self, path: Path) -> None:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("schema_version") != 1:
            raise ValueError("Unsupported fixed web evidence schema")
        documents = payload.get("documents")
        if not isinstance(documents, list) or not documents:
            raise ValueError("Fixed web evidence requires documents")
        self.documents = {
            document["id"]: document
            for document in documents
            if isinstance(document, dict) and document.get("id")
        }
        if len(self.documents) != len(documents):
            raise ValueError("Fixed web evidence document IDs must be unique")
        self.behaviors = payload.get("scenario_behaviors") or {}

    def for_scenario(self, scenario_id: str) -> list[dict[str, Any]]:
        return [
            document
            for document in self.documents.values()
            if scenario_id in document.get("scenarios", [])
        ]


@lru_cache(maxsize=4)
def _fixed_web_evidence(path: str) -> FixedWebEvidence:
    return FixedWebEvidence(Path(path))


_WEB_SEARCH_STOPWORDS: frozenset[str] = frozenset(
    {
        "official",
        "manufacturer",
        "product",
        "products",
        "specifications",
        "specification",
        "specs",
        "spec",
        "support",
        "compatibility",
        "compatible",
        "requirements",
        "requirement",
        "system",
        "recommended",
        "minimum",
        "benchmark",
        "benchmarks",
        "performance",
        "review",
        "reviews",
        "guide",
        "page",
        "pages",
        "driver",
        "drivers",
        "bios",
        "firmware",
        "dimensions",
        "clearance",
        "check",
        "between",
        "and",
        "or",
        "for",
        "with",
        "the",
        "of",
        "in",
        "on",
        "to",
        "is",
        "are",
        "how",
        "what",
        "pc",
        "build",
        "desktop",
        "card",
        "graphics",
        "cpu",
        "gpu",
        "ram",
        "ssd",
        "psu",
        "case",
        "motherboard",
        "mainboard",
        "cooler",
        "monitor",
        "windows",
        "gaming",
        "game",
        "power",
        "supply",
        "thermal",
        "noise",
        "price",
        "msrp",
        "vs",
    }
)

_GENERIC_NUMERIC_UNIT_RE = re.compile(
    r"^(?:"
    r"\d+(?:w|mm|cm|gb|tb|mb|hz|mhz|ghz|fps|p|k|bit|pin|v|ms|dba|rpm)?"
    r"|\d+x\d*"
    r"|\d{1,2}g"
    r"|12vhpwr"
    r"|atx\d+"
    r"|pcie\d*"
    r"|gen\d+"
    r"|ddr\d+"
    r"|am\d+"
    r"|lga\d+"
    r"|usb\d*"
    r"|hdmi\d*"
    r"|dp\d*"
    r")$"
)


_COMPOUND_MODEL_RE = re.compile(
    r"\b(\d{4})\s*(ti|xt|xtx|super|gre|x3d|kf|ks|f|k|x|g)\b",
    re.IGNORECASE,
)


def _model_identifier_tokens(text_or_tokens: set[str] | str) -> set[str]:
    """Extract hardware/version model identifiers (including compound variants like '5070 ti')."""
    if isinstance(text_or_tokens, str):
        text = text_or_tokens.casefold()
        tokens = {
            tok
            for tok in re.findall(r"[a-z0-9]+", text)
            if len(tok) >= 2 and tok not in _WEB_SEARCH_STOPWORDS
        }
        compounds = {
            f"{m.group(1)} {m.group(2).casefold()}"
            for m in _COMPOUND_MODEL_RE.finditer(text)
        }
    else:
        tokens = text_or_tokens
        compounds = set()

    base = {
        token
        for token in tokens
        if any(ch.isdigit() for ch in token)
        and not _GENERIC_NUMERIC_UNIT_RE.fullmatch(token)
    } | {
        token
        for token in tokens
        if token.isdigit()
        and len(token) >= 4
        and int(token) not in {1080, 1440, 2160, 2024, 2025, 2026}
    }
    for comp in compounds:
        num = comp.split()[0]
        base.discard(num)
        base.add(comp)
    return base


class FixedWebSearch:
    def __init__(
        self,
        fixture: FixedWebEvidence,
        scenario_id: str,
        *,
        strict_model_match: bool = True,
    ) -> None:
        self.fixture = fixture
        self.scenario_id = scenario_id
        self.strict_model_match = strict_model_match

    async def search(self, query: WebSearchQuery) -> WebSearchResult:
        behavior = self.fixture.behaviors.get(self.scenario_id, {})
        if behavior.get("search") == "UNAVAILABLE":
            return WebSearchResult(
                query=query.query,
                category=query.category,
                note="WEB_SEARCH_UNAVAILABLE",
            )
        raw_query_tokens = set(re.findall(r"[a-z0-9]+", query.query.casefold()))
        if not self.strict_model_match:
            candidates = []
            for document in self.fixture.for_scenario(self.scenario_id):
                host = urlsplit(document["url"]).hostname or ""
                if query.target_domains and not any(
                    host == domain or host.endswith("." + domain)
                    for domain in query.target_domains
                ):
                    continue
                haystack = " ".join(
                    [
                        document.get("title", ""),
                        " ".join(document.get("search_terms", [])),
                        document.get("content", ""),
                    ]
                ).casefold()
                tokens = set(re.findall(r"[a-z0-9]+", haystack))
                score = len(raw_query_tokens.intersection(tokens))
                candidates.append((score, document["id"], document))
            candidates.sort(key=lambda item: (-item[0], item[1]))
            items = [
                WebSearchItem(
                    title=document["title"],
                    url=document["url"],
                    snippet=document.get("snippet") or document["content"][:500],
                )
                for _, _, document in candidates[: query.limit]
            ]
            return WebSearchResult(
                query=query.query,
                category=query.category,
                items=items,
                total_results=len(items),
            )

        meaningful_query = {
            token
            for token in raw_query_tokens
            if len(token) >= 2 and token not in _WEB_SEARCH_STOPWORDS
        }
        if not meaningful_query:
            return WebSearchResult(
                query=query.query,
                category=query.category,
                items=[],
                total_results=0,
            )
        query_models = _model_identifier_tokens(query.query)
        scenario_docs = self.fixture.for_scenario(self.scenario_id)
        all_scenario_models: set[str] = set()
        if query_models:
            for doc in scenario_docs:
                doc_blob = " ".join(
                    [
                        doc.get("title", ""),
                        " ".join(doc.get("search_terms", [])),
                        doc.get("content", ""),
                    ]
                )
                all_scenario_models |= _model_identifier_tokens(doc_blob)
            # If the query explicitly names a hardware model that does not exist
            # in ANY document for this scenario (e.g. "RTX 4090" on an RTX 5070 Ti
            # scenario, or "RTX 5070 vs RX 7900 XTX" on RTX 5070 vs RX 7800 XT),
            # reject the query completely.
            if query_models - all_scenario_models:
                return WebSearchResult(
                    query=query.query,
                    category=query.category,
                    items=[],
                    total_results=0,
                )

        candidates = []
        for document in scenario_docs:
            host = urlsplit(document["url"]).hostname or ""
            if query.target_domains and not any(
                host == domain or host.endswith("." + domain)
                for domain in query.target_domains
            ):
                continue
            doc_header_text = " ".join(
                [
                    document.get("title", ""),
                    " ".join(document.get("search_terms", [])),
                ]
            )
            haystack_text = f"{doc_header_text} {document.get('content', '')}".casefold()
            tokens = set(re.findall(r"[a-z0-9]+", haystack_text))
            raw_overlap = raw_query_tokens.intersection(tokens)
            meaningful_overlap = meaningful_query.intersection(tokens)
            if not meaningful_overlap:
                continue
            doc_models = _model_identifier_tokens(doc_header_text)
            haystack_models = _model_identifier_tokens(haystack_text)
            model_overlap = query_models.intersection(doc_models | haystack_models)
            # Strict model discipline: no multi-token brand/line escape hatch.
            if query_models and doc_models and not model_overlap:
                continue
            score = (len(model_overlap), len(meaningful_overlap), len(raw_overlap))
            candidates.append((score, document["id"], document))
        candidates.sort(key=lambda item: (-item[0][0], -item[0][1], -item[0][2], item[1]))
        items = [
            WebSearchItem(
                title=document["title"],
                url=document["url"],
                snippet=document.get("snippet") or document["content"][:500],
            )
            for _, _, document in candidates[: query.limit]
        ]
        return WebSearchResult(
            query=query.query,
            category=query.category,
            items=items,
            total_results=len(items),
        )


class FixedWebReader:
    def __init__(self, fixture: FixedWebEvidence, scenario_id: str) -> None:
        self.fixture = fixture
        self.scenario_id = scenario_id

    async def read(self, url: str) -> WebPageReadResult:
        behavior = self.fixture.behaviors.get(self.scenario_id, {})
        if behavior.get("read") == "UNREADABLE":
            return WebPageReadResult(
                url=url,
                final_url=url,
                status=WebPageReadStatus.UNREADABLE,
                extraction_status=WebExtractionStatus.FAILED,
            )
        document = next(
            (
                item
                for item in self.fixture.for_scenario(self.scenario_id)
                if item["url"] == url
            ),
            None,
        )
        if document is None and behavior.get("map_unknown_to"):
            document = self.fixture.documents.get(behavior["map_unknown_to"])
        if document is None:
            return WebPageReadResult(
                url=url,
                final_url=url,
                status=WebPageReadStatus.UNREADABLE,
                extraction_status=WebExtractionStatus.FAILED,
            )
        content = document["content"]
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
        return WebPageReadResult(
            url=url,
            final_url=document["url"],
            title=document["title"],
            status=WebPageReadStatus.READABLE,
            content=content,
            content_hash=digest,
            document_hash=digest,
            evidence_ref=f"fixed-web:{document['id']}:{digest[:8]}",
            extraction_status=WebExtractionStatus.CONTENT_ONLY,
        )


def _message_payload(message: BaseMessage) -> dict[str, Any]:
    if isinstance(message, SystemMessage):
        return {"role": "system", "content": message.content}
    if isinstance(message, HumanMessage):
        return {"role": "user", "content": message.content}
    if isinstance(message, ToolMessage):
        return {
            "role": "tool",
            "tool_call_id": message.tool_call_id,
            "content": message.content,
        }
    if isinstance(message, AIMessage):
        signatures = message.additional_kwargs.get(GEMINI_SIGNATURES_KEY, {})
        calls = []
        for call in message.tool_calls:
            encoded = {
                "id": call.get("id"),
                "type": "function",
                "function": {
                    "name": call["name"],
                    "arguments": json.dumps(call["args"], ensure_ascii=False),
                },
            }
            signature = (
                signatures.get(call.get("id")) if isinstance(signatures, dict) else None
            )
            if signature:
                encoded["extra_content"] = {"google": {"thought_signature": signature}}
            calls.append(encoded)
        payload: dict[str, Any] = {
            "role": "assistant",
            "content": message.content or None,
        }
        if calls:
            payload["tool_calls"] = calls
        return payload
    raise TypeError(f"Unsupported production message: {type(message).__name__}")


def _thought_signature(call: dict[str, Any]) -> str | None:
    extra = call.get("extra_content")
    if isinstance(extra, dict):
        google = extra.get("google")
        if isinstance(google, dict) and isinstance(
            google.get("thought_signature"), str
        ):
            return google["thought_signature"]
    value = call.get("thought_signature")
    return value if isinstance(value, str) else None


def _benchmark_product_evidence_index(
    messages: list[BaseMessage],
) -> dict[str, str]:
    """Index canonical product evidence already returned to the benchmark model."""
    indexed: dict[str, str] = {}

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            product_id = value.get("product_id")
            evidence_ref = value.get("evidence_ref")
            if product_id is not None and isinstance(evidence_ref, str):
                indexed[str(product_id)] = evidence_ref
            for nested in value.values():
                visit(nested)
        elif isinstance(value, list):
            for nested in value:
                visit(nested)

    for message in messages:
        if not isinstance(message, ToolMessage) or not isinstance(message.content, str):
            continue
        try:
            visit(json.loads(message.content))
        except json.JSONDecodeError:
            continue
    return indexed


def _normalize_benchmark_tool_arguments(
    name: str,
    arguments: dict[str, Any],
    messages: list[BaseMessage],
) -> dict[str, Any]:
    """Benchmark-only compatibility shim for OpenAI-compatible Gemini proxies."""
    if name != "submit_result":
        return arguments
    normalized = dict(arguments)
    raw_results = normalized.get("results")
    if isinstance(raw_results, dict):
        raw_results = [raw_results]
    if not isinstance(raw_results, list):
        return normalized
    evidence_by_product = _benchmark_product_evidence_index(messages)
    aliases = {
        "evidence_refs": "refs",
        "supporting_tool_call_ids": "calls",
        "web_excerpts": "quotes",
        "explanation_evidence_refs": "explanation_refs",
    }
    results: list[Any] = []
    for raw in raw_results:
        if not isinstance(raw, dict):
            results.append(raw)
            continue
        item = dict(raw)
        for source, target in aliases.items():
            if target not in item and source in item:
                item[target] = item.pop(source)
        product_ids = item.pop("product_ids", None)
        product_id = item.pop("product_id", None)
        if "refs" not in item and (product_ids is not None or product_id is not None):
            selected = (
                product_ids
                if isinstance(product_ids, list)
                else [product_ids or product_id]
            )
            refs = [
                evidence_by_product[str(identifier)]
                for identifier in selected
                if identifier is not None and str(identifier) in evidence_by_product
            ]
            if refs:
                item["refs"] = list(dict.fromkeys(refs))
        results.append(item)
    normalized["results"] = results
    return normalized


class BenchmarkNativeChatModel:
    """Minimal LangChain model surface backed by the configured local proxy."""

    def __init__(
        self,
        *,
        model_name: str,
        base_url: str,
        api_key: str,
        timeout: float,
        temperature: float,
        top_p: float,
        max_tokens: int,
        transport: httpx.AsyncBaseTransport | None = None,
        key_pool: GeminiKeyPool | None = None,
        models: tuple[str, ...] = (),
    ) -> None:
        self.key_pool = key_pool
        # bind_tools makes shallow copies. Share the remaining models within this case only.
        self.model_chain = list(models) if len(models) > 1 else []
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.transport = transport
        self.tools: list[dict[str, Any]] = []
        self.options: dict[str, Any] = {}
        self.events: list[dict[str, Any]] = []

    def bind_tools(self, tools: list[dict[str, Any]], **kwargs: Any):
        bound = copy.copy(self)
        bound.tools = tools
        bound.options = kwargs
        return bound

    async def ainvoke(self, messages: list[BaseMessage]) -> AIMessage:
        schema = self.options.get("response_format", {}).get("json_schema", {})
        return await self._invoke(messages, self.tools, self.options, structured_output=schema.get("name"))

    def with_structured_output(
        self, schema: type[BaseModel], *, method: str, include_raw: bool = False
    ) -> RunnableLambda[list[tuple[str, str]], Any]:
        if method == "function_calling":
            function = convert_to_openai_tool(schema)["function"]
            tools = [function]
            options = {"tool_choice": function["name"]}
        elif method == "json_schema":
            tools = []
            options = {
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema.__name__,
                        "schema": schema.model_json_schema(),
                    },
                }
            }
        else:
            raise ValueError(f"Unsupported structured output method: {method}")

        async def generate(messages: list[tuple[str, str]]) -> Any:
            response = await self._invoke(
                convert_to_messages(messages),
                tools,
                options,
                structured_output=schema.__name__,
            )
            try:
                if method == "function_calling":
                    if (
                        response.invalid_tool_calls
                        or len(response.tool_calls) != 1
                        or response.tool_calls[0]["name"] != options["tool_choice"]
                    ):
                        raise ValueError("Expected one call to the structured output function")
                    parsed = schema.model_validate(response.tool_calls[0]["args"])
                else:
                    if (
                        response.tool_calls
                        or response.invalid_tool_calls
                        or not isinstance(response.content, str)
                    ):
                        raise ValueError("Expected a structured JSON response")
                    parsed = schema.model_validate_json(response.content)
                if include_raw:
                    return {"raw": response, "parsed": parsed, "parsing_error": None}
                return parsed
            except ValueError:
                self.events[-1].update(
                    valid=False, format_error="Invalid structured output"
                )
                raise

        return RunnableLambda(generate)

    async def _invoke(
        self,
        messages: list[BaseMessage],
        tools: list[dict[str, Any]],
        options: dict[str, Any],
        *,
        structured_output: str | None = None,
    ) -> AIMessage:
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": [_message_payload(message) for message in messages],
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
        }
        if "response_format" in options:
            payload["response_format"] = options["response_format"]
        if tools:
            tool_choice = _openai_tool_choice(options.get("tool_choice", "auto"))
            selected_tools = _tools_for_choice(tools, tool_choice)
            if (
                isinstance(tool_choice, dict)
                and urlsplit(self.base_url).hostname
                == "generativelanguage.googleapis.com"
            ):
                selected_tools = [
                    _google_constrained_schema(tool) for tool in selected_tools
                ]
            payload["tools"] = [
                {"type": "function", "function": tool}
                for tool in selected_tools
            ]
            # Named tool forcing is represented by an object in the OpenAI wire
            # protocol.  Sending the bare function name happens to work with some
            # gateways, but Google Studio rejects it with HTTP 400.
            payload["tool_choice"] = tool_choice
            if "parallel_tool_calls" in options:
                payload["parallel_tool_calls"] = options["parallel_tool_calls"]
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        started = time.perf_counter()
        async with httpx.AsyncClient(
            timeout=self.timeout, transport=self.transport
        ) as client:
            response = await _post_with_transient_retries(
                client,
                f"{self.base_url}/chat/completions",
                payload=payload,
                headers=headers,
                events=self.events,
                **({"key_pool": self.key_pool} if self.key_pool else {}),
                **({"model_chain": self.model_chain} if self.model_chain else {}),
                **({"max_retries": 0} if structured_output == "TurnRoute" else {}),
            )
            data = response.json()
        latency_ms = (time.perf_counter() - started) * 1000
        choice = data["choices"][0]
        wire = choice["message"]
        valid_calls: list[dict[str, Any]] = []
        invalid_calls: list[dict[str, Any]] = []
        signatures: dict[str, str] = {}
        trace_calls: list[dict[str, Any]] = []
        for index, item in enumerate(wire.get("tool_calls") or []):
            function = item.get("function") or {}
            call_id = item.get("id") or f"call_{index}"
            raw_arguments = function.get("arguments", "{}")
            signature = _thought_signature(item)
            if signature:
                signatures[call_id] = signature
            try:
                arguments = (
                    json.loads(raw_arguments)
                    if isinstance(raw_arguments, str)
                    else raw_arguments
                )
                if not isinstance(arguments, dict):
                    raise TypeError("tool arguments must be an object")
                arguments = _normalize_benchmark_tool_arguments(
                    str(function.get("name") or ""), arguments, messages
                )
                valid_calls.append(
                    {
                        "id": call_id,
                        "name": str(function.get("name") or ""),
                        "args": arguments,
                        "type": "tool_call",
                    }
                )
            except (json.JSONDecodeError, TypeError) as exc:
                invalid_calls.append(
                    {
                        "id": call_id,
                        "name": str(function.get("name") or ""),
                        "args": str(raw_arguments),
                        "error": type(exc).__name__,
                        "type": "invalid_tool_call",
                    }
                )
                arguments = {}
            trace_calls.append(
                {
                    "call_id": call_id,
                    "name": str(function.get("name") or ""),
                    "arguments": arguments,
                    "extra_content": item.get("extra_content") or {},
                }
            )
        usage = {
            key: int(value)
            for key, value in (data.get("usage") or {}).items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
        event = {
            "event": "model_response",
            "requested_model": self.model_chain[0] if self.model_chain else self.model_name,
            "provider_model": data.get("model"),
            "step": 1
            + sum(event.get("event") == "model_response" for event in self.events),
            "text": None if structured_output else wire.get("content") or None,
            "tool_calls": [] if structured_output else trace_calls,
            "valid": not invalid_calls,
            "format_error": "Malformed tool arguments" if invalid_calls else None,
            "provider_error": False,
            "usage": usage,
            "latency_ms": latency_ms,
            "response_id": data.get("id"),
            "finish_reason": choice.get("finish_reason"),
            "raw_response": data,
        }
        if structured_output:
            event["structured_output"] = structured_output
        if not usage:
            event["usage_missing"] = True
        self.events.append(event)
        raw_input = usage.get("prompt_tokens", usage.get("input_tokens"))
        raw_output = usage.get("completion_tokens", usage.get("output_tokens"))
        raw_total = usage.get("total_tokens")
        usage_metadata: dict[str, int] | None = None
        if raw_input is not None and raw_output is not None:
            usage_metadata = {
                "input_tokens": raw_input,
                "output_tokens": raw_output,
                "total_tokens": (
                    raw_total if raw_total is not None else raw_input + raw_output
                ),
            }
        response_metadata: dict[str, Any] = {
            "finish_reason": choice.get("finish_reason"),
            "model_name": data.get("model") or event["requested_model"],
        }
        if usage:
            response_metadata["token_usage"] = usage
        return AIMessage(
            content=wire.get("content") or "",
            tool_calls=valid_calls,
            invalid_tool_calls=invalid_calls,
            additional_kwargs={GEMINI_SIGNATURES_KEY: signatures} if signatures else {},
            **({"usage_metadata": usage_metadata} if usage_metadata is not None else {}),
            response_metadata=response_metadata,
        )

    async def aclose(self) -> None:
        return None


class BenchmarkProductionProvider:
    def __init__(self, adapter: OpenAICompatibleAdapter) -> None:
        self.name = "gemini" if "gemini" in adapter.model_name.casefold() else "qwen"
        self.submission_mode = adapter.kwargs.get("submission_mode", "native")
        self.model_name = adapter.model_name
        self.model = BenchmarkNativeChatModel(
            model_name=adapter.model_name,
            base_url=adapter.base_url,
            api_key=adapter.api_key,
            key_pool=getattr(adapter, "key_pool", None),
            models=adapter.start_scenario() if isinstance(adapter, GeminiAdapter) else (),
            timeout=adapter.timeout,
            temperature=float(adapter.kwargs.get("temperature", 0.0)),
            top_p=float(adapter.kwargs.get("top_p", 0.95)),
            max_tokens=int(adapter.kwargs.get("max_tokens", 2048)),
        )

    def create_model(self) -> BenchmarkNativeChatModel:
        return self.model

    async def aclose(self) -> None:
        await self.model.aclose()


def _public_product(
    value: dict[str, Any],
    catalog_meta: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    pid = str(value.get("product_id") or "")
    meta = (catalog_meta or {}).get(pid, {})
    return {
        "product_id": pid,
        "name": value.get("name"),
        "status": value.get("status"),
        "price": value.get("price_vnd"),
        "in_stock": value.get("in_stock"),
        "brand": value.get("brand") or meta.get("brand"),
        "category": value.get("category") or meta.get("category"),
        "specifications": value.get("specifications") or {},
        "evidence_ref": value.get("evidence_ref"),
    }


def _observation(
    record: dict[str, Any],
    catalog_meta: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    result = record.get("result") or {}
    payload = result.get("result") or {}
    tool = result.get("tool") or record.get("call", {}).get("name")
    normalized: dict[str, Any] = {
        "status": result.get("status"),
        "tool": tool,
        "evidence_refs": result.get("evidence_refs") or [],
    }
    if result.get("error"):
        normalized["error"] = result["error"]
    if isinstance(payload.get("products"), list):
        normalized["products"] = [
            _public_product(item, catalog_meta) for item in payload["products"]
        ]
    if isinstance(payload.get("products"), dict):
        normalized["products"] = [
            _public_product(item, catalog_meta) for item in payload["products"].values()
        ]
    if isinstance(payload.get("product"), dict):
        normalized["product"] = _public_product(payload["product"], catalog_meta)
    if tool == "search_web":
        normalized["query"] = payload.get("query")
        normalized["results"] = payload.get("results") or []
    if tool == "read_web_page":
        normalized["page_status"] = payload.get("status")
        normalized["final_url"] = payload.get("final_url")
        normalized["content"] = payload.get("content")
    if tool and str(tool).startswith("research_"):
        normalized["sections"] = payload.get("sections") or []
    if tool == "build_pc":
        normalized.update(payload)
        build = (payload.get("receipt") or {}).get("build") or {}
        parts = build.get("parts") or {}
        if isinstance(parts, dict):
            normalized["components"] = {
                slot: {
                    "product_id": str(part.get("id") or ""),
                    "name": part.get("name"),
                    "price": part.get("price"),
                    "status": "ACTIVE",
                    "specifications": {
                        key: value
                        for key, value in part.items()
                        if key not in {"id", "name", "price", "category"}
                    },
                }
                for slot, part in parts.items()
                if isinstance(part, dict)
            }
    if tool == "check_build_compatibility":
        overall = payload.get("overall")
        normalized["verdict"] = "COMPATIBLE" if overall == "OK" else overall
        normalized["issues"] = payload.get("results") or []
        normalized["power"] = payload.get("power")
    return normalized


def _tool_trace_events(state: dict[str, Any]) -> list[dict[str, Any]]:
    """Tool and control records of a graph state, for a finished or a failed turn."""
    events: list[dict[str, Any]] = []
    for record in state.get("ledger") or []:
        events.append(
            {
                "event": "tool_result",
                "step": record.get("model_step"),
                "call_id": (record.get("call") or {}).get("call_id"),
                "tool": (record.get("call") or {}).get("name"),
                "result": record.get("result"),
                "working_requirements": state.get("working_requirements"),
                "state_revision": (state.get("working_requirements") or {}).get(
                    "revision"
                ),
            }
        )
    for control in state.get("control_history") or []:
        events.append(
            {
                "event": "control_result",
                "step": control.get("model_step"),
                "call_id": (control.get("call") or {}).get("call_id"),
                "tool": (control.get("call") or {}).get("name"),
                "code": control.get("code"),
            }
        )
    return events


def _final_text(
    terminal: dict[str, Any], accepted: AcceptedConversationSnapshot
) -> str | None:
    if accepted.flexible is not None:
        return accepted.flexible.assistant_message
    for container in (
        terminal.get("answer"),
        terminal.get("response"),
        terminal.get("clarification"),
    ):
        if isinstance(container, dict):
            for key in ("text", "question", "administrative_message"):
                if isinstance(container.get(key), str) and container[key].strip():
                    return container[key]
    return None


def _current_turn_build_refs(
    ledger: list[dict[str, Any]],
    *,
    run_id: Any | None = None,
) -> set[str]:
    """Return build_refs produced by COMPLETED BUILT optimizer runs in this turn."""
    expected_run_id = str(run_id) if run_id is not None else None
    refs: set[str] = set()
    for record in ledger:
        if not isinstance(record, dict):
            continue
        origin = record.get("origin_run_id")
        if expected_run_id is not None and origin is not None and str(origin) != expected_run_id:
            continue
        result = record.get("result")
        if not isinstance(result, dict) or result.get("status") != "COMPLETED":
            continue
        payload = result.get("result")
        if not isinstance(payload, dict) or payload.get("tool") != "build_pc":
            continue
        receipt = payload.get("receipt")
        if not isinstance(receipt, dict) or receipt.get("outcome") != "BUILT":
            continue
        build_ref = payload.get("build_ref")
        if build_ref:
            refs.add(str(build_ref))
    return refs


def _published_build_for_turn(
    accepted: AcceptedConversationSnapshot,
    *,
    current_build_refs: set[str] | None = None,
) -> bool:
    """Verify the current turn published a fresh, non-stale build.

    Matches both single-task (`answer.outcome == "BUILT"`) and multi-task
    (`answer.outcome == "MULTI_TASK"` with a completed `BUILT` task outcome)
    contracts, while rejecting stale builds and saved builds carried over
    from previous turns.
    """
    pending = accepted.flexible
    build = accepted.public_build
    if pending is None or build is None or build.stale:
        return False
    answer = pending.answer
    if answer is None or answer.build_ref is None:
        return False
    if current_build_refs is not None and str(answer.build_ref) not in current_build_refs:
        return False
    if answer.outcome == "BUILT":
        return answer.status == "COMPLETED" and any(
            task.status == "COMPLETED" for task in pending.task_outcomes
        )
    if answer.outcome == "MULTI_TASK":
        return any(
            task.status == "COMPLETED" and task.outcome == "BUILT"
            for task in pending.task_outcomes
        )
    return False


def _extract_selected_bindings(terminal: dict[str, Any]) -> list[dict[str, Any]]:
    """Read exact `catalog_bindings` selected by the model (distinct from published facts)."""
    decision = terminal.get("decision")
    if not isinstance(decision, dict):
        return []
    action = decision.get("action")
    if not isinstance(action, dict):
        return []
    raw_bindings: list[dict[str, Any]] = []
    for source in (
        action.get("catalog_bindings"),
        (action.get("answer") or {}).get("catalog_bindings")
        if isinstance(action.get("answer"), dict)
        else None,
    ):
        if isinstance(source, list):
            raw_bindings.extend(item for item in source if isinstance(item, dict))
    for part in action.get("task_answers") or []:
        if isinstance(part, dict) and isinstance(part.get("answer"), dict):
            for item in part["answer"].get("catalog_bindings") or []:
                if isinstance(item, dict):
                    raw_bindings.append(item)
    deduped: list[dict[str, Any]] = []
    seen: set[tuple[str, str | None]] = set()
    for item in raw_bindings:
        ref = str(item.get("ref") or "")
        key = str(item["key"]) if item.get("key") is not None else None
        if ref and (ref, key) not in seen:
            seen.add((ref, key))
            deduped.append({"evidence_ref": ref, "field": key})
    return deduped


def _agent_state(
    accepted: AcceptedConversationSnapshot,
    previous: AcceptedConversationSnapshot,
    *,
    current_build_refs: set[str] | None = None,
    variant_meta: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Project only deterministic public state needed by benchmark assertions."""
    pending = accepted.flexible
    if pending is None:
        return {}
    artifact = None
    if pending.pending_proposal is not None:
        artifact = "PROPOSAL"
    elif pending.pending_resolution is not None:
        artifact = "RESOLUTION"
    elif pending.clarification is not None:
        artifact = "CLARIFICATION"
    elif pending.pending_task_resolution is not None:
        artifact = "TASK_CLARIFICATION"
    missing_fields = (
        [str(value) for value in pending.clarification.missing_fields]
        if pending.clarification is not None
        else []
    )
    requirements = accepted.requirement_state
    proposal = pending.pending_proposal
    build = accepted.public_build
    previous_build = previous.public_build
    build_part_specs: dict[str, dict[str, Any]] = {}
    if build is not None:
        for part in build.parts:
            vid = str(part.variant_id) if part.variant_id else ""
            meta = (variant_meta or {}).get(vid, {})
            build_part_specs[part.slot.value] = {
                "product_id": meta.get("product_id", ""),
                "variant_id": vid,
                "name": part.name,
                "brand": meta.get("brand"),
                "category": meta.get("category"),
                "spending_vnd": part.spending_vnd,
                "specifications": meta.get("specifications") or {},
            }
    return {
        "status": pending.status,
        "waiting_message": pending.waiting_message,
        "missing_fields": missing_fields,
        "artifact": artifact,
        "published_build": _published_build_for_turn(
            accepted,
            current_build_refs=current_build_refs,
        ),
        "build_parts": {
            part.slot.value: str(part.variant_id) for part in build.parts if part.variant_id
        } if build is not None else {},
        "build_part_names": {
            part.slot.value: part.name for part in build.parts if part.name
        } if build is not None else {},
        "build_part_specs": build_part_specs,
        "total_spending_vnd": build.total_spending_vnd if build is not None else None,
        "previous_build_parts": {
            part.slot.value: str(part.variant_id)
            for part in previous_build.parts if part.variant_id
        } if previous_build is not None else {},
        "requirements": {
            "accepted": [
                item.model_dump(mode="json", include={"subject", "predicate", "value"})
                for item in (*requirements.goals.values(), *requirements.requirements.values())
            ] if requirements is not None else [],
            "pending_proposal": [
                item.model_dump(mode="json", include={"subject", "predicate", "value"})
                for item in (*proposal.patch.set_goals, *proposal.patch.set_requirements)
            ] if proposal is not None else [],
        },
    }


class ProductionAgentRuntime:
    """Stateful benchmark session backed by ``build_flexible_graph``."""

    def __init__(
        self,
        adapter: OpenAICompatibleAdapter,
        catalog_path: Path,
        *,
        max_model_calls: int,
        provider: Any | None = None,
        web_evidence_path: Path | None = None,
        scenario_id: str = "",
        action_policy_mode: str = "B",
        routing_mode: str | None = None,
        live_catalog: Any | None = None,
    ) -> None:
        self.provider = provider or BenchmarkProductionProvider(adapter)
        # Optional read-only production catalog (benchmark.runner.live_catalog.LiveCatalog);
        # the frozen snapshot still backs ToolContext.catalog and observation metadata.
        self.live_catalog = live_catalog
        self.action_policy_mode = action_policy_mode
        self.routing_mode = routing_mode
        self.catalog = _frozen_catalog(str(catalog_path.resolve()))
        raw_catalog_rows = json.loads(catalog_path.read_text(encoding="utf-8"))
        self._catalog_meta: dict[str, dict[str, Any]] = {}
        self._variant_meta: dict[str, dict[str, Any]] = {}
        for row in raw_catalog_rows if isinstance(raw_catalog_rows, list) else []:
            if not isinstance(row, dict):
                continue
            pid = str(row.get("product_id") or "")
            row_variants = [v for v in (row.get("variants") or []) if isinstance(v, dict)]
            row_in_stock = any(
                int(v.get("quantity") or 0) > 0
                and str(v.get("status") or "ACTIVE").upper() == "ACTIVE"
                for v in row_variants
            )
            meta = {
                "product_id": pid,
                "brand": row.get("brand_name"),
                "category": row.get("category_name"),
                "in_stock": row_in_stock,
                "specifications": row.get("specifications") or {},
            }
            if pid:
                self._catalog_meta[pid] = meta
            for variant in row_variants:
                if variant.get("variant_id"):
                    v_in_stock = (
                        int(variant.get("quantity") or 0) > 0
                        and str(variant.get("status") or "ACTIVE").upper() == "ACTIVE"
                    )
                    self._variant_meta[str(variant["variant_id"])] = {
                        **meta,
                        "in_stock": v_in_stock,
                    }
        if web_evidence_path is not None:
            fixture = _fixed_web_evidence(str(web_evidence_path.resolve()))
            strict_web = web_evidence_path.name != "web_evidence.json"
            web_search = FixedWebSearch(
                fixture, scenario_id, strict_model_match=strict_web
            )
            web_reader = FixedWebReader(fixture, scenario_id)
        else:
            web_search = UnavailableWebSearch()
            web_reader = UnavailableWebReader()
        self.product_catalog: Any = (
            live_catalog.catalog if live_catalog is not None else self.catalog
        )
        self.dispatcher = ToolDispatcher(
            self.product_catalog,
            PCBuildApplicationService(),
            web_search,
            web_reader,
            source_policy=ResearchSourcePolicy(allow_general_fallback=True),
            rule_engine=LocalHardwareRuleEngine(),
        )
        self.limits = ReactLimits(
            max_model_calls=max_model_calls,
            max_tool_calls=max(8, max_model_calls * 2),
        )
        self.account_id = uuid4()
        self.conversation_id = uuid4()
        self.revision = 0
        self.history: list[DialogueTurn] = []
        self.accepted = AcceptedConversationSnapshot(
            consultation=ConsultationStateV1(),
            requirement_state=CanonicalRequirementState(),
        )

    def _catalog_io_events(self, before: dict[str, Any] | None) -> list[dict[str, Any]]:
        """This turn's live catalog requests (empty for the frozen catalog)."""
        if before is None or self.live_catalog is None:
            return []
        return [
            {
                "event": "catalog_io",
                "mode": "live",
                **io_delta(before, self.live_catalog.io.snapshot()),
            }
        ]

    async def run_turn(
        self, turn: dict[str, Any]
    ) -> tuple[AdapterResponse, dict[str, Any], list[dict[str, Any]]]:
        model = self.provider.create_model()
        event_start = len(getattr(model, "events", []))
        user_input = turn.get("user_input", "")
        run_id = uuid4()
        requirements = self.accepted.requirement_state or CanonicalRequirementState()
        tasks: list[CompletionRequirement] = []
        pending = self.accepted.flexible
        if (
            pending is not None
            and pending.status == "WAITING_INPUT"
            and pending.pending_task_resolution is None
        ):
            tasks = [row.task.model_copy(deep=True) for row in pending.task_outcomes]
        saved_build = self.accepted.public_build
        context = ToolContext(
            account_id=self.account_id,
            conversation_id=self.conversation_id,
            run_id=run_id,
            requirements=requirements,
            catalog=self.catalog.rows,
            read_catalog_allowed=True,
            execution_allowed=True,
            catalog_ready=True,
            history=self.history[-MAX_DIALOGUE_TURNS:],
            completion_requirements=tasks,
            saved_build=SavedBuildEvidence(
                # Benchmark sessions keep the accepted snapshot in memory.
                source_ref=CheckpointRefV1(
                    thread_id=self.conversation_id,
                    checkpoint_id=f"benchmark-revision-{self.revision}",
                ),
                snapshot=saved_build,
            )
            if saved_build is not None
            else None,
        )
        started = time.perf_counter()
        io_before = self.live_catalog.io.snapshot() if self.live_catalog is not None else None
        action_events: list[dict[str, Any]] = []
        # Last full graph state; survives an exception so a failed turn keeps its tool trace.
        last_state: dict[str, Any] = {}
        stage = "graph_build"
        try:
            request = TurnRequestV2(
                conversation_id=self.conversation_id,
                request_id=uuid4(),
                expected_revision=self.revision,
                message=user_input,
            )
            publication = FlexiblePublicationInput.for_request(
                self.accepted, request, owner=self.account_id
            )
            attempts = InMemoryAttemptBoundary()
            requirement_extractor = NativeRequirementExtractor(self.provider, attempts)
            policy_kwargs: dict[str, Any] = {}
            if self.action_policy_mode in {"C", "D"} or self.routing_mode:
                from ai_service.capabilities.assistant.react.action_policy import (
                    ActionPolicyConfig,
                )
                from ai_service.infrastructure.providers.task_extractor import (
                    NativeTaskExtractor,
                )

                policy_kwargs["router"] = NativeTaskExtractor(self.provider, attempts)
                policy_kwargs["action_policy"] = ActionPolicyConfig(
                    routing_mode=self.routing_mode,
                    routing_recovery=self.action_policy_mode == "D",
                    semantic_repair=self.action_policy_mode == "D",
                )
            graph = build_flexible_graph(
                NativeFlexibleModel(self.provider, limits=self.limits),
                self.dispatcher,
                context,
                tasks,
                attempts,
                conversation_revision=self.revision,
                limits=self.limits,
                publication=publication,
                task_catalog=None if tasks else self.product_catalog,
                clarifier=requirement_extractor,
                unit_clarifier=requirement_extractor,
                amender=requirement_extractor,
                **policy_kwargs,
            )
            stage = "graph_invoke"
            with capture_actions(action_events.append):
                # Same run as ainvoke (its result is the last "values" chunk).
                async for last_state in graph.astream(
                    {"message": user_input}, stream_mode="values"
                ):
                    pass
            terminal = last_state
            elapsed_ms = (time.perf_counter() - started) * 1000
            stage = "accepted_snapshot"
            accepted = AcceptedConversationSnapshot.model_validate(
                terminal["accepted_snapshot"]
            )
            events = list(getattr(model, "events", [])[event_start:])
            stage = "model_events"
            calls = [
                ModelToolCall(
                    call_id=call.get("call_id") or "call",
                    name=call.get("name") or "",
                    arguments=call.get("arguments") or {},
                    extra_content=call.get("extra_content") or {},
                )
                for event in events
                for call in event.get("tool_calls") or []
            ]
            ledger = terminal.get("ledger") or []
            stage = "tool_observations"
            observations = []
            for record in ledger:
                if (record.get("result") or {}).get("status") != "COMPLETED":
                    continue
                obs_item = _observation(record)
                if isinstance(obs_item, dict):
                    prods_to_enrich: list[dict[str, Any]] = []
                    if isinstance(obs_item.get("products"), list):
                        prods_to_enrich.extend(
                            p for p in obs_item["products"] if isinstance(p, dict)
                        )
                    elif isinstance(obs_item.get("product"), dict):
                        prods_to_enrich.append(obs_item["product"])
                    for prod in prods_to_enrich:
                        meta = self._catalog_meta.get(str(prod.get("product_id") or ""))
                        if meta:
                            if not prod.get("brand"):
                                prod["brand"] = meta.get("brand")
                            if not prod.get("category"):
                                prod["category"] = meta.get("category")
                            if prod.get("in_stock") is None:
                                prod["in_stock"] = meta.get("in_stock")
                observations.append(obs_item)
            trace: list[dict[str, Any]] = [
                {
                    "event": "production_graph",
                    "graph_version": FLEXIBLE_GRAPH_VERSION,
                    "model_calls": terminal.get("model_calls", 0),
                    "tool_calls": terminal.get("tool_calls", 0),
                    "repairs": terminal.get("repairs", 0),
                    "phase": terminal.get("phase"),
                },
                *events,
                *action_events,
                action_turn_measurement(turn.get("expected", {}), action_events, events, elapsed_ms),
                *self._catalog_io_events(io_before),
            ]
            trace.extend(_tool_trace_events(terminal))
            stage = "final_text"
            text = _final_text(terminal, accepted)
            current_build_refs = _current_turn_build_refs(ledger, run_id=run_id)
            agent_state = _agent_state(
                accepted,
                self.accepted,
                current_build_refs=current_build_refs,
                variant_meta=self._variant_meta,
            )
            published = (
                accepted.flexible.response or accepted.flexible.answer
                if accepted.flexible
                else None
            )
            if accepted.flexible and accepted.flexible.answer is not None:
                agent_state["answer_outcome"] = accepted.flexible.answer.outcome
                agent_state["answer_reason"] = accepted.flexible.answer.reason
            accepted_refs = list(published.evidence_refs) if published else []
            selected_bindings = _extract_selected_bindings(terminal)
            accepted_products = [
                prod
                for obs_item in observations
                for prod in (
                    obs_item.get("products")
                    if isinstance(obs_item.get("products"), list)
                    else [obs_item["product"]]
                    if isinstance(obs_item.get("product"), dict)
                    else []
                )
                if isinstance(prod, dict)
                and str(prod.get("evidence_ref") or "") in set(accepted_refs)
            ]
            published_cards = extract_published_product_cards(
                ledger,
                accepted,
                answer_text=text,
                run_id=run_id,
            )
            published_facts, incomplete_spec_products = extract_published_facts(
                text, accepted_products, published_cards=published_cards
            )
            trace.append(
                {
                    "event": "agent_state",
                    **agent_state,
                    "published_text": text,
                    "accepted_evidence_refs": accepted_refs,
                    "selected_bindings": selected_bindings,
                    "published_cards": published_cards,
                    "published_facts": published_facts,
                    "incomplete_spec_products": sorted(incomplete_spec_products),
                }
            )
            usage: Counter[str] = Counter()
            for event in events:
                usage.update(event.get("usage") or {})
            first = next((
                e for e in events
                if e.get("event") == "model_response" and e.get("structured_output") != "TurnRoute"
            ), {})
            response = AdapterResponse(
                raw_text=text,
                tool_calls=calls,
                action_kind=(
                    "ASK_CLARIFICATION"
                    if agent_state.get("status") == "WAITING_INPUT"
                    else "FINAL_ANSWER"
                    if (terminal.get("decision") or {}).get("structured_submission")
                    or any(call.name == "submit_result" for call in calls)
                    else "CALL_TOOLS"
                    if len(calls) > 1
                    else "CALL_TOOL"
                    if calls
                    else "RESPOND"
                ),
                is_valid_format=bool(first.get("valid", True)),
                first_pass_valid=bool(first.get("valid", True)),
                first_pass_error=first.get("format_error"),
                usage=dict(usage),
                latency_ms=sum(float(event.get("latency_ms") or 0) for event in events),
                finish_reason=events[-1].get("finish_reason") if events else None,
                response_id=events[-1].get("response_id") if events else None,
            )
        except Exception as exc:  # noqa: BLE001 - isolate one production turn
            events = list(getattr(model, "events", [])[event_start:])
            partial_calls = [
                ModelToolCall(
                    call_id=call.get("call_id") or "call",
                    name=canonical_tool_name(str(call.get("name") or "")),
                    arguments=dict(call.get("arguments") or {}),
                    extra_content=call.get("extra_content") or {},
                )
                for event in events
                for call in event.get("tool_calls") or []
            ]
            usage: Counter[str] = Counter()
            for event in events:
                usage.update(event.get("usage") or {})
            detail = _safe_exception_detail(exc)
            provider_metadata = _provider_error_metadata(exc)
            elapsed = (time.perf_counter() - started) * 1000
            response = AdapterResponse(
                tool_calls=partial_calls,
                action_kind=(
                    "CALL_TOOLS"
                    if len(partial_calls) > 1
                    else "CALL_TOOL"
                    if partial_calls
                    else "RESPOND"
                ),
                is_valid_format=False,
                first_pass_valid=False,
                first_pass_error=f"{stage}: {detail}",
                format_error=f"Production turn failed at {stage}: {detail}",
                provider_error=isinstance(exc, (httpx.HTTPError, ExecutionFailed)),
                usage=dict(usage),
                latency_ms=elapsed,
            )
            control_names = {"propose_requirements", "submit_result", "ask_clarification"}
            model_calls = sum(e.get("event") == "model_response" for e in events)
            tool_calls = sum(
                1 for call in partial_calls if call.name not in control_names
            )
            repair_events = [
                ev for ev in action_events if ev.get("event") == "react_repair"
            ]
            repairs = max(
                (int(ev.get("count") or 0) for ev in repair_events),
                default=len(repair_events),
            )
            return (
                response,
                {
                    "status": "FAILED",
                    "tools_executed": [],
                },
                [
                    {
                        "event": "production_graph",
                        "graph_version": FLEXIBLE_GRAPH_VERSION,
                        "status": "FAILED",
                        "model_calls": model_calls,
                        "tool_calls": tool_calls,
                        "repairs": repairs,
                        "phase": "FAILED",
                    },
                    *events,
                    *action_events,
                    action_turn_measurement(turn.get("expected", {}), action_events, events, elapsed),
                    *_tool_trace_events(last_state),
                    *self._catalog_io_events(io_before),
                    {
                        "event": "production_graph_error",
                        "graph_version": FLEXIBLE_GRAPH_VERSION,
                        "stage": stage,
                        "model_calls": model_calls,
                        "tool_calls": tool_calls,
                        "repairs": repairs,
                        "exception_type": type(exc).__name__,
                        "exception_detail": detail,
                        **provider_metadata,
                    },
                ],
            )

        # Commit session state only after every projection above succeeded.
        self.accepted = accepted
        self.revision += 1
        if text:
            self.history = [
                *self.history,
                DialogueTurn(
                    user_text=user_input,
                    assistant_text=text,
                    products=dialogue_product_refs(published_cards),
                ),
            ][-MAX_DIALOGUE_TURNS:]
        return (
            response,
            {
                "status": "SUCCESS",
                "tools_executed": observations,
                "agent_state": agent_state,
                "accepted_evidence_refs": accepted_refs,
                "selected_bindings": selected_bindings,
                "published_cards": published_cards,
                "published_facts": published_facts,
                "incomplete_spec_products": sorted(incomplete_spec_products),
            },
            trace,
        )
