"""Evidence from the current turn. Catalog and accepted state remain authoritative."""

import re
import unicodedata
from enum import StrEnum
from typing import Literal, Protocol

from pydantic import Field, JsonValue, StrictBool

from ai_service.capabilities.assistant.stateful_contracts import Contract
from ai_service.capabilities.web_search.research_contracts import (
    ResearchDriverArgs,
    SoftwareType,
)
from ai_service.capabilities.web_search.source_policy import DEFAULT_MANUFACTURERS
from ai_service.config.enums import RoutingMode

from .contracts import (
    CatalogResult,
    CompareProductsArgs,
    ComparisonResult,
    DetailsResult,
    ToolContext,
    ToolName,
    ToolRecord,
    ToolResult,
)
from .control_actions import ControlName


class ActionOffer(Contract):
    step: int
    tools: tuple[ToolName, ...]
    controls: tuple[ControlName, ...]
    filtered_tools: tuple[ToolName, ...] = ()


class ActionPolicyConfig(Contract):
    """Run-scoped policy. Unknown versions fail validation on recovery."""

    version: Literal["context-action-v1"] = "context-action-v1"
    soft_routing: bool = False
    routing_recovery: bool = False
    semantic_repair: bool = False
    routing_mode: RoutingMode | None = Field(default=None, exclude_if=lambda v: v is None)
    router_version: Literal["joint-v1"] = "joint-v1"

    @property
    def mode(self) -> RoutingMode:
        # Old checkpoints and settings only carry the soft-routing switch.
        return self.routing_mode or (RoutingMode.RULE_BASED if self.soft_routing else RoutingMode.OFF)


class RequestIntent(StrEnum):
    SEARCH = "SEARCH"
    COMPARE = "COMPARE"
    HARDWARE = "HARDWARE"
    COMPATIBILITY = "COMPATIBILITY"
    WORKLOAD = "WORKLOAD"
    DRIVER = "DRIVER"
    BUILD = "BUILD"
    SAVED_BUILD = "SAVED_BUILD"
    GENERAL = "GENERAL"
    UNCLEAR = "UNCLEAR"


class RouteSlot(Contract):
    kind: Literal["PRODUCT", "CATEGORY", "ATTRIBUTE", "QUANTITY", "OS", "WORKLOAD"]
    quote: str = Field(min_length=1, max_length=120)


class TurnRoute(Contract):
    """Advisory projection. Slots are verbatim spans, never executable arguments."""

    intents: list[RequestIntent] = Field(min_length=1, max_length=10)
    slots: list[RouteSlot] = Field(max_length=16)
    sources: list[Literal["STORE", "MANUFACTURER", "WEB"]] = Field(max_length=3)
    mutation_intent: StrictBool
    requires_clarification: StrictBool

    def relevant(self) -> frozenset[RequestIntent]:
        intents = set(self.intents)
        if (self.requires_clarification or RequestIntent.UNCLEAR in intents
                or self.mutation_intent != (RequestIntent.BUILD in intents)):
            return frozenset()
        if "STORE" in self.sources:
            intents.add(RequestIntent.SEARCH)
        if set(self.sources).intersection({"MANUFACTURER", "WEB"}) and not intents.intersection({
            RequestIntent.DRIVER, RequestIntent.COMPATIBILITY, RequestIntent.WORKLOAD,
        }):
            intents.add(RequestIntent.HARDWARE)
        return frozenset(intents)


class RouteInput(Contract):
    user_message: str
    recent_requests: list[str]
    saved_parts: list[str]
    accepted_quotes: list[str]
    pending_question: str | None

    @classmethod
    def from_turn(cls, message: str, context: ToolContext) -> "RouteInput":
        requirements = context.requirements
        accepted = [*requirements.goals.values(), *requirements.requirements.values()]
        return cls(
            user_message=message,
            recent_requests=[t.user_text[:500] for t in context.history[-2:]],
            saved_parts=[p.name for p in context.saved_build.snapshot.parts] if context.saved_build else [],
            accepted_quotes=list(dict.fromkeys(r.evidence.quote[:120] for r in accepted))[:12],
            pending_question=context.pending.question[:300] if context.pending else None,
        )

    def check(self, route: TurnRoute) -> TurnRoute:
        for slot in route.slots:
            sources = [self.user_message, *self.recent_requests, *self.accepted_quotes]
            if slot.kind == "PRODUCT":
                sources.extend(self.saved_parts)
            if not slot.quote.strip() or not any(slot.quote in text for text in sources):
                raise ValueError("Unbound routing slot")
        return route


class TurnRouter(Protocol):
    async def route(self, payload: dict[str, JsonValue]) -> TurnRoute: ...


_COURTESY = re.compile(
    r"^(?:(?:a thoi|thoi|bay gio|minh muon|toi muon|minh can|toi can|"
    r"ban|hay|giup minh|giup toi|cho minh|cho toi|please|can you|i want to)\b[\s,:-]*)+"
)
_CLAUSES = re.compile(
    r"[;!?\n]+|\b(?:sau do|dong thoi|roi|and then)\b"
    r"|\b(?:va|and)\b(?=\s+(?:tim|tra cuu|so sanh|kiem tra|build|rap|lap|"
    r"doi|thay|nang cap|cho minh|cho toi|tai|lay|gui|tu van|goi y|"
    r"find|compare|research|check|replace|upgrade|download|send|get)\b)"
)
_BUILD = re.compile(
    r"^(?:build|rap|lap|dung|tao|len|assemble|configure)\b"
    r"(?:\s+(?:giup minh|giup toi|cho minh|cho toi|mot|bo|a|me))*"
    r"\s+(?:pc|may tinh|cau hinh|dan pc|setup|tron bo|dan may)\b"
    r"|^(?:build|rap|lap|dung|len|assemble)\s+\d+(?:[.,]\d+)*"
    r"\s*(?:trieu|tr|vnd|dong|usd|dollars?)\b"
    r"|^(?:doi|thay|nang cap|giam|tang|chuyen|replace|upgrade|change)\b"
    r".*\b(?:trong (?:bo|dan|cau hinh)|cau hinh|ngan sach|in (?:my|the) build)\b"
)
_SYSTEM_ADVICE = re.compile(
    r"^(?:tu van|goi y|de xuat|chon|recommend|suggest)\b"
    r"(?:\s+(?:giup|cho|minh|toi|em|mot|nguyen|tron|me|a|complete|full))*"
    r"\s+(?:dan pc|bo pc|dan may|bo may tinh|cau hinh pc|pc(?= (?:de|cho|choi|lam|gaming|van phong)\b)|"
    r"pc hoan chinh|pc tron bo|pc build|gaming pc|desktop pc)\b"
)
_SYSTEM_NEED = re.compile(r"^(?:mot|nguyen) (?:bo pc|dan pc|bo may tinh|dan may)\b")
_READ = re.compile(
    r"^(?:tim|liet ke|xem|search|find|show|so sanh|compare|tra cuu|kiem tra|"
    r"explain|research|check|look up|giai thich|nho giai thich)\b"
    r"\s+.+|\b(?:tuong thich voi|co lap duoc|co vua|co chay duoc|bao nhieu fps|"
    r"version nao|phien ban nao|co can cap nhat|does .+ fit|compatible with)\b"
)
_WRITE_CLAUSE = re.compile(
    r"(?:^|,\s*)(?:a thoi\s+|thoi\s+)?"
    r"(?:build|rap|lap|dung|tao|len|doi|thay|nang cap|chuyen|replace|upgrade|change)\b"
)
_PART = re.compile(
    r"\b(?:gpu|cpu|mainboard|bo mach|main|ssd|ram|psu|nguon|tan(?: nhiet)?|"
    r"vga|rtx|gtx|ryzen|radeon|geforce|linh kien|san pham|case|cooler|card|"
    r"man hinh|monitor|chuot|ban phim|tai nghe|keyboard|mouse)\b"
)
_SAVED_TARGET = re.compile(
    r"\b(?:(?:cau hinh(?: pc)?|dan may|dan pc|bo pc)(?: nay| cu| cua minh| da luu| truoc)|"
    r"(?:my|the|saved|previous) build)\b"
)
_COMPARE = re.compile(r"^(?:so sanh|compare)\s+.+|\b(?:khac gi|khac nhau the nao)\b")
_SEARCH = re.compile(r"^(?:tim (?!hieu\b)|liet ke |xem |search(?: for)? |find |show )")
_LOOKUP = re.compile(
    r"^(?:tra cuu|tim hieu|kiem tra|cho biet|research|check|look up)\b"
)
_SPECS = re.compile(
    r"\b(?:thong so|dac tinh|kich thuoc|specs|specifications|tdp|vram)\b"
)
_FIT = re.compile(
    r"\b(?:tuong thich (?:voi|khong)|co lap duoc|co vua|co chay duoc (?:voi|luon)|"
    r"compatible with|does .+ fit|will .+ work with)\b"
)
_WORKLOAD = re.compile(r"\b(?:choi|chay|game|gaming|workload|fps)\b")
_BENCHMARK = re.compile(
    r"\b(?:fps|benchmark|hieu nang|yeu cau cau hinh|system requirements)\b"
)
_SOFTWARE = re.compile(r"\b(?:driver|firmware|bios|chipset driver)\b")
_RELEASE = re.compile(
    r"\b(?:moi nhat|phien ban|cap nhat|tai|version|update|download|latest)\b"
)
_MANUFACTURER = re.compile(
    r"\b(?:theo|tu|according to|from)\s+(" +
    "|".join(map(re.escape, DEFAULT_MANUFACTURERS)) + r")\b"
)
_OFFICIAL = re.compile(
    r"\b(?:theo hang|tu hang|trang hang|nha san xuat|chinh thuc|official|manufacturer|datasheet)\b"
)
_WEB = re.compile(
    r"\b(?:theo hang|tu hang|trang hang|nha san xuat|"
    r"tren web|chinh thuc|official|website|manufacturer|datasheet)\b"
)
_SHOP = re.compile(
    r"\b(?:shop|gearpc|catalog|tai cua hang|o cua hang|cua hang (?:minh|ban|co)|"
    r"dang ban|con hang|het hang|ton kho|in stock|out of stock|your store)\b"
)
_PRICE = re.compile(r"\b(?:gia ban|bao gia|gia bao nhieu|gia tai shop|shop price)\b")
_FOLLOWUP_PRICE = re.compile(
    r"^(?:con|mau do|con do|the other|what about)\b.*\b(?:gia|price)\b"
)
_PROCESSOR = re.compile(r"\b(?:cpu|processor|ryzen|core i[3579])\b")
_BOARD = re.compile(r"\b(?:mainboard|main|bo mach chu|motherboard)\b")
_VERSION_LOOKUP = re.compile(
    r"\b(?:moi nhat|phien ban nao|tai ve|latest|what version|download)\b"
)
_SOFTWARE_REQUEST = re.compile(
    r"^(?:driver|firmware|bios|tai|lay|gui|cai|nen cai|tu van|goi y|send|get|download|install)\b"
)
_CATALOG_READS = frozenset({
    ToolName.SEARCH_CATALOG, ToolName.GET_PRODUCT_DETAILS, ToolName.COMPARE_PRODUCTS,
})
_LANES = {
    RequestIntent.GENERAL: set[ToolName](),
    RequestIntent.SEARCH: {ToolName.SEARCH_CATALOG, ToolName.GET_PRODUCT_DETAILS},
    RequestIntent.COMPARE: _CATALOG_READS,
    RequestIntent.HARDWARE: {ToolName.RESEARCH_HARDWARE, ToolName.GET_PRODUCT_DETAILS},
    RequestIntent.COMPATIBILITY: {ToolName.RESEARCH_COMPATIBILITY},
    RequestIntent.WORKLOAD: {ToolName.RESEARCH_WORKLOAD},
    RequestIntent.DRIVER: {ToolName.RESEARCH_DRIVER},
    RequestIntent.BUILD: {
        ToolName.SEARCH_CATALOG,
        ToolName.GET_PRODUCT_DETAILS,
        ToolName.RESEARCH_PC_BUILD,
    },
    RequestIntent.SAVED_BUILD: {ToolName.RESEARCH_PC_BUILD},
}


def request_clauses(message: str) -> tuple[str, ...]:
    folded = unicodedata.normalize("NFKD", message.casefold().replace("đ", "d"))
    folded = "".join(char for char in folded if not unicodedata.combining(char))
    return tuple(
        _COURTESY.sub("", part.strip()).strip(" .,:")
        for part in _CLAUSES.split(folded)
        if part.strip(" .,:")
    )


def _build_clause(clause: str) -> bool:
    if _BUILD.search(clause):
        return True
    if _SAVED_TARGET.search(clause) or _FIT.search(clause):
        return False
    if _SYSTEM_ADVICE.search(clause):
        return True
    return bool(
        _SYSTEM_NEED.search(clause) and not _SHOP.search(clause)
        and re.search(r"\b(?:ngan sach|tam|duoi|toi da|khoang)\s+\d", clause)
        and not re.search(r"\b(?:co|khong|nao|gi|sao|bao nhieu)\b", clause)
    )


def request_access(message: str) -> tuple[bool, bool]:
    """Bind read-only and build guards once, independently of the soft tool offer."""
    clauses = request_clauses(message)
    if any(_build_clause(clause) for clause in clauses):
        return False, True
    read_only = bool(clauses) and all(
        (_READ.search(clause) or _store_scope(clause)
         or official_request(clause) or _independent_software_request(clause)
         or _FIT.search(clause))
        and not _WRITE_CLAUSE.search(clause)
        for clause in clauses
    )
    return read_only, False


def requests_build(message: str) -> bool:
    return request_access(message)[1]


def official_request(clause: str) -> bool:
    return bool(_MANUFACTURER.search(clause) or _OFFICIAL.search(clause))


def _store_scope(clause: str) -> bool:
    return bool(
        _SHOP.search(clause) or (_PRICE.search(clause) and not _WEB.search(clause)
                                 and not official_request(clause))
    )


def _shop_lookup(clause: str) -> bool:
    return not _build_clause(clause) and _store_scope(clause)


def requires_catalog(message: str) -> bool:
    return any(_shop_lookup(clause) for clause in request_clauses(message))


def catalog_repair_hint(results: list[ToolResult], refs: list[str]) -> str:
    """Summarize current lookups without treating retrieval as verification."""
    reads = [r for r in results if r.tool in _CATALOG_READS]
    if not reads:
        return "No catalog lookup yet. Shop claims require catalog evidence."

    completed = [r for r in reads if r.status == "COMPLETED"]
    empty = sum(isinstance(r.result, CatalogResult) and not r.result.products for r in completed)
    errors = sorted({r.error.value for r in reads if r.error})
    available = {ref for r in completed for ref in r.evidence_refs}
    summary = (
        f"Catalog: completed={len(completed)}, empty searches={empty}, "
        f"failed={sum(r.status == 'FAILED' for r in reads)}, "
        f"rejected={sum(r.status == 'REJECTED' for r in reads)}."
    )
    if errors:
        summary += " " + ", ".join(errors) + "."
    if available:
        if available.isdisjoint(refs):
            return summary + " No catalog refs selected. Cite only relevant products or report insufficient evidence."
        return summary + " Selected refs do not verify the requested product or details. Check returned data or report the gap."
    if empty:
        return summary + " No product evidence. If unresolved, cite the relevant empty lookup in submit_result.calls."
    return summary + " No verified product. Report the lookup problem without inferring availability."


def catalog_feedback(
    message: str, records: list[ToolRecord], refs: list[str],
    negative_calls: tuple[str, ...] = (),
) -> str | None:
    """Only current, selected catalog evidence can establish a shop result."""
    from .submissions import matches_lookup, only_other_models

    if not requires_catalog(message):
        return None
    for row in records:
        if row.call.name not in _CATALOG_READS or not row.result:
            continue
        if row.call.call_id in negative_calls and (
            row.call.name != ToolName.SEARCH_CATALOG or matches_lookup(message, row)
        ):
            # The existing negative-answer validator checks the actual outcome.
            return None
        payload = row.result.result
        if row.result.status == "COMPLETED" and isinstance(
            payload, (CatalogResult, DetailsResult, ComparisonResult)
        ):
            products = [payload.product] if isinstance(payload, DetailsResult) else payload.products
            if any(
                p.evidence_ref in refs and p.evidence_ref in row.result.evidence_refs
                and matches_lookup(message, row, p)
                for p in products
            ):
                return None
    hint = catalog_repair_hint([row.result for row in records if row.result], refs)
    if not refs:
        for row in records:
            if (row.result and only_other_models(message, row.result.result)
                    and matches_lookup(message, row)):
                return (
                    f"Lookup {row.call.call_id} returned other models only. "
                    "If unresolved, submit its ID in calls without product refs."
                )
    return hint


def requests_build_from_saved_requirements(message: str) -> bool:
    return any(
        _build_clause(clause)
        and re.search(
            r"\b(?:theo yeu cau da xac nhan|using the confirmed requirements)\b", clause
        )
        for clause in request_clauses(message)
    )


def is_read_request(message: str) -> bool:
    return request_access(message)[0]


def _clause_intents(clause: str, context: ToolContext) -> set[RequestIntent]:
    part = _PART.search(clause)
    saved = context.saved_build is not None and _SAVED_TARGET.search(clause)
    intents = set()
    if _build_clause(clause):
        intents.add(RequestIntent.BUILD)
    if _COMPARE.search(clause) and (part or saved or context.completion_requirements):
        intents.add(RequestIntent.COMPARE)
    shop = _shop_lookup(clause)
    driver = _independent_software_request(clause)
    official = official_request(clause)
    if shop or (_SEARCH.search(clause) and part and not _WEB.search(clause) and not official and not driver):
        intents.add(RequestIntent.SEARCH)
    fit = bool(_FIT.search(clause) and (part or saved))
    if fit:
        intents.add(RequestIntent.COMPATIBILITY)
    if _WORKLOAD.search(clause) and _BENCHMARK.search(clause):
        intents.add(RequestIntent.WORKLOAD)
    if driver:
        intents.add(RequestIntent.DRIVER)
    if (official and not fit and not driver) or (
        (part or _WEB.search(clause))
        and (_SPECS.search(clause) or (_WEB.search(clause) and part))
        and (not shop or _WEB.search(clause))
        and not _build_clause(clause)
    ):
        intents.add(RequestIntent.HARDWARE)
    if saved and RequestIntent.BUILD not in intents:
        intents.add(RequestIntent.SAVED_BUILD)
    return intents


def turn_intents(
    message: str, context: ToolContext, records: list[ToolRecord]
) -> frozenset[RequestIntent]:
    """Route only when every request clause has positive evidence of its scope."""
    clauses = request_clauses(message)
    classified = [_clause_intents(clause, context) for clause in clauses]
    if classified and all(classified):
        return frozenset().union(*classified)
    if (
        len(clauses) == 1
        and _FOLLOWUP_PRICE.search(clauses[0])
        and (
            any(
                record.result
                and isinstance(record.result.result, (CatalogResult, DetailsResult))
                for record in records
            )
            or (
                context.history
                and any(
                    _SEARCH.search(c) and _PART.search(c)
                    for c in request_clauses(context.history[-1].user_text)
                )
            )
        )
    ):
        return frozenset({RequestIntent.SEARCH})
    return frozenset()


def relevant_offer(
    eligible: ActionOffer, intents: frozenset[RequestIntent]
) -> ActionOffer:
    if not intents:
        return eligible
    relevant = set().union(*(_LANES[intent] for intent in intents))
    return ActionOffer(
        step=eligible.step,
        tools=tuple(name for name in eligible.tools if name in relevant),
        controls=tuple(
            name
            for name in eligible.controls
            if name != ControlName.PROPOSE_REQUIREMENTS
            or RequestIntent.BUILD in intents
        ),
    )


def _independent_software_request(clause: str) -> bool:
    return bool(
        _SOFTWARE.search(clause)
        and not re.fullmatch(r"(?:driver|bios|firmware) la gi|what is (?:a )?(?:driver|bios|firmware)", clause)
        and (
            _VERSION_LOOKUP.search(clause)
            or (
                not _FIT.search(clause)
                and (
                    _RELEASE.search(clause)
                    or _SEARCH.search(clause)
                    or _LOOKUP.search(clause)
                    or _SOFTWARE_REQUEST.search(clause)
                )
            )
        )
    )


def _hardware_pair_question(message: str) -> bool:
    return any(
        _FIT.search(part) and _PROCESSOR.search(part) and _BOARD.search(part)
        for part in request_clauses(message)
    )


def required_read(
    name: ToolName, message: str, context: ToolContext, records: list[ToolRecord]
) -> bool:
    if any(
        row.call.name == name and row.result and row.result.status == "COMPLETED"
        for row in records
    ):
        return False
    if name == ToolName.RESEARCH_COMPATIBILITY:
        return _hardware_pair_question(message)
    if name == ToolName.COMPARE_PRODUCTS:
        return any(task.kind == "COMPARE" for task in context.completion_requirements)
    return False


def semantic_feedback(args: Contract, message: str, context: ToolContext) -> str | None:
    """Use explicit request relations and typed arguments independently of routing."""
    from .evidence_requirements import argument_conflict

    if conflict := argument_conflict(args, message, context):
        return conflict
    if (
        isinstance(args, ResearchDriverArgs)
        and _hardware_pair_question(message)
        and not any(
            _independent_software_request(clause) for clause in request_clauses(message)
        )
        and (
            args.software_type != SoftwareType.BIOS_UPDATE
            or not any(_SOFTWARE.search(clause) for clause in request_clauses(message))
        )
    ):
        return "Use research_compatibility for the requested CPU and motherboard pair."
    if isinstance(args, CompareProductsArgs) and args.product_ids and not args.queries:
        comparisons = [
            t for t in context.completion_requirements if t.kind == "COMPARE"
        ]
        if len(comparisons) == len(context.completion_requirements) == 1 and set(
            args.product_ids
        ).isdisjoint(comparisons[0].product_ids):
            return "Use compare_products with the selected catalog products."
    return None
