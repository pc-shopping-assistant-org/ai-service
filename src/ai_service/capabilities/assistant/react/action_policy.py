"""Evidence from the current turn. Catalog and accepted state remain authoritative."""

import re
import unicodedata
from enum import StrEnum
from typing import Literal

from ai_service.capabilities.assistant.stateful_contracts import Contract
from ai_service.capabilities.web_search.research_contracts import (
    ResearchDriverArgs,
    SoftwareType,
)

from .contracts import (
    CatalogResult,
    CompareProductsArgs,
    DetailsResult,
    ToolContext,
    ToolName,
    ToolRecord,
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


class RequestIntent(StrEnum):
    SEARCH = "SEARCH"
    COMPARE = "COMPARE"
    HARDWARE = "HARDWARE"
    COMPATIBILITY = "COMPATIBILITY"
    WORKLOAD = "WORKLOAD"
    DRIVER = "DRIVER"
    BUILD = "BUILD"
    SAVED_BUILD = "SAVED_BUILD"


_COURTESY = re.compile(
    r"^(?:(?:a thoi|thoi|bay gio|minh muon|toi muon|minh can|toi can|"
    r"ban|hay|giup minh|giup toi|cho minh|cho toi|please|can you|i want to)\b[\s,:-]*)+"
)
_CLAUSES = re.compile(
    r"[;!?\n]+|\b(?:sau do|dong thoi|roi|and then)\b"
    r"|\b(?:va|and)\b(?=\s+(?:tim|tra cuu|so sanh|kiem tra|build|rap|lap|"
    r"doi|thay|nang cap|find|compare|research|check|replace|upgrade)\b)"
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
    r"\b(?:(?:cau hinh|dan may|bo pc)(?: nay| cu| cua minh| da luu| truoc)|"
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
    r"\b(?:tuong thich voi|co lap duoc|co vua|co chay duoc (?:voi|luon)|"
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
_WEB = re.compile(r"\b(?:hang|nha san xuat|tren web|official|website)\b")
_FOLLOWUP_PRICE = re.compile(
    r"^(?:con|mau do|con do|the other|what about)\b.*\b(?:gia|price)\b"
)
_PROCESSOR = re.compile(r"\b(?:cpu|processor|ryzen|core i[3579])\b")
_BOARD = re.compile(r"\b(?:mainboard|main|bo mach chu|motherboard)\b")
_VERSION_LOOKUP = re.compile(
    r"\b(?:moi nhat|phien ban nao|tai ve|latest|what version|download)\b"
)
_LANES = {
    RequestIntent.SEARCH: {ToolName.SEARCH_CATALOG, ToolName.GET_PRODUCT_DETAILS},
    RequestIntent.COMPARE: {
        ToolName.SEARCH_CATALOG,
        ToolName.GET_PRODUCT_DETAILS,
        ToolName.COMPARE_PRODUCTS,
    },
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


def requests_build(message: str) -> bool:
    return any(_BUILD.search(clause) for clause in request_clauses(message))


def requests_build_from_saved_requirements(message: str) -> bool:
    return any(
        _BUILD.search(clause)
        and re.search(
            r"\b(?:theo yeu cau da xac nhan|using the confirmed requirements)\b", clause
        )
        for clause in request_clauses(message)
    )


def is_read_request(message: str) -> bool:
    clauses = request_clauses(message)
    return bool(clauses) and all(
        _READ.search(clause) and not _WRITE_CLAUSE.search(clause) for clause in clauses
    )


def _clause_intents(clause: str, context: ToolContext) -> set[RequestIntent]:
    part = _PART.search(clause)
    saved = context.saved_build is not None and _SAVED_TARGET.search(clause)
    intents = set()
    if _BUILD.search(clause):
        intents.add(RequestIntent.BUILD)
    if _COMPARE.search(clause) and (part or saved or context.completion_requirements):
        intents.add(RequestIntent.COMPARE)
    if _SEARCH.search(clause) and part and not _WEB.search(clause):
        intents.add(RequestIntent.SEARCH)
    fit = bool(_FIT.search(clause) and (part or saved))
    if fit:
        intents.add(RequestIntent.COMPATIBILITY)
    if _WORKLOAD.search(clause) and _BENCHMARK.search(clause):
        intents.add(RequestIntent.WORKLOAD)
    if _SOFTWARE.search(clause) and (
        _VERSION_LOOKUP.search(clause)
        or (not fit and (_RELEASE.search(clause) or _LOOKUP.search(clause)))
    ):
        intents.add(RequestIntent.DRIVER)
    if (
        part
        and _SPECS.search(clause)
        and (_LOOKUP.search(clause) or _WEB.search(clause))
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


def _hardware_pair_question(message: str) -> bool:
    clauses = request_clauses(message)
    return any(
        _FIT.search(part) and _PROCESSOR.search(part) and _BOARD.search(part)
        for part in clauses
    ) and not any(
        _SOFTWARE.search(part)
        and (
            _VERSION_LOOKUP.search(part)
            or (not _FIT.search(part) and _RELEASE.search(part))
        )
        for part in clauses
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
    if (
        isinstance(args, ResearchDriverArgs)
        and _hardware_pair_question(message)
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
