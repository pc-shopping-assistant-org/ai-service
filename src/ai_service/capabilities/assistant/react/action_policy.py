"""Evidence from the current turn. Catalog and accepted state remain authoritative."""

import re
import unicodedata

from ai_service.capabilities.assistant.stateful_contracts import Contract

from .contracts import ToolName
from .control_actions import ControlName


class ActionOffer(Contract):
    step: int
    tools: tuple[ToolName, ...]
    controls: tuple[ControlName, ...]


_COURTESY = re.compile(
    r"^(?:(?:a thoi|thoi|bay gio|minh muon|toi muon|minh can|toi can|"
    r"ban|hay|giup minh|giup toi|cho minh|cho toi|please|can you|i want to)\b[\s,:-]*)+"
)
_CLAUSES = re.compile(r"[;!?\n]+|\b(?:sau do|dong thoi|roi|and then|va|and)\b")
_BUILD = re.compile(
    r"^(?:build|rap|lap|dung|tao|len|assemble|configure)\b"
    r"(?:\s+(?:giup minh|giup toi|cho minh|cho toi|mot|bo|a|me))*"
    r"\s+(?:pc|may tinh|cau hinh|dan pc|setup|tron bo|dan may)\b"
    r"|^(?:doi|thay|nang cap|giam|tang|chuyen|replace|upgrade|change)\b"
    r".*\b(?:trong (?:bo|dan|cau hinh)|cau hinh|ngan sach|in (?:my|the) build)\b"
)
_READ = re.compile(
    r"^(?:tim|liet ke|xem|search|find|show|so sanh|compare|tra cuu|kiem tra|explain)\b"
    r"\s+.+|\b(?:tuong thich voi|co lap duoc|co vua|co chay duoc|bao nhieu fps|"
    r"version nao|phien ban nao|co can cap nhat|does .+ fit|compatible with)\b"
)
_WRITE_CLAUSE = re.compile(
    r"(?:^|,\s*)(?:a thoi\s+|thoi\s+)?"
    r"(?:build|rap|lap|dung|tao|len|doi|thay|nang cap|chuyen|replace|upgrade|change)\b"
)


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
