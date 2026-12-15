"""Turn evidence obligations. Never infer them from a model action or an offer."""

import re
from dataclasses import dataclass
from decimal import Decimal

from ai_service.application.ports.web_search import WebFactStatus, WebPageReadStatus
from ai_service.capabilities.assistant.requirements.units import (
    MEASUREMENT,
    UNIT_ALIASES,
)
from ai_service.capabilities.assistant.stateful_contracts import Contract
from ai_service.capabilities.web_search.research_contracts import (
    ResearchCompatibilityArgs,
    ResearchDriverArgs,
    ResearchHardwareArgs,
)
from ai_service.capabilities.web_search.source_policy import (
    ResearchSourcePolicy,
    within_domains,
)

from .action_policy import (
    _FIT,
    _FOLLOWUP_PRICE,
    _MANUFACTURER,
    _PART,
    _SOFTWARE,
    _build_clause,
    _independent_software_request,
    _shop_lookup,
    catalog_repair_hint,
    official_request,
    request_clauses,
)
from .contracts import (
    AnswerCandidate,
    CatalogResult,
    ComparisonResult,
    DetailsResult,
    ProductEvidence,
    ResearchResult,
    SearchCatalogArgs,
    ToolContext,
    ToolName,
    ToolResult,
    result_web_pages,
)
from .submissions import matches_lookup

_SOURCES = ResearchSourcePolicy()
_STOCK = re.compile(r"\b(?:con hang|het hang|ton kho|in stock|out of stock)\b")
_MODEL = re.compile(
    r"\b(ryzen(?:\s+[3579](?=\s+\d{3}))?|i[3579]|rtx|gtx|rx|[abhxz](?=\d{3}))"
    r"[\s-]*(\d{3,5}[a-z]*)(?:\s+(ti super|ti|super|xtx?|x3d))?\b"
)
_OS = re.compile(
    r"\b(?:windows|win|ubuntu|linux|macos|debian|fedora)\s*(?:\d+(?:\.\d+)?)?\b"
)
_WORKLOAD_REQ = re.compile(
    r"\b(?:steam|recommended|minimum|fps|1080p|1440p|4k|system requirements|"
    r"cau hinh (?:de nghi|khuyen nghi|toi thieu))\b"
)
_ATTRIBUTES = {
    "threads": r"(?<!dung )(?<!khoi )\b(?:luong|threads?)\b",
    "cores": r"(?<!xac )\b(?:nhan|cores?(?!\s+(?:i[3579]|ultra)))\b",
    "tdp": r"\b(?:tdp|thermal design power)\b",
    "vram": r"\b(?:vram|graphics memory|video memory)\b",
    "dimensions": r"\b(?:kich thuoc|dimensions)\b",
    "nvme": r"\bnvme\b",
    "socket": r"\bsocket\b",
}


def _fold(text: str) -> str:
    return " ".join(request_clauses(text.replace("_", " ")))


def _models(text: str) -> set[str]:
    # Keep the numeric token intact. "Ryzen 7 600" cannot identify "Ryzen 7600".
    return {
        family.split()[0] + number + suffix.replace(" ", "")
        for family, number, suffix in _MODEL.findall(text)
    }


def _attributes(text: str) -> set[str]:
    return {key for key, pattern in _ATTRIBUTES.items() if re.search(pattern, text)}


def _measurements(text: str, unit: str, field: str) -> set[Decimal]:
    """Do not attribute unrelated quantities of the same unit to this field."""
    matches = [
        match for match in MEASUREMENT.finditer(text.casefold())
        if UNIT_ALIASES[match[2].casefold()][0] == unit
        and match[1].count(".") + match[1].count(",") <= 1
    ]
    if len(matches) > 1:
        labels = list(re.finditer(_ATTRIBUTES[field], text))
        matches = [
            m for m in matches if any(
                (label.end() <= m.start() and not text[label.end():m.start()].strip(" :|="))
                or (m.end() <= label.start() and not text[m.end():label.start()].strip(" :|="))
                for label in labels
            )
        ]
    return {Decimal(m[1].replace(",", ".")) for m in matches}


def _web_attribute_support(request: str, content: str, answer: AnswerCandidate) -> bool:
    """Legacy unstructured web excerpts have no catalog field bindings."""
    requested = _attributes(request)
    if not requested <= _attributes(content):
        return False
    prose = _fold(answer.explanation.text if answer.explanation else answer.text)
    for key, unit in (("tdp", "W"), ("vram", "GB")):
        if key in requested and not _measurements(prose, unit, key) <= _measurements(
            content, unit, key
        ):
            return False
    for key in requested.intersection({"threads", "cores"}):
        counts = re.findall(rf"\b(\d+)\s*{_ATTRIBUTES[key]}", prose)
        for count in counts:
            if not re.search(
                rf"\b{count}\s*{_ATTRIBUTES[key]}|{_ATTRIBUTES[key]}[\s:|]+{count}\b",
                content,
            ):
                return False
    return True


# Compatibility for submissions made before the model could select field keys.
# Keep these hints out of value verification. A field value always comes from
# the selected product, never from the explanation or another product's specs.
_LEGACY_CATALOG_FIELDS = {
    "rpm": (r"\brpm\b|toc do quat", r"rpm|fan.speed|toc do quat"),
    "dba": (r"\bdba?\b|do on", r"\bdba?\b|noise|do on"),
}


def catalog_fields(
    message: str, candidate: AnswerCandidate, product: ProductEvidence,
) -> list[str]:
    from .outcomes import AnswerValidationError

    fields = dict.fromkeys(candidate.specs)
    for binding in candidate.catalog_bindings:
        if binding.ref != product.evidence_ref or binding.key is None:
            continue
        if product.display_spec(binding.key) is None:
            raise AnswerValidationError(
                "Catalog field outside the selected snapshot", repair_code="MISSING_EVIDENCE",
                missing_fields=["submit_result.specs"],
            )
        fields[binding.key] = None
    request = _fold(message)
    specs = product.specifications
    # Explicit selectors can request any catalog key. Keep the pre-existing
    # obligations as a floor when a model omits a field or a checkpoint predates
    # spec selection. Do not select a field by substring of a different key.
    obligations = {
        key: _ATTRIBUTES[key] for key in sorted(_attributes(request) - {"nvme"})
    }
    obligations.update({
        key: field for key, (ask, field) in _LEGACY_CATALOG_FIELDS.items()
        if re.search(ask, request)
    })
    for name, pattern in obligations.items():
        keys = [key for key in specs if re.match(pattern, _fold(key))]
        if name == "dimensions" and not keys and "form_factor" in specs:
            # Old checkpoints only have a display value. A size standard
            # cannot establish a physical length.
            prose = _fold(candidate.explanation.text if candidate.explanation else candidate.text)
            standard = specs["form_factor"]
            if (
                re.search(r"(?<![a-z])(?:mm|cm|inch(?:es)?)\b", request)
                or ("form_factor" not in fields and (
                    not isinstance(standard, str) or not standard.strip()
                    or re.search(r"(?<![a-z])(?:mm|cm|inch(?:es)?)\b", prose)
                    or not re.search(rf"(?<!\w){re.escape(_fold(standard))}(?!\w)", prose)
                ))
            ):
                raise AnswerValidationError(
                    "Unsupported size claim", repair_code="MISSING_EVIDENCE",
                    missing_fields=["submit_result.specs"],
                )
            keys = ["form_factor"]
        if not fields.keys() & set(keys):
            fields[keys[0] if len(keys) == 1 else name] = None
    models = _models(request)
    if fields and models and _models(_fold(product.name)).isdisjoint(models):
        raise AnswerValidationError(
            "search_catalog: selected product does not match a requested model",
            repair_code="MISSING_EVIDENCE", missing_fields=["submit_result.refs"],
        )
    return list(fields)


def _os(text: str) -> set[str]:
    return {
        re.sub("^win(?=\\d|$)", "windows", value.replace(" ", ""))
        for value in _OS.findall(text)
    }


def _subject(clause: str, context: ToolContext) -> str:
    if (
        context.saved_build
        and not _models(clause)
        and re.search(r"\b(?:cau hinh|bo pc|dan may|saved build|my build)\b", clause)
    ):
        parts = [
            part.name
            for part in context.saved_build.snapshot.parts
            if re.search(rf"\b{re.escape(part.slot.value.casefold())}\b", clause)
        ]
        if parts:
            return _fold(" ".join([clause, *parts]))
    if (
        context.history
        and not _models(clause)
        and re.search(r"\b(?:nay|do|tren|vua roi|cua no|that|this|its)\b", clause)
    ):
        previous = _fold(context.history[-1].user_text)
        if len(_models(previous)) == 1:
            return (
                clause + " " + " ".join(match[0] for match in _MODEL.finditer(previous))
            )
    return clause


_LATEST_RELEASE = re.compile(r"\b(?:moi nhat|latest|newest|most recent)\b")
_PINNED_RELEASE = re.compile(
    r"\b(?:(?:driver|bios|firmware|version|phien ban|ban)\s+v?([a-z]*\d[\w.-]*)"
    r"|v?(\d+(?:\.\d+)+))\b"
)


def _driver_version_conflict(version: str | None, clauses: tuple[str, ...]) -> str | None:
    # The query preset defaults to latest. Never silently drop an explicit pin.
    text = _OS.sub(" ", _MODEL.sub(" ", " ".join(clauses)))
    pins = {a or b for a, b in _PINNED_RELEASE.findall(text)}
    latest = _LATEST_RELEASE.search(text)
    if version is None:
        if pins and not latest:
            return "Include the exact driver release requested by the user."
        return None
    value = version.casefold()
    if value == "latest":
        if latest:
            return None
        return "Use latest only for a newest-release request, otherwise copy the release or omit version."
    if pins and value.removeprefix("v") in pins:
        return None
    if not pins and any(c.isdigit() for c in value) and re.search(
        rf"(?<![\w.]){re.escape(value)}(?![\w.])", text
    ):
        return None
    return "Copy the requested driver release, use latest for the newest release or omit version."


_PRICE_MENTION_RE = re.compile(
    r"\b\d+(?:[.,]\d+)*\s*(?:trieu|tr|k|nghin|ngan|vnd|dong|cu|usd|dollars?)\b"
    r"|\b\d{1,3}(?:[.,]\d{3}){2,}\b|\b\d{6,}\b|\$\s*\d+"
)
_COMPOUND_BRAND_RE = re.compile(r"[,;/&|]|\b(?:or|hoac|and|va)\b")


def _user_constraint_scope(message: str, context: ToolContext) -> str:
    parts = [message]
    if context.task_message and context.task_message != message:
        parts.append(context.task_message)
    parts.extend(turn.user_text for turn in context.history[-2:])
    parts.extend(
        req.evidence.quote
        for req in (
            *context.requirements.goals.values(),
            *context.requirements.requirements.values(),
        )
    )
    if context.saved_build:
        parts.extend(part.name for part in context.saved_build.snapshot.parts)
    return _fold(" ".join(parts))


def argument_conflict(args: Contract, message: str, context: ToolContext) -> str | None:
    if isinstance(args, SearchCatalogArgs):
        scope = _user_constraint_scope(message, context)
        if args.brand:
            folded_brand = _fold(args.brand)
            if _COMPOUND_BRAND_RE.search(folded_brand):
                return (
                    "Use one brand per search_catalog call; for multiple brands (OR), "
                    "make separate calls or omit brand."
                )
            if folded_brand and not re.search(
                rf"(?<!\w){re.escape(folded_brand)}(?!\w)", scope
            ):
                return "Do not invent a brand filter that the user did not specify."
        if args.min_price is not None or args.max_price is not None:
            has_budget_goal = any(
                goal.predicate == "budget"
                for goal in context.requirements.goals.values()
            )
            if not has_budget_goal and not _PRICE_MENTION_RE.search(scope):
                return (
                    "Do not invent min_price or max_price when the user did not "
                    "specify a price range."
                )
        return None
    clauses = request_clauses(message)
    if isinstance(args, ResearchDriverArgs):
        clauses = (
            tuple(c for c in clauses if _independent_software_request(c)) or clauses
        )
        supplied = args.component_name
        if args.operating_system:
            known = _os(" ".join(clauses))
            if not known and context.history:
                known = _os(_fold(context.history[-1].user_text))
            if not known.intersection(_os(_fold(args.operating_system))):
                return "Use the requested operating system or omit operating_system when unspecified."
        # Keep decimal release numbers intact while separating unrelated sentences.
        sentences = tuple(s for c in clauses for s in re.split(r"\.\s+", c))
        software = tuple(s for s in sentences if _independent_software_request(s))
        if conflict := _driver_version_conflict(args.version, software or clauses):
            return conflict
    elif isinstance(args, ResearchHardwareArgs):
        clauses = tuple(c for c in clauses if official_request(c)) or clauses
        supplied = args.model
    elif isinstance(args, ResearchCompatibilityArgs):
        clauses = tuple(c for c in clauses if _FIT.search(c)) or clauses
        supplied = args.part_a + " " + args.part_b
    else:
        return None
    requested = _models(" ".join(_subject(c, context) for c in clauses))
    actual = _models(_fold(supplied))
    if requested and actual - requested:
        return "Preserve the exact model identifiers in the request. Ask if the model is ambiguous."
    return None


@dataclass(frozen=True)
class EvidenceNeed:
    tool: ToolName
    clause: str
    subject: str


def evidence_needs(message: str, context: ToolContext) -> list[EvidenceNeed]:
    needs = []
    for clause in request_clauses(message):
        subject = _subject(clause, context)
        if _shop_lookup(clause) or (_FOLLOWUP_PRICE.search(clause) and context.history):
            needs.append(EvidenceNeed(ToolName.SEARCH_CATALOG, clause, subject))
        driver = _independent_software_request(clause)
        fit = _FIT.search(clause) and (
            _models(subject) or _PART.search(subject) or context.saved_build
        )
        if driver:
            needs.append(EvidenceNeed(ToolName.RESEARCH_DRIVER, clause, subject))
        if fit:
            needs.append(EvidenceNeed(ToolName.RESEARCH_COMPATIBILITY, clause, subject))
        workload = bool(
            not _build_clause(clause)
            and not driver
            and not fit
            and not _models(subject)
            and _WORKLOAD_REQ.search(clause)
        )
        if workload:
            needs.append(EvidenceNeed(ToolName.RESEARCH_WORKLOAD, clause, subject))
        elif official_request(clause) and not driver and not fit:
            needs.append(EvidenceNeed(ToolName.RESEARCH_HARDWARE, clause, subject))
    return needs


def non_claim(text: str) -> bool:
    """Allow bounded clarification and abstention, never arbitrary '?' suffixes."""
    folded = _fold(text)
    return bool(
        re.fullmatch(
            r"(?:(?:minh|toi|hien|hien tai) )*(?:chua|khong) (?:co )?(?:du )?"
            r"(?:du lieu|thong tin|bang chung|nguon)(?: de (?:xac nhan|ket luan|tra loi))?",
            folded,
        )
        or re.fullmatch(r"(?:ten|ma|model) [a-z ]+ (?:day du )?nhe", folded)
        or (
            text.rstrip().endswith("?")
            and re.fullmatch(
                r"(?:(?:minh|toi) )?(?:can|muon|dang dung|dung|su dung|co the cho biet|cho biet|"
                r"co the noi ro|vui long cung cap|which|what|could you specify) [^.!?;:,\d]+",
                folded,
            )
            and len(request_clauses(text)) == 1
            and not _STOCK.search(folded)
            and not re.search(
                r"\b(?:vi|nen|gia la|ho tro|tuong thich|because|supports?)\b", folded
            )
        )
    )


def _catalog(
    need: EvidenceNeed, item: ToolResult, refs: set[str], context: ToolContext,
    answer: AnswerCandidate, allow_missing_specs: bool,
) -> bool:
    payload = item.result
    if isinstance(payload, DetailsResult):
        products = [payload.product]
    elif isinstance(payload, (CatalogResult, ComparisonResult)):
        products = payload.products
    else:
        return False
    ids = {
        pid
        for task in context.completion_requirements
        if task.kind in {"ANSWER", "COMPARE"}
        for pid in task.product_ids
    }
    for product in products:
        if product.evidence_ref not in refs or (ids and product.product_id not in ids):
            continue
        if not matches_lookup(need.subject, None, product):
            continue
        if re.search(r"\b(?:gia|price)\b", need.clause) and product.price_vnd is None:
            continue
        if _STOCK.search(need.clause) and product.in_stock is None:
            continue
        # NVMe is also a product constraint. A matching price cannot prove it.
        if "nvme" in _attributes(need.clause):
            content = " ".join([product.name, *(f"{k} {v}" for k, v in
                product.specifications.items() if v not in (None, False, "", [], {}))])
            if "nvme" not in _attributes(_fold(content)):
                continue
        # Match a candidate to a target. Explicit task coverage (including every
        # product and ref in a comparison) is enforced separately by validate_answer.
        requested = _models(need.subject)
        if requested and requested.isdisjoint(_models(_fold(product.name))):
            continue
        if not allow_missing_specs and any(
            product.display_spec(key) is None
            for key in catalog_fields(need.clause, answer, product)
        ):
            continue
        return True
    return False


def _supports(
    need: EvidenceNeed, item: ToolResult, answer: AnswerCandidate, context: ToolContext,
    allow_missing_specs: bool,
) -> bool:
    refs = set(answer.evidence_refs).intersection(item.evidence_refs)
    if (
        not refs
        or item.status != "COMPLETED"
        or item.constraints_revision != context.requirements.revision
    ):
        return False
    if need.tool == ToolName.SEARCH_CATALOG:
        return _catalog(need, item, refs, context, answer, allow_missing_specs)
    payload = item.result
    models = _models(need.subject)
    if isinstance(payload, ResearchResult) and payload.tool != need.tool:
        return False
    manufacturer = _MANUFACTURER.search(need.clause)
    domains = _SOURCES.official_domains(
        need.subject, manufacturer[1] if manufacturer else None
    )
    if not domains and not manufacturer:
        if any(model.startswith("rx") for model in models):
            domains = _SOURCES.official_domains("Radeon")
        elif any(model.startswith("i") for model in models):
            domains = _SOURCES.official_domains("Intel")
    official = (
        (official_request(need.clause) and need.tool != ToolName.RESEARCH_WORKLOAD)
        or need.tool == ToolName.RESEARCH_DRIVER
    )
    for page in result_web_pages(payload):
        if page.status != WebPageReadStatus.READABLE or (
            official and not within_domains(page.final_url, domains)
        ):
            continue
        quotes = [
            e.quote
            for e in answer.web_excerpts
            if e.evidence_ref == page.evidence_ref and e.evidence_ref in refs
        ]
        quotes.extend(
            f"{f.fact.model} {f.fact.attribute} {f.fact.quote}"
            for f in page.facts
            if f.evidence_ref in refs and f.fact.fact_status == WebFactStatus.SUPPORTED
        )
        if not quotes:
            continue
        content = _fold(" ".join(quotes))
        identities = _models(content) or _models(_fold(page.title or ""))
        if not models <= identities or not _web_attribute_support(
            need.clause, content, answer
        ):
            continue
        if need.tool == ToolName.RESEARCH_DRIVER and (
            not _SOFTWARE.search(content) or not _os(need.clause) <= _os(content)
        ):
            continue
        if need.tool == ToolName.RESEARCH_COMPATIBILITY and not re.search(
            r"\b(?:compatible|compatibility|supports?|fits?|tuong thich|ho tro|lap duoc)\b",
            content,
        ):
            continue
        return True
    return False


def require_evidence(
    message: str,
    context: ToolContext,
    ledger: list[ToolResult],
    answers: list[AnswerCandidate],
    *,
    allow_missing_specs: bool = False,
) -> None:
    from .outcomes import AnswerValidationError

    for need in evidence_needs(message, context):
        if not any(
            _supports(need, item, answer, context, allow_missing_specs)
            for item in ledger
            for answer in answers
        ):
            hint = f"{need.tool.value}: cite matching current evidence for {need.clause[:120]} or report insufficient evidence."
            if need.tool == ToolName.SEARCH_CATALOG:
                current = [r for r in ledger if r.constraints_revision == context.requirements.revision]
                refs = [ref for answer in answers for ref in answer.evidence_refs]
                hint = f"{need.tool.value}: {catalog_repair_hint(current, refs)}"
            raise AnswerValidationError(
                hint, repair_code="MISSING_EVIDENCE", missing_fields=[hint]
            )
