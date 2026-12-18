"""Turn evidence obligations. Never infer them from a model action or an offer."""

import re
from collections.abc import Sequence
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
    SearchWebResult,
    ToolContext,
    ToolName,
    ToolRecord,
    ToolResult,
    WebExcerpt,
    result_web_pages,
)
from .submissions import is_unavailable_tool_result, matches_lookup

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
    r"\b(?:steam|system requirements|benchmark|recommended|minimum|"
    r"cau hinh (?:de nghi|khuyen nghi|toi thieu|chinh thuc)|"
    r"(?:bao nhieu|dat bao nhieu|duoc bao nhieu|muc)\s+fps|\d+\s*fps)\b"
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


# "nhan" and "luong" also occur in "chat luong", "so luong", "nhan xet". They stay
# in _ATTRIBUTES to verify an explicit "N nhan / N luong" claim against evidence, but
# must not turn a question into a mandatory cores/threads catalog field. A model that
# really needs these values selects the catalog field itself.
_REQUESTED_ATTRIBUTES = {
    **_ATTRIBUTES,
    "threads": r"\bthreads?\b",
    "cores": r"\bcores?(?!\s+(?:i[3579]|ultra))\b",
}


def _attributes(text: str, patterns: dict[str, str] = _ATTRIBUTES) -> set[str]:
    return {key for key, pattern in patterns.items() if re.search(pattern, text)}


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


def _required_catalog_fields(
    message: str, candidate: AnswerCandidate, product: ProductEvidence, selected: set[str],
) -> list[str]:
    """Keep user obligations independent of optional fields selected by the model."""
    from .outcomes import AnswerValidationError

    request = _fold(message)
    specs = product.specifications
    # Keep pre-existing attribute obligations as a floor when a model omits a
    # requested field or a checkpoint predates spec selection. Do not select a
    # field by substring of a different key.
    obligations = {
        key: _ATTRIBUTES[key]
        for key in sorted(_attributes(request, _REQUESTED_ATTRIBUTES) - {"nvme"})
    }
    obligations.update({
        key: field for key, (ask, field) in _LEGACY_CATALOG_FIELDS.items()
        if re.search(ask, request)
    })
    required: dict[str, None] = {}
    for name, pattern in obligations.items():
        keys = [key for key in specs if re.match(pattern, _fold(key))]
        if name == "dimensions" and not keys and "form_factor" in specs:
            # Old checkpoints only have a display value. A size standard
            # cannot establish a physical length.
            prose = _fold(candidate.explanation.text if candidate.explanation else candidate.text)
            standard = specs["form_factor"]
            if (
                re.search(r"(?<![a-z])(?:mm|cm|inch(?:es)?)\b", f"{request} {prose}")
                or ("form_factor" not in selected and (
                    not isinstance(standard, str) or not standard.strip()
                    or not re.search(rf"(?<!\w){re.escape(_fold(standard))}(?!\w)", prose)
                ))
            ):
                raise AnswerValidationError(
                    "Unsupported size claim", repair_code="MISSING_EVIDENCE",
                    missing_fields=["submit_result.specs"],
                )
            keys = ["form_factor"]
        matched_selected = [key for key in keys if key in selected]
        if matched_selected:
            for key in matched_selected:
                required[key] = None
        else:
            required[keys[0] if len(keys) == 1 else name] = None
    models = _models(request)
    if (required or selected) and models and _models(_fold(product.name)).isdisjoint(models):
        raise AnswerValidationError(
            "search_catalog: selected product does not match a requested model",
            repair_code="MISSING_EVIDENCE", missing_fields=["submit_result.refs"],
        )
    return list(required)


def catalog_fields(
    message: str, candidate: AnswerCandidate, product: ProductEvidence,
    *, catalog_only: bool, general_spec_request: bool = False,
) -> tuple[dict[str, str], bool]:
    """Resolve one product's canonical fields and whether required evidence is missing."""
    from .outcomes import AnswerValidationError

    bound = [b.key for b in candidate.catalog_bindings if b.ref == product.evidence_ref]
    scoped = [key for key in bound if key is not None]
    selected = [*candidate.specs, *scoped]
    required = (
        _required_catalog_fields(message, candidate, product, set(selected))
        if catalog_only else []
    )
    # Legacy unscoped keys are optional across products. A scoped key must exist
    # on its exact ref, even in an answer that also cites web evidence.
    fields = {
        key: value for key in dict.fromkeys([*required, *selected])
        if (value := product.display_spec(key)) is not None
    }
    if any(key not in fields for key in scoped):
        raise AnswerValidationError(
            "Catalog field outside the selected snapshot", repair_code="MISSING_EVIDENCE",
            missing_fields=["submit_result.specs"],
        )
    missing = any(key not in fields for key in required) or (
        general_spec_request and (None in bound or (catalog_only and not product.specifications))
    )
    return fields, missing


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


_COMPOUND_BRAND_RE = re.compile(r"[,;/&|]|\b(?:or|hoac|and|va)\b")
_EXPLICIT_UPPER_PRICE_RE = re.compile(
    r"\b(?:duoi|khong qua|toi da|<=|under|below|max)\s*(\d+(?:[.,]\d+)?)\s*(trieu|tr|cu|k|nghin|ngan|vnd|dong)?\b"
)
_EXPLICIT_LOWER_PRICE_RE = re.compile(
    r"\b(?:tren|tu|toi thieu|>=|over|above|min)\s*(\d+(?:[.,]\d+)?)\s*(trieu|tr|cu|k|nghin|ngan|vnd|dong)?\b"
)


def _parse_vnd_amount(raw: str, unit: str | None) -> int | None:
    try:
        val = float(raw.replace(",", "."))
    except ValueError:
        return None
    u = (unit or "").casefold()
    if u in {"trieu", "tr", "cu"}:
        return round(val * 1_000_000)
    if u in {"k", "nghin", "ngan"}:
        return round(val * 1_000)
    if val >= 100_000:
        return round(val)
    return None


def _confirmed_price_bounds(
    message: str, context: ToolContext
) -> tuple[int | None, int | None]:
    """Return confirmed (lower_bound_vnd, upper_bound_vnd) from user constraints.
    Does NOT trigger on exploratory queries without explicit user price bounds."""
    from ai_service.capabilities.assistant.requirements.contracts import QuantityValue

    lower: int | None = None
    upper: int | None = None
    for goal in context.requirements.goals.values():
        if (
            goal.predicate == "budget"
            and goal.strength == "HARD"
            and isinstance(goal.value, QuantityValue)
            and goal.value.unit == "VND"
        ):
            if goal.operator in {"LTE", "EQ"}:
                upper = min(upper, goal.value.amount) if upper is not None else goal.value.amount
            elif goal.operator == "GTE":
                lower = max(lower, goal.value.amount) if lower is not None else goal.value.amount
    folded_msg = _fold(message)
    for match in _EXPLICIT_UPPER_PRICE_RE.finditer(folded_msg):
        amt = _parse_vnd_amount(match.group(1), match.group(2))
        if amt is not None:
            upper = min(upper, amt) if upper is not None else amt
    for match in _EXPLICIT_LOWER_PRICE_RE.finditer(folded_msg):
        amt = _parse_vnd_amount(match.group(1), match.group(2))
        if amt is not None:
            lower = max(lower, amt) if lower is not None else amt
    return lower, upper


def argument_conflict(args: Contract, message: str, context: ToolContext) -> str | None:
    if isinstance(args, SearchCatalogArgs):
        from ai_service.capabilities.assistant.requirements.contracts import TextValue

        if args.brand:
            folded_brand = _fold(args.brand)
            if _COMPOUND_BRAND_RE.search(folded_brand):
                return (
                    "Use one brand per search_catalog call; for multiple brands (OR), "
                    "make separate calls or omit brand."
                )
            # Distinguish exploration vs confirmed user constraints: allow exploratory
            # single brands, but block a brand that directly contradicts an explicit
            # HARD brand requirement for the same subject/category.
            for req in context.requirements.requirements.values():
                if (
                    req.strength != "HARD"
                    or req.predicate != "brand"
                    or not isinstance(req.value, TextValue)
                ):
                    continue
                if args.category is not None and str(req.subject) != str(args.category):
                    continue
                req_brand = _fold(req.value.text)
                if req.operator == "NEQ" and folded_brand == req_brand:
                    return (
                        f"brand='{args.brand}' contradicts the user's exclusion "
                        f"constraint ({req.subject}.brand != {req.value.text})."
                    )
                if req.operator == "EQ" and args.category is not None and folded_brand != req_brand:
                    return (
                        f"brand='{args.brand}' contradicts the user's required brand "
                        f"({req.subject}.brand == {req.value.text})."
                    )
        if (
            args.min_price is not None
            and args.max_price is not None
            and args.min_price > args.max_price
        ):
            return "Invalid price filter: min_price cannot exceed max_price."
        if args.min_price is not None or args.max_price is not None:
            lower_bound, upper_bound = _confirmed_price_bounds(message, context)
            if upper_bound is not None and args.min_price is not None and args.min_price > upper_bound:
                return (
                    f"min_price={args.min_price} contradicts the user's upper price "
                    f"constraint ({upper_bound} VND)."
                )
            if lower_bound is not None and args.max_price is not None and args.max_price < lower_bound:
                return (
                    f"max_price={args.max_price} contradicts the user's lower price "
                    f"constraint ({lower_bound} VND)."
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
        supplied = " ".join(args.subjects)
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


def _in_build_task(clause: str, context: ToolContext) -> bool:
    """The clause belongs to a BUILD task of this turn (typed tasks, never wording).

    A single BUILD task owns the whole message; with registered tasks only the BUILD
    task's own quote does. Before any BUILD task exists nothing is excluded.
    """
    if not any(task.kind == "BUILD" for task in context.completion_requirements):
        return False
    drafts = context.requested_tasks.tasks if context.requested_tasks else []
    if not drafts:
        return True
    return any(d.kind == "BUILD" and clause in _fold(d.quote) for d in drafts)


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
            not _in_build_task(clause, context)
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
        has_web_evidence = bool(answer.web_excerpts) or any(
            ref.startswith(("web:", "fixed-web:")) for ref in answer.evidence_refs
        )
        if not allow_missing_specs and not has_web_evidence:
            _, missing = catalog_fields(need.clause, answer, product, catalog_only=True)
            if missing:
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


def requests_general_catalog_specs(message: str) -> bool:
    """Return True when the user explicitly asks for general technical specs/specifications."""
    folded = _fold(message)
    return bool(
        re.search(
            r"\b(?:thong so|chi tiet ky thuat|specs?|specifications?)\b",
            folded,
        )
    )


def requests_catalog_specs(
    message: str, context: ToolContext | None = None
) -> bool:
    """Return True only when the user explicitly asks for technical specs/attributes,
    not general product listing, price/availability, or open-ended comparisons."""
    del context
    folded = _fold(message)
    if _attributes(folded, _REQUESTED_ATTRIBUTES) - {"nvme"}:
        return True
    if any(re.search(ask, folded) for ask, _ in _LEGACY_CATALOG_FIELDS.values()):
        return True
    return requests_general_catalog_specs(message)


def ledger_supports_evidence_needs(
    message: str, context: ToolContext, ledger: list[ToolResult]
) -> bool:
    """Verify whether already-completed current-revision ledger records actually contain
    canonical content satisfying EVERY EvidenceNeed (never treating READABLE alone as sufficient)."""
    needs = evidence_needs(message, context)
    if not needs:
        return False
    current = [
        item
        for item in ledger
        if item.status == "COMPLETED"
        and item.constraints_revision == context.requirements.revision
        and item.evidence_refs
    ]
    if not current:
        return False
    for need in needs:
        supported = False
        for item in current:
            if need.tool == ToolName.SEARCH_CATALOG:
                candidate = AnswerCandidate(
                    text="probe",
                    evidence_refs=list(item.evidence_refs),
                )
                if _supports(need, item, candidate, context, allow_missing_specs=False):
                    supported = True
                    break
            else:
                excerpts = [
                    WebExcerpt(
                        evidence_ref=page.evidence_ref,
                        quote=page.content.strip()[:1800],
                    )
                    for page in result_web_pages(item.result)
                    if page.status == WebPageReadStatus.READABLE
                    and page.evidence_ref
                    and page.content
                    and page.content.strip()
                ][:8]
                candidate = AnswerCandidate(
                    text="probe",
                    evidence_refs=list(item.evidence_refs),
                    web_excerpts=excerpts,
                )
                if _supports(need, item, candidate, context, allow_missing_specs=False):
                    supported = True
                    break
        if not supported:
            return False
    return True


def _unresolved_covers(
    need: EvidenceNeed,
    entry: ToolRecord | ToolResult,
    context: ToolContext,
    same_tool_need_count: int,
) -> bool:
    """Match an unresolved failed/empty tool record/result to one EvidenceNeed using
    structured tool identity (call arguments, ResearchSection subjects, adapter error)."""
    record = entry if isinstance(entry, ToolRecord) else None
    item = entry.result if isinstance(entry, ToolRecord) else entry
    if (
        item is None
        or item.tool != need.tool
        or item.constraints_revision != context.requirements.revision
    ):
        return False
    if is_unavailable_tool_result(item):
        return True
    payload = item.result
    if need.tool == ToolName.SEARCH_CATALOG and isinstance(payload, CatalogResult):
        if record is not None:
            return matches_lookup(need.subject, record)
        return same_tool_need_count == 1
    if isinstance(payload, ResearchResult):
        failed_subjects = [
            subj
            for sec in payload.sections
            for subj in (
                sec.missing_subjects
                if sec.missing_subjects is not None
                else sec.subjects
            )
            if subj and subj.strip()
        ]
        if not failed_subjects:
            return same_tool_need_count == 1
        need_models = _models(need.subject)
        if need_models:
            return need_models <= _models(_fold(" ".join(failed_subjects)))
        folded_need = _fold(need.subject)
        return any(
            folded_subj in folded_need or folded_need in folded_subj
            for subj in failed_subjects
            if (folded_subj := _fold(subj))
        )
    if isinstance(payload, SearchWebResult):
        need_models = _models(need.subject)
        if need_models:
            return need_models <= _models(_fold(payload.query))
        return same_tool_need_count == 1
    return same_tool_need_count == 1


def require_evidence(
    message: str,
    context: ToolContext,
    ledger: list[ToolResult],
    answers: list[AnswerCandidate],
    *,
    allow_missing_specs: bool = False,
    unresolved: Sequence[ToolRecord | ToolResult] | None = None,
) -> None:
    from .outcomes import AnswerValidationError

    needs = evidence_needs(message, context)
    for need in needs:
        if unresolved:
            same_tool_count = sum(1 for other in needs if other.tool == need.tool)
            if any(
                _unresolved_covers(need, entry, context, same_tool_count)
                for entry in unresolved
            ):
                continue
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
