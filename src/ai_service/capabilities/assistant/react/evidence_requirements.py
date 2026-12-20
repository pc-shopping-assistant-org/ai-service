"""Turn evidence obligations. Never infer them from a model action or an offer."""

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from uuid import UUID

from ai_service.application.ports.web_search import WebFactStatus, WebPageReadStatus
from ai_service.capabilities.assistant.requirements.units import (
    MEASUREMENT,
    UNIT_ALIASES,
)
from ai_service.capabilities.web_search.source_policy import (
    ResearchSourcePolicy,
    within_domains,
)

from .action_policy import (
    _CATALOG_READS,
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
    CompletionRequirement,
    DetailsResult,
    ProductEvidence,
    ResearchResult,
    RouteProjection,
    SearchWebResult,
    ToolContext,
    ToolName,
    ToolRecord,
    ToolResult,
    WebExcerpt,
    result_web_pages,
)
from .submissions import (
    is_negative_lookup_result,
    is_unavailable_tool_result,
    is_unresolved_lookup_result,
    matches_lookup,
)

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
    from .tools import catalog_model_ids

    # The catalog's own CPU/GPU model ids (shared with candidate selection and build
    # slots) name parts this older pattern cannot, e.g. "Ryzen 9 9950X3D". Both sides of
    # every comparison use this one union, so a product and its request still agree.
    return {
        family.split()[0] + number + suffix.replace(" ", "")
        for family, number, suffix in _MODEL.findall(text)
    } | catalog_model_ids(text)


def product_models(product: ProductEvidence) -> set[str]:
    """Model identities a product answers to: its name plus the typed chipset it carries.

    A chipset is an attribute shared by many boards ("B650" for B650M and B650E boards), so a
    request naming it is matched by the product's typed `chipset`, never by a name prefix. A
    CPU or GPU suffix (7600 vs 7600X) stays part of the identity.
    """
    models = _models(_fold(product.name))
    chipset = product.specifications.get("chipset")
    if isinstance(chipset, str):
        models |= _models(_fold(chipset))
    return models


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
    if (required or selected) and models and product_models(product).isdisjoint(models):
        raise AnswerValidationError(
            "search_catalog: selected product does not match a requested model",
            repair_code="MISSING_EVIDENCE", missing_fields=["submit_result.refs"],
        )
    return list(required)


def catalog_fields(
    message: str, candidate: AnswerCandidate, product: ProductEvidence,
    *, catalog_only: bool, general_spec_request: bool = False,
    asked: bool = False, scope: Sequence[ProductEvidence] = (),
) -> tuple[dict[str, str], bool]:
    """Resolve one product's canonical fields and whether required evidence is missing.

    `asked` says the task's own attribute slots (see `attributes_for`) requested specs. A product
    with no specifications is only reported missing then when no product of its task has any, so a
    sibling the user did not ask about is never flagged. The router's attribute slots are advice:
    they never require a binding (nothing could verify one), only an explicit report of missing
    data does.
    """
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
    no_data = catalog_only and not product.specifications and (
        general_spec_request or (asked and not any(p.specifications for p in scope))
    )
    missing = any(key not in fields for key in required) or (
        (general_spec_request or asked) and None in bound
    ) or no_data
    return fields, missing


def _os(text: str) -> set[str]:
    return {
        re.sub("^win(?=\\d|$)", "windows", value.replace(" ", ""))
        for value in _OS.findall(text)
    }


def _subject(clause: str, context: ToolContext) -> str:
    """The clause plus the products its references resolve to (validated route slots)."""
    if context.route and context.route.products and not _models(clause):
        return _fold(" ".join([clause, *context.route.products]))
    return clause


@dataclass(frozen=True)
class EvidenceNeed:
    """One requested lookup. Any evidence from `tools` can satisfy it, subject to `official`."""

    tools: frozenset[ToolName]
    clause: str
    subject: str
    official: bool | None = None
    # Registered task this lookup belongs to; None when the route did not anchor one.
    task: int | None = None
    # False when the clause named its sources and the store is not among them.
    catalog_ok: bool = True
    # True when the lookup's own tools came back empty and the store's reads were opened for it.
    disclosed: bool = False
    # Models of the subject that a cited, partial research already reported as uncovered. They
    # are settled by that honest report; the evidence must stand on the rest.
    settled: frozenset[str] = frozenset()

    @property
    def models(self) -> frozenset[str]:
        return frozenset(_models(self.subject) - self.settled)

    @property
    def tool(self) -> ToolName:
        # Representative tool for hints only; the choice is deterministic, not a mapping.
        research = self.tools - _CATALOG_READS
        if research:
            return min(research, key=lambda t: t.value)
        return ToolName.SEARCH_CATALOG if ToolName.SEARCH_CATALOG in self.tools else min(
            self.tools, key=lambda t: t.value
        )

    def needs_official(self) -> bool:
        if self.official is not None:
            return self.official
        return (
            official_request(self.clause) and ToolName.RESEARCH_WORKLOAD not in self.tools
        ) or ToolName.RESEARCH_DRIVER in self.tools


def _need(tool: ToolName, clause: str, subject: str) -> EvidenceNeed:
    return EvidenceNeed(frozenset({tool}), clause, subject)


def disclosed_needs(
    needs: list[EvidenceNeed], ledger: Sequence[ToolResult], context: ToolContext
) -> list[EvidenceNeed]:
    """Progressive disclosure, as the validator sees it.

    The offer opens the store's reads once a lookup came back empty (see `lookup_unresolved`);
    a need must then accept what those reads return, or the validator would keep demanding the
    tool the lane already exhausted. An official-source request, a clause that excluded the
    store, and a need the store's reads already serve are left exactly as they were, and the
    identity checks of `_supports` still apply (a disclosed need must also be covered whole,
    see `_covers_subject`, and must name a model the store can be checked against).
    """

    current = [i for i in ledger if i.constraints_revision == context.requirements.revision]
    return [
        replace(need, tools=need.tools | _CATALOG_READS, disclosed=True)
        if (
            need.catalog_ok
            and not need.needs_official()
            and not need.tools & _CATALOG_READS
            # Store evidence is checked against the identity the request names; without one
            # (a game, a workload) nothing in the store could ever satisfy it.
            and _models(need.subject)
            and any(
                item.tool in need.tools and is_unresolved_lookup_result(item)
                for item in current
            )
        )
        else need
        for need in needs
    ]


def _covers_subject(
    need: EvidenceNeed, ledger: Sequence[ToolResult], answers: list[AnswerCandidate]
) -> bool:
    """A disclosed need names parts the answer must all stand on (never one of two)."""
    wanted = need.models
    refs = {ref for answer in answers for ref in answer.evidence_refs}
    named: set[str] = set()
    for item in ledger:
        payload = item.result
        if item.status != "COMPLETED" or not isinstance(
            payload, (CatalogResult, DetailsResult, ComparisonResult)
        ):
            continue
        products = [payload.product] if isinstance(payload, DetailsResult) else payload.products
        for product in products:
            if product.evidence_ref in refs:
                named |= product_models(product)
    return wanted <= named


def comparison_gaps(
    subjects: Sequence[str], ledger: Sequence[ToolResult], selected: set[str]
) -> list[str]:
    """Mentions of a comparison that the selected catalog products do not stand on yet.

    Each mention needs a product of its own. A mention that carries a model number is
    only stood on by a product that carries it too; one without a model number is not
    narrowed, so no product is ever picked for the user from its wording.
    """
    chosen: dict[UUID, ProductEvidence] = {}
    for item in ledger:
        payload = item.result
        if item.status != "COMPLETED" or not isinstance(
            payload, (CatalogResult, DetailsResult, ComparisonResult)
        ):
            continue
        for product in (
            [payload.product] if isinstance(payload, DetailsResult) else payload.products
        ):
            if product.evidence_ref in selected:
                chosen.setdefault(product.product_id, product)
    models = {pid: product_models(p) for pid, p in chosen.items()}
    wanted = {subject: _models(_fold(subject)) for subject in subjects}
    free = set(chosen)
    gaps: list[str] = []
    # The most specific mention first: one with a model number fits fewer products.
    for subject in sorted(subjects, key=lambda s: (not wanted[s], s)):
        fits = [pid for pid in chosen if pid in free and wanted[subject] <= models[pid]]
        if not fits:
            gaps.append(f"NOT_COVERED: {subject}")
        else:
            free.discard(fits[0])
    return gaps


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
    """Route clauses own the text they anchored; the wording floor owns the rest.

    A route that understood only part of the request must not hide the remainder, so the
    text outside every anchored clause still goes through the floor. An older intents-only
    route describes the whole message, so the floor only runs when it yields nothing.
    """
    route = context.route
    if route is None or not (route.clauses or route.intents):
        return _worded_needs(message, context)
    routed = _routed_needs(message, context)
    if not route.clauses:
        return routed or _worded_needs(message, context)
    rest = _uncovered_text(message, route)
    return routed + _beyond_the_route(route, context) + (
        _worded_needs(rest, context) if rest else []
    )


def _beyond_the_route(route: RouteProjection, context: ToolContext) -> list[EvidenceNeed]:
    """A clause may be anchored wider than the one lookup it was labelled with.

    Only a clause that spans several sentences is searched, and the wording floor can only add a
    need from another family than the clause already has; it never repeats or contradicts the
    route's own need.
    """

    from .action_policy import _LANES, RequestIntent

    extra: list[EvidenceNeed] = []
    for clause in route.clauses:
        # A clause of one sentence is what the router labelled; only a quote spanning several
        # sentences can hide a second lookup.
        if clause.kind in _NO_LOOKUP or len(request_clauses(clause.quote)) < 2:
            continue
        lane = _LANES[RequestIntent(clause.kind)]
        extra += [
            replace(need, task=clause.task)
            for need in _worded_needs(clause.quote, context)
            if need.tools.isdisjoint(lane)
        ]
    return extra


def _uncovered_text(message: str, route: RouteProjection) -> str:
    """The message without the spans its anchored clauses cover (all of it if they do not fit)."""
    spans = sorted(
        (c.start, c.end) for c in route.clauses if message[c.start : c.end] == c.quote
    )
    pieces, cursor = [], 0
    for start, end in spans:
        if start > cursor:
            pieces.append(message[cursor:start])
        cursor = max(cursor, end)
    pieces.append(message[cursor:])
    return " ".join(piece.strip() for piece in pieces if piece.strip(" .,;:!?\n"))


# A driver is always for one device, so an unnamed device cannot be verified (the answer is a
# clarification). Generic hardware and compatibility questions stay answerable without a model.
_COMPONENT_BOUND = frozenset({ToolName.RESEARCH_DRIVER})
_NO_LOOKUP = frozenset({"GENERAL", "UNCLEAR", "BUILD", "SAVED_BUILD", "COMPARE"})


def _routed_needs(message: str, context: ToolContext) -> list[EvidenceNeed]:
    """Needs from the validated route: clause kinds and sources, never message wording.

    A kind only says which evidence families can satisfy the lookup (the same lanes the
    offer already uses); an unrouted, general, unclear, build or comparison clause yields no
    need here, so the caller falls back to the wording floor or to task validation.
    """
    from .action_policy import _LANES, RequestIntent

    route = context.route
    if route is None:
        return []
    lookups = sum(
        1 for c in route.clauses if c.kind not in _NO_LOOKUP
    )
    entries = [(c.kind, _fold(c.quote), c.task, c.sources) for c in route.clauses]
    entries += [(kind, _fold(message), None, []) for kind in route.intents]
    needs = []
    for kind, clause, task, clause_sources in entries:
        try:
            intent = RequestIntent(kind)
        except ValueError:
            continue
        if kind in _NO_LOOKUP:
            continue
        # Sources belong to a clause. The turn-level list only speaks for a turn with a single
        # lookup; with several and no clause sources nothing can be required of one of them.
        sources = clause_sources or (route.sources if lookups <= 1 else [])
        needs.append(EvidenceNeed(
            frozenset(_LANES[intent]), clause, _subject(clause, context),
            official=intent == RequestIntent.DRIVER
            or ("MANUFACTURER" in sources and intent != RequestIntent.WORKLOAD),
            task=task,
            catalog_ok=not sources or "STORE" in sources or intent == RequestIntent.SEARCH,
        ))
    return needs


def _worded_needs(message: str, context: ToolContext) -> list[EvidenceNeed]:
    """Wording floor for turns the route cannot describe (no route, general, unclear)."""
    needs = []
    for clause in request_clauses(message):
        subject = _subject(clause, context)
        if _shop_lookup(clause) or (_FOLLOWUP_PRICE.search(clause) and context.history):
            needs.append(_need(ToolName.SEARCH_CATALOG, clause, subject))
        driver = _independent_software_request(clause)
        fit = _FIT.search(clause) and (
            _models(subject) or _PART.search(subject) or context.saved_build
        )
        if driver:
            needs.append(_need(ToolName.RESEARCH_DRIVER, clause, subject))
        if fit:
            needs.append(_need(ToolName.RESEARCH_COMPATIBILITY, clause, subject))
        workload = bool(
            not _in_build_task(clause, context)
            and not driver
            and not fit
            and not _models(subject)
            and _WORKLOAD_REQ.search(clause)
        )
        if workload:
            needs.append(_need(ToolName.RESEARCH_WORKLOAD, clause, subject))
        elif official_request(clause) and not driver and not fit:
            needs.append(_need(ToolName.RESEARCH_HARDWARE, clause, subject))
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
        # A resolved product id is the typed identity of the request; wording only decides when
        # nothing was resolved.
        if not ids and not matches_lookup(need.subject, None, product):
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
        if not ids and requested and requested.isdisjoint(product_models(product)):
            continue
        has_web_evidence = bool(answer.web_excerpts) or any(
            ref.startswith(("web:", "fixed-web:")) for ref in answer.evidence_refs
        )
        if not allow_missing_specs and not has_web_evidence:
            slots = context.route.attributes_for(need.task) if context.route else []
            _, missing = catalog_fields(
                need.clause, answer, product, catalog_only=True, asked=bool(slots),
                scope=products,
            )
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
    payload = item.result
    if isinstance(payload, (CatalogResult, DetailsResult, ComparisonResult)):
        # Store facts never stand in for an official-source request.
        return (
            bool(need.tools & _CATALOG_READS)
            and need.catalog_ok
            and not (need.official and ToolName.SEARCH_CATALOG not in need.tools)
            and _catalog(need, item, refs, context, answer, allow_missing_specs)
        )
    if not need.tools - _CATALOG_READS:
        return False
    models = need.models
    # An empty set is not a verified subject: a driver lookup must name the device it is for.
    if not models and need.tools & _COMPONENT_BOUND:
        return False
    # A routed need accepts research from any tool; its domain, identity and content checks below
    # decide. Only the wording floor, which has no route to say otherwise, pins the tool.
    if (
        need.official is None
        and isinstance(payload, ResearchResult)
        and payload.tool not in need.tools
    ):
        return False
    # Routed needs carry the source requirement as data; wording is read only for the floor.
    manufacturer = None if need.official is not None else _MANUFACTURER.search(need.clause)
    domains = _SOURCES.official_domains(
        need.subject, manufacturer[1] if manufacturer else None
    )
    if not domains and not manufacturer:
        if any(model.startswith("rx") for model in models):
            domains = _SOURCES.official_domains("Radeon")
        elif any(model.startswith("i") for model in models):
            domains = _SOURCES.official_domains("Intel")
    official = need.needs_official()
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
        if ToolName.RESEARCH_DRIVER in need.tools and (
            not _SOFTWARE.search(content) or not _os(need.clause) <= _os(content)
        ):
            continue
        if ToolName.RESEARCH_COMPATIBILITY in need.tools and not re.search(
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
    folded = _fold(message)
    if _attributes(folded, _REQUESTED_ATTRIBUTES) - {"nvme"}:
        return True
    if any(re.search(ask, folded) for ask, _ in _LEGACY_CATALOG_FIELDS.values()):
        return True
    return requests_general_catalog_specs(message)


def _current_completed(ledger: Sequence[ToolResult], context: ToolContext) -> list[ToolResult]:
    return [
        item
        for item in ledger
        if item.status == "COMPLETED"
        and item.constraints_revision == context.requirements.revision
        and item.evidence_refs
    ]


def _ledger_supports_need(
    need: EvidenceNeed, current: list[ToolResult], context: ToolContext
) -> bool:
    for item in current:
        if isinstance(item.result, (CatalogResult, DetailsResult, ComparisonResult)):
            candidate = AnswerCandidate(
                text="probe",
                evidence_refs=list(item.evidence_refs),
            )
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
            return True
    return False


def _need_resolved(
    need: EvidenceNeed, current: list[ToolResult], context: ToolContext
) -> bool:
    """The completed evidence of the whole ledger settles the need (a disclosed one whole)."""
    if not _ledger_supports_need(need, current, context):
        return False
    if not need.disclosed:
        return True
    probe = AnswerCandidate(
        text="probe", evidence_refs=[ref for item in current for ref in item.evidence_refs]
    )
    return _covers_subject(need, current, [probe])


def ledger_supports_evidence_needs(
    message: str, context: ToolContext, ledger: list[ToolResult]
) -> bool:
    """Verify whether already-completed current-revision ledger records actually contain
    canonical content satisfying EVERY EvidenceNeed (never treating READABLE alone as sufficient)."""
    needs = disclosed_needs(evidence_needs(message, context), ledger, context)
    if not needs:
        return False
    current = _current_completed(ledger, context)
    if not current:
        return False
    return all(_need_resolved(need, current, context) for need in needs)


def _store_looked_up(records: Sequence[ToolRecord], context: ToolContext) -> set[str]:
    """Model identities the store already answered for this turn: found, or asked and empty."""
    looked_up: set[str] = set()
    for row in records:
        item = row.result
        if item is None or item.constraints_revision != context.requirements.revision:
            continue
        payload = item.result
        if isinstance(payload, (CatalogResult, DetailsResult, ComparisonResult)):
            if item.status == "COMPLETED":
                found = [payload.product] if isinstance(payload, DetailsResult) else payload.products
                for product in found:
                    looked_up |= product_models(product)
            if is_negative_lookup_result(item):
                args = row.call.arguments
                looked_up |= _models(
                    _fold(str(args.get("query") or args.get("semantic_query") or ""))
                )
    return looked_up


def recovery_read_tools(
    message: str, context: ToolContext, records: Sequence[ToolRecord]
) -> frozenset[ToolName] | None:
    """The reads that could still settle what the turn left open, or None when the store is spent.

    Progressive disclosure may only open tools whose evidence the validator accepts. An
    official-source request, a clause that excluded the store, and a lookup the store's own lane
    already served all stay out; so does a need the ledger already supports. For each need that
    remains, the validator accepts its own lane and any store read (see `_supports`), so that is
    what opens, never the other lanes. A tool is not spent by having been called: it may serve
    another subject. The set is spent only when every model the need names was already looked up
    in the store, found or empty; the caller then falls back to every eligible read. An empty set
    means nothing is open.
    """
    ledger = [row.result for row in records if row.result is not None]
    current = _current_completed(ledger, context)
    opened: set[ToolName] = set()
    for need in disclosed_needs(evidence_needs(message, context), ledger, context):
        if not (
            need.catalog_ok
            and not need.needs_official()
            and (need.disclosed or ToolName.SEARCH_CATALOG not in need.tools)
            and need.tools & _CATALOG_READS
            and not _need_resolved(need, current, context)
        ):
            continue
        named = _models(need.subject)
        if named and named <= _store_looked_up(records, context):
            return None
        opened |= need.tools | _CATALOG_READS
    return frozenset(opened)


def catalog_lookup_verifies_nothing(
    item: ToolResult, context: ToolContext, message: str
) -> bool:
    """A completed catalog lookup that returned products, none of which verifies the request.

    The server decides this itself with the identity checks a positive answer must pass (requested
    model, resolved product, attributes the products' own data must carry), applied to every
    returned product with all of its refs cited. It is a statement about this lookup only, never
    about the catalog. Without a catalog need the server can read, nothing is waived.
    """
    payload = item.result
    if (
        item.status != "COMPLETED"
        or not isinstance(payload, CatalogResult)
        or not payload.products
        or item.constraints_revision != context.requirements.revision
    ):
        return False
    needs = [
        need
        for need in evidence_needs(message, context)
        if need.tools & _CATALOG_READS and need.catalog_ok
    ]
    if not needs:
        return False
    everything = AnswerCandidate(text="-", evidence_refs=list(item.evidence_refs))
    return not any(
        _supports(need, item, everything, context, allow_missing_specs=True)
        for need in needs
    )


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
        or item.tool not in need.tools
        or item.constraints_revision != context.requirements.revision
    ):
        return False
    if is_unavailable_tool_result(item):
        return True
    payload = item.result
    if need.tools & _CATALOG_READS and isinstance(payload, CatalogResult):
        if payload.products:
            # Products came back: only a lookup the server finds verifying nothing is unresolved.
            return catalog_lookup_verifies_nothing(item, context, context.task_message or "")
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


def _settled_models(
    need: EvidenceNeed,
    unresolved: Sequence[ToolRecord | ToolResult],
    context: ToolContext,
    cited_refs: set[str],
) -> frozenset[str]:
    """Models of the need that cited partial research names as uncovered (never invented).

    Only research the answer actually stands on counts: its pages are cited, so the answer is
    rendered as partial (see `validate_answer`) rather than as a complete result.
    """
    asked = _models(need.subject)
    settled: set[str] = set()
    for entry in unresolved:
        item = entry.result if isinstance(entry, ToolRecord) else entry
        if (
            item is None
            or item.tool not in need.tools
            or item.constraints_revision != context.requirements.revision
            or not isinstance(item.result, ResearchResult)
            or cited_refs.isdisjoint(item.evidence_refs)
        ):
            continue
        for section in item.result.sections:
            for subject in section.missing_subjects or ():
                settled |= _models(_fold(subject))
    return frozenset(settled & asked)


def _answers_for(
    need: EvidenceNeed,
    answers: list[AnswerCandidate],
    answer_tasks: Sequence[int | None] | None,
) -> list[AnswerCandidate]:
    if (
        need.task is None
        or answer_tasks is None
        or len(answer_tasks) != len(answers)
        or any(task is None for task in answer_tasks)
    ):
        return answers
    return [a for a, task in zip(answers, answer_tasks, strict=True) if task == need.task]


def _missing_evidence_hint(
    need: EvidenceNeed,
    ledger: Sequence[ToolResult],
    context: ToolContext,
    *,
    way_out: bool = True,
) -> str:
    """What is still missing and which source rule really applies, never which tool to call.

    The subjects come from the research sections themselves (`missing_subjects`); a source rule
    is stated only when the need carries it. The way out stays open: current evidence, any
    available tool, or an honest report of insufficient evidence.
    """
    asked = _fold(need.subject)
    missing = list(dict.fromkeys(
        subject[:60]
        for item in ledger
        if item.constraints_revision == context.requirements.revision
        and item.tool in need.tools
        and isinstance(item.result, ResearchResult)
        for section in item.result.sections
        for subject in section.missing_subjects or ()
        # Only subjects this need asked about: another lookup's gap is not this one's.
        if _fold(subject) in asked
    ))[:3]
    hint = (
        f"No current evidence covers {'; '.join(missing)}."
        if missing
        else f"No current evidence matches: {need.clause[:120]}."
    )
    if need.needs_official():
        hint += " An official source is required."
    elif not need.catalog_ok:
        hint += " Store data does not count here."
    return hint + (
        " Cite current evidence, use an available tool, or report insufficient evidence."
        if way_out
        else ""
    )


REJECTED_CLAIM_NAMES_SHOWN = 3
REJECTED_CLAIM_NAME_CHARS = 60


def rejected_claim_hint(
    cause: str, message: str, context: ToolContext, ledger: Sequence[ToolResult]
) -> str:
    """Why a missing-data claim was refused, and the part of the request still open, if any.

    The cause is the validator's own static reason. The open part is what `_missing_evidence_hint`
    reports for the first need the current evidence does not settle (its missing subjects come
    from the research sections), so the next call knows what the claim left uncovered.
    """
    current = _current_completed(list(ledger), context)
    needs = disclosed_needs(evidence_needs(message, context), list(ledger), context)
    open_need = next((n for n in needs if not _need_resolved(n, current, context)), None)
    reason = f"{cause[:120]}."
    # What the lookups actually returned: a claim that nothing was found cannot stand next to
    # products, and the next call should know what came back instead of guessing.
    returned = [
        product.name[:REJECTED_CLAIM_NAME_CHARS]
        for item in current
        if isinstance(item.result, CatalogResult)
        for product in item.result.products
    ]
    if returned:
        reason += (
            f" The catalog lookup returned {len(returned)} product(s), e.g. "
            f"{'; '.join(returned[:REJECTED_CLAIM_NAMES_SHOWN])}. Check them against the request; "
            "if they do not match, look up again with different terms."
        )
    if open_need is not None:
        return f"{reason} {_missing_evidence_hint(open_need, ledger, context, way_out=False)}"
    # No route, or a request the wording floor cannot read: the research sections still say
    # which subjects no source covered.
    covered = {
        _fold(subject)
        for item in current
        if isinstance(item.result, ResearchResult)
        for section in item.result.sections
        for subject in section.covered_subjects or ()
    }
    missing = list(dict.fromkeys(
        subject[:60]
        for item in current
        if isinstance(item.result, ResearchResult)
        for section in item.result.sections
        for subject in section.missing_subjects or ()
        if _fold(subject) not in covered
    ))[:3]
    return f"{reason} No current evidence covers {'; '.join(missing)}." if missing else reason


def _cited_store_products(
    ledger: Sequence[ToolResult], answers: list[AnswerCandidate], context: ToolContext
) -> list[ProductEvidence]:
    refs = {ref for answer in answers for ref in answer.evidence_refs}
    cited: list[ProductEvidence] = []
    for item in ledger:
        payload = item.result
        if (
            item.status != "COMPLETED"
            or item.constraints_revision != context.requirements.revision
            or not isinstance(payload, (CatalogResult, DetailsResult, ComparisonResult))
        ):
            continue
        products = [payload.product] if isinstance(payload, DetailsResult) else payload.products
        cited += [product for product in products if product.evidence_ref in refs]
    return cited


def require_named_subject(
    message: str,
    context: ToolContext,
    ledger: list[ToolResult],
    answers: list[AnswerCandidate],
    tasks: Sequence[CompletionRequirement] = (),
) -> None:
    """A turn with no lookup need still may not publish store products it never asked about.

    Without a route the wording floor can miss a request entirely, and nothing then ties the
    cited products to the message. The identity a catalog need already checks is applied to
    them: the typed product ids of the request, else the models the message names (see
    `_catalog`). A message that names nothing holds the answer to nothing.
    """
    from .outcomes import AnswerValidationError

    cited = _cited_store_products(ledger, answers, context)
    if not cited:
        return
    ids = {
        pid
        for task in (*context.completion_requirements, *tasks)
        if task.kind in {"ANSWER", "COMPARE"}
        for pid in task.product_ids
    }
    named = _models(_subject(_fold(message), context))
    if ids:
        if any(product.product_id in ids for product in cited):
            return
    elif not named or any(named & product_models(product) for product in cited):
        return
    floor = EvidenceNeed(_CATALOG_READS, message.strip(), _fold(message), official=False)
    hint = _missing_evidence_hint(floor, ledger, context)
    raise AnswerValidationError(hint, repair_code="MISSING_EVIDENCE", missing_fields=[hint])


def require_evidence(
    message: str,
    context: ToolContext,
    ledger: list[ToolResult],
    answers: list[AnswerCandidate],
    *,
    allow_missing_specs: bool = False,
    unresolved: Sequence[ToolRecord | ToolResult] | None = None,
    answer_tasks: Sequence[int | None] | None = None,
    tasks: Sequence[CompletionRequirement] = (),
) -> None:
    from .outcomes import AnswerValidationError

    needs = disclosed_needs(evidence_needs(message, context), ledger, context)
    if not needs:
        require_named_subject(message, context, ledger, answers, tasks)
    for need in needs:
        if unresolved:
            same_tool_count = sum(1 for other in needs if other.tools == need.tools)
            if any(
                _unresolved_covers(need, entry, context, same_tool_count)
                for entry in unresolved
            ):
                continue
            settled = _settled_models(
                need, unresolved, context, {r for a in answers for r in a.evidence_refs}
            )
            if settled:
                need = replace(need, settled=settled)
        # A lookup is satisfied by the answer of its own task. Without a task mapping the
        # answers are pooled, as before.
        scoped = _answers_for(need, answers, answer_tasks)
        if not any(
            _supports(need, item, answer, context, allow_missing_specs)
            for item in ledger
            for answer in scoped
        ) or (need.disclosed and not _covers_subject(need, ledger, scoped)):
            hint = _missing_evidence_hint(need, ledger, context)
            if need.tool == ToolName.SEARCH_CATALOG:
                current = [r for r in ledger if r.constraints_revision == context.requirements.revision]
                refs = [ref for answer in answers for ref in answer.evidence_refs]
                hint = f"{need.tool.value}: {catalog_repair_hint(current, refs)}"
            raise AnswerValidationError(
                hint, repair_code="MISSING_EVIDENCE", missing_fields=[hint]
            )


def needs_catalog(message: str, context: ToolContext) -> bool:
    """The request asks for a store lookup (route sources and kinds first, wording as floor)."""
    return any(
        ToolName.SEARCH_CATALOG in need.tools
        for need in evidence_needs(message, context)
    )
