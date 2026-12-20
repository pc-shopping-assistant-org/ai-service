"""Model selects results; application derives outcomes from canonical evidence."""

import re
from collections import Counter
from dataclasses import dataclass
from uuid import UUID

from pydantic import Field, StrictInt

from ai_service.application.ports.catalog import canonical_category
from ai_service.application.ports.web_search import WebFactStatus, WebPageReadStatus
from ai_service.capabilities.assistant.stateful_contracts import Contract, Text
from ai_service.capabilities.web_search.research_contracts import ResearchSourceStatus

from .actions import (
    AskClarificationAction,
    FinalAnswerAction,
    FinalOutcome,
    TaskFinalCandidate,
    decode_flexible_decision,
)
from .contracts import (
    MAX_CATALOG_FIELDS_PER_PRODUCT,
    WEB_PASSAGE_SEGMENTATION_VERSION,
    AnswerCandidate,
    BuildResult,
    CatalogBinding,
    CatalogFields,
    CatalogResult,
    ComparisonResult,
    CompletionRequirement,
    ConsultationExplanation,
    DetailsResult,
    ProductEvidence,
    ProductReview,
    ReadWebPageResult,
    ResearchResult,
    SearchWebResult,
    ToolContext,
    ToolError,
    ToolName,
    ToolRecord,
    ToolResult,
    WebExcerpt,
    result_web_pages,
)

MAX_TASK_RESULTS = 8
MAX_SUPPORTING_CALL_IDS = 20


@dataclass(frozen=True)
class CatalogChoice:
    call_id: str
    ref: str | None
    label: str
    keys: tuple[str, ...] = ()


_CATEGORY_TERMS = {
    "PSU": r"\b(?:psu|bộ nguồn|nguồn máy tính|power supply)\b",
    "GPU": r"\b(?:gpu|vga|rtx|gtx|card đồ họa)\b",
    "MAINBOARD": r"\b(?:mainboard|motherboard|bo mạch chủ)\b",
    "CPU": r"\b(?:cpu|ryzen|bộ xử lý)\b",
    "RAM": r"\bram\b",
    "STORAGE": r"\b(?:ssd|hdd|ổ cứng)\b",
}


def _identifiers(text: str) -> set[str]:
    # Retain capacities and model numbers, not the metrics being requested.
    return {
        re.sub(r"\s+", "", match.casefold())
        for match in re.findall(
            r"\b(?:\d+\s*(?:w|gb|tb)|[a-z]{0,6}\d{3,5}(?:ti|xt|x|m|k|f|kf|g|s)?)\b(?!\s*(?:rpm|hz|mm|dba|%))",
            text,
            re.IGNORECASE,
        )
    }


def matches_lookup(
    message: str, record: ToolRecord | None, product: ProductEvidence | None = None
) -> bool:
    """Reject conflicting product types and require explicit identifiers to survive lookup."""
    from .tools import _matches_requested_model, catalog_model_ids

    if record is None and product is None:
        return False
    args = record.call.arguments if record else {}
    category = canonical_category(str(args.get("category") or "")).upper()
    types = {
        code
        for code, pattern in _CATEGORY_TERMS.items()
        if re.search(pattern, message, re.IGNORECASE)
    }
    if types and category in _CATEGORY_TERMS and category not in types:
        return False
    if product:
        text = product.name
        if product.specifications.get("wattage"):
            text += f" {product.specifications['wattage']}W"
    else:
        text = str(args.get("query") or args.get("semantic_query") or "")
    found = {
        code
        for code, pattern in _CATEGORY_TERMS.items()
        if re.search(pattern, text, re.IGNORECASE)
    }
    if types and found and types.isdisjoint(found):
        return False
    wanted = _identifiers(message)
    actual = _identifiers(text)
    if wanted and not wanted.intersection(actual):
        return False
    if product:
        return len(types) > 1 or _matches_requested_model(message, product.name, candidate=True)
    if actual - wanted:
        return False
    if args.get("brand") and str(args["brand"]).casefold() not in message.casefold():
        return False
    # Normalize category labels on both sides without discarding extra filters.
    # Equal numeric tokens alone cannot distinguish different model suffixes.
    if catalog_model_ids(text) - catalog_model_ids(message):
        return False
    for code in sorted(types & found):
        pattern = _CATEGORY_TERMS[code]
        text = re.sub(pattern, code, text, flags=re.IGNORECASE)
        message = re.sub(pattern, code, message, flags=re.IGNORECASE)
    words = set(re.findall(r"\w+", text.casefold()))
    return bool(
        (types and category in types and not words)
        or (words and words <= set(re.findall(r"\w+", message.casefold())))
    )


def only_other_models(message: str, payload: object) -> bool:
    """A nonempty search may have returned only distinct, identifiable models."""
    from .tools import catalog_model_ids

    if not isinstance(payload, CatalogResult) or not payload.products:
        return False
    wanted = catalog_model_ids(message)
    return len(wanted) == 1 and all(
        (found := catalog_model_ids(product.name)) and wanted.isdisjoint(found)
        for product in payload.products
    )


def catalog_choices(
    records: list[ToolRecord], context: ToolContext, message: str
) -> tuple[CatalogChoice, ...]:
    """One immutable, one-based menu for this inference only. Persist canonical IDs only."""
    from .tools import project_current_tools

    tasks = context.completion_requirements
    if (
        not context.execution_allowed
        or not context.read_catalog_allowed
        or len(tasks) > 1
        or (tasks and tasks[0].kind not in {"ANSWER", "COMPARE"})
    ):
        return ()
    target = set(tasks[0].product_ids) if tasks else set()
    choices: dict[str, CatalogChoice] = {}
    empty: list[CatalogChoice] = []
    has_products = False
    for row in project_current_tools(records, context):
        result = row.result
        # A catalog-only menu cannot express a failed web call alongside
        # product refs. Keep the standard refs/calls submission in that case.
        if (result and result.constraints_revision == context.requirements.revision
                and result.status == "FAILED" and result.error == ToolError.WEB_SEARCH_UNAVAILABLE):
            return ()
        if (
            not result
            or result.status != "COMPLETED"
            or result.constraints_revision != context.requirements.revision
        ):
            continue
        payload = result.result
        if not isinstance(payload, (CatalogResult, DetailsResult, ComparisonResult)):
            return ()
        products = (
            [payload.product]
            if isinstance(payload, DetailsResult)
            else payload.products
        )
        if not target and matches_lookup(message, row) and (
            not products or only_other_models(message, payload)
        ):
            label = "No exact model verified" if products else "No results"
            empty.append(
                CatalogChoice(
                    row.call.call_id, None, f"{label}: {row.call.arguments}"
                )
            )
            continue
        if products:
            has_products = True
        for product in products:
            if target and product.product_id not in target:
                continue
            if product.evidence_ref in result.evidence_refs and (
                target or matches_lookup(message, row, product)
            ):
                choices[product.evidence_ref] = CatalogChoice(
                    row.call.call_id, product.evidence_ref, product.name,
                    product.selectable_catalog_keys(),
                )
    if has_products and empty:
        return ()
    return tuple((list(choices.values()) or empty)[:MAX_SUPPORTING_CALL_IDS])


def _same_lookup(rows: list[ToolRecord]) -> bool:
    first = rows[0]
    queries = {str(row.call.arguments.get("query", "")).casefold() for row in rows}
    longest = max(queries, key=len)

    def key(row: ToolRecord) -> tuple[object, ...]:
        args = dict(row.call.arguments)
        if row.call.name == ToolName.SEARCH_CATALOG:
            query = str(args.get("query") or "").casefold()
            args["query"] = query
            if (
                query.isdecimal()
                and _identifiers(longest) == {query}
                and longest.endswith(" " + query)
            ):
                args["query"] = longest
        return (
            row.origin_run_id,
            row.call.name,
            row.result and row.result.constraints_revision,
            args,
        )

    return all(key(row) == key(first) for row in rows[1:])


def is_missing_comparison_result(result: ToolResult) -> bool:
    return (
        result.tool == ToolName.COMPARE_PRODUCTS
        and result.status == "REJECTED"
        and result.error == ToolError.PRODUCT_NOT_FOUND
    )


def is_negative_lookup_result(result: ToolResult) -> bool:
    """Return True for lookup results that support an unresolved answer."""
    if is_missing_comparison_result(result):
        return True
    if result.status != "COMPLETED":
        return False
    payload = result.result
    if isinstance(payload, CatalogResult):
        return not payload.products
    if isinstance(payload, SearchWebResult):
        return not payload.results
    if isinstance(payload, ReadWebPageResult):
        return payload.status != WebPageReadStatus.READABLE
    if isinstance(payload, ResearchResult):
        return bool(payload.sections) and all(
            section.status != ResearchSourceStatus.READABLE
            for section in payload.sections
        )
    return False


def is_unavailable_tool_result(result: ToolResult) -> bool:
    """Return True for adapter unavailability failures accepted by negative outcomes."""
    return result.status == "FAILED" and result.error in {
        ToolError.CATALOG_UNAVAILABLE,
        ToolError.WEB_SEARCH_UNAVAILABLE,
    }


def is_unresolved_lookup_result(result: ToolResult) -> bool:
    """A lookup that left part of the request without evidence.

    Empty, unavailable, or partial: a completed research whose section names subjects it could
    not cover (`missing_subjects`). A partial result is not a tool failure and keeps the
    evidence it did gather; this only says the lane has not settled every subject.
    """
    return (
        is_negative_lookup_result(result)
        or is_unavailable_tool_result(result)
        or is_partial_research_result(result)
    )


def is_partial_research_result(result: ToolResult) -> bool:
    """A completed research that read some subjects and names others it could not cover.

    One where nothing was readable is a negative lookup instead (see `is_negative_lookup_result`).
    """
    return (
        result.status == "COMPLETED"
        and isinstance(result.result, ResearchResult)
        and any(section.missing_subjects for section in result.result.sections)
        and not is_negative_lookup_result(result)
    )


def evidence_requirements(
    value: object,
    records: list[ToolRecord],
    context: ToolContext,
    *,
    build_authorized: bool = False,
) -> list[CompletionRequirement]:
    """Derive completion checks from canonical operations, never a task LLM call.

    Fixed UI/pending tasks take precedence at the caller. Internal searches do not
    become separate tasks. A started build remains an obligation through repairs;
    a later plain response cannot bypass its result-completion check.
    """
    started_build = any(
        row.call.name == ToolName.BUILD_PC
        and row.origin_run_id == context.run_id
        and (row.result is None or row.result.status != "REJECTED")
        for row in records
    )
    build_task = CompletionRequirement(
        kind="BUILD", constraints_revision=context.requirements.revision
    )
    if not value:
        return [build_task] if started_build else []
    action = decode_flexible_decision(value).action
    if isinstance(action, AskClarificationAction):
        if not (context.build_mutation_allowed or build_authorized):
            return []
        return [
            CompletionRequirement(
                kind="BUILD", constraints_revision=context.requirements.revision
            )
        ]
    if not isinstance(action, FinalAnswerAction):
        return [build_task] if started_build else []
    parts: list[TaskFinalCandidate | FinalAnswerAction] = (
        list(action.task_answers) if action.task_answers else [action]
    )
    tasks = []
    for part in parts:
        refs = set(part.answer.evidence_refs)
        selected = [
            row.result.result
            for row in records
            if row.result
            and (
                row.call.call_id in part.supporting_tool_call_ids
                or refs.intersection(row.result.evidence_refs)
                or (
                    isinstance(row.result.result, BuildResult)
                    and row.result.result.build_ref == part.answer.build_ref
                )
            )
        ]
        if any(isinstance(result, BuildResult) for result in selected):
            task = CompletionRequirement(
                kind="BUILD", constraints_revision=context.requirements.revision
            )
        elif comparison := next(
            (result for result in selected if isinstance(result, ComparisonResult)),
            None,
        ):
            task = CompletionRequirement(
                kind="COMPARE", product_ids=[p.product_id for p in comparison.products]
            )
        elif context.saved_build and context.saved_build.evidence_ref in refs:
            task = CompletionRequirement(
                kind="EXPLAIN_SAVED_BUILD",
                saved_build_ref=context.saved_build.evidence_ref,
            )
        else:
            task = CompletionRequirement(kind="ANSWER")
        tasks.append(task)
    if started_build and not any(task.kind == "BUILD" for task in tasks):
        tasks.append(build_task)
    return tasks


def reconcile_registered_tasks(
    routed: list[CompletionRequirement],
    value: object,
    records: list[ToolRecord],
    context: ToolContext,
    *,
    build_authorized: bool = False,
) -> list[CompletionRequirement]:
    """Routed tasks are the user's obligations; extra submitted parts are the model's own.

    The router can miss a task the model then answers. Parts indexed beyond the routed
    tasks are validated as supporting tasks derived from what they cite, exactly like
    tool-driven registration, so a missed intent never rejects a proven answer. Routed
    tasks are never dropped here: an omitted routed task stays incomplete.
    """
    if not routed or not value:
        return routed
    action = decode_flexible_decision(value).action
    if not isinstance(action, FinalAnswerAction) or len(action.task_answers) <= len(
        routed
    ):
        return routed
    driven = evidence_requirements(
        value, records, context, build_authorized=build_authorized
    )
    extras = sorted(
        (
            (part.task_index, driven[position])
            for position, part in enumerate(action.task_answers)
            if part.task_index >= len(routed) and position < len(driven)
        ),
        key=lambda item: item[0],
    )
    return [*routed, *(task for _, task in extras)]


class SubmissionContractError(ValueError):
    """A refused selection whose message is static guidance the model may be shown verbatim."""


class ResultSelection(Contract):
    specs: CatalogFields = Field(default_factory=list)
    task_index: StrictInt | None = Field(default=0, ge=0, lt=MAX_TASK_RESULTS)
    text: Text = Field(max_length=8000)
    evidence_refs: list[Text] = Field(default_factory=list, max_length=100)
    build_ref: UUID | None = None
    supporting_tool_call_ids: list[Text] = Field(default_factory=list, max_length=20)
    web_excerpts: list[WebExcerpt] = Field(default_factory=list, max_length=8)
    explanation: Text | None = Field(default=None, max_length=4000)
    explanation_evidence_refs: list[Text] | None = Field(default=None, max_length=100)
    review: ProductReview | None = None


class SubmitResults(Contract):
    """Submit selected evidence for requested tasks. Never assert completion status."""

    results: list[ResultSelection] = Field(min_length=1, max_length=MAX_TASK_RESULTS)


def _scoped_specs(selection: ResultSelection) -> list[CatalogBinding]:
    """Resolve positions only against this result's ordered, canonical refs."""
    bindings: list[CatalogBinding] = []
    for field in selection.specs:
        index, sep, key = field.partition(":")
        if not sep or not index.isdecimal():
            continue
        position = int(index)
        if not 1 <= position <= len(selection.evidence_refs):
            raise SubmissionContractError("Use a 1-based position in submit_result.refs")
        bindings.append(CatalogBinding(ref=selection.evidence_refs[position - 1], key=key or None))
    if bindings and len(bindings) != len(selection.specs):
        raise SubmissionContractError("Use N:key for every scoped spec, N: for missing data")
    per_product = Counter(binding.ref for binding in bindings)
    if per_product and (top := max(per_product.values())) > MAX_CATALOG_FIELDS_PER_PRODUCT:
        raise SubmissionContractError(
            f"At most {MAX_CATALOG_FIELDS_PER_PRODUCT} specification keys per product; "
            f"one product has {top}. Keep only the keys the user asked about."
        )
    return bindings


def selected_answer(
    selection: ResultSelection, records: list[ToolRecord],
) -> AnswerCandidate:
    explanation_refs = (
        selection.explanation_evidence_refs
        if selection.explanation_evidence_refs
        else selection.evidence_refs
    )
    bindings = _scoped_specs(selection)
    if selection.specs:
        products_by_ref: dict[str, ProductEvidence] = {}
        for record in records:
            payload = record.result.result if record.result else None
            if isinstance(payload, (CatalogResult, ComparisonResult, DetailsResult)):
                products = (
                    [payload.product]
                    if isinstance(payload, DetailsResult)
                    else payload.products
                )
                for product in products:
                    if product.evidence_ref in selection.evidence_refs:
                        products_by_ref[product.evidence_ref] = product
        if bindings:
            if products_by_ref:
                for binding in bindings:
                    bound_product = products_by_ref.get(binding.ref)
                    if bound_product is None:
                        raise SubmissionContractError(
                            "Scoped spec position N:key must reference a catalog product in refs."
                        )
                    if binding.key is not None:
                        valid_keys = bound_product.selectable_catalog_keys()
                        if binding.key not in valid_keys:
                            valid_hint = ", ".join(valid_keys[:20])
                            raise SubmissionContractError(
                                f"Unknown specification key '{binding.key}' for {bound_product.name}. "
                                f"Copy an exact key from [{valid_hint}] or use N: for missing data."
                            )
        else:
            keys: set[str] = set()
            for product in products_by_ref.values():
                keys.update(product.selectable_catalog_keys())
            if keys and not set(selection.specs) <= keys:
                valid_hint = ", ".join(sorted(keys)[:20])
                raise SubmissionContractError(
                    f"Unknown specification key. Copy an exact key from [{valid_hint}] or use N:key / N: for missing data."
                )
    return AnswerCandidate(
        specs=[] if bindings else selection.specs,
        catalog_bindings=bindings,
        text=selection.text,
        evidence_refs=selection.evidence_refs,
        build_ref=selection.build_ref,
        web_excerpts=selection.web_excerpts,
        review=selection.review,
        explanation=ConsultationExplanation(
            text=selection.explanation,
            evidence_refs=explanation_refs,
        )
        if selection.explanation and explanation_refs
        else None,
    )


def catalog_item_identity(ref: str) -> str | None:
    """`catalog:<kind>:<id>` of a digest-qualified catalog ref, else None.

    Refs are typed identifiers with a fixed shape; this reads their fields, not prose.
    """
    parts = ref.split(":")
    if len(parts) != 4 or parts[0] != "catalog" or not all(parts):
        return None
    return ":".join(parts[:3])


def resolve_result_selection(
    selection: ResultSelection,
    records: list[ToolRecord],
    *,
    context: ToolContext | None = None,
) -> tuple[ResultSelection, list[ToolRecord]]:
    """Resolve model-selected calls into canonical evidence for every answer lane."""
    from .tools import matches_source_content, project_current_tools
    by_id = {record.call.call_id: record for record in records}
    by_name: dict[str, list[ToolRecord]] = {}
    for record in records:
        by_name.setdefault(record.call.name, []).append(record)
    ids: list[str] = []
    for cid in selection.supporting_tool_call_ids:
        if cid in by_id:
            ids.append(cid)
        elif cid in by_name and len(by_name[cid]) == 1:
            ids.append(by_name[cid][0].call.call_id)
        elif not (selection.build_ref is not None or cid.startswith("build-")):
            ids.append(cid)
    if (
        len(by_id) != len(records)
        or len(ids) != len(set(ids))
        or not set(ids) <= by_id.keys()
    ):
        raise SubmissionContractError("Submission requires canonical unique tool selections")
    known_refs = {
        ref
        for record in records
        if record.result and record.result.status == "COMPLETED"
        for ref in record.result.evidence_refs
    }
    build_by_uuid = {
        str(record.result.result.build_ref): record.result.result.build_ref
        for record in records
        if record.result and isinstance(record.result.result, BuildResult)
    }
    build_alias_to_ref: dict[str, str] = {}
    for record in records:
        if not record.result or not isinstance(record.result.result, BuildResult):
            continue
        payload = record.result.result
        canonical_ref = f"build:{payload.build_ref}"
        build_alias_to_ref[str(payload.build_ref)] = canonical_ref
        build_alias_to_ref.setdefault(record.call.call_id, canonical_ref)
        if payload.receipt.build is not None:
            for part in payload.receipt.build.parts.values():
                if part.id is not None:
                    part_id = str(part.id)
                    build_alias_to_ref.setdefault(part_id, canonical_ref)
                    build_alias_to_ref.setdefault(
                        f"catalog:variant:{part_id}", canonical_ref
                    )

    # A catalog ref is `catalog:<kind>:<id>:<digest>`. Naming an item without its digest is
    # unambiguous when the current ledger holds exactly one snapshot of it, so the runtime
    # supplies the digest it already stored. A digest that is present is never second-guessed.
    refs_by_identity: dict[str, set[str]] = {}
    for known in known_refs:
        identity = catalog_item_identity(known)
        if identity is not None:
            refs_by_identity.setdefault(identity, set()).add(known)

    # Map each readable page's evidence_ref to (page_content, segmentation_version, passages_by_id, has_passages).
    # NEVER re-chunk legacy pages with the current chunker when original segmentation is unknown:
    # pages without immutable stored `passages` reject `#pN` explicitly (model must cite verbatim `quotes`).
    web_passages_by_ref: dict[str, tuple[str, str | None, dict[str, str], bool]] = {}
    passage_records = (
        project_current_tools(records, context) if context is not None else records
    )
    for record in passage_records:
        if not record.result or record.result.status != "COMPLETED":
            continue
        if (
            context is not None
            and record.result.constraints_revision != context.requirements.revision
        ):
            continue
        for page in result_web_pages(record.result.result):
            if (
                page.status == WebPageReadStatus.READABLE
                and page.evidence_ref
                and page.evidence_ref in known_refs
                and page.evidence_ref in record.result.evidence_refs
                and page.content
            ):
                if page.passages:
                    by_pid = {
                        p.passage_id: p.text
                        for p in page.passages
                        if p.source_url == page.final_url
                        and p.document_hash == page.document_hash
                        and p.evidence_ref == f"{page.evidence_ref}#{p.passage_id}"
                    }
                    web_passages_by_ref.setdefault(
                        page.evidence_ref,
                        (page.content, page.segmentation_version, by_pid, True),
                    )
                else:
                    web_passages_by_ref.setdefault(
                        page.evidence_ref,
                        (page.content, page.segmentation_version, {}, False),
                    )

    resolved_excerpts: list[WebExcerpt] = []
    seen_excerpts: set[tuple[str, str]] = set()

    def _add_excerpt(base_ref: str, quote: str) -> None:
        key = (base_ref, quote)
        if key not in seen_excerpts and len(resolved_excerpts) < 8:
            seen_excerpts.add(key)
            resolved_excerpts.append(WebExcerpt(evidence_ref=base_ref, quote=quote))

    def _resolve_passage_ref(ref: str) -> tuple[str, str] | None:
        base, sep, suffix = ref.partition("#p")
        if not sep or not base.startswith("web:") or not suffix.isdecimal():
            return None
        entry = web_passages_by_ref.get(base)
        if not entry:
            raise SubmissionContractError("Unknown web passage reference")
        page_content, seg_version, passages_by_id, has_passages = entry
        if (
            seg_version is not None
            and seg_version != WEB_PASSAGE_SEGMENTATION_VERSION
        ):
            raise SubmissionContractError("Incompatible web passage segmentation version")
        if not has_passages:
            raise SubmissionContractError(
                "Legacy web page lacks immutable passage records; cite verbatim quote instead"
            )
        pid = f"p{int(suffix)}"
        quote = passages_by_id.get(pid)
        if quote is None:
            raise SubmissionContractError("Unknown web passage reference")
        if not matches_source_content(quote, page_content):
            raise SubmissionContractError("Web passage reference failed source integrity verification")
        return base, quote

    for excerpt in selection.web_excerpts:
        resolved = _resolve_passage_ref(excerpt.evidence_ref)
        if resolved is not None:
            _add_excerpt(resolved[0], resolved[1])
        else:
            _add_excerpt(excerpt.evidence_ref, excerpt.quote)

    def _normalize_ref(ref: str, *, collect_excerpt: bool = True) -> str:
        resolved = _resolve_passage_ref(ref)
        if resolved is not None:
            if collect_excerpt:
                _add_excerpt(resolved[0], resolved[1])
            return resolved[0]
        if ref in known_refs:
            return ref
        if ref in build_alias_to_ref:
            return build_alias_to_ref[ref]
        snapshots = refs_by_identity.get(ref, set())
        return next(iter(snapshots)) if len(snapshots) == 1 else ref

    raw_normalized_refs = [_normalize_ref(ref) for ref in selection.evidence_refs]
    normalized_refs = list(dict.fromkeys(raw_normalized_refs))
    # Preserve 1-based N:key catalog bindings against the pre-deduplication `selection.evidence_refs`
    # order so multiple passage refs from the same web page never shift catalog positions!
    remapped_specs = list(selection.specs)
    if selection.specs and raw_normalized_refs != normalized_refs:
        ref_to_norm_pos = {ref: idx for idx, ref in enumerate(normalized_refs, 1)}
        remapped_specs = []
        for field in selection.specs:
            index_str, sep, key = field.partition(":")
            if sep and index_str.isdecimal():
                orig_pos = int(index_str)
                if not 1 <= orig_pos <= len(raw_normalized_refs):
                    raise SubmissionContractError("Use a 1-based position in submit_result.refs")
                target_ref = raw_normalized_refs[orig_pos - 1]
                new_pos = ref_to_norm_pos[target_ref]
                remapped_specs.append(f"{new_pos}:{key}")
            else:
                remapped_specs.append(field)
    normalized_explanation_refs = (
        list(
            dict.fromkeys(
                _normalize_ref(ref, collect_excerpt=False)
                for ref in selection.explanation_evidence_refs
            )
        )
        if selection.explanation_evidence_refs is not None
        else None
    )
    resolved_build_ref = selection.build_ref
    if resolved_build_ref is None:
        matched_builds = {
            build_by_uuid[ref[6:]]
            for ref in normalized_refs
            if ref.startswith("build:") and ref[6:] in build_by_uuid
        }
        if len(matched_builds) == 1:
            resolved_build_ref = next(iter(matched_builds))
    refs = set(normalized_refs) | set(normalized_explanation_refs or [])
    if not ids and not refs and resolved_build_ref is None:
        # One completed canonical operation has no selection ambiguity. Final
        # task/identity validation still decides whether it fulfills this request.
        candidates = [
            record
            for record in records
            if record.result
            and record.result.status == "COMPLETED"
            and isinstance(
                record.result.result,
                (
                    BuildResult,
                    CatalogResult,
                    DetailsResult,
                    ComparisonResult,
                ),
            )
        ]
        targeted_empty = [
            row
            for row in candidates
            if row.result
            and isinstance(row.result.result, CatalogResult)
            and not row.result.result.products
            and _identifiers(selection.text)
            and matches_lookup(selection.text, row)
        ]
        if len(targeted_empty) == 1 and not any(
            row.result
            and isinstance(row.result.result, CatalogResult)
            and any(
                matches_lookup(selection.text, row, p)
                for p in row.result.result.products
            )
            for row in candidates
        ):
            ids = [targeted_empty[0].call.call_id]
        elif len(candidates) == 1 and (
            not _identifiers(selection.text)
            or not candidates[0].result
            or not isinstance(candidates[0].result.result, CatalogResult)
            or candidates[0].result.result.products
        ):
            ids = [candidates[0].call.call_id]
        elif (
            records
            and _same_lookup(records)
            and not known_refs
            and (
                not _identifiers(selection.text)
                or targeted_empty
                or all(row.call.name != ToolName.SEARCH_CATALOG for row in records)
            )
            and not any(
                record.result and isinstance(record.result.result, BuildResult)
                for record in records
            )
        ):
            # All lookups returned empty/unreadable data (no positive evidence to
            # disambiguate). Bind the homogeneous negative calls so canonical
            # negative-outcome validation can certify INSUFFICIENT_EVIDENCE /
            # DEPENDENCY_UNAVAILABLE instead of deadlocking on repeated searches.
            negative_completed = [
                record.call.call_id
                for record in records
                if record.result and is_negative_lookup_result(record.result)
            ]
            if negative_completed:
                ids = negative_completed[:MAX_SUPPORTING_CALL_IDS]
            else:
                unavailable = [
                    record.call.call_id
                    for record in records
                    if record.result and is_unavailable_tool_result(record.result)
                ]
                if unavailable:
                    ids = unavailable[:MAX_SUPPORTING_CALL_IDS]
    selected = [
        record
        for record in records
        if record.result
        and (
            record.call.call_id in ids
            or refs.intersection(record.result.evidence_refs)
            or (
                isinstance(record.result.result, BuildResult)
                and record.result.result.build_ref == resolved_build_ref
            )
        )
    ]
    # Selecting a canonical result by call ID/build ref also selects its evidence, and citing
    # evidence of a research that left subjects uncovered also selects that research: the
    # runtime already knows what it could not cover, so the model need not declare it.
    if refs:
        partial = [
            record.call.call_id
            for record in selected
            if record.call.call_id not in ids
            and record.result
            and is_partial_research_result(record.result)
        ]
        ids = [*ids, *partial][:MAX_SUPPORTING_CALL_IDS]
    updates: dict[str, object] = {}
    if ids != selection.supporting_tool_call_ids:
        updates["supporting_tool_call_ids"] = ids
    if normalized_refs != selection.evidence_refs:
        updates["evidence_refs"] = normalized_refs
    if remapped_specs != selection.specs:
        updates["specs"] = remapped_specs
    if normalized_explanation_refs != selection.explanation_evidence_refs:
        updates["explanation_evidence_refs"] = normalized_explanation_refs
    if resolved_build_ref != selection.build_ref:
        updates["build_ref"] = resolved_build_ref
    if resolved_excerpts != selection.web_excerpts:
        updates["web_excerpts"] = resolved_excerpts
    resolved_selection = selection.model_copy(update=updates) if updates else selection
    def _is_auto_expandable(result: ToolResult) -> bool:
        from .evidence_requirements import catalog_lookup_verifies_nothing

        payload = result.result
        if isinstance(payload, (BuildResult, DetailsResult, ComparisonResult)):
            return True
        # A lone product the server finds not to verify the request is not "the" answer.
        return (
            isinstance(payload, CatalogResult)
            and len(payload.products) <= 1
            and not (
                context is not None
                and catalog_lookup_verifies_nothing(result, context, context.task_message or "")
            )
        )

    if not resolved_selection.evidence_refs and any(
        record.result and _is_auto_expandable(record.result)
        for record in selected
    ):
        resolved_selection = resolved_selection.model_copy(
            update={
                "evidence_refs": list(
                    dict.fromkeys(
                        ref
                        for record in selected
                        if record.result and _is_auto_expandable(record.result)
                        for ref in record.result.evidence_refs
                    )
                )
            }
        )
    return resolved_selection, selected


def _derive_part(
    selection: ResultSelection,
    records: list[ToolRecord],
    *,
    context: ToolContext | None = None,
) -> TaskFinalCandidate:
    if selection.task_index is None:
        raise ValueError("Conversation response is not a business-task outcome")
    resolved_selection, selected = resolve_result_selection(
        selection, records, context=context
    )
    outcome: FinalOutcome = "ANSWERED"
    refs = set(resolved_selection.evidence_refs)
    supporting = list(resolved_selection.supporting_tool_call_ids)
    build_ref = selection.build_ref
    for record in selected:
        result = record.result
        assert result is not None
        payload = result.result
        if (
            isinstance(payload, BuildResult)
            and payload.search_evidence is not None
            and payload.search_evidence.outcome != "FEASIBLE"
        ):
            outcome = payload.search_evidence.outcome
            supporting = [record.call.call_id]
            build_ref = None
            resolved_selection = resolved_selection.model_copy(
                update={
                    "evidence_refs": list(result.evidence_refs),
                    "explanation_evidence_refs": None,
                }
            )
            break
        if isinstance(payload, BuildResult) and payload.receipt.outcome == "BUILT":
            outcome = "BUILT"
            build_ref = payload.build_ref
        if any(
            fact.evidence_ref in refs
            and fact.fact.fact_status != WebFactStatus.SUPPORTED
            for page in result_web_pages(payload)
            for fact in page.facts
        ):
            outcome = "INSUFFICIENT_EVIDENCE"
            supporting.append(record.call.call_id)
    if selected and outcome == "ANSWERED" and supporting and not refs:
        outcome = (
            "DEPENDENCY_UNAVAILABLE"
            if all(
                record.result and record.result.status == "FAILED"
                for record in selected
            )
            else "INSUFFICIENT_EVIDENCE"
        )
    candidate = selected_answer(resolved_selection, selected).model_copy(
        update={"build_ref": build_ref}
    )
    return TaskFinalCandidate(
        task_index=selection.task_index,
        outcome=outcome,
        answer=candidate,
        supporting_tool_call_ids=list(dict.fromkeys(supporting)),
    )


def derive_final_action(
    submission: SubmitResults,
    records: list[ToolRecord],
    *,
    context: ToolContext | None = None,
) -> FinalAnswerAction:
    submission = SubmitResults.model_validate(submission.model_dump())
    parts = [
        _derive_part(selection, records, context=context)
        for selection in submission.results
    ]
    if len(parts) == 1:
        if parts[0].task_index != 0:
            raise ValueError("A single result must target the first requested task")
        part = parts[0]
        built_records = [
            record
            for record in records
            if record.result
            and record.result.status == "COMPLETED"
            and isinstance(record.result.result, BuildResult)
            and record.result.result.receipt.outcome == "BUILT"
        ]
        if len(built_records) == 1 and part.outcome in {"ANSWERED", "BUILT"}:
            built_record = built_records[0]
            assert built_record.result is not None
            assert isinstance(built_record.result.result, BuildResult)
            known_refs = {
                ref
                for record in records
                if record.result and record.result.status == "COMPLETED"
                for ref in record.result.evidence_refs
            }
            valid_refs = list(
                dict.fromkeys(
                    [
                        *built_record.result.evidence_refs,
                        *(
                            ref
                            for ref in part.answer.evidence_refs
                            if ref in known_refs
                        ),
                    ]
                )
            )
            explanation = part.answer.explanation
            if explanation is not None:
                valid_exp_refs = list(
                    dict.fromkeys(
                        ref
                        for ref in explanation.evidence_refs
                        if ref in set(valid_refs)
                    )
                ) or list(built_record.result.evidence_refs)
                explanation = explanation.model_copy(
                    update={"evidence_refs": valid_exp_refs}
                )
            part = part.model_copy(
                update={
                    "outcome": "BUILT",
                    "answer": part.answer.model_copy(
                        update={
                            "build_ref": built_record.result.result.build_ref,
                            "evidence_refs": valid_refs,
                            "explanation": explanation,
                        }
                    ),
                }
            )
        return FinalAnswerAction.model_validate(part.model_dump(exclude={"task_index"}))
    return FinalAnswerAction(
        outcome="MULTI_TASK",
        answer=AnswerCandidate(text="Task results"),
        task_answers=parts,
    )
