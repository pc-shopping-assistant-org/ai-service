"""Bound model-facing observations without modifying canonical tool results."""

import json
from typing import Any

from pydantic import ValidationError

from ai_service.application.ports.web_search import WebPageReadStatus
from ai_service.capabilities.assistant.react.contracts import (
    TOOL_SCHEMAS,
    TOP_LEVEL_CATALOG_KEYS,
    BuildResult,
    CatalogResult,
    ComparisonResult,
    DetailsResult,
    ReadWebPageResult,
    ResearchResult,
    ResearchSection,
    ToolCall,
    ToolError,
    ToolName,
    ToolResult,
)
from ai_service.capabilities.web_search.research_contracts import ResearchSourceStatus
from ai_service.capabilities.web_search.source_policy import SourceTier


def _clip(text: str, limit: int) -> str:
    return text.encode()[: max(limit, 0)].decode("utf-8", errors="ignore")


def _base_payload(
    result: ToolResult, *, include_evidence_refs: bool = True
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "tool_call_id": result.tool_call_id,
        "tool": result.tool,
        "status": result.status,
    }
    if result.error is not None:
        payload["error"] = result.error
    if include_evidence_refs and result.evidence_refs:
        payload["evidence_refs"] = result.evidence_refs
    return payload


def _source(
    page: ReadWebPageResult,
    *,
    query: str | None = None,
    passage_scores: dict[int, list[float]] | None = None,
    section: ResearchSection | None = None,
) -> dict[str, Any]:
    source: dict[str, Any] = {
        "url": page.final_url or page.url,
        "status": page.status.value,
    }
    if page.title:
        source["title"] = page.title
    if page.evidence_ref:
        # A page with stored passages is cited through its passage refs; its own page ref is not
        # submittable there, so it is not shown. Legacy pages (verbatim quotes) keep it.
        if not page.passages:
            source["evidence_ref"] = page.evidence_ref
        if section is not None:
            if section.page_tiers and page.evidence_ref in section.page_tiers:
                source["tier"] = section.page_tiers[page.evidence_ref]
            if section.page_subjects and page.evidence_ref in section.page_subjects:
                source["covered_subjects"] = section.page_subjects[page.evidence_ref]
    if page.passages and page.evidence_ref:
        # Project directly from stored immutable canonical passages (NEVER re-chunking).
        total_passages = page.total_passages or len(page.passages)
        if len(page.passages) == 1 and total_passages == 1:
            only = page.passages[0]
            source["content"] = only.text
            source["passage_refs"] = [only.evidence_ref]
            if passage_scores is not None:
                passage_scores[id(source)] = [only.relevance_score]
        else:
            source["total_passages"] = total_passages
            source["projected_passages"] = len(page.passages)
            source["passages"] = [
                {
                    "ref": p.evidence_ref,
                    **({"heading": p.heading} if p.heading else {}),
                    "text": p.text,
                }
                for p in page.passages
            ]
            if passage_scores is not None:
                passage_scores[id(source)] = [p.relevance_score for p in page.passages]
    elif page.content:
        # Legacy page without stored immutable passages: NEVER fabricate #pN refs
        # with the current chunker (unknown original segmentation). Model cites verbatim quotes.
        source["content"] = page.content
    if page.facts:
        source["facts"] = [item.model_dump(mode="json") for item in page.facts]
    return source


def _section(
    section: ResearchSection,
    *,
    passage_scores: dict[int, list[float]] | None = None,
) -> dict[str, Any]:
    projected: dict[str, Any] = {
        "subjects": section.subjects,
        "focus": section.focus,
        "status": section.status.value,
        "official_source_status": section.official_source_status.value,
        # Query history/domains/hashes are replay data; the model only needs
        # to know which source tiers produced nothing to avoid overclaiming.
        "tiers": {step.tier.value: step.status.value for step in section.search_steps},
        "sources": [
            _source(
                page,
                query=section.query,
                passage_scores=passage_scores,
                section=section,
            )
            for page in section.pages
        ],
    }
    if section.covered_subjects is not None:
        projected["covered_subjects"] = section.covered_subjects
    if section.missing_subjects is not None:
        projected["missing_subjects"] = section.missing_subjects
    if section.covered_tiers is not None:
        projected["covered_tiers"] = section.covered_tiers
    return projected


def _research_payload(result: ToolResult, research: ResearchResult, limit: int) -> str:
    payload = _base_payload(result, include_evidence_refs=False)
    passage_scores: dict[int, list[float]] = {}
    projected: dict[str, Any] = {
        "sections": [
            _section(section, passage_scores=passage_scores)
            for section in research.sections
        ],
    }
    if research.missing_conditions:
        projected["missing_conditions"] = [c.value for c in research.missing_conditions]
    if research.build_source_ref is not None:
        projected["build_source_ref"] = research.build_source_ref
    has_readable_pages = any(
        page.status == WebPageReadStatus.READABLE
        for sec in research.sections
        for page in sec.pages
    )
    if not has_readable_pages:
        projected["guidance"] = (
            "No readable web sources were retrieved. If verified catalog or build evidence is "
            "available, answer using the verified evidence and explicitly state that web reviews "
            "or external sources were unavailable; otherwise cite this call ID in submit_result.calls."
        )
    elif any(
        bool(sec.missing_subjects)
        or (
            any(step.tier == SourceTier.INDEPENDENT_REVIEW for step in sec.search_steps)
            and not any(
                step.tier in {SourceTier.INDEPENDENT_REVIEW, SourceTier.GENERAL_WEB}
                and step.status == ResearchSourceStatus.READABLE
                for step in sec.search_steps
            )
        )
        for sec in research.sections
    ):
        projected["guidance"] = (
            "Partial web coverage: summarize only retrieved sources, clearly distinguish official "
            "manufacturer specs from independent reviews, and state missing subjects or unavailable "
            "independent reviews explicitly."
        )
    payload["result"] = projected

    def encoded() -> str:
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    if len(encoded().encode()) <= limit:
        return encoded()
    if "guidance" in projected:
        projected.pop("guidance", None)
        if len(encoded().encode()) <= limit:
            return encoded()

    # Relevance-first pruning: drop lowest-relevance passages first while preserving
    # immutable #pN refs on all surviving passages. Never revert to raw prefix clipping
    # that strips passage refs!
    sources = [s for sec in projected["sections"] for s in sec["sources"]]
    payload["projection"] = {"truncated": True}

    while len(encoded().encode()) > limit:
        candidates: list[tuple[float, int, dict[str, Any], int]] = []
        for s_idx, src in enumerate(sources):
            plist = src.get("passages")
            if isinstance(plist, list) and len(plist) > 1:
                scores = passage_scores.get(id(src)) or [0.0] * len(plist)
                for p_idx in range(len(plist)):
                    score = scores[p_idx] if p_idx < len(scores) else 0.0
                    candidates.append((score, -p_idx, src, p_idx))
        if not candidates:
            break
        # Drop the globally lowest-relevance passage (tie-break: later passage first).
        _, _, victim_src, victim_idx = min(candidates, key=lambda row: (row[0], row[1]))
        victim_src["passages"].pop(victim_idx)
        victim_scores = passage_scores.get(id(victim_src))
        if victim_scores is not None and victim_idx < len(victim_scores):
            victim_scores.pop(victim_idx)
        victim_src["projected_passages"] = len(victim_src["passages"])

    if len(encoded().encode()) <= limit:
        return encoded()

    has_immutable_passages = any(
        bool(page.passages) for sec in research.sections for page in sec.pages
    )
    if not has_immutable_passages:
        # Legacy pages without stored WebPassageRecord: share remaining budget across
        # all sources proportionally while preserving every evidence_ref and fact.
        contents = [s for s in sources if "content" in s or s.get("passages")]
        for source in sources:
            source.pop("passages", None)
            source.pop("passage_refs", None)
            source.pop("projected_passages", None)
        for source in contents:
            source["content"] = ""
        overhead = len(encoded().encode())
        share = (limit - overhead) // max(len(contents), 1)
        for page, source in zip(
            [p for sec in research.sections for p in sec.pages if p.content], contents
        ):
            source["content"] = _clip(page.content or "", share)
        output = encoded()
        if len(output.encode()) > limit:
            raise ValueError("REACT_TOOL_CONTEXT_TOO_LARGE")
        return output

    # For immutable stored passages: drop lowest-relevance secondary source first, then
    # clip INSIDE the surviving highest-relevance passage while keeping its canonical `ref`!
    while len(encoded().encode()) > limit:
        populated = [
            (
                max(passage_scores.get(id(src)) or [0.0]),
                src,
            )
            for src in sources
            if (isinstance(src.get("passages"), list) and src["passages"])
            or bool(src.get("content"))
        ]
        if len(populated) <= 1:
            break
        _, weakest = min(populated, key=lambda row: row[0])
        if isinstance(weakest.get("passages"), list):
            weakest["passages"] = []
            weakest["projected_passages"] = 0
        else:
            weakest.pop("content", None)
            weakest.pop("passage_refs", None)

    if len(encoded().encode()) <= limit:
        return encoded()

    active_entries: list[tuple[dict[str, Any], str]] = []
    for src in sources:
        if isinstance(src.get("passages"), list) and src["passages"]:
            for p_entry in src["passages"]:
                active_entries.append((p_entry, "text"))
        elif isinstance(src.get("content"), str) and src["content"]:
            active_entries.append((src, "content"))
    if active_entries:
        originals = [entry[key] for entry, key in active_entries]
        for entry, key in active_entries:
            entry[key] = ""
        overhead = len(encoded().encode())
        share = (limit - overhead) // max(len(active_entries), 1)
        for (entry, key), orig in zip(active_entries, originals):
            entry[key] = _clip(orig, share)
    output = encoded()
    if len(output.encode()) > limit:
        raise ValueError("REACT_TOOL_CONTEXT_TOO_LARGE")
    return output


_INTERNAL_PART_KEYS = {
    "category",
    "performance_score",
    "integrated_graphics_score",
    "stock_cooler_score",
}


def _clean_part(part: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in part.items()
        if key not in _INTERNAL_PART_KEYS
        and value is not None
        and value is not False
        and value != []
        and value != {}
    }


def _clean_build(raw: dict[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {
        "total_price": raw["total_price"],
    }
    if raw.get("objective") is not None:
        cleaned["objective"] = raw["objective"]
    if raw.get("ranking_status") is not None:
        cleaned["ranking_status"] = raw["ranking_status"]
    cleaned["compatibility_status"] = raw["compatibility_status"]
    if raw.get("owned_categories"):
        cleaned["owned_categories"] = raw["owned_categories"]
    if power := raw.get("power_estimate"):
        cleaned["power_estimate"] = {
            "estimated_sustained_peak_watts": power["estimated_sustained_peak_watts"],
            "recommended_capacity_watts": power["recommended_capacity_watts"],
        }
    cleaned["parts"] = {
        slot: _clean_part(part) for slot, part in raw.get("parts", {}).items()
    }
    return cleaned


def project_build_result(build: BuildResult) -> dict[str, Any]:
    # Optimizer inputs/pool identities are replay data, not model context.
    receipt, search = build.receipt, build.search_evidence
    projected: dict[str, Any] = {
        "build_ref": str(build.build_ref),
        "evidence_ref": f"build:{build.build_ref}",
        "outcome": search.outcome
        if search and receipt.outcome != "BUILT"
        else receipt.outcome,
        "build": _clean_build(
            receipt.build.model_dump(mode="json", exclude_none=True)
        )
        if receipt.build
        else None,
    }
    if receipt.outcome == "BUILT":
        requested_objective = (
            receipt.compilation.optimizer_input.requested_objective
            if receipt.compilation.optimizer_input is not None
            else None
        )
        if requested_objective is not None and (
            receipt.build is None or receipt.build.objective != requested_objective
        ):
            projected["requested_objective"] = requested_objective.value
            if receipt.recommendation_reason is not None:
                projected["recommendation_reason"] = receipt.recommendation_reason.value
    if search is not None and receipt.outcome != "BUILT":
        projected["search_evidence"] = {
            "outcome": search.outcome,
            "termination": search.termination,
        }
    return projected


def format_bad_arguments_detail(
    tool_name: str, arguments: dict[str, Any]
) -> str | None:
    """Return concise, field-level schema error guidance without leaking raw input values."""
    try:
        name = ToolName(tool_name)
    except ValueError:
        return None
    schema = TOOL_SCHEMAS.get(name)
    if schema is None:
        return None
    try:
        schema.model_validate(arguments)
    except ValidationError as exc:
        errors = exc.errors(include_url=False, include_input=False)
    else:
        return None

    extra_fields: list[str] = []
    other_notes: list[str] = []
    for err in errors:
        err_type = str(err.get("type") or "")
        loc = ".".join(str(part) for part in (err.get("loc") or ()))
        if err_type == "extra_forbidden" and loc:
            if loc not in extra_fields:
                extra_fields.append(loc)
            continue
        if err_type == "missing" and loc:
            note = f"Missing required parameter '{loc}'."
        elif loc:
            note = f"Invalid parameter '{loc}': {err.get('msg', 'invalid value')}."
        else:
            note = f"{err.get('msg', 'Invalid arguments')}."
        if note not in other_notes:
            other_notes.append(note)

    parts: list[str] = []
    if extra_fields:
        joined = ", ".join(extra_fields[:6])
        allowed = ", ".join(sorted(schema.model_fields))
        parts.append(
            f"Unexpected parameter(s): {joined} (remove them). Allowed parameters: {allowed}."
        )
    parts.extend(other_notes[:3])
    if not parts:
        return None
    detail = " ".join(parts)
    return detail[:400]


def observation_json(result: ToolResult, byte_limit: int, *, call: ToolCall | None = None) -> str:
    if isinstance(result.result, ResearchResult):
        return _research_payload(result, result.result, byte_limit)
    if isinstance(result.result, BuildResult):
        build = result.result
        payload = _base_payload(
            result, include_evidence_refs=build.receipt.outcome != "BUILT"
        )
        payload["result"] = project_build_result(build)
    elif isinstance(result.result, (CatalogResult, DetailsResult, ComparisonResult)):
        payload = _base_payload(result, include_evidence_refs=False)
        # Drop non-decision catalog metadata (constant status, URL slug, image URL) and
        # typed identity the runtime reads itself, from model-facing observations while keeping canonical Ledger untouched.
        excluded_product_fields = {
            "retrieved_at",
            "status",
            "seo_name",
            "image_url",
            "brand_name",
            "category_id",
            "category_name",
            "hardware_type",
            "sku",
        }

        def _project_product(product: Any) -> dict[str, Any]:
            dumped = product.model_dump(mode="json", exclude=excluded_product_fields)
            keys = [
                key
                for key in product.selectable_catalog_keys()
                if key not in TOP_LEVEL_CATALOG_KEYS
            ]
            if keys:
                dumped["spec_keys"] = keys
            return dumped

        if isinstance(result.result, DetailsResult):
            payload["result"] = {
                "tool": result.result.tool,
                "product": _project_product(result.result.product),
            }
        else:
            payload["result"] = {
                "tool": result.result.tool,
                "products": [_project_product(item) for item in result.result.products],
            }
    else:
        payload = _base_payload(result)
        if result.result is not None:
            payload["result"] = result.model_dump(mode="json")["result"]
        if (
            result.status == "REJECTED"
            and result.error == ToolError.BAD_ARGUMENTS
            and call is not None
            and call.call_id == result.tool_call_id
            and call.name == result.tool
        ):
            detail = format_bad_arguments_detail(call.name, call.arguments)
            if detail:
                payload["error_detail"] = detail

    empty_search = isinstance(result.result, CatalogResult) and not result.result.products
    if empty_search:
        payload["result"].update(
            outcome="NO_RESULTS",
            returned_count=0,
            guidance=(
                "No matches for this lookup only. Broaden using shorter keywords in the "
                "user's/catalog language, fewer modifiers, or query='*' with a category "
                "while preserving user requirements; if still unavailable, cite this call ID "
                "in submit_result.calls."
            ),
        )
        if call and call.call_id == result.tool_call_id and call.name == result.tool:
            payload["result"]["submitted_arguments"] = call.arguments

    def encoded() -> str:
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    if len(encoded().encode()) <= byte_limit:
        return encoded()
    if "error_detail" in payload:
        payload.pop("error_detail", None)
        if len(encoded().encode()) <= byte_limit:
            return encoded()
    if empty_search:
        # Never truncate the query into a different search. The original tool
        # call remains available alongside the observation.
        for field in ("submitted_arguments", "guidance"):
            payload["result"].pop(field, None)
            if len(encoded().encode()) <= byte_limit:
                return encoded()
    # Keep whole structured entries/values. Never slice a JSON document or number.
    payload["projection"] = {"truncated": True}

    def candidates() -> list[tuple[int, list | dict, str | int, str]]:
        options: list[tuple[int, list | dict, str | int, str]] = []

        def walk(value: Any, path: str) -> None:
            if isinstance(value, dict):
                for key, item in value.items():
                    if (
                        isinstance(item, str)
                        and key in {"content", "description", "snippet", "text"}
                        and item
                    ):
                        options.append(
                            (len(item.encode()), value, key, path + "." + key)
                        )
                    walk(item, path + "." + key)
            elif isinstance(value, list):
                if len(value) > 1:
                    options.append(
                        (
                            len(json.dumps(value[-1], ensure_ascii=False).encode()),
                            value,
                            len(value) - 1,
                            path,
                        )
                    )
                for index, item in enumerate(value):
                    walk(item, f"{path}[{index}]")

        walk(payload.get("result"), "result")
        return options

    while len(encoded().encode()) > byte_limit:
        options = candidates()
        if not options:
            # A single indivisible entry can exceed the budget (e.g. build trace).
            # Preserve outcome identity and refs; full data stays in the ledger.
            payload["result"] = None
            break
        _, container, key, _path = max(options, key=lambda row: row[0])
        if isinstance(container, list):
            container.pop(int(key))
        else:
            original = container[str(key)].encode()
            container[str(key)] = original[
                : min(len(original) // 2, byte_limit // 2)
            ].decode("utf-8", errors="ignore")
    output = encoded()
    if len(output.encode()) > byte_limit:
        raise ValueError("REACT_TOOL_CONTEXT_TOO_LARGE")
    return output
