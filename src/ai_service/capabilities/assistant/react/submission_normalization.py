"""Deterministic bookkeeping for a plain-text answer that follows tool evidence.

The model's text is never trusted. Call IDs, evidence refs, build refs and web
excerpts are attached only when the text itself demonstrably refers to that
evidence: a product/part name it mentions, or a sentence that appears verbatim
in a readable source page. The result is an ordinary ``SubmitResults`` that
still goes through canonical grounding and task-completion validation.
"""

import re

from ai_service.application.ports.web_search import WebPageReadStatus

from .actions import FinalAnswerAction
from .contracts import (
    AnswerCandidate,
    BuildResult,
    CatalogResult,
    ComparisonResult,
    CompletionRequirement,
    DetailsResult,
    ResearchResult,
    ToolContext,
    ToolRecord,
    WebExcerpt,
    result_web_pages,
)
from .submissions import (
    ResultSelection,
    SubmitResults,
    derive_final_action,
    is_negative_lookup_result,
)
from .tools import matches_source_content, project_current_tools

MIN_EXCERPT_CHARS = 30
MAX_EXCERPTS_PER_PAGE = 2
MAX_EXCERPTS = 8
_NON_ALNUM = re.compile(r"[^\w]+")
_SENTENCES = re.compile(r"(?<=[.!?;])\s+|\n+")


def _fold(value: str) -> str:
    return _NON_ALNUM.sub(" ", value.casefold()).strip()


def _mentions(folded_text: str, name: str) -> bool:
    """A chipset token alone cannot identify a product."""
    folded_name = _fold(name)
    if not folded_name:
        return False
    padded = f" {folded_text} "
    return f" {folded_name} " in padded


def _excerpts(text: str, record: ToolRecord) -> list[WebExcerpt]:
    assert record.result is not None
    spans = [
        span.strip(" \t\"'“”")
        for span in _SENTENCES.split(text)
        if MIN_EXCERPT_CHARS <= len(span.strip()) <= 2000
    ]
    found: list[WebExcerpt] = []
    for page in result_web_pages(record.result.result):
        if (
            page.status != WebPageReadStatus.READABLE
            or not page.evidence_ref
            or page.evidence_ref not in record.result.evidence_refs
            or not page.content
        ):
            continue
        matched = [span for span in spans if matches_source_content(span, page.content)]
        found.extend(
            WebExcerpt(evidence_ref=page.evidence_ref, quote=span)
            for span in matched[:MAX_EXCERPTS_PER_PAGE]
        )
    return found


def normalize_plain_text_submission(
    text: str,
    records: list[ToolRecord],
    context: ToolContext,
    required: list[CompletionRequirement],
) -> SubmitResults | None:
    """Return a submission only for one requested task with provable linkage."""
    if len(required) > 1 or not text.strip() or len(text) > 8000:
        return None
    folded_text = _fold(text)
    call_ids: list[str] = []
    refs: list[str] = []
    excerpts: list[WebExcerpt] = []
    builds: list[BuildResult] = []
    for record in project_current_tools(records, context):
        result = record.result
        if (
            result is None
            or result.status != "COMPLETED"
            or not result.evidence_refs
            or result.constraints_revision != context.requirements.revision
        ):
            continue
        linked_refs: list[str] = []
        record_excerpts = _excerpts(text, record)
        if record_excerpts:
            linked_refs = list(dict.fromkeys(e.evidence_ref for e in record_excerpts))
            excerpts.extend(record_excerpts)
        payload = result.result
        if isinstance(payload, CatalogResult | ComparisonResult | DetailsResult):
            products = (
                [payload.product]
                if isinstance(payload, DetailsResult)
                else payload.products
            )
            linked_refs = [
                product.evidence_ref
                for product in products
                if product.evidence_ref in result.evidence_refs
                and _mentions(folded_text, product.name)
            ]
        elif (
            isinstance(payload, BuildResult)
            and payload.receipt.outcome == "BUILT"
            and payload.receipt.build is not None
            and required
            and required[0].kind == "BUILD"
            and any(
                _mentions(folded_text, part.name)
                for part in payload.receipt.build.parts.values()
            )
        ):
            linked_refs = list(result.evidence_refs)
            builds.append(payload)
        if linked_refs:
            call_ids.append(record.call.call_id)
            refs.extend(linked_refs)
    if not refs or len(builds) > 1 or len(call_ids) > 20 or len(set(refs)) > 100:
        return None
    if excerpts and (
        len(excerpts) > MAX_EXCERPTS
        or any(
            span.strip(" \t\"'“”") not in {excerpt.quote for excerpt in excerpts}
            for span in _SENTENCES.split(text)
            if span.strip()
        )
    ):
        return None
    cleaned_text = text.strip()
    if not excerpts and len(cleaned_text) > 4000:
        return None
    return SubmitResults(
        results=[
            ResultSelection(
                task_index=0,
                text=cleaned_text,
                evidence_refs=list(dict.fromkeys(refs)),
                build_ref=builds[0].build_ref if len(builds) == 1 else None,
                supporting_tool_call_ids=list(dict.fromkeys(call_ids)),
                web_excerpts=excerpts,
                # Preserve valid consultation prose through the exact same
                # grounding, URL/ref sanitization, and publication gates as
                # structured submit_result. Omit for verbatim web excerpts so
                # canonical quote rendering does not duplicate the text.
                explanation=cleaned_text if not excerpts else None,
            )
        ]
    )


def grounded_submission_candidate(
    text: str,
    records: list[ToolRecord],
    context: ToolContext,
    *,
    missing_lookup: bool = False,
) -> FinalAnswerAction | None:
    """Limit inference to linked records. The graph still validates the full ledger."""
    try:
        current = project_current_tools(records, context)
        if (
            missing_lookup
            and len(current) == 1
            and all(task.kind == "ANSWER" for task in context.completion_requirements)
            and len(context.completion_requirements) <= 1
        ):
            record = current[0]
            result = record.result
            if (
                result
                and isinstance(result.result, ResearchResult)
                and result.constraints_revision == context.requirements.revision
                and is_negative_lookup_result(result)
            ):
                # Discard all model prose. The negative renderer uses only the
                # selected lookup's canonical subjects and retrieval status.
                return FinalAnswerAction(
                    outcome="INSUFFICIENT_EVIDENCE",
                    answer=AnswerCandidate(text="INSUFFICIENT_EVIDENCE"),
                    supporting_tool_call_ids=[record.call.call_id],
                )
        submission = normalize_plain_text_submission(
            text, current, context, context.completion_requirements
        )
        if submission is None:
            return None
        ids = submission.results[0].supporting_tool_call_ids
        return derive_final_action(
            submission, [record for record in current if record.call.call_id in ids]
        )
    except ValueError:
        return None
