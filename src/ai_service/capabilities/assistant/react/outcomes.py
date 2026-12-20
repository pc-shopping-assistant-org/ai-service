"""V2 result completion. Negative tool outcomes never prove absent PC builds."""

from collections.abc import Sequence
from typing import Literal
from uuid import UUID

from pydantic import Field, StrictInt, model_validator

from ai_service.application.ports.web_search import WebFactStatus, WebPageReadStatus
from ai_service.capabilities.assistant.requirements.search_report import search_report
from ai_service.capabilities.assistant.stateful_contracts import (
    AnswerPresentationV1,
    Contract,
    Text,
)
from ai_service.capabilities.pc_builder.application.service import (
    PCBuildApplicationService,
)
from ai_service.capabilities.web_search.research_contracts import ResearchSourceStatus

from .actions import FinalAnswerAction, FinalOutcome, SubmissionReason
from .contracts import (
    BuildResult,
    CatalogResult,
    ComparisonResult,
    CompletionRequirement,
    DetailsResult,
    ReadWebPageResult,
    ResearchResult,
    SearchWebResult,
    ToolContext,
    ToolError,
    ToolName,
    ToolRecord,
    ToolResult,
    ValidatedAnswer,
    result_web_pages,
)
from .search_evidence import BuildSearchEvidence
from .submissions import (
    is_missing_comparison_result,
    is_negative_lookup_result,
    is_unavailable_tool_result,
    is_unresolved_lookup_result,
    only_other_models,
)
from .task_dependencies import check_task_dependencies

_WEB_RESEARCH_TOOLS = frozenset(
    {
        ToolName.RESEARCH_HARDWARE,
        ToolName.RESEARCH_COMPATIBILITY,
        ToolName.RESEARCH_WORKLOAD,
        ToolName.RESEARCH_DRIVER,
        ToolName.RESEARCH_PC_BUILD,
        ToolName.SEARCH_WEB,
        ToolName.READ_WEB_PAGE,
    }
)


def _is_failed_web_result(item: ToolResult) -> bool:
    if item.tool not in _WEB_RESEARCH_TOOLS:
        return False
    return is_negative_lookup_result(item) or is_unavailable_tool_result(item)


def _is_unresolved_web_result(item: ToolResult) -> bool:
    """Failed, or a partial research that left subjects uncovered (an answered part may cite it)."""
    return item.tool in _WEB_RESEARCH_TOOLS and is_unresolved_lookup_result(item)


def _is_partial_evidence_negative(
    action: FinalAnswerAction,
    ledger: Sequence[ToolResult],
    context: ToolContext,
) -> bool:
    if (
        action.outcome != "INSUFFICIENT_EVIDENCE"
        or not action.answer.evidence_refs
        or not action.supporting_tool_call_ids
    ):
        return False
    by_id = {item.tool_call_id: item for item in ledger}
    if not set(action.supporting_tool_call_ids) <= by_id.keys():
        return False
    return all(
        by_id[call_id].constraints_revision == context.requirements.revision
        and _is_failed_web_result(by_id[call_id])
        for call_id in action.supporting_tool_call_ids
    )


def _superseded_by_cited_web(
    failed_item: ToolResult,
    ledger: Sequence[ToolResult],
    cited_refs: set[str],
    revision: int,
) -> bool:
    """True when a failed research retry's subjects are already covered by a cited readable result."""
    if not cited_refs or not isinstance(failed_item.result, ResearchResult):
        return False
    needed = {
        " ".join(subj.casefold().split())
        for sec in failed_item.result.sections
        for subj in (
            sec.missing_subjects if sec.missing_subjects is not None else sec.subjects
        )
        if subj and subj.strip()
    }
    if not needed:
        return False
    covered: set[str] = set()
    for item in ledger:
        if (
            item.tool != failed_item.tool
            or item.status != "COMPLETED"
            or item.constraints_revision != revision
            or not isinstance(item.result, ResearchResult)
            or not cited_refs.intersection(item.evidence_refs)
        ):
            continue
        for sec in item.result.sections:
            if any(
                page.status == WebPageReadStatus.READABLE
                and page.evidence_ref in cited_refs
                for page in sec.pages
            ):
                for subj in sec.covered_subjects or sec.subjects:
                    if subj and subj.strip():
                        covered.add(" ".join(subj.casefold().split()))
    return needed <= covered


def _failed_research_limitation_note(items: Sequence[ToolResult]) -> str:
    subjects: list[str] = []
    for item in items:
        if isinstance(item.result, ResearchResult):
            for section in item.result.sections:
                for subj in (
                    section.missing_subjects
                    if section.missing_subjects is not None
                    else section.subjects
                ):
                    if subj not in subjects:
                        subjects.append(subj)
    if subjects:
        return (
            "Lưu ý: Hiện chưa truy xuất được nguồn web hoặc bài đánh giá độc lập cho: "
            + ", ".join(subjects)
            + ". Nội dung phía trên dựa trên dữ liệu đã xác minh tại shop."
        )
    return (
        "Lưu ý: Hiện chưa truy xuất được nguồn web hoặc bài đánh giá độc lập. "
        "Nội dung phía trên dựa trên dữ liệu đã xác minh tại shop."
    )

type AnswerReason = Literal[
    "NO_RESULTS",
    "PRODUCT_FOUND_BUT_SPEC_MISSING",
    "SOURCE_UNAVAILABLE",
    "DEPENDENCY_UNAVAILABLE",
    "SCOPED_EXHAUSTION",
    "INCOMPLETE_SEARCH",
    "FACT_UNKNOWN",
    "FACT_CONFLICT",
]


class InvalidTaskAnswer(ValueError):
    """Static failure plus trusted task indices; no model/adapter exception prose."""

    def __init__(self, task_indices: list[int], *, detail: "AnswerValidationError | None" = None):
        super().__init__("Invalid registered task answer")
        self.task_indices = task_indices
        self.detail = detail


type ValidationRepairCode = Literal[
    "INVALID_ACTION",
    "MISSING_EVIDENCE",
    "TASK_INCOMPLETE",
    "SEARCH_PROOF_REQUIRED",
]


class AnswerValidationError(ValueError):
    """Static final-answer validation failure with structured repair metadata."""

    def __init__(
        self,
        message: str,
        *,
        repair_code: ValidationRepairCode = "TASK_INCOMPLETE",
        missing_fields: Sequence[str] = (),
        reason: SubmissionReason | None = None,
    ) -> None:
        super().__init__(message)
        self.repair_code = repair_code
        self.missing_fields = list(missing_fields)
        self.reason = reason


class TaskOutcome(Contract):
    task: CompletionRequirement
    status: Literal["COMPLETED", "UNRESOLVED"]
    outcome: FinalOutcome | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    reason: AnswerReason | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class FlexibleAnswer(Contract):
    schema_version: StrictInt = Field(default=2, ge=2, le=2)
    text: Text
    presentation: AnswerPresentationV1 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    status: Literal["COMPLETED", "UNRESOLVED"]
    outcome: Literal[
        "ANSWERED",
        "BUILT",
        "INSUFFICIENT_EVIDENCE",
        "DEPENDENCY_UNAVAILABLE",
        "INFEASIBLE",
        "SEARCH_INCOMPLETE",
        "MULTI_TASK",
    ]
    reason: AnswerReason | None = None
    evidence_refs: list[Text] = Field(default_factory=list, max_length=100)
    supporting_tool_call_ids: list[Text] = Field(default_factory=list, max_length=20)
    build_ref: UUID | None = None
    task_outcomes: list[TaskOutcome] = Field(min_length=1, max_length=8)
    search_evidence: BuildSearchEvidence | None = None

    @model_validator(mode="after")
    def completion_consistency(self) -> "FlexibleAnswer":
        completed = all(task.status == "COMPLETED" for task in self.task_outcomes)
        if completed != (self.status == "COMPLETED"):
            raise ValueError("Answer status must reflect trusted task completion")
        negative = self.outcome in {"INSUFFICIENT_EVIDENCE", "DEPENDENCY_UNAVAILABLE"}
        if self.outcome == "MULTI_TASK":
            if (
                len(self.task_outcomes) < 2
                or self.reason is not None
                or any(row.outcome is None for row in self.task_outcomes)
            ):
                raise ValueError(
                    "Multi-task answer requires individual validated outcomes"
                )
            if bool(self.build_ref) != any(
                row.outcome == "BUILT" for row in self.task_outcomes
            ):
                raise ValueError(
                    "Multi-task build reference must match a completed build outcome"
                )
            searched = [
                row
                for row in self.task_outcomes
                if row.outcome in {"INFEASIBLE", "SEARCH_INCOMPLETE"}
            ]
            if bool(searched) != bool(self.search_evidence) or any(
                row.task.kind != "BUILD"
                or self.search_evidence is None
                or row.outcome != self.search_evidence.outcome
                or row.status
                != ("COMPLETED" if row.outcome == "INFEASIBLE" else "UNRESOLVED")
                for row in searched
            ):
                raise ValueError(
                    "Multi-task search outcome lacks matching scoped evidence"
                )
            return self
        if self.outcome in {"INFEASIBLE", "SEARCH_INCOMPLETE"}:
            if (
                self.search_evidence is None
                or self.search_evidence.outcome != self.outcome
                or self.build_ref is not None
            ):
                raise ValueError(
                    "Search answer requires matching scoped execution evidence"
                )
            expected_reason = (
                "SCOPED_EXHAUSTION"
                if self.outcome == "INFEASIBLE"
                else "INCOMPLETE_SEARCH"
            )
            if self.reason != expected_reason:
                raise ValueError("Search answer reason does not match outcome")
            for task in self.task_outcomes:
                expected = (
                    "COMPLETED"
                    if task.task.kind == "BUILD" and self.outcome == "INFEASIBLE"
                    else "UNRESOLVED"
                )
                if task.status != expected:
                    raise ValueError(
                        "Search answer cannot complete unrelated or incomplete tasks"
                    )
        elif self.search_evidence is not None:
            raise ValueError("Non-search answer cannot carry no-solution evidence")
        elif negative:
            if completed or self.reason is None or self.build_ref is not None:
                raise ValueError(
                    "Negative data outcome cannot complete tasks or claim a build"
                )
        elif not completed or self.reason is not None:
            raise ValueError("Successful answer requires completed tasks")
        return self


def completed_answer(
    answer: ValidatedAnswer,
    required: list[CompletionRequirement],
) -> FlexibleAnswer:
    answer = ValidatedAnswer.model_validate(answer.model_dump())
    if answer.status != "COMPLETED":
        raise ValueError("Clarification is not a completed final answer")
    return FlexibleAnswer(
        text=answer.text,
        presentation=answer.presentation,
        status="COMPLETED",
        outcome="BUILT"
        if (answer.build_ref and any(task.kind == "BUILD" for task in required))
        else "ANSWERED",
        evidence_refs=answer.evidence_refs,
        build_ref=answer.build_ref,
        task_outcomes=[TaskOutcome(task=task, status="COMPLETED") for task in required],
    )


def _verified_comparisons(ledger: list[ToolResult], context: ToolContext) -> list[ComparisonResult]:
    return [
        item.result for item in ledger
        if item.status == "COMPLETED"
        and item.constraints_revision == context.requirements.revision
        and isinstance(item.result, ComparisonResult)
        and all(p.evidence_ref in item.evidence_refs for p in item.result.products)
    ]


def validate_negative_answer(
    action: FinalAnswerAction,
    ledger: list[ToolResult],
    context: ToolContext,
    required: list[CompletionRequirement],
) -> FlexibleAnswer:
    """Validate only actual unavailable/empty results, not claims in free prose.

    Caller first verifies context hashes against immutable call/result pairs.
    This is an unresolved response, not successful completion of BUILD/COMPARE.
    Missing facts need canonical UNKNOWN/CONFLICT references; general readable
    prose does not certify absence. Optimizer reports use a separate boundary.
    """
    from .evidence_requirements import catalog_lookup_verifies_nothing

    action = FinalAnswerAction.model_validate(action.model_dump())
    context = ToolContext.model_validate(context.model_dump())
    ledger = [ToolResult.model_validate(item.model_dump()) for item in ledger]
    tasks = [
        CompletionRequirement.model_validate(task.model_dump()) for task in required
    ]
    ids = action.supporting_tool_call_ids
    by_id = {item.tool_call_id: item for item in ledger}
    if (
        not tasks
        or not ids
        or len(ids) != len(set(ids))
        or len(by_id) != len(ledger)
        or not set(ids) <= by_id.keys()
        or action.answer.build_ref is not None
        or action.answer.web_excerpts
        or action.answer.review is not None
        or action.answer.clarification_fields
    ):
        raise ValueError("Negative answer requires exact canonical tool outcomes")
    selected = [by_id[identifier] for identifier in ids]
    if any(
        item.constraints_revision != context.requirements.revision for item in selected
    ):
        raise ValueError("Negative answer uses stale requirements")
    if any(task.kind == "BUILD" for task in tasks) and any(
        item.status == "COMPLETED"
        and item.constraints_revision == context.requirements.revision
        and isinstance(item.result, BuildResult)
        and item.result.receipt.outcome == "BUILT"
        for item in ledger
    ):
        raise AnswerValidationError(
            "A completed build cannot be discarded by a negative lookup; submit the build alongside any unresolved lookup.",
            reason=SubmissionReason.BUILD_REF,
            repair_code="TASK_INCOMPLETE",
            missing_fields=["submit_result.build_ref"],
        )
    for task in tasks:
        if task.kind == "COMPARE" and any(
            {p.product_id for p in comparison.products} == set(task.product_ids)
            for comparison in _verified_comparisons(ledger, context)
        ):
            raise AnswerValidationError(
                "A verified comparison cannot be discarded by a negative lookup",
                missing_fields=["submit_result.refs"],
                reason=SubmissionReason.COMPARISON,
            )
    if action.answer.evidence_refs:
        from .tools import validate_answer

        refs = set(action.answer.evidence_refs)
        statuses: list[WebFactStatus] = []
        found: set[str] = set()
        for item in selected:
            if action.outcome != "INSUFFICIENT_EVIDENCE" or item.status != "COMPLETED":
                raise ValueError("Missing fact requires a completed structured page")
            facts = [
                fact
                for page in result_web_pages(item.result)
                if page.status == WebPageReadStatus.READABLE
                for fact in page.facts
                if fact.evidence_ref in refs
            ]
            if not facts or any(
                fact.fact.fact_status == WebFactStatus.SUPPORTED for fact in facts
            ):
                raise ValueError("Missing fact requires canonical UNKNOWN/CONFLICT")
            statuses.extend(fact.fact.fact_status for fact in facts)
            found.update(fact.evidence_ref for fact in facts)
        if found != refs:
            raise ValueError("Unknown missing-fact reference")
        # Reuse the grounded fact/citation renderer, not LLM prose. Its local ANSWER
        # rendering check does not complete any of the actual requested tasks.
        rendered = validate_answer(
            action.answer, selected, context, [CompletionRequirement(kind="ANSWER")]
        )
        return FlexibleAnswer(
            text=rendered.text + "\n\nChưa đủ bằng chứng để hoàn thành yêu cầu.",
            status="UNRESOLVED",
            outcome="INSUFFICIENT_EVIDENCE",
            reason="FACT_CONFLICT"
            if WebFactStatus.CONFLICT in statuses
            else "FACT_UNKNOWN",
            evidence_refs=action.answer.evidence_refs,
            supporting_tool_call_ids=ids,
            task_outcomes=[
                TaskOutcome(task=task, status="UNRESOLVED") for task in tasks
            ],
        )
    if action.outcome == "DEPENDENCY_UNAVAILABLE":
        if not all(
            (
                item.status == "FAILED"
                and item.error
                in {
                    ToolError.CATALOG_UNAVAILABLE,
                    ToolError.WEB_SEARCH_UNAVAILABLE,
                }
            )
            or (
                isinstance(item.result, ResearchResult)
                and all(
                    section.status == ResearchSourceStatus.UNAVAILABLE
                    for section in item.result.sections
                )
            )
            for item in selected
        ):
            raise ValueError("Dependency failure requires actual adapter failure")
        reason: AnswerReason = "DEPENDENCY_UNAVAILABLE"
        text = "Nguồn dữ liệu hiện không khả dụng. Yêu cầu chưa hoàn thành; vui lòng thử lại sau."
    elif action.outcome == "INSUFFICIENT_EVIDENCE":
        reasons = []
        for item in selected:
            payload = item.result
            if is_missing_comparison_result(item):
                reasons.append("NO_RESULTS")
                continue
            if item.status != "COMPLETED":
                raise ValueError("Insufficient evidence requires a typed data outcome")
            if (isinstance(payload, CatalogResult) and not payload.products) or (
                isinstance(payload, SearchWebResult) and not payload.results
            ):
                reasons.append("NO_RESULTS")
            elif (
                len(tasks) == 1 and tasks[0].kind == "ANSWER" and not tasks[0].product_ids
                and len(selected) == 1 and only_other_models(context.task_message or "", payload)
            ):
                reasons.append("FACT_UNKNOWN")
            elif (
                isinstance(payload, ReadWebPageResult)
                and payload.status != WebPageReadStatus.READABLE
            ):
                reasons.append("SOURCE_UNAVAILABLE")
            elif isinstance(payload, ResearchResult) and all(
                section.status != ResearchSourceStatus.READABLE
                for section in payload.sections
            ):
                reasons.append(
                    "NO_RESULTS"
                    if all(
                        section.status == ResearchSourceStatus.NO_RESULTS
                        for section in payload.sections
                    )
                    else "SOURCE_UNAVAILABLE"
                )
            elif (
                len(tasks) == 1 and tasks[0].kind == "ANSWER" and not tasks[0].product_ids
                and len(selected) == 1
                and catalog_lookup_verifies_nothing(item, context, context.task_message or "")
            ):
                # Typed, server-derived: the products this lookup returned do not verify the
                # request. Honest about this lookup only; it never says the shop has none.
                reasons.append("LOOKUP_UNVERIFIED")
            else:
                raise ValueError("Tool result does not support the missing-data claim")
        reason = (
            "FACT_UNKNOWN" if "FACT_UNKNOWN" in reasons or "LOOKUP_UNVERIFIED" in reasons
            else "SOURCE_UNAVAILABLE" if "SOURCE_UNAVAILABLE" in reasons
            else "NO_RESULTS"
        )
        text = (
            "Trong các kết quả đã tra cứu, chưa xác minh được sản phẩm phù hợp với yêu cầu. "
            "Chưa thể kết luận cửa hàng không có sản phẩm này; bạn có thể bổ sung hoặc "
            "nới điều kiện để mình tra cứu lại."
            if "LOOKUP_UNVERIFIED" in reasons and "FACT_UNKNOWN" not in reasons
            else "Lượt tìm kiếm trả về model khác. Chưa đủ dữ liệu để xác nhận đúng sản phẩm yêu cầu."
            if reason == "FACT_UNKNOWN"
            else "Chưa đọc được nội dung nguồn đã chọn. Yêu cầu chưa hoàn thành."
            if reason == "SOURCE_UNAVAILABLE"
            else "Chưa xác định được đủ sản phẩm trong catalog để hoàn thành so sánh."
            if all(is_missing_comparison_result(item) for item in selected)
            else "Lượt tìm kiếm đã chọn không trả kết quả. Chưa đủ dữ liệu để hoàn thành yêu cầu."
        )
        sections = [
            section
            for item in selected
            if isinstance(item.result, ResearchResult)
            for section in item.result.sections
        ]
        if sections and all(
            section.status == ResearchSourceStatus.UNAVAILABLE for section in sections
        ):
            # Every source was unreachable, not unreadable: say so (a retry may help).
            text = _WEB_SOURCES_UNAVAILABLE
        elif any(section.status == ResearchSourceStatus.UNAVAILABLE for section in sections):
            text += "\n" + _WEB_SOURCES_UNAVAILABLE
    else:
        raise ValueError("Tool data failure is not optimizer search evidence")
    for item in selected:
        if isinstance(item.result, ResearchResult):
            if any(
                section.status == ResearchSourceStatus.SOURCE_UNRESOLVED
                for section in item.result.sections
            ):
                text += "\nChưa xác định được nguồn chính thức; cần bổ sung hãng hoặc model đầy đủ."
            text += "\n" + "\n".join(
                f"- {', '.join(section.subjects)}: {_section_state(section.status)}."
                for section in item.result.sections
            )
    return FlexibleAnswer(
        text=text,
        status="UNRESOLVED",
        outcome=action.outcome,
        reason=reason,
        supporting_tool_call_ids=ids,
        task_outcomes=[TaskOutcome(task=task, status="UNRESOLVED") for task in tasks],
    )


_WEB_SOURCES_UNAVAILABLE = (
    "Nguồn tra cứu web hiện không khả dụng. Yêu cầu chưa hoàn thành; vui lòng thử lại sau."
)


def _section_state(status: ResearchSourceStatus) -> str:
    """User-facing state of one research section; other states keep their stable key."""
    return (
        "nguồn web không khả dụng"
        if status == ResearchSourceStatus.UNAVAILABLE
        else status.value
    )


def validate_search_answer(
    action: FinalAnswerAction,
    ledger: list[ToolResult],
    context: ToolContext,
    required: list[CompletionRequirement],
    service: PCBuildApplicationService,
) -> FlexibleAnswer:
    """Re-derive the selected report; prose/legacy receipt outcome is never proof."""
    action = FinalAnswerAction.model_validate(action.model_dump())
    context = ToolContext.model_validate(context.model_dump())
    tasks = [
        CompletionRequirement.model_validate(task.model_dump()) for task in required
    ]
    ledger = [ToolResult.model_validate(item.model_dump()) for item in ledger]
    if (
        action.outcome not in {"INFEASIBLE", "SEARCH_INCOMPLETE"}
        or len(action.supporting_tool_call_ids) != 1
        or not any(task.kind == "BUILD" for task in tasks)
        or action.answer.build_ref is not None
        or action.answer.web_excerpts
        or action.answer.review is not None
        or len({item.tool_call_id for item in ledger}) != len(ledger)
    ):
        raise ValueError(
            "Search answer requires one canonical optimizer outcome and BUILD task"
        )
    selected = next(
        (
            item
            for item in ledger
            if item.tool_call_id == action.supporting_tool_call_ids[0]
        ),
        None,
    )
    if (
        selected is None
        or selected.status != "COMPLETED"
        or not isinstance(selected.result, BuildResult)
    ):
        raise ValueError("Missing completed optimizer outcome")
    if selected.constraints_revision != context.requirements.revision or any(
        task.kind == "BUILD"
        and task.constraints_revision != context.requirements.revision
        for task in tasks
    ):
        raise ValueError("Search outcome/task is stale")
    if not set(action.answer.evidence_refs) <= set(selected.evidence_refs):
        raise ValueError("Search answer cites unrelated evidence")
    payload = selected.result
    keep_ids = (
        {
            part.variant_id
            for part in context.saved_build.snapshot.parts
            if part.variant_id is not None
        }
        if context.saved_build is not None
        else set()
    )
    report = search_report(
        context.requirements,
        context.catalog,
        service,
        payload.receipt,
        build_ref=payload.build_ref,
        preferred_variant_ids=keep_ids or None,
    )
    if (
        report is None
        or payload.search_evidence != report
        or report.outcome != action.outcome
    ):
        raise ValueError(
            "Search report is missing, changed or does not support requested outcome"
        )
    proven = report.outcome == "INFEASIBLE"
    task_outcomes = [
        TaskOutcome(
            task=task,
            status="COMPLETED" if proven and task.kind == "BUILD" else "UNRESOLVED",
        )
        for task in tasks
    ]
    completed = all(task.status == "COMPLETED" for task in task_outcomes)
    text = (
        "Trong tập ứng viên đã cung cấp, không có cấu hình thỏa ngân sách và các ràng buộc được hỗ trợ. Kết luận không áp dụng cho toàn catalog hoặc các linh kiện ngoài tập này."
        if proven
        else "Chưa tìm được cấu hình trong tập ứng viên đã cung cấp. Dữ liệu hoặc phạm vi tìm kiếm chưa đủ để kết luận vô nghiệm."
    )
    if not completed:
        trace = payload.receipt.search_trace
        if trace and trace.metadata_rejections:
            text += " Catalog còn thiếu thông số tương thích hoặc công suất; cần bổ sung dữ liệu trước khi kết luận về ngân sách."
        if trace and trace.scoring_rejections:
            text += " Chưa đủ dữ liệu chấm điểm để xếp hạng cấu hình."
        text += " Yêu cầu chưa hoàn thành đầy đủ."
    return FlexibleAnswer(
        text=text,
        status="COMPLETED" if completed else "UNRESOLVED",
        outcome=action.outcome,
        reason="SCOPED_EXHAUSTION" if proven else "INCOMPLETE_SEARCH",
        evidence_refs=selected.evidence_refs,
        supporting_tool_call_ids=action.supporting_tool_call_ids,
        task_outcomes=task_outcomes,
        search_evidence=report,
    )


def validate_final_answer(
    action: FinalAnswerAction,
    ledger: list[ToolResult],
    context: ToolContext,
    required: list[CompletionRequirement],
    service: PCBuildApplicationService,
    *,
    user_message: str | None = None,
    records: Sequence[ToolRecord] | None = None,
) -> FlexibleAnswer:
    """Canonical final-action policy shared by graph and publication preparation."""
    from .evidence_requirements import (
        catalog_lookup_verifies_nothing,
        needs_catalog,
        require_evidence,
    )

    if user_message:
        context = context.model_copy(update={"task_message": user_message})
    result = _validate_outcome(action, ledger, context, required, service)
    answered = [part for part in action.task_answers if part.outcome in {"ANSWERED", "BUILT"}]
    candidates = [part.answer for part in answered] if action.task_answers else [action.answer]
    candidate_tasks = [part.task_index for part in answered] if action.task_answers else None
    unresolved: list[ToolRecord | ToolResult] = []
    seen_unresolved_ids: set[str] = set()
    by_id = {item.tool_call_id: item for item in ledger}
    records_by_id = {row.call.call_id: row for row in (records or ())}

    def _add_unresolved(item: ToolResult | None) -> None:
        if item is not None and item.tool_call_id not in seen_unresolved_ids:
            seen_unresolved_ids.add(item.tool_call_id)
            unresolved.append(records_by_id.get(item.tool_call_id, item))
    # Evaluate catalog coverage across the whole answer. A separate unresolved
    # research part need not repeat the successful comparison's references.
    outcomes = {action.outcome, *(part.outcome for part in action.task_answers)}
    if result.status == "UNRESOLVED" and outcomes.intersection(
        {"INSUFFICIENT_EVIDENCE", "DEPENDENCY_UNAVAILABLE"}
    ):
        comparisons = _verified_comparisons(ledger, context)
        if comparisons and not any(
            all(p.evidence_ref in result.evidence_refs for p in comparison.products)
            for comparison in comparisons
        ):
            raise AnswerValidationError(
                "A negative lookup cannot discard a verified comparison",
                missing_fields=["submit_result.refs"],
                reason=SubmissionReason.COMPARISON,
            )
    if result.status == "UNRESOLVED" and any(
        call_id in by_id and _is_failed_web_result(by_id[call_id])
        for call_id in result.supporting_tool_call_ids
    ):
        catalog_required = needs_catalog(context.task_message or "", context) or any(
            task.kind == "COMPARE" for task in required
        )
        catalog_refs = {
            ref for item in ledger
            if item.status == "COMPLETED"
            and item.constraints_revision == context.requirements.revision
            and (isinstance(item.result, ComparisonResult) or (
                catalog_required and isinstance(item.result, (CatalogResult, DetailsResult))
            ))
            for ref in item.evidence_refs
        }
        if catalog_refs and catalog_refs.isdisjoint(result.evidence_refs):
            raise AnswerValidationError(
                "Verified catalog evidence omitted from partial answer",
                missing_fields=["submit_result.refs"],
                reason=SubmissionReason.CATALOG,
            )
    partial_negative = _is_partial_evidence_negative(action, ledger, context)
    if action.task_answers:
        for part in action.task_answers:
            if part.outcome in {"INSUFFICIENT_EVIDENCE", "DEPENDENCY_UNAVAILABLE"}:
                for call_id in part.supporting_tool_call_ids:
                    item = by_id.get(call_id)
                    if item is not None and (
                        is_negative_lookup_result(item)
                        or is_unavailable_tool_result(item)
                        or catalog_lookup_verifies_nothing(
                            item, context, context.task_message or ""
                        )
                    ):
                        _add_unresolved(item)
            elif part.outcome in {"ANSWERED", "BUILT"}:
                for call_id in part.supporting_tool_call_ids:
                    item = by_id.get(call_id)
                    if item is not None and _is_unresolved_web_result(item):
                        _add_unresolved(item)
    elif (
        action.outcome in {"ANSWERED", "BUILT"} or partial_negative
    ) and action.supporting_tool_call_ids:
        for call_id in action.supporting_tool_call_ids:
            item = by_id.get(call_id)
            if item is not None and (
                _is_failed_web_result(item)
                or (action.outcome in {"ANSWERED", "BUILT"} and _is_unresolved_web_result(item))
            ):
                _add_unresolved(item)
    if candidates and (
        result.status == "COMPLETED"
        or action.task_answers
        or result.reason == "PRODUCT_FOUND_BUT_SPEC_MISSING"
        or (
            result.reason == "SOURCE_UNAVAILABLE"
            and (action.outcome in {"ANSWERED", "BUILT"} or partial_negative)
        )
    ):
        require_evidence(
            context.task_message or "", context, ledger, candidates,
            allow_missing_specs=result.reason == "PRODUCT_FOUND_BUT_SPEC_MISSING",
            unresolved=unresolved or None,
            answer_tasks=candidate_tasks,
            tasks=required,
        )
    return result


def _validate_outcome(
    action: FinalAnswerAction,
    ledger: list[ToolResult],
    context: ToolContext,
    required: list[CompletionRequirement],
    service: PCBuildApplicationService,
) -> FlexibleAnswer:
    from .tools import validate_answer

    action = FinalAnswerAction.model_validate(action.model_dump())
    ledger = [ToolResult.model_validate(item.model_dump()) for item in ledger]
    context = ToolContext.model_validate(context.model_dump())
    if action.outcome == "MULTI_TASK":
        return validate_task_answers(action, ledger, context, required, service)
    if action.outcome in {"INFEASIBLE", "SEARCH_INCOMPLETE"}:
        return validate_search_answer(action, ledger, context, required, service)
    if action.outcome in {"INSUFFICIENT_EVIDENCE", "DEPENDENCY_UNAVAILABLE"} and not _is_partial_evidence_negative(
        action, ledger, context
    ):
        return validate_negative_answer(action, ledger, context, required)
    selected = set(action.answer.evidence_refs)
    if any(
        fact.evidence_ref in selected
        and fact.fact.fact_status != WebFactStatus.SUPPORTED
        for item in ledger
        for page in result_web_pages(item.result)
        for fact in page.facts
    ):
        raise AnswerValidationError(
            "Unknown/conflicting fact requires unresolved insufficient evidence",
            repair_code="MISSING_EVIDENCE",
            missing_fields=["submit_result.calls"],
        )
    if any(
        isinstance(item.result, BuildResult)
        and item.result.receipt.outcome != "BUILT"
        and selected.intersection(item.evidence_refs)
        for item in ledger
    ):
        raise AnswerValidationError(
            "No-solution receipt requires scoped search validation",
            repair_code="SEARCH_PROOF_REQUIRED",
            missing_fields=["supporting_tool_call_ids", "search_evidence"],
        )
    if action.outcome == "BUILT" and action.answer.build_ref is None:
        raise AnswerValidationError(
            "Built answer requires an optimizer build reference",
            reason=SubmissionReason.BUILD_REF,
            repair_code="MISSING_EVIDENCE",
            missing_fields=["submit_result.build_ref"],
        )
    validated = validate_answer(action.answer, ledger, context, required)
    by_id = {item.tool_call_id: item for item in ledger}
    cited_refs = set(validated.evidence_refs)
    failed_web_calls = [
        by_id[call_id]
        for call_id in action.supporting_tool_call_ids
        if call_id in by_id
        and by_id[call_id].constraints_revision == context.requirements.revision
        and _is_failed_web_result(by_id[call_id])
        and not _superseded_by_cited_web(
            by_id[call_id], ledger, cited_refs, context.requirements.revision
        )
    ]
    if validated.build_ref is not None and (failed_web_calls or validated.partial_research):
        from .evidence_requirements import evidence_needs

        has_web_obligation = (
            validated.partial_research
            or any(task.kind != "BUILD" for task in required)
            or any(
                bool(need.tools & _WEB_RESEARCH_TOOLS)
                for need in evidence_needs(context.task_message or "", context)
            )
        )
        if has_web_obligation:
            raise AnswerValidationError(
                "Completed build and unresolved web research must be submitted as separate results",
                repair_code="TASK_INCOMPLETE",
                missing_fields=[
                    (
                        "submit_result.results: submit the completed build (build_ref) as one result "
                        "and the unresolved research (calls) as a separate result"
                    )
                ],
            )
        # Exploratory failed web call on a pure BUILD turn does not invalidate or taint the build.
        failed_web_calls = []
    if failed_web_calls:
        note = _failed_research_limitation_note(failed_web_calls)
        text = validated.text if note in validated.text else f"{validated.text}\n\n{note}"
        validated = validated.model_copy(update={"text": text})
    if validated.missing_specs or validated.partial_research or failed_web_calls:
        return FlexibleAnswer(
            text=validated.text,
            status="UNRESOLVED",
            outcome="INSUFFICIENT_EVIDENCE",
            reason="PRODUCT_FOUND_BUT_SPEC_MISSING" if validated.missing_specs else "SOURCE_UNAVAILABLE",
            evidence_refs=validated.evidence_refs,
            supporting_tool_call_ids=action.supporting_tool_call_ids,
            task_outcomes=[TaskOutcome(task=task, status="UNRESOLVED") for task in required],
        )
    return completed_answer(validated, required)


def validate_task_answers(
    action: FinalAnswerAction,
    ledger: list[ToolResult],
    context: ToolContext,
    required: list[CompletionRequirement],
    service: PCBuildApplicationService,
) -> FlexibleAnswer:
    """Aggregate independently proven task results; model cannot supply task kinds/statuses."""
    tasks = [
        CompletionRequirement.model_validate(task.model_dump()) for task in required
    ]
    parts = {part.task_index: part for part in action.task_answers}
    if (
        len(tasks) < 2
        or len(parts) != len(action.task_answers)
        or set(parts) != set(range(len(tasks)))
    ):
        raise InvalidTaskAnswer(
            [
                index
                for index in range(len(tasks))
                if sum(part.task_index == index for part in action.task_answers) != 1
            ]
        )
    answers = []
    for index, task in enumerate(tasks):
        part = parts[index]
        task_context = context
        if (
            context.requested_tasks is not None
            and len(context.requested_tasks.tasks) == len(tasks)
            and context.requested_tasks.tasks[index].kind == task.kind
            and context.requested_tasks.tasks[index].quote
        ):
            task_context = context.model_copy(
                update={
                    "task_message": context.requested_tasks.tasks[index].quote
                }
            )
        if context.route is not None:
            # The task sees only the route facts that were anchored inside its own clause.
            task_context = task_context.model_copy(
                update={"route": context.route.for_task(index)}
            )
        try:
            if part.outcome == "BUILT" and task.kind != "BUILD":
                raise ValueError(
                    "BUILT candidate must target the registered BUILD task"
                )
            single = FinalAnswerAction(**part.model_dump(exclude={"task_index"}))
            result = _validate_outcome(single, ledger, task_context, [task], service)
            if result.outcome != part.outcome and result.reason not in {
                "PRODUCT_FOUND_BUT_SPEC_MISSING",
                "SOURCE_UNAVAILABLE",
            }:
                raise ValueError("Task outcome differs from the proven result")
        except AnswerValidationError as exc:
            raise InvalidTaskAnswer([index], detail=exc if exc.reason else None) from exc
        except ValueError as exc:
            raise InvalidTaskAnswer([index]) from exc
        answers.append(result)
    findings = check_task_dependencies(context.task_dependencies, tasks, answers, ledger)
    if contradictions := [f for f in findings if f.kind == "CONTRADICTORY"]:
        raise InvalidTaskAnswer(
            sorted({f.task_index for f in contradictions}),
            detail=AnswerValidationError(
                "Task output conflicts with the task it uses",
                repair_code="TASK_INCOMPLETE",
                missing_fields=["submit_result.refs"],
                reason=contradictions[0].reason,
            ),
        )
    # A dependent task cannot stay COMPLETED on top of a source without usable evidence.
    dependency_unavailable = {
        f.task_index for f in findings if f.kind == "MISSING_EVIDENCE"
    }
    builds = {answer.build_ref for answer in answers if answer.build_ref is not None}
    reports = [answer.search_evidence for answer in answers if answer.search_evidence]
    if len(builds) > 1 or any(report != reports[0] for report in reports):
        raise ValueError("Multi-task result has conflicting build/search snapshots")
    return FlexibleAnswer(
        outcome="MULTI_TASK",
        status="COMPLETED"
        if all(answer.status == "COMPLETED" for answer in answers)
        and not dependency_unavailable
        else "UNRESOLVED",
        text="\n\n".join(
            f"{index + 1}. {tasks[index].kind}\n{answer.text}"
            for index, answer in enumerate(answers)
        ),
        evidence_refs=list(
            dict.fromkeys(ref for answer in answers for ref in answer.evidence_refs)
        ),
        supporting_tool_call_ids=list(
            dict.fromkeys(
                ref for answer in answers for ref in answer.supporting_tool_call_ids
            )
        ),
        build_ref=next(iter(builds), None),
        search_evidence=reports[0] if reports else None,
        task_outcomes=[
            TaskOutcome(
                task=tasks[index],
                status="UNRESOLVED",
                outcome="DEPENDENCY_UNAVAILABLE",
                reason="DEPENDENCY_UNAVAILABLE",
            )
            if index in dependency_unavailable
            else TaskOutcome(
                task=tasks[index],
                status=answer.status,
                outcome="INSUFFICIENT_EVIDENCE"
                if answer.reason
                in {"PRODUCT_FOUND_BUT_SPEC_MISSING", "SOURCE_UNAVAILABLE"}
                else parts[index].outcome,
                reason=answer.reason,
            )
            for index, answer in enumerate(answers)
        ],
    )
