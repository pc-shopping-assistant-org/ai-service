"""Phase 6H: partial research must be answerable without a schema dead end.

Audit group C (S4-01/03/06/08, S7-07): research that read one subject but not another left the
model able to cite only the readable refs; the validator then demanded the uncovered subject and
`submit_result` had no way to state it. The runtime already knows which subjects are missing, so
selecting a partial research result also selects its call and the answer publishes as UNRESOLVED
with the missing subjects named. It never becomes COMPLETED.
"""

from __future__ import annotations

import pytest
from test_phase3_web_research_coverage import _ctx, _make_passage

from ai_service.application.ports.web_search import WebPageReadStatus
from ai_service.capabilities.assistant.react.contracts import (
    CompletionRequirement,
    ReadWebPageResult,
    ResearchResult,
    ResearchSearchStep,
    ResearchSection,
    RouteProjection,
    SearchWebItem,
    ToolCall,
    ToolContext,
    ToolName,
    ToolRecord,
    ToolResult,
)
from ai_service.capabilities.assistant.react.model_contracts import ResultInput
from ai_service.capabilities.assistant.react.outcomes import (
    AnswerValidationError,
    validate_final_answer,
)
from ai_service.capabilities.assistant.react.submissions import (
    ResultSelection,
    SubmitResults,
    derive_final_action,
    is_unresolved_lookup_result,
)
from ai_service.capabilities.assistant.react.tools import call_hash
from ai_service.capabilities.pc_builder.application.service import (
    PCBuildApplicationService,
)
from ai_service.capabilities.web_search.research_contracts import (
    HardwareResearchFocus,
    ResearchSourceStatus,
)
from ai_service.capabilities.web_search.source_policy import (
    OfficialSourceStatus,
    SourceTier,
)
from ai_service.infrastructure.providers.react_model import _compact_submission

MESSAGE = "So sánh hiệu năng RTX 5070 và RTX 4070 Super"
CTX = _ctx(MESSAGE).model_copy(update={"route": RouteProjection(intents=["HARDWARE"])})
QUOTE = "RTX 4070 Super averages 87 FPS at 1440p Ultra."


def _partial_record(ctx: ToolContext, *, missing: list[str]) -> tuple[ToolRecord, str]:
    digest = "a" * 64
    covered = [s for s in ("RTX 5070", "RTX 4070 Super") if s not in missing]
    ref = f"web:{digest}"
    url = "https://www.techpowerup.com/review/rtx-4070-super"
    page = ReadWebPageResult(
        url=url,
        final_url=url,
        title="RTX 4070 Super Review",
        status=WebPageReadStatus.READABLE,
        content=QUOTE,
        evidence_ref=ref,
        document_hash=digest,
        passages=[_make_passage(ref, url, digest, 1, QUOTE)],
        total_passages=1,
    )
    section = ResearchSection(
        subjects=["RTX 5070", "RTX 4070 Super"],
        focus=HardwareResearchFocus.PERFORMANCE.value,
        query="RTX 5070 vs RTX 4070 Super 1440p",
        status=ResearchSourceStatus.READABLE,
        official_source_status=OfficialSourceStatus.UNKNOWN,
        search_steps=[
            ResearchSearchStep(
                tier=SourceTier.INDEPENDENT_REVIEW,
                query="review",
                target_domains=["techpowerup.com"],
                status=ResearchSourceStatus.READABLE,
                result_urls=[url],
            )
        ],
        results=[SearchWebItem(title="4070S", url=url, snippet=QUOTE)],
        pages=[page],
        covered_subjects=covered,
        missing_subjects=missing,
        covered_tiers={subject: ["INDEPENDENT_REVIEW"] for subject in covered},
        page_subjects={ref: covered},
        page_tiers={ref: "INDEPENDENT_REVIEW"},
    )
    call = ToolCall(
        call_id="r1",
        name=ToolName.RESEARCH_HARDWARE,
        arguments={"subjects": ["RTX 5070", "RTX 4070 Super"], "query": "1440p"},
    )
    result = ToolResult(
        tool_call_id="r1",
        tool=ToolName.RESEARCH_HARDWARE,
        status="COMPLETED",
        input_hash=call_hash(call, ctx),
        constraints_revision=0,
        result=ResearchResult(
            tool=ToolName.RESEARCH_HARDWARE,
            sections=[section],
            source_policy_version="v1",
            source_policy_hash="2" * 64,
        ),
        evidence_refs=[ref],
    )
    return ToolRecord(call=call, result=result, origin_run_id=ctx.run_id, model_step=1), ref


def _publish(record: ToolRecord, selection: ResultSelection):
    ctx = CTX
    action = derive_final_action(SubmitResults(results=[selection]), [record], context=ctx)
    assert record.result is not None
    return action, validate_final_answer(
        action, [record.result], ctx, [CompletionRequirement(kind="ANSWER")],
        PCBuildApplicationService(),
    )


def test_partial_research_is_unresolved_lookup_not_negative():
    record, _ = _partial_record(CTX, missing=["RTX 5070"])
    assert record.result is not None
    assert is_unresolved_lookup_result(record.result)


def test_citing_only_the_readable_ref_publishes_unresolved_with_missing_subject():
    """Before 6H this was rejected 4x with 'No current evidence covers RTX 5070'."""
    record, ref = _partial_record(CTX, missing=["RTX 5070"])
    selection = ResultSelection(
        text="RTX 4070 Super đạt 87 FPS ở 1440p Ultra. Chưa có nguồn đọc được cho RTX 5070.",
        evidence_refs=[f"{ref}#p1"],
    )
    action, answer = _publish(record, selection)
    # The runtime attached the call it already knows; the model did not have to declare it.
    assert action.supporting_tool_call_ids == ["r1"]
    assert action.outcome == "ANSWERED"
    assert answer.status == "UNRESOLVED"
    assert answer.outcome == "INSUFFICIENT_EVIDENCE"
    assert answer.reason == "SOURCE_UNAVAILABLE"
    assert "RTX 5070" in answer.text
    assert all(task.status == "UNRESOLVED" for task in answer.task_outcomes)


def test_note_names_only_subjects_that_stay_missing():
    record, ref = _partial_record(CTX, missing=["RTX 5070"])
    selection = ResultSelection(text="RTX 4070 Super đạt 87 FPS.", evidence_refs=[f"{ref}#p1"])
    _, answer = _publish(record, selection)
    assert "Chưa có đủ nguồn bằng chứng đọc được cho: RTX 5070." in answer.text
    # The covered part is never reported as missing, and the web evidence is not called shop data.
    assert "cho: RTX 5070, RTX 4070 Super" not in answer.text
    assert "tại shop" not in answer.text
    assert answer.text.count("Chưa có đủ nguồn") == 1


def test_nothing_missing_attaches_no_call():
    record, ref = _partial_record(CTX, missing=[])
    selection = ResultSelection(
        text="RTX 4070 Super đạt 87 FPS ở 1440p Ultra.", evidence_refs=[f"{ref}#p1"]
    )
    action = derive_final_action(SubmitResults(results=[selection]), [record], context=CTX)
    assert action.supporting_tool_call_ids == []


def test_answer_without_any_source_for_the_missing_subject_is_never_completed():
    """Counter-test: claiming the missing subject's figures must not publish."""
    record, ref = _partial_record(CTX, missing=["RTX 5070"])
    selection = ResultSelection(
        text="RTX 5070 đạt 95 FPS còn RTX 4070 Super đạt 87 FPS ở 1440p Ultra.",
        evidence_refs=[f"{ref}#p1"],
    )
    try:
        _, answer = _publish(record, selection)
    except AnswerValidationError:
        return
    assert answer.status == "UNRESOLVED"


def test_cross_revision_partial_research_is_not_attached():
    record, ref = _partial_record(CTX, missing=["RTX 5070"])
    assert record.result is not None
    stale = record.result.model_copy(update={"constraints_revision": 3})
    stale_record = record.model_copy(update={"result": stale})
    selection = ResultSelection(text="RTX 4070 Super đạt 87 FPS.", evidence_refs=[f"{ref}#p1"])
    with pytest.raises(ValueError):
        _publish(stale_record, selection)


def _item_fields(records: list[ToolRecord]) -> dict[str, object]:
    wire = {"properties": {"results": {"items": ResultInput.model_json_schema()}}}
    _compact_submission(wire, records, CTX)
    return wire["properties"]["results"]["items"]["properties"]  # type: ignore[no-any-return]


def test_schema_keeps_calls_while_research_is_partial():
    partial, _ = _partial_record(CTX, missing=["RTX 5070"])
    complete, _ = _partial_record(CTX, missing=[])
    assert "calls" in _item_fields([partial])
    # Nothing unresolved and every result carries refs: the field is not offered (no extra tokens).
    assert "calls" not in _item_fields([complete])
