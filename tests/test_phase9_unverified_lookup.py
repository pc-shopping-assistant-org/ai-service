"""R3: a lookup that returned products, none of which verifies the request, ends honestly.

Three states stay distinct: no results (empty lookup), results that verify nothing (server-derived,
this lookup only) and a product that does satisfy the request (never waived).
"""

from __future__ import annotations

import json

import pytest
import test_phase8c_replay as base
from test_progressive_disclosure import (
    ScriptedModel,
    Shop,
    answer_from,
    call,
    intents,
    product,
    run,
)

from ai_service.capabilities.assistant.react.contracts import CatalogResult
from ai_service.capabilities.assistant.react.evidence_requirements import (
    catalog_lookup_verifies_nothing,
)
from ai_service.capabilities.assistant.react.outcomes import validate_final_answer
from ai_service.capabilities.assistant.react.submissions import (
    ResultSelection,
    SubmitResults,
    derive_final_action,
)
from ai_service.capabilities.assistant.react.tools import project_current_tools

MESSAGE = "SSD Samsung NVMe 1TB dưới 3 triệu."


def _load(name: str):
    data = json.loads((base.FIXTURES / f"{name}.json").read_text())
    execution = base.FlexibleExecutionContext.model_validate(data["publication_context"])
    ctx = execution.context.model_copy(deep=True)
    required = list(execution.required) or [base.CompletionRequirement(kind="ANSWER")]
    ctx.completion_requirements = required
    ctx.task_message = ctx.task_message or data["message"]
    ctx.route = (
        base.route_projection(data["turn_route"], ctx.task_message, data["task_resolution"])
        if data["turn_route"]
        else None
    )
    transcript = project_current_tools(
        [base.ToolRecord.model_validate(item) for item in data["ledger"]], ctx
    )
    return ctx, required, transcript


def _negative(name: str):
    ctx, required, transcript = _load(name)
    lookup = next(
        e for e in transcript if isinstance(e.result.result, CatalogResult) and e.result.result.products
    )
    action = derive_final_action(
        SubmitResults(
            results=[
                ResultSelection(text="INSUFFICIENT_EVIDENCE", supporting_tool_call_ids=[lookup.call.call_id])
            ]
        ),
        transcript,
        context=ctx,
    )
    return validate_final_answer(
        action,
        [e.result for e in transcript if e.result],
        ctx,
        required,
        base.PCBuildApplicationService(),
        user_message=ctx.task_message,
        records=transcript,
    )


def test_a_lookup_whose_products_do_not_verify_the_request_ends_unresolved_and_scoped() -> None:
    answer = _negative("SSD")  # 980 PRO 2TB and PC bundles for "SSD Samsung NVMe 1TB"
    assert answer.status == "UNRESOLVED"
    assert answer.outcome == "INSUFFICIENT_EVIDENCE"
    assert all(task.status == "UNRESOLVED" for task in answer.task_outcomes)
    assert "chưa xác minh được" in answer.text
    assert "không có sản phẩm này" in answer.text and "Chưa thể kết luận" in answer.text
    assert answer.evidence_refs == []  # nothing cited as if it satisfied the request


@pytest.mark.parametrize("name", ["A", "C", "ASUS"])
def test_a_negative_is_refused_while_a_product_satisfies_the_request(name: str) -> None:
    # The server, not the model's claim, decides: these lookups hold verifiable products.
    ctx, _, transcript = _load(name)
    lookups = [e.result for e in transcript if isinstance(e.result.result, CatalogResult)]
    assert lookups
    assert not any(catalog_lookup_verifies_nothing(item, ctx, ctx.task_message) for item in lookups)
    with pytest.raises(ValueError, match="missing-data claim"):
        _negative(name)


def test_the_predicate_never_waives_an_empty_lookup_or_another_revision() -> None:
    ctx, _, transcript = _load("SSD")
    item = next(e.result for e in transcript if isinstance(e.result.result, CatalogResult))
    empty = item.model_copy(update={"result": item.result.model_copy(update={"products": []})})
    assert not catalog_lookup_verifies_nothing(empty, ctx, ctx.task_message)  # the empty path owns it
    stale = item.model_copy(update={"constraints_revision": item.constraints_revision + 1})
    assert not catalog_lookup_verifies_nothing(stale, ctx, ctx.task_message)


@pytest.mark.asyncio
async def test_a_stalled_turn_publishes_what_the_unverified_lookup_proves() -> None:
    other = product("Ổ cứng SSD Samsung 980 PRO 2TB PCIe NVMe", "catalog:ssd:2tb", capacity_gb=2000)
    model = ScriptedModel(
        call("shop", "search_catalog", {"query": "SSD Samsung NVMe 1TB"}),
        answer_from("catalog:ssd:2tb"),
        answer_from("catalog:ssd:2tb"),
        answer_from("catalog:ssd:2tb"),
        answer_from("catalog:ssd:2tb"),
    )
    result, _events, _ = await run(model, intents("SEARCH"), message=MESSAGE, products=Shop(other))
    assert result is not None
    answer = result["answer"]
    assert answer["outcome"] == "INSUFFICIENT_EVIDENCE"
    assert answer["status"] == "UNRESOLVED"
    assert answer["evidence_refs"] == []
    assert "chưa xác minh được" in answer["text"]


def test_several_unverified_lookups_of_one_task_end_honestly_together() -> None:
    ctx, required, transcript = _load("SSD")
    lookup = next(e for e in transcript if isinstance(e.result.result, CatalogResult))
    twin = lookup.model_copy(
        update={"call": lookup.call.model_copy(update={"call_id": "second-lookup"})}
    )
    twin = twin.model_copy(
        update={"result": lookup.result.model_copy(update={"tool_call_id": "second-lookup"})}
    )
    action = derive_final_action(
        SubmitResults(
            results=[
                ResultSelection(
                    text="INSUFFICIENT_EVIDENCE",
                    supporting_tool_call_ids=[lookup.call.call_id, "second-lookup"],
                )
            ]
        ),
        [*transcript, twin],
        context=ctx,
    )
    answer = validate_final_answer(
        action,
        [e.result for e in (*transcript, twin) if e.result],
        ctx,
        required,
        base.PCBuildApplicationService(),
        user_message=ctx.task_message,
        records=[*transcript, twin],
    )
    assert answer.status == "UNRESOLVED" and answer.outcome == "INSUFFICIENT_EVIDENCE"
