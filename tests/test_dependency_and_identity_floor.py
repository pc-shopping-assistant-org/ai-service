"""Review dependencies, component identity and continuation offers (static-traced, unrun)."""

import pytest
from test_pending_relation import pending_graph, stored
from test_route_coverage import with_route
from test_task_dependencies import TASKS, answer, completed, product
from test_turn_evidence import source

from ai_service.capabilities.assistant.react.action_policy import (
    RequestIntent,
    TurnRoute,
)
from ai_service.capabilities.assistant.react.contracts import (
    AnswerCandidate,
    CatalogResult,
    ReadWebPageResult,
    ToolName,
)
from ai_service.capabilities.assistant.react.evidence_requirements import (
    evidence_needs,
    require_evidence,
)
from ai_service.capabilities.assistant.react.outcomes import AnswerValidationError
from ai_service.capabilities.assistant.react.task_dependencies import (
    check_task_dependencies,
)


def review(ref: str, title: str):
    page = ReadWebPageResult(
        url="https://example.org/r", final_url="https://example.org/r",
        content=title, title=title, status="READABLE", evidence_ref=ref,
    )
    return completed(f"review-{ref}", "read_web_page", page, [ref])


def search_of(*names: str):
    products = [product(name) for name in names]
    return products, completed(
        "search", "search_catalog", CatalogResult(products=products),
        [p.evidence_ref for p in products],
    )


@pytest.mark.parametrize(
    ("chosen", "reviewed", "expected"),
    [
        ("Intel Core i5-12400", "Review Core i5-12400 benchmark", []),  # verifiable
        ("Intel Core i5-12400", "Review Core i7-13700 benchmark", ["CONTRADICTORY"]),
        ("Intel Core i5-12400", "Review of a processor", []),  # page names no model
        ("Bàn phím cơ", "Review Core i7-13700 benchmark", []),  # source names no model
    ],
)
def test_a_review_must_concern_a_product_its_source_selected(chosen, reviewed, expected):
    products, search = search_of(chosen)
    findings = check_task_dependencies(
        [(1, 0)], TASKS,
        [answer(refs=[products[0].evidence_ref]), answer(refs=["page"])],
        [search, review("page", reviewed)],
    )
    assert [f.kind for f in findings] == expected


def test_a_review_of_an_unsuccessful_source_is_never_left_completed():
    findings = check_task_dependencies(
        [(1, 0)], TASKS, [answer(status="UNRESOLVED"), answer(refs=["page"])],
        [review("page", "Review Core i5-12400")],
    )
    assert [f.kind for f in findings] == ["MISSING_EVIDENCE"]


def test_a_driver_lookup_without_a_device_is_not_a_verified_subject():
    # The vendor is named and its official page is cited, so the domain and content checks would
    # pass; only the missing device keeps the page from verifying the lookup.
    message = "Cho mình driver NVIDIA mới nhất"
    ctx = with_route(message, ("DRIVER", message, ["MANUFACTURER"]))  # no PRODUCT slot
    page, excerpt = source(ctx, "NVIDIA RTX 4070 driver download", "www.nvidia.com")
    answer_ = AnswerCandidate(text="Kết quả", evidence_refs=["page"], web_excerpts=[excerpt])
    with pytest.raises(AnswerValidationError):
        require_evidence(message, ctx, [page.result], [answer_])
    named = "Cho mình driver NVIDIA mới nhất cho RTX 4070"
    named_ctx = with_route(named, ("DRIVER", named, ["MANUFACTURER"]))
    require_evidence(named, named_ctx, [page.result], [answer_])  # same page, device named


def test_a_workload_lookup_does_not_need_a_hardware_model():
    message = "Game này cần cấu hình đề nghị là gì?"
    ctx = with_route(message, ("WORKLOAD", message, []))
    page, excerpt = source(ctx, "Recommended: 16GB RAM", "store.steampowered.com")
    answer_ = AnswerCandidate(text="Kết quả", evidence_refs=["page"], web_excerpts=[excerpt])
    require_evidence(message, ctx, [page.result], [answer_])


def test_a_lookup_hidden_inside_a_wide_clause_stays_an_obligation():
    message = "Shop có SSD không? Theo Intel thì i5-12400 có bao nhiêu luồng?"
    ctx = with_route(message, ("SEARCH", message, []))  # anchored wider than its label
    tools = [need.tool for need in evidence_needs(message, ctx)]
    assert ToolName.SEARCH_CATALOG in tools and ToolName.RESEARCH_HARDWARE in tools


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "offered"),
    [(RequestIntent.GENERAL, True), (RequestIntent.SEARCH, False)],
)
async def test_continue_keeps_the_continuing_control_unless_the_route_names_a_lookup(
    kind, offered
):
    from test_turn_routing import Agent, Router

    quote = "Tôi muốn mua bàn phím dưới 2tr"
    stored_route = TurnRoute.model_validate(stored(kind, quote, "CONTINUE"))
    agent = Agent()
    graph, request, _ = pending_graph(Router(stored_route), agent=agent)
    await graph.ainvoke(request.execution_input())
    assert agent.offers, "the agent must be reached for the offer to be inspected"
    assert ("propose_requirements" in agent.offers[0][1]) is offered


def test_a_generic_hardware_question_stays_answerable_without_a_model():
    message = "CPU nhiều luồng có lợi gì khi render?"
    ctx = with_route(message, ("HARDWARE", message, []))
    page, excerpt = source(ctx, "More threads help rendering workloads", "example.org")
    answer_ = AnswerCandidate(text="Kết quả", evidence_refs=["page"], web_excerpts=[excerpt])
    require_evidence(message, ctx, [page.result], [answer_])


def test_a_compatibility_need_is_met_by_any_valid_source_not_one_named_tool():
    message = "i5-12400 có tương thích mainboard LGA1700 không?"
    ctx = with_route(message, ("COMPATIBILITY", message, []), )
    page, excerpt = source(
        ctx, "i5-12400 is compatible with LGA1700 boards", "www.intel.com"
    )  # a plain page read, not the compatibility research tool
    answer_ = AnswerCandidate(text="Kết quả", evidence_refs=["page"], web_excerpts=[excerpt])
    require_evidence(message, ctx, [page.result], [answer_])


def test_the_route_is_part_of_the_effective_request_identity():
    from test_typed_clarification_and_identity import routed_context

    first = routed_context("Shop có SSD không?", "SEARCH").model_dump(
        mode="json", exclude={"catalog"}
    )
    second = routed_context("Shop có SSD không?", "HARDWARE").model_dump(
        mode="json", exclude={"catalog"}
    )
    assert first != second  # the same message under two routes is two different requests
