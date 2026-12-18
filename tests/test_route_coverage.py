"""The route projection follows the registered tasks; evidence coverage is per clause and task."""

import pytest
from test_react_tools import Catalog, context
from test_turn_evidence import catalog_record, source

from ai_service.capabilities.assistant.react.action_policy import (
    RequestIntent,
    RouteClause,
    TurnRoute,
)
from ai_service.capabilities.assistant.react.contracts import AnswerCandidate, ToolName
from ai_service.capabilities.assistant.react.evidence_requirements import (
    evidence_needs,
    require_evidence,
)
from ai_service.capabilities.assistant.react.outcomes import AnswerValidationError
from ai_service.capabilities.assistant.react.route_tasks import (
    continues_pending,
    route_projection,
)


def route(*clauses, sources=(), relation=None):
    return TurnRoute(
        clauses=[
            RouteClause(kind=RequestIntent(kind), quote=quote, sources=list(own))
            for kind, quote, own in clauses
        ],
        slots=[],
        sources=list(sources),
        mutation_intent=any(kind == "BUILD" for kind, _, _ in clauses),
        requires_clarification=False,
        pending_relation=relation,
    ).model_dump(mode="json")


def with_route(message, *clauses, sources=()):
    ctx = context()
    ctx.route = route_projection(route(*clauses, sources=sources), message)
    return ctx


def test_projection_keeps_only_clauses_that_became_tasks():
    message = "Shop có SSD 1TB không? Cho mình thông số RTX 4070."
    projection = route_projection(
        route(
            ("SEARCH", "Shop có SSD 1TB không?", []),
            ("SEARCH", "Shop có SSD 1TB", []),  # overlaps the first: merged into it
            ("HARDWARE", "một câu router bịa ra", []),  # not in the message: unanchored
            ("HARDWARE", "Cho mình thông số RTX 4070.", []),
        ),
        message,
    )
    assert [c.quote for c in projection.clauses] == [
        "Shop có SSD 1TB không?",
        "Cho mình thông số RTX 4070.",
    ]
    assert [c.task for c in projection.clauses] == [0, 1]
    assert all(message[c.start : c.end] == c.quote for c in projection.clauses)


def test_an_untrusted_route_projects_nothing():
    unclear = route(("SEARCH", "Shop có SSD không?", []))
    unclear["requires_clarification"] = True
    assert route_projection(unclear, "Shop có SSD không?") is None


def test_a_route_that_understood_part_of_the_request_keeps_the_rest_an_obligation():
    message = "Shop có SSD 1TB không? Theo Intel thì i5-12400 có bao nhiêu luồng?"
    ctx = with_route(message, ("SEARCH", "Shop có SSD 1TB không?", []))
    needs = evidence_needs(message, ctx)
    tools = [need.tool for need in needs]
    # The routed lookup, and the lookup the route missed (found only by the floor).
    assert tools.count(ToolName.SEARCH_CATALOG) == 1
    assert ToolName.RESEARCH_HARDWARE in tools


def test_evidence_of_one_task_cannot_complete_another_of_the_same_kind():
    message = "Shop có RTX 4060 không? Shop có RTX 4070 không?"
    ctx = with_route(
        message,
        ("SEARCH", "Shop có RTX 4060 không?", []),
        ("SEARCH", "Shop có RTX 4070 không?", []),
    )
    first, second = Catalog().product, Catalog().product.model_copy(deep=True)
    first.name, first.evidence_ref = "RTX 4060", "ref-4060"
    second.name, second.evidence_ref = "RTX 4070", "ref-4070"
    rows = [catalog_record([first]), catalog_record([second])]
    own = [
        AnswerCandidate(text="a", evidence_refs=["ref-4060"]),
        AnswerCandidate(text="b", evidence_refs=["ref-4070"]),
    ]
    require_evidence(message, ctx, rows, own, answer_tasks=[0, 1])
    # Both tasks cite the 4060: the 4070 task has no evidence of its own.
    swapped = [own[0], AnswerCandidate(text="b", evidence_refs=["ref-4060"])]
    with pytest.raises(AnswerValidationError):
        require_evidence(message, ctx, rows, swapped, answer_tasks=[0, 1])
    # The first task cites both products and the second only the 4060. Pooled, the answers would
    # cover every model name; scoped, the 4070 lookup is still unanswered by its own task.
    pooled = [
        AnswerCandidate(text="a", evidence_refs=["ref-4060", "ref-4070"]),
        AnswerCandidate(text="b", evidence_refs=["ref-4060"]),
    ]
    require_evidence(message, ctx, rows, pooled)  # no task mapping: answers are pooled
    with pytest.raises(AnswerValidationError):
        require_evidence(message, ctx, rows, pooled, answer_tasks=[0, 1])
    with pytest.raises(AnswerValidationError):
        require_evidence(message, ctx, rows, [own[0]], answer_tasks=[0])


def test_each_clause_states_its_own_sources():
    message = "Thông số chính hãng của i5-12400. Review độc lập về i5-12400."
    ctx = with_route(
        message,
        ("HARDWARE", "Thông số chính hãng của i5-12400.", ["MANUFACTURER"]),
        ("HARDWARE", "Review độc lập về i5-12400.", ["WEB"]),
        sources=["MANUFACTURER", "WEB"],
    )
    official, official_quote = source(ctx, "i5-12400: 12 threads", "www.intel.com", "official")
    review, review_quote = source(ctx, "i5-12400: 12 threads", "example.org", "review")
    both = AnswerCandidate(
        text="Kết quả", evidence_refs=["official", "review"],
        web_excerpts=[official_quote, review_quote],
    )
    require_evidence(message, ctx, [official.result, review.result], [both])
    # A review page cannot stand in for the manufacturer clause...
    only_review = AnswerCandidate(
        text="Kết quả", evidence_refs=["review"], web_excerpts=[review_quote]
    )
    with pytest.raises(AnswerValidationError):
        require_evidence(message, ctx, [review.result], [only_review])


def test_the_turn_sources_do_not_bind_a_turn_with_several_lookups():
    message = "Giá RTX 4070 ở shop. Review độc lập về i5-12400."
    ctx = with_route(
        message,
        ("SEARCH", "Giá RTX 4070 ở shop.", []),
        ("HARDWARE", "Review độc lập về i5-12400.", []),
        sources=["STORE", "MANUFACTURER", "WEB"],
    )
    review = [n for n in evidence_needs(message, ctx) if ToolName.RESEARCH_HARDWARE in n.tools]
    assert review and review[0].official is False


def test_a_clause_that_excludes_the_store_is_not_answered_by_store_facts():
    message = "Review độc lập về i5-12400."
    ctx = with_route(message, ("HARDWARE", message, ["WEB"]))
    product = Catalog().product
    product.name, product.specifications = "Core i5-12400", {"threads": 12}
    row = catalog_record([product])
    answer = AnswerCandidate(text="a", evidence_refs=row.evidence_refs)
    with pytest.raises(AnswerValidationError):
        require_evidence(message, ctx, [row], [answer])


@pytest.mark.parametrize(
    ("clauses", "continues"),
    [
        ([("BUILD", "Dưới 20 triệu", [])], True),
        ([("GENERAL", "Dưới 20 triệu", [])], True),
        ([("SEARCH", "Bàn phím dưới 2 triệu", [])], False),
        ([("BUILD", "Dưới 20 triệu", []), ("DRIVER", "driver RTX 4070", [])], False),
    ],
)
def test_a_continue_that_also_names_a_lookup_is_not_trusted_as_a_continuation(
    clauses, continues
):
    stored = route(*clauses, relation="CONTINUE")
    assert continues_pending(stored) is continues
