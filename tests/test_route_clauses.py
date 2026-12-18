"""Route clauses: schema compatibility and anchoring onto the existing task contracts."""

from ai_service.capabilities.assistant.react.action_policy import (
    RequestIntent,
    RouteClause,
    RouteSlot,
    TurnRoute,
)
from ai_service.capabilities.assistant.react.route_tasks import (
    DependencyIssue,
    resolve_route,
)

SEARCH, COMPARE, BUILD = RequestIntent.SEARCH, RequestIntent.COMPARE, RequestIntent.BUILD


def route(*clauses: RouteClause, slots: list[RouteSlot] | None = None, **extra) -> TurnRoute:
    return TurnRoute(
        clauses=list(clauses),
        slots=slots or [],
        sources=[],
        mutation_intent=extra.pop("mutation_intent", False),
        requires_clarification=False,
        **extra,
    )


def test_route_without_clauses_keeps_the_legacy_shape():
    legacy = TurnRoute.model_validate(
        {
            "intents": ["SEARCH"],
            "slots": [],
            "sources": ["STORE"],
            "mutation_intent": False,
            "requires_clarification": False,
        }
    )
    assert legacy.clauses == []
    assert "clauses" not in legacy.model_dump(mode="json")
    assert legacy.relevant() == {SEARCH}


def test_clauses_widen_intents_and_intents_are_optional():
    parsed = route(
        RouteClause(kind=SEARCH, quote="a"), RouteClause(kind=COMPARE, quote="b", uses=[0])
    )
    assert parsed.intents == [SEARCH, COMPARE]
    widened = TurnRoute.model_validate(
        {
            "intents": ["SEARCH"],
            "clauses": [{"kind": "COMPARE", "quote": "so sánh"}],
            "slots": [],
            "sources": [],
            "mutation_intent": False,
            "requires_clarification": False,
        }
    )
    assert widened.intents == [SEARCH, COMPARE]


def test_route_with_neither_intents_nor_clauses_is_rejected():
    import pytest

    with pytest.raises(ValueError):
        TurnRoute.model_validate(
            {
                "slots": [],
                "sources": [],
                "mutation_intent": False,
                "requires_clarification": False,
            }
        )


def test_dependent_clause_points_at_the_task_it_named():
    message = "Tìm 3 GPU dưới 15 triệu rồi so sánh chúng"
    graph = resolve_route(
        route(
            RouteClause(kind=SEARCH, quote="Tìm 3 GPU dưới 15 triệu"),
            RouteClause(kind=COMPARE, quote="so sánh chúng", uses=[0]),
        ),
        message,
        allow_build=False,
    )
    assert [task.kind for task in graph.draft.tasks] == ["ANSWER", "ANSWER"]
    # No two named products were quoted, so COMPARE degrades but keeps its identity.
    assert graph.clauses[1].downgraded and graph.clauses[1].task_index == 1
    assert graph.edges == ((1, 0),)
    assert graph.issues == ()


def test_compare_with_two_named_products_stays_compare():
    message = "So sánh RTX 4060 và RX 7600"
    graph = resolve_route(
        route(
            RouteClause(kind=COMPARE, quote=message),
            slots=[
                RouteSlot(kind="PRODUCT", quote="RTX 4060"),
                RouteSlot(kind="PRODUCT", quote="RX 7600"),
            ],
        ),
        message,
        allow_build=False,
    )
    (task,) = graph.draft.tasks
    assert task.kind == "COMPARE"
    assert [s.quote for s in task.subjects] == ["RTX 4060", "RX 7600"]


def test_dropped_clause_does_not_shift_the_task_a_later_clause_uses():
    message = "Tìm 3 GPU dưới 15 triệu rồi so sánh chúng"
    graph = resolve_route(
        route(
            RouteClause(kind=SEARCH, quote="Tìm 3 GPU dưới 15 triệu"),
            RouteClause(kind=SEARCH, quote="câu không có trong tin nhắn"),
            RouteClause(kind=COMPARE, quote="so sánh chúng", uses=[0, 1]),
        ),
        message,
        allow_build=False,
    )
    assert [c.task_index for c in graph.clauses] == [0, None, 1]
    assert graph.edges == ((1, 0),)
    assert graph.issues == ((2, DependencyIssue.TARGET_WITHOUT_TASK),)


def test_invalid_dependency_metadata_drops_the_edge_not_the_task():
    message = "Tìm chuột dưới 500k và review RTX 5070"
    graph = resolve_route(
        route(
            RouteClause(kind=SEARCH, quote="Tìm chuột dưới 500k", uses=[0, 1, -1, 7]),
            RouteClause(kind=RequestIntent.HARDWARE, quote="review RTX 5070", uses=[1]),
        ),
        message,
        allow_build=False,
    )
    assert len(graph.draft.tasks) == 2
    assert graph.edges == ()
    assert {issue for _, issue in graph.issues} == {DependencyIssue.INVALID_INDEX}


def test_duplicate_clauses_merge_and_uses_follow_the_survivor():
    message = "Tìm chuột Logitech dưới 500k rồi so sánh chúng"
    graph = resolve_route(
        route(
            RouteClause(kind=SEARCH, quote="Tìm chuột Logitech dưới 500k"),
            RouteClause(kind=SEARCH, quote="chuột Logitech dưới 500k"),
            RouteClause(kind=COMPARE, quote="so sánh chúng", uses=[1]),
        ),
        message,
        allow_build=False,
    )
    assert len(graph.draft.tasks) == 2
    assert graph.clauses[1].merged_into == 0 and graph.clauses[1].task_index == 0
    assert graph.edges == ((1, 0),)


def test_an_edge_that_a_merge_turns_backwards_is_dropped():
    # Clause 2 merges into task 0, so "uses clause 1" would make task 0 depend on a later task.
    message = "Tìm chuột Logitech dưới 500k và review RTX 5070"
    graph = resolve_route(
        route(
            RouteClause(kind=SEARCH, quote="Tìm chuột Logitech dưới 500k"),
            RouteClause(kind=RequestIntent.HARDWARE, quote="review RTX 5070"),
            RouteClause(kind=SEARCH, quote="chuột Logitech dưới 500k", uses=[1]),
        ),
        message,
        allow_build=False,
    )
    assert len(graph.draft.tasks) == 2
    assert graph.edges == ()
    assert graph.issues == ((2, DependencyIssue.INVALID_INDEX),)


def test_two_clauses_merged_into_one_task_state_one_edge():
    message = "Tìm chuột Logitech dưới 500k rồi so sánh chúng"
    graph = resolve_route(
        route(
            RouteClause(kind=SEARCH, quote="Tìm chuột Logitech dưới 500k"),
            RouteClause(kind=COMPARE, quote="so sánh chúng", uses=[0]),
            RouteClause(kind=COMPARE, quote="so sánh", uses=[0]),
        ),
        message,
        allow_build=False,
    )
    assert graph.clauses[2].merged_into == 1
    assert graph.edges == ((1, 0),)


def test_build_quote_that_swallows_another_task_is_trimmed_not_shared():
    message = "Build PC 20 triệu và tìm chuột dưới 500k"
    graph = resolve_route(
        route(
            RouteClause(kind=BUILD, quote=message),
            RouteClause(kind=SEARCH, quote="tìm chuột dưới 500k"),
            mutation_intent=True,
        ),
        message,
        allow_build=True,
    )
    build, other = graph.draft.tasks
    assert build.kind == "BUILD" and "500k" not in build.quote
    assert build.end <= other.start
    assert "20 triệu" in build.quote


def test_route_never_creates_a_build_task_without_authority():
    message = "Build PC 20 triệu và tìm chuột dưới 500k"
    graph = resolve_route(
        route(
            RouteClause(kind=BUILD, quote="Build PC 20 triệu"),
            RouteClause(kind=SEARCH, quote="tìm chuột dưới 500k"),
            mutation_intent=True,
        ),
        message,
        allow_build=False,
    )
    assert [task.kind for task in graph.draft.tasks] == ["ANSWER"]
    assert graph.clauses[0].task_index is None


def test_unanchored_route_is_unusable_and_leaves_tool_driven_behaviour():
    graph = resolve_route(
        route(RouteClause(kind=SEARCH, quote="không có trong tin")),
        "Xin chào",
        allow_build=True,
    )
    assert not graph.usable
