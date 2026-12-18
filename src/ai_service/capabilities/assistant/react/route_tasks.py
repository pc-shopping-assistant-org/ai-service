"""Anchor route clauses to the user message and project them onto existing task contracts.

The router only proposes ``(kind, quote, uses)``. Offsets come from ``quote_span``,
canonical product identities from ``resolve_tasks`` and completion from the ledger.
Nothing here chooses tools. ``routed_build`` reports whether a BUILD clause is anchored;
authority is still decided by the caller (read-only, discard, continuation) and passed in
as ``allow_build``.

Clause identity is the clause's position in ``TurnRoute.clauses``. It is never
renumbered: a clause that cannot be anchored, is merged into an earlier one, or is
downgraded keeps its position, so ``uses`` always resolves to the task it named.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from ai_service.capabilities.assistant.requirements.tasks import (
    TaskDraft,
    TaskDraftBatch,
    TaskEvidence,
    validate_multi_task_spans,
)
from ai_service.capabilities.assistant.source_quotes import quote_span

from .action_policy import RequestIntent, TurnRoute
from .contracts import RoutedClause, RouteProjection

# Intent to task kind. Several lookup-style intents share the ANSWER kind; the
# ledger, not this table, decides which evidence completes them.
TASK_KINDS: dict[RequestIntent, str] = {
    RequestIntent.BUILD: "BUILD",
    RequestIntent.COMPARE: "COMPARE",
    RequestIntent.SAVED_BUILD: "EXPLAIN_SAVED_BUILD",
    RequestIntent.SEARCH: "ANSWER",
    RequestIntent.HARDWARE: "ANSWER",
    RequestIntent.COMPATIBILITY: "ANSWER",
    RequestIntent.WORKLOAD: "ANSWER",
    RequestIntent.DRIVER: "ANSWER",
}


class DependencyIssue(StrEnum):
    """Why a ``uses`` edge was dropped. The task itself is unaffected."""

    INVALID_INDEX = "INVALID_INDEX"  # not an earlier clause, duplicate, or self/cycle
    TARGET_WITHOUT_TASK = "TARGET_WITHOUT_TASK"  # clause produced no task to depend on


@dataclass(frozen=True)
class ResolvedClause:
    index: int
    kind: RequestIntent
    task_index: int | None  # None: no task (unanchored, no task kind, unauthorized BUILD)
    merged_into: int | None = None  # clause index of the surviving duplicate
    downgraded: bool = False  # COMPARE without two named products became ANSWER


@dataclass(frozen=True)
class RouteGraph:
    draft: TaskDraftBatch
    clauses: tuple[ResolvedClause, ...]
    # (dependent task index, source task index); source < dependent, so acyclic.
    edges: tuple[tuple[int, int], ...]
    issues: tuple[tuple[int, DependencyIssue], ...]

    @property
    def usable(self) -> bool:
        return bool(self.draft.tasks)


EMPTY = RouteGraph(TaskDraftBatch(tasks=[]), (), (), ())


def _trim(message: str, start: int, end: int) -> tuple[int, int] | None:
    piece = message[start:end]
    lead = len(piece) - len(piece.lstrip())
    trail = len(piece) - len(piece.rstrip())
    start, end = start + lead, end - trail
    return (start, end) if end > start else None


def _without(
    message: str, outer: tuple[int, int], inner: tuple[int, int]
) -> tuple[int, int] | None:
    """Longest side of ``outer`` once the contained ``inner`` span is cut out."""
    sides = [
        side
        for side in (
            _trim(message, outer[0], inner[0]),
            _trim(message, inner[1], outer[1]),
        )
        if side is not None
    ]
    return max(sides, key=lambda side: side[1] - side[0], default=None)


def resolve_route(
    route: TurnRoute, message: str, *, allow_build: bool
) -> RouteGraph:
    """Project route clauses onto ``TaskDraftBatch``; unusable routes return ``EMPTY``."""
    spans: dict[int, tuple[int, int]] = {}
    for index, clause in enumerate(route.clauses):
        if clause.kind not in TASK_KINDS:
            continue
        if clause.kind == RequestIntent.BUILD and not allow_build:
            continue
        try:
            found = quote_span(message, clause.quote, allow_repeated=True)
        except ValueError:
            continue
        spans[index] = (found["start"], found["end"])

    # A BUILD quote that swallows another task would hand it the BUILD budget. Cut the
    # contained task out and keep the longer remainder instead of discarding the route.
    for build_index, build_span in list(spans.items()):
        if route.clauses[build_index].kind != RequestIntent.BUILD:
            continue
        for other_index, other in spans.items():
            if (
                route.clauses[other_index].kind != RequestIntent.BUILD
                and build_span[0] <= other[0]
                and other[1] <= build_span[1]
            ):
                trimmed = _without(message, build_span, other)
                if trimmed is None:
                    del spans[build_index]
                    break
                build_span = trimmed
                spans[build_index] = trimmed

    survivors: dict[int, int] = {}  # clause index -> surviving clause index
    for index in sorted(spans):
        survivors[index] = next(
            (
                earlier
                for earlier in sorted(spans)
                if earlier < index
                and survivors[earlier] == earlier
                and route.clauses[earlier].kind == route.clauses[index].kind
                and spans[earlier][0] < spans[index][1]
                and spans[index][0] < spans[earlier][1]
            ),
            index,
        )

    product_slots = [slot.quote for slot in route.slots if slot.kind == "PRODUCT"]
    tasks: list[TaskDraft] = []
    clauses: list[ResolvedClause] = []
    task_of: dict[int, int] = {}
    for index, clause in enumerate(route.clauses):
        if index not in spans:
            clauses.append(ResolvedClause(index, clause.kind, None))
            continue
        survivor = survivors[index]
        if survivor != index:
            clauses.append(
                ResolvedClause(index, clause.kind, task_of[survivor], merged_into=survivor)
            )
            continue
        start, end = spans[index]
        kind = TASK_KINDS[clause.kind]
        subjects: list[TaskEvidence] = []
        downgraded = False
        if kind == "COMPARE":
            seen: set[str] = set()
            for quote in product_slots:
                try:
                    found = quote_span(
                        message, quote, start=start, end=end, allow_repeated=True
                    )
                except ValueError:
                    continue
                text = message[found["start"] : found["end"]]
                if text.casefold() not in seen and len(subjects) < 5:
                    seen.add(text.casefold())
                    subjects.append(
                        TaskEvidence(start=found["start"], end=found["end"], quote=text)
                    )
            if len(subjects) < 2:
                kind, subjects, downgraded = "ANSWER", [], True
        task_of[index] = len(tasks)
        tasks.append(
            TaskDraft(
                start=start,
                end=end,
                quote=message[start:end],
                kind=kind,  # type: ignore[arg-type]
                subjects=subjects,
            )
        )
        clauses.append(
            ResolvedClause(index, clause.kind, task_of[index], downgraded=downgraded)
        )

    batch = TaskDraftBatch(tasks=tasks)
    try:
        batch.validate_source(message)
        validate_multi_task_spans(batch)
    except ValueError:
        return EMPTY

    edges: list[tuple[int, int]] = []
    issues: list[tuple[int, DependencyIssue]] = []
    for index, clause in enumerate(route.clauses):
        dependent = clauses[index].task_index
        for target in dict.fromkeys(clause.uses):
            if not 0 <= target < index:
                issues.append((index, DependencyIssue.INVALID_INDEX))
                continue
            source = clauses[target].task_index
            if source is None or dependent is None:
                issues.append((index, DependencyIssue.TARGET_WITHOUT_TASK))
            elif source >= dependent:
                issues.append((index, DependencyIssue.INVALID_INDEX))
            elif (dependent, source) not in edges:
                edges.append((dependent, source))
    return RouteGraph(batch, tuple(clauses), tuple(edges), tuple(issues))


def _build_spans(
    route: Mapping[str, Any] | None, message: str
) -> list[tuple[int, int]]:
    """Spans of BUILD tasks that a valid, mutation-consistent route anchors in ``message``."""
    if not route:
        return []
    try:
        parsed = TurnRoute.model_validate(route)
    except ValueError:
        return []
    if not parsed.relevant():
        return []
    graph = resolve_route(parsed, message, allow_build=True)
    return [(task.start, task.end) for task in graph.draft.tasks if task.kind == "BUILD"]


def routed_build(route: Mapping[str, Any] | None, message: str) -> bool:
    """The stored turn route anchors a BUILD clause in this message.

    This is the semantic replacement for the old wording check. It is evidence of the
    user's intent, not of authority: callers still apply read-only, discard, pending and
    continuation rules, and a receipt still has to verify its own quotes. An absent,
    failed, malformed or unanchored route is simply False (fail closed).
    """
    return bool(_build_spans(route, message))


def items_outside_build(
    route: Mapping[str, Any] | None, message: str, items: Sequence[Any]
) -> list[int]:
    """Indexes of requirement items whose quote lies outside every routed BUILD clause."""
    spans = _build_spans(route, message)
    return [
        index
        for index, item in enumerate(items)
        if not any(start <= item.start and item.end <= end for start, end in spans)
    ]


def _pending_relation(route: Mapping[str, Any] | None) -> tuple[TurnRoute, str] | None:
    if not route:
        return None
    try:
        parsed = TurnRoute.model_validate(route)
    except ValueError:
        return None
    return (parsed, parsed.pending_relation) if parsed.pending_relation else None


def continues_pending(route: Mapping[str, Any] | None) -> bool:
    """The route says this message answers the open question. Never authority by itself.

    An answer to a pending build question carries no lookup of its own. A route that also names
    a lookup, a comparison or a driver contradicts CONTINUE, so it is not trusted as a
    continuation (the turn is staged and confirmed instead of admitted directly).
    """
    found = _pending_relation(route)
    if not found or found[1] != "CONTINUE":
        return False
    return set(found[0].intents) <= {RequestIntent.BUILD, RequestIntent.GENERAL}


def independent_of_pending(route: Mapping[str, Any] | None) -> bool:
    """A separate request that does not build: it is answered as a read and the pending stays.

    A route that is unclear, broad or contains BUILD never qualifies, so the pending is
    neither answered nor discarded by mistake.
    """
    found = _pending_relation(route)
    if not found or found[1] != "INDEPENDENT":
        return False
    relevant = found[0].relevant()
    return bool(relevant) and RequestIntent.BUILD not in relevant




def route_projection(
    route: Mapping[str, Any] | None,
    message: str,
    registered: Mapping[str, Any] | None = None,
) -> RouteProjection | None:
    """The validated route as evidence-validation input, from the same resolution as the tasks.

    Only clauses that anchored in ``message`` and survived merging appear, with the anchored
    span, the task index they became and their own sources. A route the offer does not trust
    (unclear, clarification, mutation mismatch) yields None so the wording floor applies.
    """
    if not route:
        return None
    try:
        parsed = TurnRoute.model_validate(route)
    except ValueError:
        return None
    if not parsed.relevant():
        return None
    products = [s.quote for s in parsed.slots if s.kind == "PRODUCT"][:16]
    attributes = [s.quote for s in parsed.slots if s.kind == "ATTRIBUTE"][:16]
    if not parsed.clauses:
        # Older routes only name intents; they describe the whole message.
        return RouteProjection(
            intents=[i.value for i in parsed.intents],
            products=products,
            attributes=attributes,
            sources=list(parsed.sources),
        )
    tasks = (registered or {}).get("tasks") or []
    spans = {(t["start"], t["end"]): i for i, t in enumerate(tasks)}
    kinds = {t["kind"] for t in tasks}
    # Resolve exactly as registration did: a BUILD clause without authority is not a task.
    graph = resolve_route(parsed, message, allow_build=not tasks or "BUILD" in kinds)
    clauses = []
    for resolved in graph.clauses:
        if resolved.task_index is None or resolved.merged_into is not None:
            continue
        task = graph.draft.tasks[resolved.task_index]
        source = parsed.clauses[resolved.index]
        if len(task.quote) > 200:
            continue  # not projectable; its text stays with the wording floor
        clauses.append(
            RoutedClause(
                kind=resolved.kind.value,
                quote=task.quote,
                start=task.start,
                end=task.end,
                task=spans.get((task.start, task.end)) if tasks else resolved.task_index,
                sources=list(source.sources),
            )
        )
    # Each ATTRIBUTE slot is scoped by where its quote lies in the message: inside a task clause it
    # belongs to that task, elsewhere to none in particular. The n-th slot with one quote binds the
    # n-th occurrence, so a repeated quote in two clauses is two slots.
    scoped: dict[int, list[str]] = {}
    loose: list[str] = []
    cursor: dict[str, int] = {}
    for slot in parsed.slots:
        if slot.kind != "ATTRIBUTE":
            continue
        try:
            found = quote_span(message, slot.quote, start=cursor.get(slot.quote, 0), allow_repeated=True)
        except ValueError:
            loose.append(slot.quote)
            continue
        cursor[slot.quote] = found["end"]
        owner = min(
            (
                index for index, c in enumerate(clauses)
                if c.start <= found["start"] and found["end"] <= c.end
            ),
            key=lambda index: clauses[index].end - clauses[index].start,
            default=None,
        )
        if owner is None:
            loose.append(slot.quote)
        else:
            scoped.setdefault(owner, []).append(slot.quote)
    clauses = [
        c.model_copy(update={"attributes": scoped.get(index, [])[:16]})
        for index, c in enumerate(clauses)
    ]
    return RouteProjection(
        clauses=clauses, products=products, attributes=loose[:16], sources=list(parsed.sources)
    )
