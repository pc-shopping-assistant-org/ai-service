"""Internal V2 loop; publication and execution ownership remain application-owned.

Used by the managed V2 runtime. Inputs are trusted accepted/checkpoint state,
never raw request dictionaries.
"""

from __future__ import annotations

from time import perf_counter
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from ai_service.application.activity import ActivitySink
from ai_service.application.call_attempts import (
    ROUTER_OPERATION,
    AttemptBoundary,
    AttemptKind,
    RouteAlreadyAttempted,
)
from ai_service.capabilities.assistant.provenance import canonical_hash
from ai_service.capabilities.assistant.react.action_policy import (
    ActionPolicyConfig,
    RouteInput,
    TurnRoute,
    TurnRouter,
)
from ai_service.capabilities.assistant.react.contracts import (
    CompletionRequirement,
    ReactLimits,
    ToolContext,
)
from ai_service.capabilities.assistant.react.phases import ReActPhase
from ai_service.capabilities.assistant.react.route_tasks import independent_of_pending
from ai_service.capabilities.assistant.react.snapshot_publication import (
    FlexiblePublicationInput,
)
from ai_service.capabilities.assistant.react.task_amendment import TaskAmender
from ai_service.capabilities.assistant.react.task_resolution import (
    TaskCatalog,
    TaskClarificationExtractor,
)
from ai_service.capabilities.assistant.react.tools import ToolDispatcher
from ai_service.capabilities.assistant.requirements.amendment import PendingAmender
from ai_service.capabilities.assistant.requirements.build import (
    ClarificationExtractor,
    RequirementCatalog,
)
from ai_service.capabilities.assistant.requirements.quantity_clarification import (
    UnitClarificationExtractor,
)
from ai_service.config.enums import RoutingMode
from ai_service.infrastructure.action_observability import observe_action
from ai_service.infrastructure.graph.flexible_clarification import (
    build_clarification_nodes,
)
from ai_service.infrastructure.graph.flexible_loop import build_loop_nodes
from ai_service.infrastructure.graph.flexible_state import (
    FLEXIBLE_GRAPH_VERSION,
    FlexibleModel,
    FlexibleRuntime,
    FlexibleState,
)
from ai_service.infrastructure.observability import observed_async, observed_sync
from ai_service.infrastructure.providers.failures import (
    provider_error_details,
    provider_failure,
)


class _RouterFailure(Exception):
    """Only inference and schema errors may degrade to a broad offer.

    ``detail`` carries the provider diagnosis for the trace only; it never reaches routing.
    """

    def __init__(self, reason: str, detail: dict[str, Any] | None = None) -> None:
        super().__init__(reason)
        self.detail = detail or {}


def _router_failure_detail(error: BaseException) -> dict[str, Any]:
    """Safe cause of a failed route (no provider message, which may echo credentials)."""
    failure = provider_failure(error)
    details = provider_error_details(error)
    return {
        "failure": failure.value if failure is not None else None,
        "status_code": details["status_code"],
        "upstream_status": details["upstream_status"],
        "root_error_type": details["root_error_type"],
    }


def build_flexible_graph(
    model: FlexibleModel,
    dispatcher: ToolDispatcher,
    context: ToolContext,
    required: list[CompletionRequirement],
    attempts: AttemptBoundary,
    *,
    conversation_revision: int,
    limits: ReactLimits | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    publication: FlexiblePublicationInput | None = None,
    task_catalog: TaskCatalog | None = None,
    clarifier: ClarificationExtractor | None = None,
    unit_clarifier: UnitClarificationExtractor | None = None,
    task_clarifier: TaskClarificationExtractor | None = None,
    amender: PendingAmender | None = None,
    task_amender: TaskAmender | None = None,
    catalog_loader: RequirementCatalog | None = None,
    activity_sink: ActivitySink | None = None,
    action_policy: ActionPolicyConfig | None = None,
    router: TurnRouter | None = None,
) -> CompiledStateGraph:
    trusted = ToolContext.model_validate(context.model_dump())
    if publication and publication.read_only_turn:
        trusted.read_only_turn = True
    tasks = [CompletionRequirement.model_validate(t.model_dump()) for t in required]
    registering = task_catalog is not None
    if (
        publication
        and publication.accepted.flexible
        and publication.accepted.flexible.status == "WAITING_INPUT"
        and publication.accepted.flexible.pending_task_resolution is None
        and bool(publication.accepted.flexible.task_outcomes)
        and not publication.discard_pending
        and not publication.read_only_turn
    ):
        tasks = [
            row.task.model_copy(deep=True)
            for row in publication.accepted.flexible.task_outcomes
        ]
        registering = False
    if publication and publication.task_reply and not registering:
        raise ValueError("Task selection requires canonical task re-resolution")
    if registering and (tasks or publication is None):
        raise ValueError("Dynamic registration requires stored source, not fixed tasks")
    if (
        not tasks and not registering and publication is None
    ) or conversation_revision < 0:
        raise ValueError("Trusted tasks and publication revision are required")

    resolved_limits = limits or ReactLimits()
    validated_publication = (
        FlexiblePublicationInput.model_validate(publication.model_dump())
        if publication
        else None
    )
    bootstrap_tasks = tasks
    if (
        registering
        and validated_publication
        and validated_publication.accepted.flexible
    ):
        bootstrap_tasks = [
            row.task for row in validated_publication.accepted.flexible.task_outcomes
        ]
    turn_input = (
        validated_publication.turn_input(trusted, bootstrap_tasks)
        if validated_publication
        else {}
    )

    runtime = FlexibleRuntime(
        trusted=trusted,
        tasks=tasks,
        registering=registering,
        limits=resolved_limits,
        publication=validated_publication,
        conversation_revision=conversation_revision,
        turn_input=turn_input,
        catalog_loader=catalog_loader,
        clarifier=clarifier,
        unit_clarifier=unit_clarifier,
        action_policy=action_policy or ActionPolicyConfig(),
    )
    clarification = build_clarification_nodes(
        runtime,
        task_catalog=task_catalog,
        task_clarifier=task_clarifier,
        amender=amender,
        task_amender=task_amender,
    )
    loop = build_loop_nodes(
        runtime,
        model=model,
        dispatcher=dispatcher,
        attempts=attempts,
        activity_sink=activity_sink,
        resolve_eagerly=clarification.resolve_eagerly if task_catalog else None,
    )

    def begin(state: FlexibleState) -> FlexibleState:
        return runtime.initialize(state, runtime.turn_input)

    def before_agent(state: FlexibleState) -> str:
        if (
            runtime.policy(state).mode == RoutingMode.LLM
            and state.get("turn_route") is None
        ):
            return "route_turn"
        return "agent"

    async def route_turn(state: FlexibleState) -> FlexibleState:
        policy = runtime.policy(state)
        started = perf_counter()
        trusted_context = runtime.base_context(state)
        trusted_context.pending = runtime.current(state).pending
        request = RouteInput.from_turn(state["message"], trusted_context)
        data = request.model_dump(mode="json")
        result = None
        reason = "unavailable"
        failure_detail: dict[str, Any] = {}
        attempted = False

        if (
            router is not None
            and state.get("model_calls", 0) + 1 < runtime.limits.max_model_calls
        ):
            # Catch provider faults only. Admission, cancellation and ledger errors
            # must not be converted into successful routing fallbacks.
            async def dispatch() -> TurnRoute:
                try:
                    return request.check(
                        TurnRoute.model_validate(await router.route(data))
                    )
                except Exception as exc:
                    raise _RouterFailure(
                        type(exc).__name__, _router_failure_detail(exc)
                    ) from exc

            attempted = True
            try:
                result = await attempts.invoke(
                    AttemptKind.MODEL,
                    ROUTER_OPERATION,
                    canonical_hash({"version": policy.router_version, "input": data}),
                    dispatch,
                )
                reason = "classified" if result.relevant() else "unclear"
            except RouteAlreadyAttempted:
                reason = "already_reserved"
            except _RouterFailure as exc:
                reason = str(exc)
                failure_detail = exc.detail
        observe_action(
            "turn_route",
            version=policy.router_version,
            reason=reason,
            fallback=not result or not result.relevant(),
            latency_ms=(perf_counter() - started) * 1000,
            **failure_detail,
        )
        # Empty dict is a durable broad fallback, distinct from not attempted.
        return runtime.bounded(
            state,
            {
                "turn_route": result.model_dump(mode="json") if result else {},
                "model_calls": state.get("model_calls", 0) + int(attempted),
            },
        )

    builder = StateGraph(FlexibleState)
    builder.add_node("route_turn", observed_async("route_turn", route_turn))
    builder.add_edge("route_turn", "agent")
    builder.add_node("begin_turn", observed_sync("begin_turn", begin))
    builder.add_node("agent", observed_async("agent", loop.agent))
    builder.add_node(
        "validate_action", observed_async("validate_action", loop.validate)
    )
    builder.add_node("execute_tool", observed_async("execute_tool", loop.execute))
    builder.add_node(
        "resolve_proposal", observed_async("resolve_proposal", loop.resolve)
    )
    builder.add_node(
        "prepare_agent", observed_async("prepare_agent", loop.prepare_agent)
    )
    builder.add_node(
        "interpret_reply",
        observed_async("interpret_reply", clarification.interpret_reply),
    )
    builder.add_node(
        "amend_pending", observed_async("amend_pending", clarification.amend_reply)
    )

    terminal = END
    if validated_publication:

        def prepare(state: FlexibleState) -> FlexibleState:
            assert validated_publication is not None
            snapshot = validated_publication.prepare(
                state,
                runtime.base_context(state),
                runtime.registered_tasks(state),
                dispatcher.service,
                conversation_revision,
            )
            return runtime.bounded(
                state, {"accepted_snapshot": snapshot.model_dump(mode="json")}
            )

        terminal = "prepare_publish"
        builder.add_node(terminal, observed_sync(terminal, prepare))
        builder.add_edge(terminal, END)

    builder.add_conditional_edges(
        "prepare_agent",
        lambda s: (
            s["phase"]
            if s["phase"] in {ReActPhase.DECIDED.code, ReActPhase.WAITING_INPUT.code}
            else before_agent(s)
        ),
        {
            ReActPhase.DECIDED.code: "validate_action",
            "agent": "agent",
            "route_turn": "route_turn",
            ReActPhase.WAITING_INPUT.code: terminal,
        },
    )
    builder.add_edge(START, "begin_turn")
    start_agent = "prepare_agent"
    interpret_entry = "interpret_reply"
    # A pending reply is routed before it is interpreted, whether or not the turn also registers
    # tasks: a waiting BUILD keeps its stored tasks (registering is False) and still needs the
    # route's pending_relation to tell a side read from an answer.
    awaiting_task_selection = bool(
        validated_publication
        and validated_publication.accepted.flexible
        and validated_publication.accepted.flexible.pending_task_resolution
    )
    if not (registering and awaiting_task_selection):
        # Route once before the agent so the user's tasks can be registered from it.
        # The topology never depends on the routing setting: whether to route is read
        # from the run's own stored policy, so a run resumed after a configuration
        # change still finds every node it was checkpointed in.
        async def route_first(state: FlexibleState) -> FlexibleState:
            # One route per turn: a pending reply may already have been routed before
            # interpretation, and a second attempt would only hit the reservation.
            if (
                runtime.policy(state).mode != RoutingMode.LLM
                or state.get("turn_route") is not None
            ):
                return {}
            return await route_turn(state)

        async def route_pending(state: FlexibleState) -> FlexibleState:
            # Route first so a free-text reply is read against the stored route, not wording.
            update = await route_first(state)
            route = update.get("turn_route", state.get("turn_route"))
            if (
                runtime.publication is not None
                and runtime.publication.dialogue_continuation
                and independent_of_pending(route)
            ):
                update = update | {"side_read": True}
            return update

        builder.add_node("route_pending", observed_async("route_turn", route_pending))
        builder.add_conditional_edges(
            "route_pending",
            lambda s: "side_read" if s.get("side_read") else "interpret_reply",
            {"side_read": "prepare_agent", "interpret_reply": "interpret_reply"},
        )
        interpret_entry = "route_pending"
        if not registering and validated_publication:
            # Fixed tasks (a waiting BUILD keeps its own) never reach register_from_route, yet
            # BUILD authority and the side-read decision both come from the route. Route here,
            # before prepare_agent can start a BUILD, so a reply to a pending question is read
            # against its pending_relation. The route is stored once and reused by the agent.
            builder.add_node(
                "route_reply", observed_async("route_turn", route_pending)
            )
            builder.add_edge("route_reply", "prepare_agent")
            start_agent = "route_reply"
    if registering:
        registration_node = "register_request"
        builder.add_node(
            registration_node, observed_async(registration_node, clarification.register)
        )
        builder.add_node(
            "resolve_registered_tasks",
            observed_async(
                "resolve_registered_tasks", clarification.resolve_registered
            ),
        )
        if task_clarifier:
            builder.add_node(
                "interpret_task_reply",
                observed_async(
                    "interpret_task_reply", clarification.interpret_task_reply
                ),
            )
            builder.add_conditional_edges(
                registration_node,
                lambda s: (
                    ReActPhase.REPAIR.code
                    if s.get("phase") == ReActPhase.REPAIR.code
                    else ("new" if s.get("decision") else "pending")
                ),
                {
                    "new": "resolve_registered_tasks",
                    "pending": "interpret_task_reply",
                    ReActPhase.REPAIR.code: "agent",
                },
            )
            if task_amender:
                builder.add_node(
                    "amend_task",
                    observed_async("amend_task", clarification.amend_task_reply),
                )
                builder.add_conditional_edges(
                    "interpret_task_reply",
                    lambda s: (
                        ReActPhase.AMEND_TASK.code
                        if s.get("phase") == ReActPhase.AMEND_TASK.code
                        else ReActPhase.STARTED.code
                    ),
                    {
                        ReActPhase.AMEND_TASK.code: "amend_task",
                        ReActPhase.STARTED.code: "resolve_registered_tasks",
                    },
                )
                builder.add_edge("amend_task", "resolve_registered_tasks")
            else:
                builder.add_edge("interpret_task_reply", "resolve_registered_tasks")
        else:
            builder.add_conditional_edges(
                registration_node,
                lambda s: (
                    ReActPhase.REPAIR.code
                    if s.get("phase") == ReActPhase.REPAIR.code
                    else "resolve"
                ),
                {
                    "resolve": "resolve_registered_tasks",
                    ReActPhase.REPAIR.code: "agent",
                },
            )
        builder.add_edge("resolve_registered_tasks", "prepare_agent")
        if (
            validated_publication
            and validated_publication.accepted.flexible
            and validated_publication.accepted.flexible.pending_task_resolution
        ):
            start_agent = registration_node
        else:
            builder.add_node("route_first", observed_async("route_turn", route_first))
            builder.add_node(
                "register_from_route",
                observed_async(
                    "register_from_route", clarification.register_from_route
                ),
            )
            builder.add_edge("route_first", "register_from_route")
            builder.add_conditional_edges(
                "register_from_route",
                lambda s: (
                    "resolve" if (s.get("task_draft") or {}).get("tasks") else "agent"
                ),
                {"resolve": "resolve_registered_tasks", "agent": "prepare_agent"},
            )
            start_agent = "route_first"

    builder.add_conditional_edges(
        "begin_turn",
        lambda s: "side_read" if s.get("side_read") else s["phase"],
        {
            "side_read": "prepare_agent",
            ReActPhase.STARTED.code: start_agent,
            ReActPhase.WAITING_INPUT.code: terminal,
            ReActPhase.INTERPRET_REPLY.code: interpret_entry,
            ReActPhase.READY_TO_PUBLISH.code: terminal,
        },
    )
    builder.add_conditional_edges(
        "interpret_reply",
        lambda s: s["phase"],
        {
            ReActPhase.WAITING_INPUT.code: terminal,
            ReActPhase.STARTED.code: start_agent,
            ReActPhase.AMEND_PENDING.code: "amend_pending",
        },
    )
    builder.add_conditional_edges(
        "amend_pending",
        lambda s: s["phase"],
        {ReActPhase.WAITING_INPUT.code: terminal, ReActPhase.STARTED.code: start_agent},
    )
    builder.add_conditional_edges(
        "agent",
        lambda s: s["phase"],
        {
            ReActPhase.DECIDED.code: "validate_action",
            **(
                {ReActPhase.REGISTER_REQUEST.code: "register_request"}
                if registering
                else {}
            ),
        },
    )
    builder.add_conditional_edges(
        "validate_action",
        lambda s: (
            before_agent(s) if s["phase"] == ReActPhase.REPAIR.code else s["phase"]
        ),
        {
            "route_turn": "route_turn",
            "agent": "agent",
            ReActPhase.TOOL_PENDING.code: "execute_tool",
            ReActPhase.RESOLVE_PROPOSAL.code: "resolve_proposal",
            ReActPhase.WAITING_INPUT.code: terminal,
            ReActPhase.READY_TO_PUBLISH.code: terminal,
        },
    )
    builder.add_conditional_edges("execute_tool", before_agent, ["agent", "route_turn"])
    builder.add_conditional_edges(
        "resolve_proposal",
        lambda s: (
            before_agent(s) if s["phase"] == ReActPhase.REPAIR.code else s["phase"]
        ),
        {
            "route_turn": "route_turn",
            "agent": "agent",
            ReActPhase.WAITING_INPUT.code: terminal,
            ReActPhase.READY_TO_PUBLISH.code: terminal,
            ReActPhase.REQUIREMENTS_UNCHANGED.code: "prepare_agent",
            ReActPhase.REQUIREMENTS_ACCEPTED.code: "prepare_agent",
        },
    )
    return builder.compile(checkpointer=checkpointer)


__all__ = [
    "FLEXIBLE_GRAPH_VERSION",
    "FlexibleModel",
    "FlexibleState",
    "build_flexible_graph",
]
