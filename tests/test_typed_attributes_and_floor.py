"""ATTRIBUTE slots carry the requested-spec requirement, scoped to the clause that holds them.

Static-traced, unrun. Cases A-I follow the S3H.1 brief; the production validator is the code under
test and nothing here injects the decision it checks.
"""

from datetime import UTC, datetime
from uuid import uuid4

import pytest
from test_catalog_recommendation_rendering import (
    HEADSET_MSG,
    _five_headsets,
    _make_turn,
    _submit_native,
)
from test_react_tools import context

from ai_service.capabilities.assistant.react.action_policy import (
    RequestIntent,
    RouteClause,
    RouteSlot,
    TurnRoute,
)
from ai_service.capabilities.assistant.react.contracts import (
    AnswerCandidate,
    CatalogBinding,
    CompletionRequirement,
    ProductEvidence,
    ToolName,
)
from ai_service.capabilities.assistant.react.evidence_requirements import (
    catalog_fields,
    evidence_needs,
    requests_catalog_specs,
)
from ai_service.capabilities.assistant.react.outcomes import AnswerValidationError
from ai_service.capabilities.assistant.react.route_tasks import route_projection


def routed(message, clauses, *slots):
    """The projection production builds from a validated route (no registered tasks)."""
    return route_projection(
        TurnRoute(
            clauses=[RouteClause(kind=RequestIntent(k), quote=q) for k, q in clauses],
            slots=[RouteSlot(kind=k, quote=q) for k, q in slots],
            sources=["STORE"],
            # A route is only trusted when mutation_intent agrees with a BUILD clause.
            mutation_intent=any(kind == "BUILD" for kind, _ in clauses),
            requires_clarification=False,
        ).model_dump(mode="json"),
        message,
    )


def gpu(name, **specifications):
    identifier = uuid4()
    return ProductEvidence(
        product_id=identifier,
        name=name,
        price_vnd=10_000_000,
        specifications=specifications,
        evidence_ref=f"catalog:product:{identifier}:abcd1234",
        retrieved_at=datetime(2026, 12, 18, tzinfo=UTC),
    )


def turn(message, products, route, *, compare=False):
    required = (
        [CompletionRequirement(kind="COMPARE", product_ids=[p.product_id for p in products])]
        if compare
        else None
    )
    ctx, records = _make_turn(message, products, required=required, as_compare=compare)
    ctx.route = route
    return ctx, records


def submit(message, ctx, records, products, *specs):
    return _submit_native(
        message, ctx, records, explanation="Kết quả theo catalog.",
        refs=[p.evidence_ref for p in products], specs=list(specs),
    )


# --- scope: where an ATTRIBUTE slot belongs --------------------------------------------------


def test_a_slot_belongs_to_the_clause_that_contains_it():
    message = "So sánh hai tai nghe này. Tìm màn hình 180Hz dưới 5 triệu."
    projection = routed(
        message,
        [("COMPARE", "So sánh hai tai nghe này."), ("SEARCH", "Tìm màn hình 180Hz dưới 5 triệu.")],
        ("ATTRIBUTE", "180Hz"),
    )
    assert projection.attributes_for(0) == [] and projection.attributes_for(1) == ["180Hz"]
    # With several task clauses the turn as a whole owns no attribute: it belongs to one task.
    assert projection.attributes_for(None) == []
    # A task sees only what was anchored in its own clause (Case E).
    assert projection.for_task(0).attributes_for(None) == []
    assert projection.for_task(1).attributes_for(None) == ["180Hz"]


def test_a_budget_phrase_in_another_task_is_not_this_tasks_attribute():
    message = "Build PC 25 triệu. Tìm chuột dưới 500k."
    projection = routed(
        message,
        [("BUILD", "Build PC 25 triệu."), ("SEARCH", "Tìm chuột dưới 500k.")],
        ("ATTRIBUTE", "dưới 500k"),
    )
    assert projection.for_task(0).attributes_for(None) == []  # Case F: nothing leaks into BUILD


def test_a_repeated_quote_binds_each_occurrence_to_its_own_clause():
    message = "RTX 4060 có TDP bao nhiêu? RTX 4070 có TDP bao nhiêu?"
    projection = routed(
        message,
        [("HARDWARE", "RTX 4060 có TDP bao nhiêu?"), ("HARDWARE", "RTX 4070 có TDP bao nhiêu?")],
        ("ATTRIBUTE", "TDP"),
        ("ATTRIBUTE", "TDP"),
    )
    assert [c.attributes for c in projection.clauses] == [["TDP"], ["TDP"]]


def test_a_slot_outside_every_clause_is_not_enforced_across_several_tasks():
    message = "Giá RTX 4060? Giá RTX 4070? Nhớ cho TDP."
    projection = routed(
        message,
        [("SEARCH", "Giá RTX 4060?"), ("SEARCH", "Giá RTX 4070?")],
        ("ATTRIBUTE", "TDP"),
    )
    assert projection.attributes_for(0) == [] and projection.attributes_for(1) == []
    assert projection.attributes_for(None) == []  # nor on the turn as a whole
    # A task never inherits the loose slot when the projection is narrowed to it.
    assert projection.for_task(0).attributes_for(None) == []
    assert projection.for_task(1).attributes_for(None) == []


def test_the_number_of_slots_never_changes_what_is_required():
    """Case H: a slot is advice, so naming it twice adds nothing (nor does naming it once)."""
    message = "Cho tôi biết TDP của RTX 4070, tức TDP đó là bao nhiêu?"
    once = routed(message, [("HARDWARE", message)], ("ATTRIBUTE", "TDP"))
    twice = routed(message, [("HARDWARE", message)], ("ATTRIBUTE", "TDP"), ("ATTRIBUTE", "TDP"))
    ctx = context()
    answers = []
    for projection in (once, twice):
        ctx.route = projection
        answers.append(requests_catalog_specs(message, ctx))
    assert answers[0] == answers[1] == requests_catalog_specs(message, None)


# --- coverage: what the validator requires ---------------------------------------------------


MESSAGE_B = "Cho tôi biết TDP và VRAM của RTX 4070."


def test_case_b_a_gap_report_is_never_completion_and_one_key_is_only_acknowledgement():
    product = gpu("RTX 4070", tdp="200W", vram="12GB")
    route = routed(MESSAGE_B, [("HARDWARE", MESSAGE_B)], ("ATTRIBUTE", "TDP"), ("ATTRIBUTE", "VRAM"))
    ctx, records = turn(MESSAGE_B, [product], route)
    both = submit(MESSAGE_B, ctx, records, [product], "1:tdp", "1:vram")
    assert both.status == "COMPLETED" and "12GB" in both.text and "200W" in both.text
    reported = submit(MESSAGE_B, ctx, records, [product], "1:tdp", "1:")
    assert reported.status == "UNRESOLVED"  # a report of missing data never completes the task
    assert reported.reason == "PRODUCT_FOUND_BUT_SPEC_MISSING"
    # TDP and VRAM are keys the wording floor recognises, so it still renders the one the model
    # did not bind. The slot adds the requirement; it never removes the floor's own.
    one_key = submit(MESSAGE_B, ctx, records, [product], "1:tdp")
    assert "12GB" in one_key.text and "200W" in one_key.text


MESSAGE_B_UNKNOWN = "Cho tôi biết TDP và xung nhịp của RTX 4070."


def test_case_b_one_key_for_two_slots_is_acknowledgement_when_the_floor_does_not_know_one():
    """LIMIT (CONFIRMED BY SOURCE): the contract cannot say which slot a key answers.

    "xung nhịp" is not a key the wording floor recognises, so only the slot asks for it. One key
    for two slots is accepted and the boost clock is silently absent. Closing it needs the binding
    to name its slot; this pins today's behaviour so the gap is not mistaken for coverage.
    """
    product = gpu("RTX 4070", tdp="200W", boost_clock="2475MHz")
    route = routed(
        MESSAGE_B_UNKNOWN, [("HARDWARE", MESSAGE_B_UNKNOWN)],
        ("ATTRIBUTE", "TDP"), ("ATTRIBUTE", "xung nhịp"),
    )
    ctx, records = turn(MESSAGE_B_UNKNOWN, [product], route)
    both = submit(MESSAGE_B_UNKNOWN, ctx, records, [product], "1:tdp", "1:boost_clock")
    assert both.status == "COMPLETED" and "2475MHz" in both.text
    one = submit(MESSAGE_B_UNKNOWN, ctx, records, [product], "1:tdp")
    assert one.status == "COMPLETED" and "2475MHz" not in one.text
    # Nothing bound and nothing reported: the slot is advice, so this is no repair (only a
    # wording-floor key or an explicit gap report can make an answer incomplete).
    assert submit(MESSAGE_B_UNKNOWN, ctx, records, [product]).status == "COMPLETED"


def test_case_b_omitting_every_binding_is_no_repair_and_the_floor_still_shows_its_keys():
    product = gpu("RTX 4070", tdp="200W", vram="12GB")
    route = routed(MESSAGE_B, [("HARDWARE", MESSAGE_B)], ("ATTRIBUTE", "TDP"), ("ATTRIBUTE", "VRAM"))
    ctx, records = turn(MESSAGE_B, [product], route)
    answer = submit(MESSAGE_B, ctx, records, [product])
    assert answer.status == "COMPLETED"
    assert "200W" in answer.text and "12GB" in answer.text  # the wording floor requires both keys


MESSAGE_A = "So sánh RTX 4060 với RTX 4070, riêng RTX 4070 cho tôi biết thêm TDP và VRAM."


def test_case_a_a_sibling_the_user_did_not_ask_about_is_not_forced_or_flagged():
    older = gpu("RTX 4060", tdp="115W", vram="8GB")
    newer = gpu("RTX 4070", tdp="200W", vram="12GB")
    route = routed(
        MESSAGE_A, [("COMPARE", MESSAGE_A)], ("ATTRIBUTE", "TDP"), ("ATTRIBUTE", "VRAM")
    )
    ctx, records = turn(MESSAGE_A, [older, newer], route, compare=True)
    answer = submit(MESSAGE_A, ctx, records, [older, newer], "2:tdp", "2:vram")
    assert answer.status == "COMPLETED"
    assert "Catalog chưa đủ dữ liệu" not in answer.text


def test_case_g_a_sibling_without_specifications_is_flagged_only_when_nothing_can_answer():
    """Uses an attribute the wording floor does not know, so only the slot asks for it.

    A floor-known key (TDP, VRAM) is required of every selected product by wording alone, which is
    the floor's behaviour and not what the slot scoping decides.
    """
    message = "So sánh RTX 4060 với RTX 4070, riêng RTX 4070 cho tôi biết thêm xung nhịp."
    bare = gpu("RTX 4060")
    rich = gpu("RTX 4070", boost_clock="2475MHz")
    route = routed(message, [("COMPARE", message)], ("ATTRIBUTE", "xung nhịp"))
    ctx, records = turn(message, [bare, rich], route, compare=True)
    answer = submit(message, ctx, records, [bare, rich], "2:boost_clock")
    assert answer.status == "COMPLETED" and "Catalog chưa đủ dữ liệu" not in answer.text
    both_bare = [bare, gpu("RTX 4070")]
    ctx, records = turn(message, both_bare, route, compare=True)
    # Nothing in the catalog can answer: a determined gap, so the answer is UNRESOLVED, not failed.
    unresolved = submit(message, ctx, records, both_bare)
    assert unresolved.status == "UNRESOLVED"
    assert unresolved.reason == "PRODUCT_FOUND_BUT_SPEC_MISSING"


def test_case_c_a_bound_key_is_checked_to_exist_not_to_mean_the_attribute():
    """CONFIRMED BY SOURCE limit: which key answers a slot is the model's late binding."""
    headset = _five_headsets()[2]  # has gear_connection and gear_battery_life
    message = "Cho tôi biết thời lượng pin của tai nghe này."
    route = routed(message, [("HARDWARE", message)], ("ATTRIBUTE", "thời lượng pin"))
    ctx, records = turn(message, [headset], route)
    right = submit(message, ctx, records, [headset], "1:gear_battery_life")
    wrong = submit(message, ctx, records, [headset], "1:gear_connection")
    assert right.status == wrong.status == "COMPLETED"
    # The value shown is always the snapshot's own, never the model's.
    assert "120 giờ" in right.text and "120 giờ" not in wrong.text
    # A key the product does not have never reaches validation: submission rejects it as a repair.
    with pytest.raises(ValueError, match="Unknown specification key 'gear_nonexistent'"):
        submit(message, ctx, records, [headset], "1:gear_nonexistent")


def test_case_d_a_recommendation_asks_for_nothing_and_optional_specs_never_fail_it():
    headsets = _five_headsets()[:3]
    route = routed(HEADSET_MSG, [("SEARCH", HEADSET_MSG)])
    ctx, records = turn(HEADSET_MSG, headsets, route)
    for specs in ([], ["gear_connection"], ["gear_connection", "gear_battery_life"]):
        answer = submit(HEADSET_MSG, ctx, records, headsets, *specs)
        assert answer.status == "COMPLETED"
        assert "Catalog chưa đủ dữ liệu" not in answer.text


# --- the wording floor (Case I) --------------------------------------------------------------


def cpu():
    return gpu("Ryzen 5 7600", threads=12, cores=6)


def test_case_i_without_a_route_the_wording_floor_decides_what_was_asked():
    product = cpu()
    message = "How many threads does it have?"
    present, missing = catalog_fields(message, AnswerCandidate(
        text="x", evidence_refs=[product.evidence_ref]), product, catalog_only=True)
    assert present == {"threads": "12"} and missing is False  # the floor knows this key
    assert requests_catalog_specs(message, None) is True
    ctx = context()
    assert requests_catalog_specs("Cho mình xem CPU", ctx) is False


def test_a_slot_alone_never_requires_a_binding_but_an_explicit_gap_report_still_counts():
    product = cpu()
    message = "Xung nhịp của nó là bao nhiêu?"
    route = routed(message, [("HARDWARE", message)], ("ATTRIBUTE", "xung nhịp"))
    ctx = context()
    ctx.route = route
    # Advice from the router never forces the spec menu: only what the user's wording asks does.
    assert requests_catalog_specs(message, ctx) is requests_catalog_specs(message, None)
    candidate = AnswerCandidate(text="x", evidence_refs=[product.evidence_ref])
    _, unbound_missing = catalog_fields(
        message, candidate, product, catalog_only=True, asked=True, scope=[product]
    )
    assert unbound_missing is False  # nothing bound and nothing reported: no determined gap
    reported = candidate.model_copy(
        update={"catalog_bindings": [CatalogBinding(ref=product.evidence_ref, key=None)]}
    )
    _, reported_missing = catalog_fields(
        message, reported, product, catalog_only=True, asked=True, scope=[product]
    )
    assert reported_missing is True  # a report of missing data is never completion


def test_a_routed_turn_without_slots_adds_no_requirement():
    message = "Cho mình xem CPU"
    route = routed(message, [("SEARCH", message)])
    ctx = context()
    ctx.route = route
    assert requests_catalog_specs(message, ctx) is False
    ctx.route = routed(message, [("SEARCH", message)], ("ATTRIBUTE", "luồng"))
    assert requests_catalog_specs(message, ctx) is False  # the slot is advice, not a requirement


@pytest.mark.parametrize(
    ("message", "extra"),
    [
        ("Shop có card tương thích với B650 không?", []),  # one sentence: the route's label stands
        (
            "Shop có card đồ họa nào không? Card đó tương thích với B650 không?",
            [ToolName.RESEARCH_COMPATIBILITY],  # one clause spanning two requests
        ),
    ],
)
def test_the_floor_only_searches_inside_a_clause_that_spans_several_sentences(message, extra):
    from test_route_coverage import with_route

    ctx = with_route(message, ("SEARCH", message, []))
    tools = [need.tool for need in evidence_needs(message, ctx)]
    assert tools.count(ToolName.SEARCH_CATALOG) == 1
    assert [t for t in tools if t != ToolName.SEARCH_CATALOG] == extra


def test_the_attribute_slot_reaches_every_submission_mode_the_same_way():
    """The router's attribute slot is advice in every submission mode: it requires no binding.

    NATIVE, COMPACT and CONSTRAINED all keep `specs` optional, so an answer that binds nothing is
    judged only by its factual grounding, with or without a slot.
    """
    from test_catalog_recommendation_rendering import (
        ActionKind,
        ReactLimits,
        RepairFeedback,
        _field_menu,
        _submit_constrained,
        catalog_choices,
    )

    from ai_service.capabilities.assistant.react.control_actions import ControlName
    from ai_service.config.qwen import SubmissionMode
    from ai_service.infrastructure.providers.react_model import (
        _build_react_request_internal,
    )

    headsets = _five_headsets()
    ctx, records = _make_turn(HEADSET_MSG, headsets)
    asked = routed(HEADSET_MSG, [("SEARCH", HEADSET_MSG)], ("ATTRIBUTE", "thời lượng pin"))

    def item(mode, **kwargs):
        _, schemas, _ = _build_react_request_internal(
            HEADSET_MSG, records, (ToolName.SEARCH_CATALOG,), kwargs.pop("repair", None), ctx,
            submission_mode=mode, **kwargs,
        )
        submit_ = next(s for s in schemas if s["name"] == ControlName.SUBMIT_RESULT.value)
        return submit_["parameters"]["properties"]["results"]["items"]

    def constrained_item():
        choices = catalog_choices(records, ctx, HEADSET_MSG)
        repair = RepairFeedback(
            code="TASK_INCOMPLETE", missing_fields=["submit_result.results"],
            allowed_next_actions=[ActionKind.FINAL_ANSWER],
        )
        return item(
            SubmissionMode.CONSTRAINED, repair=repair, choices=choices,
            field_menu=_field_menu(choices, ReactLimits()),
        )

    def outcome(mode):
        try:
            if mode == "constrained":
                return _submit_constrained(
                    HEADSET_MSG, ctx, records, explanation="Kết quả theo catalog.",
                    evidence=[1], specs=[],
                ).status
            return submit(HEADSET_MSG, ctx, records, headsets[:1]).status
        except (AnswerValidationError, ValueError):
            return "REPAIR"

    modes = (SubmissionMode.NATIVE, SubmissionMode.COMPACT, SubmissionMode.CONSTRAINED)
    for route in (None, asked):
        ctx.route = route
        for mode in modes:
            assert "specs" not in item(mode).get("required", []), mode  # optional in every first pass
    ctx.route = None
    assert "specs" not in constrained_item()["required"]
    assert outcome("native") == outcome("constrained") == "COMPLETED"  # nothing asked, nothing owed
    ctx.route = asked
    assert "specs" not in constrained_item()["required"]
    assert outcome("native") == outcome("constrained") == "COMPLETED"  # asked: still only advice


# --- isolation between registered tasks, through the production multi-task validator ----------

PART0 = "Cho mình biết TDP của AMD Ryzen 5 7600"
PART1 = "và cho biết thời lượng pin của tai nghe chơi game ổn nhất"
FULL = f"{PART0} {PART1}"


def two_tasks(*, slot_in: int):
    """Two registered ANSWER tasks, one catalog result each, one ATTRIBUTE slot in `slot_in`."""
    from test_catalog_recommendation_rendering import (
        CanonicalRequirementState,
        TaskDraftBatch,
        ToolCall,
        ToolContext,
        ToolRecord,
        ToolResult,
        call_hash,
    )

    from ai_service.capabilities.assistant.react.contracts import CatalogResult

    cpu_ = gpu("AMD Ryzen 5 7600", tdp_watts=65, socket="AM5")
    headset = _five_headsets()[2]
    batch = TaskDraftBatch.model_validate({"tasks": [
        {"kind": "ANSWER", "start": 0, "end": len(PART0), "quote": PART0},
        {"kind": "ANSWER", "start": len(PART0) + 1, "end": len(FULL), "quote": PART1},
    ]})
    route = route_projection(
        TurnRoute(
            clauses=[
                RouteClause(kind=RequestIntent.HARDWARE, quote=PART0),
                RouteClause(kind=RequestIntent.SEARCH, quote=PART1),
            ],
            slots=[RouteSlot(
                kind="ATTRIBUTE", quote="TDP" if slot_in == 0 else "thời lượng pin"
            )],
            sources=["STORE"], mutation_intent=False, requires_clarification=False,
        ).model_dump(mode="json"),
        FULL, batch.model_dump(mode="json"),
    )
    run_id = uuid4()
    ctx = ToolContext(
        account_id=uuid4(), conversation_id=uuid4(), run_id=run_id,
        requirements=CanonicalRequirementState(), read_catalog_allowed=True,
        execution_allowed=True, task_message=FULL, requested_tasks=batch, route=route,
        completion_requirements=[CompletionRequirement(kind="ANSWER")] * 2,
    )
    rows = []
    for call_id, query, product in (("c_cpu", "Ryzen 5 7600", cpu_), ("c_hs", "tai nghe", headset)):
        call = ToolCall(call_id=call_id, name=ToolName.SEARCH_CATALOG, arguments={"query": query})
        result = ToolResult(
            tool_call_id=call_id, tool=ToolName.SEARCH_CATALOG, status="COMPLETED",
            input_hash=call_hash(call, ctx), constraints_revision=0,
            result=CatalogResult(products=[product]), evidence_refs=[product.evidence_ref],
        )
        rows.append((ToolRecord(call=call, result=result, origin_run_id=run_id), result))
    return ctx, [r for r, _ in rows], [x for _, x in rows], cpu_, headset


def validate_tasks(ctx, records, ledger, items):
    from test_catalog_recommendation_rendering import (
        PCBuildApplicationService,
        submission_decision,
    )

    from ai_service.capabilities.assistant.react.outcomes import validate_task_answers

    decision = submission_decision({"results": items}, records, ctx)
    return validate_task_answers(
        decision.action, ledger, ctx, ctx.completion_requirements, PCBuildApplicationService()
    )


def results(cpu_, headset, *, first, second):
    return [
        {"task_index": 0, "explanation": "TDP theo catalog.", "refs": [cpu_.evidence_ref],
         "specs": first},
        {"task_index": 1, "explanation": "Tai nghe phù hợp.", "refs": [headset.evidence_ref],
         "specs": second},
    ]


def test_an_unanswered_slot_fails_no_task_and_a_gap_report_stays_with_its_own_task():
    ctx, records, ledger, cpu_, headset = two_tasks(slot_in=0)
    advice_only = validate_tasks(ctx, records, ledger, results(cpu_, headset, first=[], second=[]))
    assert [o.status for o in advice_only.task_outcomes] == ["COMPLETED", "COMPLETED"]
    answered = results(cpu_, headset, first=["1:tdp_watts"], second=[])
    done = validate_tasks(ctx, records, ledger, answered)
    assert [o.status for o in done.task_outcomes] == ["COMPLETED", "COMPLETED"]
    # The model reports a determined gap for the CPU task only: that task alone is unresolved.
    reported = validate_tasks(ctx, records, ledger, results(cpu_, headset, first=["1:"], second=[]))
    assert [o.status for o in reported.task_outcomes] == ["UNRESOLVED", "COMPLETED"]


def test_a_second_tasks_gap_report_does_not_touch_the_first_task():
    ctx, records, ledger, cpu_, headset = two_tasks(slot_in=1)
    reported = validate_tasks(
        ctx, records, ledger, results(cpu_, headset, first=["1:tdp_watts"], second=["1:"])
    )
    assert [o.status for o in reported.task_outcomes] == ["COMPLETED", "UNRESOLVED"]
    done = validate_tasks(
        ctx, records, ledger,
        results(cpu_, headset, first=["1:tdp_watts"], second=["1:gear_battery_life"]),
    )
    assert [o.status for o in done.task_outcomes] == ["COMPLETED", "COMPLETED"]
    assert "120 giờ" in done.text


def test_without_the_narrowing_every_task_would_inherit_the_slot():
    """The projection alone is turn-wide; it is the per-task validator that scopes it."""
    ctx, *_ = two_tasks(slot_in=0)
    assert ctx.route.attributes_for(0) == ["TDP"] and ctx.route.attributes_for(1) == []
    assert ctx.route.for_task(1).attributes_for(None) == []
