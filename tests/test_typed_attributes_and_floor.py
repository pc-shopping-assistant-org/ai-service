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
    attributes_unaccounted,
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
            mutation_intent=False,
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


def test_one_attribute_named_twice_in_a_task_is_one_obligation():
    message = "Cho tôi biết TDP của RTX 4070, tức TDP đó là bao nhiêu?"
    projection = routed(message, [("HARDWARE", message)], ("ATTRIBUTE", "TDP"), ("ATTRIBUTE", "TDP"))
    assert projection.attributes_for(None) == ["TDP"]  # Case H


# --- coverage: what the validator requires ---------------------------------------------------


MESSAGE_B = "Cho tôi biết TDP và VRAM của RTX 4070."


def test_case_b_one_binding_for_two_attributes_is_incomplete_unless_a_gap_is_reported():
    product = gpu("RTX 4070", tdp="200W", vram="12GB")
    route = routed(MESSAGE_B, [("HARDWARE", MESSAGE_B)], ("ATTRIBUTE", "TDP"), ("ATTRIBUTE", "VRAM"))
    ctx, records = turn(MESSAGE_B, [product], route)
    with pytest.raises(AnswerValidationError) as raised:
        submit(MESSAGE_B, ctx, records, [product], "1:tdp")
    assert raised.value.missing_fields == ["submit_result.specs"]
    both = submit(MESSAGE_B, ctx, records, [product], "1:tdp", "1:vram")
    assert both.status == "COMPLETED" and "12GB" in both.text and "200W" in both.text
    honest = submit(MESSAGE_B, ctx, records, [product], "1:tdp", "1:")
    assert honest.reason == "PRODUCT_FOUND_BUT_SPEC_MISSING"  # the gap is reported, not hidden


def test_case_b_omitting_every_binding_cannot_hide_a_requested_attribute():
    product = gpu("RTX 4070", tdp="200W", vram="12GB")
    route = routed(MESSAGE_B, [("HARDWARE", MESSAGE_B)], ("ATTRIBUTE", "TDP"), ("ATTRIBUTE", "VRAM"))
    ctx, records = turn(MESSAGE_B, [product], route)
    with pytest.raises(AnswerValidationError):
        submit(MESSAGE_B, ctx, records, [product])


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
    bare = gpu("RTX 4060")
    rich = gpu("RTX 4070", tdp="200W", vram="12GB")
    route = routed(
        MESSAGE_A, [("COMPARE", MESSAGE_A)], ("ATTRIBUTE", "TDP"), ("ATTRIBUTE", "VRAM")
    )
    ctx, records = turn(MESSAGE_A, [bare, rich], route, compare=True)
    answer = submit(MESSAGE_A, ctx, records, [bare, rich], "2:tdp", "2:vram")
    assert answer.status == "COMPLETED" and "Catalog chưa đủ dữ liệu" not in answer.text
    both_bare = [bare, gpu("RTX 4070")]
    ctx, records = turn(MESSAGE_A, both_bare, route, compare=True)
    with pytest.raises(AnswerValidationError):
        submit(MESSAGE_A, ctx, records, both_bare)  # nothing bound, nothing in the catalog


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
    with pytest.raises(AnswerValidationError):  # a key the product does not have is rejected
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


def test_a_slot_adds_the_requirement_the_floor_does_not_recognise():
    product = cpu()
    message = "Xung nhịp của nó là bao nhiêu?"
    route = routed(message, [("HARDWARE", message)], ("ATTRIBUTE", "xung nhịp"))
    candidate = AnswerCandidate(text="x", evidence_refs=[product.evidence_ref])
    assert attributes_unaccounted(route.attributes_for(None), candidate) is True
    bound = candidate.model_copy(
        update={"catalog_bindings": [CatalogBinding(ref=product.evidence_ref, key="cores")]}
    )
    assert attributes_unaccounted(route.attributes_for(None), bound) is False
    reported = candidate.model_copy(
        update={"catalog_bindings": [CatalogBinding(ref=product.evidence_ref, key=None)]}
    )
    assert attributes_unaccounted(route.attributes_for(None), reported) is False


def test_a_routed_turn_without_slots_adds_no_requirement():
    message = "Cho mình xem CPU"
    route = routed(message, [("SEARCH", message)])
    candidate = AnswerCandidate(text="x", evidence_refs=["catalog:1"])
    assert attributes_unaccounted(route.attributes_for(None), candidate) is False
    ctx = context()
    ctx.route = route
    assert requests_catalog_specs(message, ctx) is False
    ctx.route = routed(message, [("SEARCH", message)], ("ATTRIBUTE", "luồng"))
    assert requests_catalog_specs(message, ctx) is True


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
    """A requested attribute makes specs/missing_specs_for part of the submission in each mode."""
    from ai_service.capabilities.assistant.react.contracts import ControlName
    from ai_service.config.qwen import SubmissionMode
    from ai_service.infrastructure.providers.react_model import _build_react_request_internal

    ctx, records = _make_turn(HEADSET_MSG, _five_headsets())

    def item(mode):
        _, schemas, _ = _build_react_request_internal(
            HEADSET_MSG, records, (ToolName.SEARCH_CATALOG,), None, ctx, submission_mode=mode
        )
        submit_ = next(s for s in schemas if s["name"] == ControlName.SUBMIT_RESULT.value)
        return submit_["parameters"]["properties"]["results"]["items"]

    modes = (SubmissionMode.NATIVE, SubmissionMode.COMPACT, SubmissionMode.CONSTRAINED)
    for mode in modes:
        assert "specs" not in item(mode).get("required", [])  # no attribute asked
    ctx.route = routed(HEADSET_MSG, [("SEARCH", HEADSET_MSG)], ("ATTRIBUTE", "ổn nhất"))
    for mode in modes:
        assert "specs" in item(mode).get("required", []), mode  # the slot makes it required
