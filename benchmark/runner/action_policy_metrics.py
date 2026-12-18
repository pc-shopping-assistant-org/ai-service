"""Paired benchmark measurements for native action offers and repair."""

from collections import Counter
from statistics import mean
from typing import Any

from .evaluator import TestCaseEvaluation
from .production_contract import canonical_tool_name


def action_turn_measurement(
    expected: dict[str, Any],
    events: list[dict[str, Any]],
    model_events: list[dict[str, Any]],
    elapsed_ms: float,
) -> dict[str, Any]:
    measurement: dict[str, Any] = {
        "event": "action_measurement",
        "latency_ms": elapsed_ms,
    }
    # A single required lookup can run immediately. Parallel calls are measured
    # only when the manifest explicitly declares every independently required call.
    tools = {canonical_tool_name(name) for name in expected.get("tools", [])}
    mode = expected.get("tool_call_mode")
    explicit_parallel = {
        canonical_tool_name(call["name"]) for call in expected.get("tool_calls", [])
    }
    if not (
        (mode == "single" and len(tools) == 1)
        or (mode == "parallel" and len(tools) > 1 and tools == explicit_parallel)
    ):
        return measurement

    schema = next(
        (event for event in events if event["event"] == "action_schema"), None
    )
    offer = next((event for event in events if event["event"] == "action_offer"), None)
    first = next(
        (
            event
            for event in model_events
            if event["event"] == "model_response" and not event.get("structured_output")
        ),
        None,
    )
    if schema is None:
        return measurement
    exposed = set(schema["tools"])
    eligible = tools.intersection(offer["eligible_tools"] if offer else exposed)
    measurement.update(
        required_actions=len(tools),
        eligible_required_actions=len(eligible),
        exposed_actions=len(exposed) if eligible else 0,
        relevant_exposed_actions=len(eligible & exposed),
        needed_actions_filtered=len(eligible - exposed),
    )
    if first is not None and eligible == tools:
        chosen = {
            canonical_tool_name(call["name"]) for call in first.get("tool_calls", [])
        }
        measurement["correct_first_selection"] = chosen == tools
    return measurement


def repair_breakdown(results: list[TestCaseEvaluation]) -> dict[str, Any]:
    """Count ``react_repair`` by code, apart from the repair a routing recovery issues.

    A tool-level routing recovery emits ``routing_recovery`` and then its own
    ``react_repair`` (INVALID_ACTION); that repair is attributed to the recovery, not to
    validation. The MISSING_EVIDENCE widening emits no event of its own, so it is read from
    the ``widened`` field of the offers.
    """
    validation: Counter[str] = Counter()
    recovery_repairs = 0
    widenings: Counter[str] = Counter()
    for row in results:
        previous = ""
        for event in row.trace:
            if event["event"] == "react_repair":
                if previous == "routing_recovery":
                    recovery_repairs += 1
                else:
                    validation[str(event.get("code"))] += 1
            elif event["event"] == "action_offer" and event.get("widened"):
                widenings[str(event["widened"])] += 1
            previous = event["event"]
    return {
        "validation_repairs": sum(validation.values()),
        "validation_repairs_by_code": dict(validation),
        "routing_recovery_repairs": recovery_repairs,
        "offer_widenings": dict(widenings),
    }


def router_fallback_causes(results: list[TestCaseEvaluation]) -> dict[str, int]:
    """Fallbacks by ``reason:failure:status`` (older traces carry the reason only)."""
    causes: Counter[str] = Counter()
    for row in results:
        for event in row.trace:
            if event["event"] == "turn_route" and event.get("fallback"):
                causes[
                    f"{event.get('reason')}:{event.get('failure') or '-'}:"
                    f"{event.get('status_code') or '-'}"
                ] += 1
    return dict(causes)


def action_policy_summary(
    results: list[TestCaseEvaluation], *, mode: str, model: str
) -> dict[str, Any]:
    counts = Counter(row.outcome for row in results)
    scored = [row for row in results if row.outcome in {"PASS", "FAIL"}]
    events = [event for row in results for event in row.trace]
    event_counts = Counter(event["event"] for event in events)
    measurements = [event for event in events if event["event"] == "action_measurement"]
    eligible = sum(row.get("eligible_required_actions", 0) for row in measurements)
    filtered = sum(row.get("needed_actions_filtered", 0) for row in measurements)
    exposed = sum(row.get("exposed_actions", 0) for row in measurements)
    relevant = sum(row.get("relevant_exposed_actions", 0) for row in measurements)
    routes = [e for e in events if e["event"] == "turn_route"]
    router_responses = [e for e in events if e.get("structured_output") == "TurnRoute"
                        and e["event"] == "model_response"]
    grounding = [int(a.passed) for row in scored for turn in row.turn_evaluations
                 for a in turn.assertion_results if a.metric == "M4" and a.passed is not None]
    selection = [
        row["correct_first_selection"]
        for row in measurements
        if "correct_first_selection" in row
    ]
    offers = [event for event in events if event["event"] == "action_offer"]
    schemas = [event for event in events if event["event"] == "action_schema"]
    case_ms = sorted(
        sum(e["latency_ms"] for e in row.trace if e["event"] == "action_measurement")
        for row in scored
        if any(e["event"] == "action_measurement" for e in row.trace)
    )
    token_totals = [
        row.usage["total_tokens"] for row in scored if "total_tokens" in row.usage
    ]

    def average(values: list[int]) -> float | None:
        return mean(values) if values else None

    def percentile(p: float) -> float | None:
        if not case_ms:
            return None
        index = (len(case_ms) - 1) * p
        left = int(index)
        right = min(left + 1, len(case_ms) - 1)
        return case_ms[left] + (case_ms[right] - case_ms[left]) * (index - left)

    return {
        "mode": mode,
        "model": model,
        "outcomes": dict(counts),
        "tsr": counts["PASS"] / len(scored) if scored else None,
        "first_tool_selection_accuracy": average(selection),
        "first_tool_selection_turns": len(selection),
        "required_but_ineligible": sum(
            row.get("required_actions", 0) for row in measurements
        )
        - eligible,
        "false_exclusion_rate": filtered / eligible if eligible else None,
        "routing_modes": sorted({e["routing_mode"] for e in offers if "routing_mode" in e}),
        "routing_recall": relevant / eligible if eligible else None,
        "routing_precision": relevant / exposed if exposed else None,
        "router_fallbacks": sum(e["fallback"] for e in routes),
        "router_fallback_causes": router_fallback_causes(results),
        "router_responses": len(router_responses),
        "router_latency_ms": sum(e["latency_ms"] for e in routes),
        "router_tokens": sum(e["usage"]["total_tokens"] for e in router_responses)
            if all("total_tokens" in e.get("usage", {}) for e in router_responses) else None,
        "grounding_m4": average(grounding),
        "scenario_usage": [
            {"case": row.case_id, "repetition": row.repetition, "outcome": row.outcome,
             "provider_tokens": row.usage.get("total_tokens"),
             "schema_tokens": sum(e.get("schema_tokens") or 0 for e in row.trace
                                  if e["event"] == "action_schema"),
             "provider_ms": sum(e.get("latency_ms") or 0 for e in row.trace
                                if e["event"] == "model_response")}
            for row in results
        ],
        "expected_eligible_actions": eligible,
        "false_exclusions": filtered,
        "model_requests_observed": len(schemas),
        "mean_business_tools_before": average(
            [len(e.get("eligible_tools", e["tools"])) for e in (offers or schemas)]
        ),
        "mean_business_tools_after": average([len(e["tools"]) for e in schemas]),
        "mean_controls_before": average(
            [
                len(e.get("eligible_controls", e["controls"]))
                for e in (offers or schemas)
            ]
        ),
        "mean_controls_after": average([len(e["controls"]) for e in schemas]),
        "mean_schema_bytes": average([e["schema_bytes"] for e in schemas]),
        "mean_estimated_schema_tokens": average(
            [e["schema_tokens"] for e in schemas if e.get("schema_tokens") is not None]
        ),
        "schema_token_estimators": sorted(
            {e["token_estimator"] for e in schemas if e.get("token_estimator")}
        ),
        "mean_provider_tokens_per_scored_case": average(token_totals),
        "cases_with_provider_usage": len(token_totals),
        "case_latency_p50_ms": percentile(0.50),
        "case_latency_p95_ms": percentile(0.95),
        "broad_fallbacks": sum(bool(e.get("broad_fallback")) for e in offers),
        "routing_recoveries": event_counts["routing_recovery"],
        # Retained for artifact compatibility: the runtime no longer emits semantic_repair.
        "semantic_repairs": event_counts["semantic_repair"],
        "react_repairs": event_counts["react_repair"],
        **repair_breakdown(results),
        "rejections": dict(
            Counter(e["reason"] for e in events if e["event"] == "action_rejected")
        ),
    }
