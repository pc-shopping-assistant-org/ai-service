"""Use M2 for tool choice and reject shotgun batches and non-exposed calls."""

from pydantic import ValidationError

from ai_service.application.ports.catalog import canonical_category
from ai_service.capabilities.assistant.react.contracts import (
    TOOL_SCHEMAS,
    SearchCatalogArgs,
)
from benchmark.runner.adapters.base import AdapterResponse
from benchmark.runner.evaluator import BenchmarkEvaluator

from .dataset import CATEGORIES, Example


def category_codes(value: str) -> set[str]:
    """Mirror BackendProductCatalog._resolve_category_ids: code first, then name."""
    term = canonical_category(value).casefold()
    return {code for code in CATEGORIES if code.casefold() == term} or {
        code for code, names in CATEGORIES.items()
        if any(term in name.casefold() for name in names)
    }


def argument_error(example: Example, response: AdapterResponse) -> str | None:
    """Score arguments only after tool selection passes. Labels never enter request()."""
    for call in response.tool_calls:
        try:
            args = TOOL_SCHEMAS[example.expected].model_validate(call.arguments)
        except ValidationError as error:
            issues = []
            for e in error.errors(include_url=False)[:3]:
                field = ".".join(map(str, e["loc"])) or "arguments"
                value = str(e["input"])[:100]
                detail = e["msg"]
                if e["type"] == "less_than_equal":
                    detail = f"exceeds schema maximum of {e['ctx']['le']}"
                issues.append(f"{call.name}.{field}={value}: {detail}")
            return " | ".join(issues)
        if isinstance(args, SearchCatalogArgs):
            if args.category:
                codes = category_codes(args.category)
                if not codes:
                    return f"category={args.category!r} is unknown. Omit category and use a product keyword."
                if codes != {example.category}:
                    expected = example.category or "no category filter"
                    return f"category={args.category!r} does not identify the requested product. Expected {expected}."
            if example.max_price and args.max_price not in (
                example.max_price,
                example.max_price - 1,
            ):
                return f"max_price={args.max_price!r}, expected {example.max_price - 1} or {example.max_price} VND."
            keyword = (args.query or "").replace(" ", "").casefold()
            if any(term.casefold() not in keyword for term in example.terms):
                return f"query={args.query!r} must include {', '.join(example.terms)}."
    return None


def assess(
    evaluator: BenchmarkEvaluator,
    example: Example,
    response: AdapterResponse,
    offered: set[str],
) -> tuple[float, str]:
    if response.provider_error:
        raise RuntimeError(response.format_error or "Provider failed")
    if not response.is_valid_format or response.finish_reason == "length":
        return 0.0, "Return a complete native tool call with JSON object arguments."
    names = {call.name for call in response.tool_calls}
    received = ", ".join(sorted(names))
    if example.expected == "RESPOND":
        if names:
            return 0.0, f"Direct response expected. Received {received}."
        if not (response.raw_text or "").strip():
            return 0.0, "Expected a non-empty direct response."
        return 1.0, "Correct direct response selection."
    expected = example.expected.value
    if expected not in offered:
        raise ValueError(
            "Runtime filtered the expected action. Exclude this input before optimization."
        )
    if not names:
        return 0.0, f"Expected {expected}, but no tool was called."
    if names - offered:
        return 0.0, f"Expected {expected}, received unoffered action(s): {received}."
    turn = {
        "assertions": [
            {
                "id": "selection",
                "metric": "M2",
                "type": "tool_selected",
                "mandatory": True,
                "params": {
                    "allowed_tools": [expected],
                    "disallowed_tools": sorted(offered - {expected}),
                },
            }
        ]
    }
    result = evaluator.evaluate_turn(turn, response, None, [])
    check = next(a for a in result.assertion_results if a.assertion_id == "selection")
    if check.status not in {"PASS", "FAIL"}:
        raise ValueError(check.details)
    if check.passed and names == {expected}:
        return 1.0, "Correct tool selection."
    return (
        0.0,
        f"Expected {expected}, received {received}.",
    )
