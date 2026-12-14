"""Fast component regression runner reusing official dataset JSONs and canonical BenchmarkEvaluator.

Runs single-turn catalog lookup/comparison/missing-data cases (tagged 'fast_component')
directly through production NativeFlexibleModel (with Phase 2.1 Short Handles + Minimal Schema),
validate_final_answer, and canonical BenchmarkEvaluator — no duplicated evaluator or fake rules.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import httpx

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from ai_service.capabilities.assistant.react.actions import (
    ActionKind,
    FinalAnswerAction,
    RepairFeedback,
    RespondAction,
)
from ai_service.capabilities.assistant.react.contracts import (
    CatalogResult,
    ComparisonResult,
    CompletionRequirement,
    ProductEvidence,
    ReactLimits,
    ToolCall,
    ToolContext,
    ToolName,
    ToolRecord,
    ToolResult,
)
from ai_service.capabilities.assistant.react.control_actions import (
    submission_decision,
)
from ai_service.capabilities.assistant.react.outcomes import (
    validate_final_answer,
)
from ai_service.capabilities.assistant.react.submissions import (
    catalog_choices,
)
from ai_service.capabilities.assistant.react.tools import call_hash
from ai_service.capabilities.assistant.requirements.contracts import (
    CanonicalRequirementState,
)
from ai_service.capabilities.pc_builder.application.service import (
    PCBuildApplicationService,
)
from ai_service.config.qwen import SubmissionMode
from ai_service.infrastructure.providers.react_model import (
    _build_react_request_internal,
    _field_menu,
    _resolve_catalog_selection,
)
from benchmark.runner.adapters.base import AdapterResponse, ModelToolCall
from benchmark.runner.evaluator import BenchmarkEvaluator
from benchmark.runner.structured_assertions import extract_published_facts

DATASET_MAP = {
    "smoke": REPO_ROOT / "benchmark" / "dataset" / "smoke_suite.json",
    "common": REPO_ROOT / "benchmark" / "dataset" / "common_regression_suite.json",
    "unseen_holdout": REPO_ROOT / "benchmark" / "dataset" / "unseen_holdout_suite.json",
}
CATALOG_PATH = REPO_ROOT / "benchmark" / "fixtures" / "catalog_snapshot.json"
ALLOWED_TOOLS = (
    ToolName.SEARCH_CATALOG,
    ToolName.GET_PRODUCT_DETAILS,
    ToolName.COMPARE_PRODUCTS,
)


def _to_product(row: dict[str, Any]) -> ProductEvidence:
    pid = UUID(row["product_id"])
    variant = row["variants"][0]
    return ProductEvidence(
        product_id=pid,
        name=row["product_name"],
        price_vnd=variant.get("price"),
        in_stock=bool((variant.get("quantity") or 0) > 0),
        seo_name=row.get("seo_name"),
        specifications=dict(row.get("specifications") or {}),
        evidence_ref=f"catalog:product:{pid}",
        retrieved_at=datetime(2026, 12, 13, 0, 0, tzinfo=UTC),
    )


def _lc_to_openai(lc_messages: list[Any]) -> list[dict[str, Any]]:
    role_map = {"system": "system", "human": "user", "ai": "assistant", "tool": "tool"}
    out = []
    for msg in lc_messages:
        role = role_map[msg.type]
        entry: dict[str, Any] = {"role": role, "content": msg.content or ""}
        if role == "assistant" and getattr(msg, "tool_calls", None):
            entry["tool_calls"] = [
                {"id": tc["id"], "type": "function", "function": {"name": tc["name"], "arguments": json.dumps(tc["args"], ensure_ascii=False)}}
                for tc in msg.tool_calls
            ]
        elif role == "tool":
            entry["tool_call_id"] = msg.tool_call_id
        out.append(entry)
    return out


def _call_llm(base_url: str, api_key: str, model: str, messages: list[dict[str, Any]], *, tools: list[dict[str, Any]] | None = None, json_schema: dict[str, Any] | None = None) -> tuple[dict[str, Any], float]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "top_p": 0.95,
        "max_tokens": 2048,
        "reasoning_effort": "none",
    }
    if tools is not None:
        payload["tools"] = [
            {"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["parameters"]}}
            for t in tools
        ]
    if json_schema is not None:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "submit_result", "strict": True, "schema": json_schema},
        }
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    t0 = time.perf_counter()
    with httpx.Client(timeout=240.0) as client:
        resp = client.post(f"{base_url.rstrip('/')}/chat/completions", json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()
    return data, time.perf_counter() - t0


def run_fast_case(case: dict[str, Any], catalog_by_id: dict[str, dict[str, Any]], *, base_url: str, api_key: str, model: str, evaluator: BenchmarkEvaluator) -> dict[str, Any]:
    turn = case["turns"][0]
    message = turn["user_input"]
    ref_pids = case.get("referenced_product_ids") or []
    products = [_to_product(catalog_by_id[pid]) for pid in ref_pids]
    is_compare = case["category_name"] == "Product Comparison" and len(products) >= 2

    tasks = (
        [CompletionRequirement(kind="COMPARE", product_ids=[p.product_id for p in products])]
        if is_compare
        else [CompletionRequirement(kind="ANSWER")]
    )
    ctx = ToolContext(
        account_id=uuid4(),
        conversation_id=uuid4(),
        run_id=uuid4(),
        task_message=message,
        requirements=CanonicalRequirementState(revision=0),
        completion_requirements=tasks,
        read_catalog_allowed=True,
        execution_allowed=True,
    )
    tool_name = "compare_products" if is_compare else "search_catalog"
    if is_compare:
        call_args: dict[str, Any] = {"queries": [p.name for p in products]}
    elif products:
        call_args = {"query": products[0].name}
    else:
        # Absent-product lookup: extract concise SKU query from parentheses if present
        title = case["name"]
        query = title.split("(", 1)[1].rsplit(")", 1)[0].strip() if "(" in title and ")" in title else title.split(":")[-1].strip()
        call_args = {"query": query}
    call = ToolCall(call_id=f"call_{case['id'].lower()}", name=tool_name, arguments=call_args)
    payload = ComparisonResult(products=products) if is_compare else CatalogResult(products=products)
    result = ToolResult(
        tool=tool_name,
        tool_call_id=call.call_id,
        status="COMPLETED",
        input_hash=call_hash(call, ctx),
        constraints_revision=0,
        result=payload,
        evidence_refs=[p.evidence_ref for p in products],
    )
    records = [ToolRecord(call=call, result=result, origin_run_id=ctx.run_id)]

    limits = ReactLimits()
    service = PCBuildApplicationService()
    choices = catalog_choices(records, ctx, message)
    field_menu = _field_menu(choices, limits)

    # Start directly in production CONSTRAINED mode for fast component regression
    repair = RepairFeedback(code="TASK_INCOMPLETE", allowed_next_actions=[ActionKind.FINAL_ANSWER])
    total_elapsed = 0.0
    total_prompt = 0
    total_comp = 0
    accepted = False
    published_text = ""
    submitted_refs: list[str] = []
    selected_bindings: list[dict[str, str]] = []
    bound_keys: list[str | None] = []
    last_error: str | None = None
    attempts = 0

    for _ in range(2):
        attempts += 1
        lc_msgs, schemas, _ = _build_react_request_internal(
            message, records, ALLOWED_TOOLS, repair, ctx,
            limits=limits, submission_mode=SubmissionMode.CONSTRAINED,
            choices=choices, field_menu=field_menu,
        )
        data, dt = _call_llm(base_url, api_key, model, _lc_to_openai(lc_msgs), json_schema=schemas[0]["parameters"])
        total_elapsed += dt
        usage = data.get("usage") or {}
        total_prompt += usage.get("prompt_tokens", 0)
        total_comp += usage.get("completion_tokens", 0)
        content = (data["choices"][0]["message"].get("content") or "").strip()
        try:
            raw = json.loads(content)
            bindings = _resolve_catalog_selection(raw["results"][0], choices, field_menu) if choices else []
            decision = submission_decision(raw, records, ctx)
            if bindings and isinstance(decision.action, FinalAnswerAction):
                decision.action.answer.catalog_bindings = bindings
            elif bindings and isinstance(decision.action, RespondAction):
                decision.action.catalog_bindings = bindings
            if not isinstance(decision.action, FinalAnswerAction):
                raise TypeError(f"Unexpected action {decision.action.kind}")
            validated = validate_final_answer(decision.action, [result], ctx, tasks, service, user_message=message)
            accepted = True
            published_text = validated.text
            submitted_refs = list(validated.evidence_refs)
            selected_bindings = [
                {"evidence_ref": b.ref, "field": b.key}
                for b in decision.action.answer.catalog_bindings
                if b.ref and b.key
            ]
            bound_keys = [b.key for b in decision.action.answer.catalog_bindings]
            break
        except (ValueError, TypeError, KeyError, IndexError, json.JSONDecodeError) as exc:
            last_error = str(exc)
            repair = RepairFeedback(code="MISSING_EVIDENCE", allowed_next_actions=[ActionKind.FINAL_ANSWER])

    # Evaluate using the canonical BenchmarkEvaluator (zero duplicated evaluator!)
    dumped_products = [p.model_dump(mode="json") for p in products]
    accepted_prods = [p for p in dumped_products if p.get("evidence_ref") in set(submitted_refs)]
    published_facts, incomplete_pids = extract_published_facts(published_text, accepted_prods)
    obs_dict = {
        "status": "SUCCESS" if accepted else "FAILED",
        "accepted_evidence_refs": submitted_refs if accepted else [],
        "selected_bindings": selected_bindings,
        "published_facts": published_facts,
        "incomplete_spec_products": sorted(incomplete_pids),
        "tools_executed": [{
            "tool": tool_name,
            "status": "COMPLETED",
            "products": dumped_products,
            "evidence_refs": [p.evidence_ref for p in products],
        }]
    }
    eval_calls = [
        ModelToolCall(call_id=call.call_id, name=tool_name, arguments=call_args),
        ModelToolCall(call_id="submit_1", name="submit_result", arguments={"results": [{"explanation": published_text, "refs": submitted_refs}]}),
    ]
    adapter_resp = AdapterResponse(
        raw_text=published_text,
        tool_calls=eval_calls,
        action_kind="FINAL_ANSWER",
    )
    turn_eval = evaluator.evaluate_turn(turn, adapter_resp, obs_dict, [])
    return {
        "id": case["id"],
        "name": case["name"],
        "category": case["category_name"],
        "difficulty": case.get("difficulty"),
        "runtime_accepted": accepted,
        "evaluator_outcome": turn_eval.outcome if accepted else "FAIL",
        "attempts": attempts,
        "bound_keys": bound_keys,
        "elapsed_s": round(total_elapsed, 2),
        "prompt_tokens": total_prompt,
        "completion_tokens": total_comp,
        "published_text": published_text,
        "error": last_error,
        "assertion_results": [
            {"id": a.assertion_id, "metric": a.metric, "status": a.status, "details": a.details}
            for a in turn_eval.assertion_results
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast component regression reusing canonical dataset & evaluator")
    parser.add_argument("--suite", choices=["smoke", "common", "unseen_holdout"], default="smoke")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    parser.add_argument("--api-key", default="ollama")
    parser.add_argument("--model", default="qwen3:8b-16k")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    catalog_by_id = {str(r["product_id"]): r for r in json.loads(CATALOG_PATH.read_text(encoding="utf-8"))}
    all_cases = json.loads(DATASET_MAP[args.suite].read_text(encoding="utf-8"))["cases"]
    fast_cases = [c for c in all_cases if "fast_component" in (c.get("tags") or [])]
    if args.limit > 0:
        fast_cases = fast_cases[: args.limit]

    evaluator = BenchmarkEvaluator()
    print(f"=== Fast Component Regression: suite={args.suite} ({len(fast_cases)} fast_component cases) model={args.model} ===", flush=True)
    rows = []
    for c in fast_cases:
        res = run_fast_case(c, catalog_by_id, base_url=args.base_url, api_key=args.api_key, model=args.model, evaluator=evaluator)
        rows.append(res)
        print(
            f"  {res['id']} [{res['difficulty']:8}] rt_acc={res['runtime_accepted']!s:5} eval={res['evaluator_outcome']:10} "
            f"att={res['attempts']} {res['elapsed_s']:5.1f}s tok={res['prompt_tokens']}/{res['completion_tokens']} keys={res['bound_keys']}",
            flush=True,
        )

    passed = sum(1 for r in rows if r["evaluator_outcome"] == "PASS")
    rt_acc = sum(1 for r in rows if r["runtime_accepted"])
    avg_lat = statistics.mean(r["elapsed_s"] for r in rows) if rows else 0.0
    print(f"\nSUMMARY: PASS={passed}/{len(rows)} ({passed/len(rows)*100:.1f}%) | RuntimeAcc={rt_acc}/{len(rows)} | AvgLatency={avg_lat:.2f}s", flush=True)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"suite": args.suite, "model": args.model, "results": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved baseline to {args.output}", flush=True)


if __name__ == "__main__":
    main()
