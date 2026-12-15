"""Live Qwen3-8B-16K End-to-End Evaluation for Web Research v2 (post-integrity fixes).

Runs 4 representative scenarios end-to-end through the REAL ProductionAgentRuntime,
REAL frozen catalog snapshot, REAL isolated external HTTPX client (SafeAsyncHTTPTransport),
REAL DuckDuckGoSearchAdapter (bounded retry/backoff), REAL 1-pass TrafilaturaReader, and
REAL local Ollama `qwen3:8b-16k` (Policy D, Routing OFF, Constrained submission):
  1. E2E-01-SINGLE-REVIEW: Single-product peripheral review (HyperX Cloud III Wired)
  2. E2E-02-MULTI-COMPARE: Direct multi-product benchmark comparison (RTX 5070 vs RTX 4070 Super)
  3. E2E-03-CATALOG-WEB:   Mixed Catalog price + live Web review (Corsair RM850e)
  4. E2E-04-MULTI-INTENT:  PC Build (20M 1080p) + Web Research (RTX 5070 1440p review)

Usage:
    UV_CACHE_DIR=/tmp/pc-shopping-uv-cache uv run python -u -m benchmark.web_research.live_qwen_e2e \
        --out benchmark/results/web_research_v2_live_qwen_e2e.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

from ai_service.capabilities.assistant.react.tools import ToolDispatcher
from ai_service.capabilities.pc_builder.application.service import (
    PCBuildApplicationService,
)
from ai_service.capabilities.web_search.source_policy import ResearchSourcePolicy
from ai_service.infrastructure.hardware import LocalHardwareRuleEngine
from ai_service.infrastructure.search.duckduckgo_adapter import DuckDuckGoSearchAdapter
from ai_service.infrastructure.search.http_safety import create_external_web_client
from ai_service.infrastructure.search.trafilatura_reader import TrafilaturaReader
from benchmark.runner.adapters.openai_compatible import OpenAICompatibleAdapter
from benchmark.runner.config import load_config
from benchmark.runner.production_runtime import ProductionAgentRuntime

E2E_SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "E2E-01-SINGLE-REVIEW",
        "kind": "single_review",
        "user_input": "Review chi tiết tai nghe HyperX Cloud III bản có dây về chất lượng âm thanh, microphone và độ thoải mái.",
    },
    {
        "id": "E2E-02-MULTI-COMPARE",
        "kind": "multi_product_comparison",
        "user_input": "So sánh hiệu năng chơi game 1440p thực tế giữa RTX 5070 và RTX 4070 Super dựa trên các bài đánh giá độc lập.",
    },
    {
        "id": "E2E-03-CATALOG-WEB",
        "kind": "catalog_plus_web",
        "user_input": "Cho mình biết giá bán tại shop của nguồn Corsair RM850e và đánh giá thực tế về độ ồn, chất lượng điện áp của nó.",
    },
    {
        "id": "E2E-04-MULTI-INTENT",
        "kind": "multi_intent_build_and_web",
        "user_input": "Build giúp mình bộ PC chơi game Full HD 1080p ngân sách 20 triệu, đồng thời review nhanh hiệu năng chơi game 1440p thực tế của RTX 5070.",
    },
]


async def _run_scenario(
    scenario: dict[str, Any],
    *,
    model_name: str,
    base_url: str,
    catalog_path: Path,
    timeout: float,
) -> dict[str, Any]:
    web_client = create_external_web_client(timeout_seconds=15.0)
    adapter = OpenAICompatibleAdapter(
        model_name=model_name,
        base_url=base_url,
        api_key="ollama",
        timeout=timeout,
        submission_mode="constrained",
    )
    runtime = ProductionAgentRuntime(
        adapter,
        catalog_path,
        max_model_calls=12,
        web_evidence_path=None,
        scenario_id=scenario["id"],
        action_policy_mode="D",
        routing_mode="off",
    )
    # Wire REAL live external web search & reader (isolated SafeAsyncHTTPTransport)
    live_search = DuckDuckGoSearchAdapter(
        min_request_interval=2.0,
        client=web_client,
        max_pages=2,
        max_retries=2,
        retry_backoff_seconds=0.8,
    )
    live_reader = TrafilaturaReader(client=web_client, validate_public_urls=True)
    runtime.dispatcher = ToolDispatcher(
        runtime.catalog,
        PCBuildApplicationService(),
        live_search,
        live_reader,
        source_policy=ResearchSourcePolicy(allow_general_fallback=True),
        rule_engine=LocalHardwareRuleEngine(),
    )

    started = time.perf_counter()
    try:
        turn = {"turn_index": 1, "user_input": scenario["user_input"], "expected": {}}
        response, observation, trace = await runtime.run_turn(turn)
    finally:
        await runtime.provider.aclose()
        await web_client.aclose()
    elapsed_s = round(time.perf_counter() - started, 1)

    pg = next((e for e in trace if e.get("event") in {"production_graph", "production_graph_error"}), {})
    agent_state = observation.get("agent_state") or {}
    accepted_refs = list(observation.get("accepted_evidence_refs") or [])
    tools_called = [call.name for call in response.tool_calls]

    web_ledger_bytes = 0
    web_pages_kept = 0
    web_passages_stored = 0
    web_total_passages = 0
    web_tiers_used: list[str] = []
    web_seg_versions: set[str] = set()
    for ev in trace:
        if ev.get("event") == "tool_result" and str(ev.get("tool") or "").startswith("research_"):
            res_obj = ev.get("result") or {}
            web_ledger_bytes += len(json.dumps(res_obj, ensure_ascii=False).encode("utf-8"))
            payload = res_obj.get("result") or {}
            for sec in payload.get("sections") or []:
                for step in sec.get("search_steps") or []:
                    web_tiers_used.append(f"{step.get('tier')}:{step.get('status')}")
                for page in sec.get("pages") or []:
                    web_pages_kept += 1
                    web_passages_stored += len(page.get("passages") or [])
                    web_total_passages += int(page.get("total_passages") or 0)
                    if page.get("segmentation_version"):
                        web_seg_versions.add(str(page["segmentation_version"]))

    repairs_detail = [
        {"count": e.get("count"), "code": e.get("code"), "exhausted": e.get("exhausted")}
        for e in trace
        if e.get("event") == "react_repair"
    ]

    result = {
        "id": scenario["id"],
        "kind": scenario["kind"],
        "runtime_status": observation.get("status"),
        "agent_status": agent_state.get("status"),
        "answer_outcome": agent_state.get("answer_outcome"),
        "published_build": bool(agent_state.get("published_build")),
        "tools_called": tools_called,
        "accepted_evidence_refs": accepted_refs,
        "has_catalog_ref": any(r.startswith("catalog:") for r in accepted_refs),
        "has_web_ref": any(r.startswith("web:") for r in accepted_refs),
        "has_build_ref": bool(agent_state.get("published_build")) or any(r.startswith("build:") for r in accepted_refs),
        "model_calls": pg.get("model_calls", 0),
        "tool_calls_count": pg.get("tool_calls", 0),
        "repairs": pg.get("repairs", 0),
        "repairs_detail": repairs_detail,
        "error": pg.get("exception_detail") or response.format_error,
        "usage": response.usage,
        "latency_s": elapsed_s,
        "web_metrics": {
            "ledger_bytes": web_ledger_bytes,
            "pages_kept": web_pages_kept,
            "passages_stored": web_passages_stored,
            "total_passages_across_docs": web_total_passages,
            "segmentation_versions": sorted(web_seg_versions),
            "tiers": web_tiers_used,
        },
        "answer_chars": len(response.raw_text or ""),
        "answer_preview": (response.raw_text or "")[:500],
    }
    print(
        f"[{result['id']}] status={result['runtime_status']}/{result['agent_status']} "
        f"outcome={result['answer_outcome']} tools={tools_called} "
        f"refs(cat={result['has_catalog_ref']},web={result['has_web_ref']},bld={result['has_build_ref']}) "
        f"calls={result['model_calls']} rep={result['repairs']} "
        f"tok={result['usage'].get('total_tokens', 0)} lat={elapsed_s}s "
        f"web_ledger={web_ledger_bytes}B passages={web_passages_stored}/{web_total_passages}",
        flush=True,
    )
    return result


async def _run_all(
    *, model_name: str, base_url: str, timeout: float, cooldown_s: float
) -> dict[str, Any]:
    config = load_config()
    catalog_path = Path(config.catalog_path)
    results: list[dict[str, Any]] = []
    for idx, scenario in enumerate(E2E_SCENARIOS):
        if idx > 0:
            await asyncio.sleep(cooldown_s)
        results.append(
            await _run_scenario(
                scenario,
                model_name=model_name,
                base_url=base_url,
                catalog_path=catalog_path,
                timeout=timeout,
            )
        )
    return {
        "model": model_name,
        "base_url": base_url,
        "submission_mode": "constrained",
        "action_policy": "D",
        "routing_mode": "off",
        "scenarios": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="qwen3:8b-16k")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    parser.add_argument("--timeout", type=float, default=240.0)
    parser.add_argument("--cooldown", type=float, default=4.0)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    report = asyncio.run(
        _run_all(
            model_name=args.model,
            base_url=args.base_url,
            timeout=args.timeout,
            cooldown_s=args.cooldown,
        )
    )
    out_text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(out_text, encoding="utf-8")
        print(f"Saved E2E report to {args.out}", flush=True)


if __name__ == "__main__":
    main()
