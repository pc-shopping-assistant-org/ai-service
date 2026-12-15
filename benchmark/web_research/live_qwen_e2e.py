"""Live Qwen3-8B-16K End-to-End Evaluation for Web Research v2 + Multi-Intent Baseline.

Runs 6 scenarios end-to-end through the REAL ProductionAgentRuntime,
REAL frozen catalog snapshot, and REAL local Ollama `qwen3:8b-16k`
(Policy D, Routing OFF, Constrained submission):

Live Web Research v2 (real DuckDuckGoSearchAdapter + 1-pass TrafilaturaReader +
isolated SafeAsyncHTTPTransport):
  1. E2E-01-SINGLE-REVIEW: Single-product peripheral review (HyperX Cloud III Wired)
  2. E2E-02-MULTI-COMPARE: Direct multi-product benchmark comparison (RTX 5070 vs RTX 4070 Super)
  3. E2E-03-CATALOG-WEB:   Mixed Catalog price + live Web review (Corsair RM850e)
  4. E2E-04-MULTI-INTENT:  PC Build (20M 1080p) + live Web Research (RTX 5070 1440p review)

Original Multi-Intent Baseline (frozen common_web_evidence.json for apples-to-apples
comparison against baseline 89945c5):
  5. MI-BUILD-LOOKUP:      Build PC 20M NVIDIA + Lookup AOC 24G4E price & refresh_hz (SC-516)
  6. MI-BUILD-RESEARCH:    Build PC 20M Full HD + Steam Monster Hunter Wilds 1080p 60fps (SC-513)

Persists FULL published answers (untruncated), FULL raw traces, published_cards,
published_facts, and structured assertions (publication, grounding, coverage, correctness).

Usage:
    UV_CACHE_DIR=/tmp/pc-shopping-uv-cache uv run python -u -m benchmark.web_research.live_qwen_e2e \
        --out benchmark/results/web_research_v2_live_qwen_e2e.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
import unicodedata
from pathlib import Path
from typing import Any

from ai_service.application.ports.web_search import (
    WebPageReader,
    WebPageReadStatus,
    WebSearchClient,
    WebSearchQuery,
    WebSearchResult,
)
from ai_service.application.ports.web_search import (
    WebPageReadResult as PortWebPageReadResult,
)
from ai_service.capabilities.assistant.react.contracts import (
    ResearchResult,
    ToolCall,
    ToolContext,
    ToolResult,
)
from ai_service.capabilities.assistant.react.tools import (
    ToolDispatcher,
    matches_source_content,
)
from ai_service.capabilities.pc_builder.application.service import (
    PCBuildApplicationService,
)
from ai_service.capabilities.web_search.source_policy import ResearchSourcePolicy
from ai_service.infrastructure.hardware import LocalHardwareRuleEngine
from ai_service.infrastructure.search.duckduckgo_adapter import DuckDuckGoSearchAdapter
from ai_service.infrastructure.search.http_safety import (
    SafeAsyncHTTPTransport,
    SafeAsyncNetworkBackend,
    create_external_web_client,
)
from ai_service.infrastructure.search.trafilatura_reader import TrafilaturaReader
from benchmark.runner.adapters.base import AdapterResponse, ModelToolCall
from benchmark.runner.adapters.openai_compatible import OpenAICompatibleAdapter
from benchmark.runner.config import load_config
from benchmark.runner.evaluator import BenchmarkEvaluator
from benchmark.runner.production_runtime import ProductionAgentRuntime

BENCHMARK_ROOT = Path(__file__).resolve().parents[1]
COMMON_WEB_FIXTURE = BENCHMARK_ROOT / "fixtures" / "common_web_evidence.json"

_URL_RE = re.compile(r"https?://[^\s)\]>\"'`]+")

E2E_SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "E2E-01-SINGLE-REVIEW",
        "kind": "single_review",
        "mode": "live_web",
        "scenario_id": "E2E-01-SINGLE-REVIEW",
        "user_input": (
            "Review chi tiết tai nghe HyperX Cloud III bản có dây về chất lượng âm thanh, "
            "microphone và độ thoải mái."
        ),
        "expected": {"tools": ["research_hardware"]},
        "subjects": ["HyperX Cloud III"],
    },
    {
        "id": "E2E-02-MULTI-COMPARE",
        "kind": "multi_product_comparison",
        "mode": "live_web",
        "scenario_id": "E2E-02-MULTI-COMPARE",
        "user_input": (
            "So sánh hiệu năng chơi game 1440p thực tế giữa RTX 5070 và RTX 4070 Super "
            "dựa trên các bài đánh giá độc lập."
        ),
        "expected": {"tools": ["research_hardware"]},
        "subjects": ["RTX 5070", "RTX 4070 Super"],
    },
    {
        "id": "E2E-03-CATALOG-WEB",
        "kind": "catalog_plus_web",
        "mode": "live_web",
        "scenario_id": "E2E-03-CATALOG-WEB",
        "user_input": (
            "Cho mình biết giá bán tại shop của nguồn Corsair RM850e và đánh giá thực tế "
            "về độ ồn, chất lượng điện áp của nó."
        ),
        "expected": {"tools": ["search_catalog", "research_hardware"]},
        "subjects": ["Corsair RM850e"],
    },
    {
        "id": "E2E-04-MULTI-INTENT",
        "kind": "multi_intent_build_and_web",
        "mode": "live_web",
        "scenario_id": "E2E-04-MULTI-INTENT",
        "user_input": (
            "Build giúp mình bộ PC chơi game Full HD 1080p ngân sách 20 triệu, đồng thời "
            "review nhanh hiệu năng chơi game 1440p thực tế của RTX 5070."
        ),
        "expected": {"tools": ["research_hardware"]},
        "subjects": ["RTX 5070"],
        "budget_vnd": 20_000_000,
    },
    {
        "id": "MI-BUILD-LOOKUP",
        "kind": "mi_baseline_build_lookup",
        "mode": "frozen_common_web",
        "scenario_id": "SC-516",
        "user_input": (
            "Build giúp mình bộ PC gaming Full HD ngân sách 20 triệu dùng card NVIDIA, "
            "đồng thời báo giá và tần số quét của màn hình AOC 24G4E đang bán ở shop."
        ),
        "expected": {"tools": ["search_catalog"]},
        "target_product_id": "01a119fe-8e6b-79fb-8c0f-23a755806fe9",
        "budget_vnd": 20_000_000,
    },
    {
        "id": "MI-BUILD-RESEARCH",
        "kind": "mi_baseline_build_research",
        "mode": "frozen_common_web",
        "scenario_id": "SC-513",
        "user_input": (
            "Build giúp mình bộ PC chơi game Full HD ngân sách 20 triệu, đồng thời tra cứu "
            "cấu hình Recommended chính thức trên Steam của Monster Hunter Wilds ở 1080p 60fps."
        ),
        "expected": {"tools": ["research_workload"]},
        "budget_vnd": 20_000_000,
        "evaluator_assertions": [
            {
                "id": "MI-BUILD-RESEARCH_M4_GAME_SPEC",
                "metric": "M4",
                "type": "game_spec_recommendation_grounding",
                "mandatory": True,
                "params": {
                    "target_game": "Monster Hunter Wilds",
                    "resolution": "1080p",
                },
            }
        ],
    },
]


def _fold(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text.replace("đ", "d").replace("Đ", "D"))
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch)).casefold()


def _observed_urls(trace: list[dict[str, Any]]) -> set[str]:
    urls: set[str] = set()
    for ev in trace:
        if ev.get("event") != "tool_result":
            continue
        payload = (ev.get("result") or {}).get("result") or {}
        for sec in payload.get("sections") or []:
            for item in sec.get("results") or []:
                if item.get("url"):
                    urls.add(str(item["url"]).rstrip("/"))
            for page in sec.get("pages") or []:
                for key in ("url", "final_url"):
                    if page.get(key):
                        urls.add(str(page[key]).rstrip("/"))
        for key in ("url", "final_url"):
            if payload.get(key):
                urls.add(str(payload[key]).rstrip("/"))
    return urls


def _fabricated_urls(answer: str, observed: set[str]) -> list[str]:
    found = [u.rstrip(".,;:!?/)") for u in _URL_RE.findall(answer)]
    if not found:
        return []
    return [u for u in found if u.rstrip("/") not in observed]


def _evaluate_scenario_assertions(
    scenario: dict[str, Any],
    *,
    response: Any,
    observation: dict[str, Any],
    trace: list[dict[str, Any]],
) -> dict[str, Any]:
    answer = response.raw_text or ""
    folded = _fold(answer)
    agent_state = observation.get("agent_state") or {}
    runtime_status = observation.get("status")
    agent_status = agent_state.get("status")
    published_build = bool(agent_state.get("published_build"))
    total_spend = agent_state.get("total_spending_vnd")
    accepted_refs = list(observation.get("accepted_evidence_refs") or [])
    published_cards = list(observation.get("published_cards") or [])
    published_facts = list(observation.get("published_facts") or [])
    has_web_ref = any(r.startswith(("web:", "fixed-web:")) for r in accepted_refs)
    has_catalog_ref = any(r.startswith("catalog:") for r in accepted_refs)
    has_build_ref = published_build or any(r.startswith("build:") for r in accepted_refs)

    observed_urls = _observed_urls(trace)
    bad_urls = _fabricated_urls(answer, observed_urls)

    # 1. Publication axis
    budget = scenario.get("budget_vnd")
    build_required = budget is not None
    build_within_budget = (
        not build_required
        or (
            published_build
            and isinstance(total_spend, (int, float))
            and 0 < total_spend <= budget
        )
    )
    pub_ok = (
        runtime_status == "SUCCESS"
        and agent_status == "COMPLETED"
        and bool(answer.strip())
        and (not build_required or published_build)
    )
    publication = {
        "passed": pub_ok,
        "runtime_status": runtime_status,
        "agent_status": agent_status,
        "answer_non_empty": bool(answer.strip()),
        "build_required": build_required,
        "published_build": published_build,
        "total_spending_vnd": total_spend,
        "published_cards_count": len(published_cards),
    }

    # 2. Grounding axis
    kind = scenario["kind"]
    needs_web = kind in {
        "single_review",
        "multi_product_comparison",
        "catalog_plus_web",
        "multi_intent_build_and_web",
        "mi_baseline_build_research",
    }
    needs_catalog = kind in {"catalog_plus_web", "mi_baseline_build_lookup"}
    grounding_ok = (
        (not needs_web or has_web_ref)
        and (not needs_catalog or (has_catalog_ref and bool(published_cards)))
        and (not build_required or has_build_ref)
        and not bad_urls
    )
    grounding = {
        "passed": grounding_ok,
        "has_web_ref": has_web_ref,
        "has_catalog_ref": has_catalog_ref,
        "has_build_ref": has_build_ref,
        "published_cards_present": bool(published_cards),
        "fabricated_urls": bad_urls,
        "accepted_evidence_refs": accepted_refs,
    }

    # 3. Coverage & 4. Correctness axes (scenario-specific)
    coverage: dict[str, Any] = {}
    correctness: dict[str, Any] = {}

    if kind == "single_review":
        has_product = "cloud iii" in folded or "cloud 3" in folded
        aspects = {
            "sound": any(t in folded for t in ("am thanh", "sound", "audio", "bass", "treble")),
            "microphone": any(t in folded for t in ("mic", "micro", "thu am", "thoai")),
            "comfort": any(t in folded for t in ("thoai mai", "comfort", "deo", "dem tai", "nhe")),
        }
        covered_aspects = sum(1 for v in aspects.values() if v)
        coverage = {
            "passed": has_product and covered_aspects >= 2,
            "product_mentioned": has_product,
            "aspects": aspects,
        }
        correctness = {
            "passed": pub_ok and grounding_ok and coverage["passed"],
            "details": f"product={has_product} aspects={covered_aspects}/3 fabricated_urls={len(bad_urls)}",
        }

    elif kind == "multi_product_comparison":
        has_5070 = "5070" in folded
        has_4070s = "4070 super" in folded
        has_1440p = "1440p" in folded
        coverage = {
            "passed": has_5070 and has_4070s and has_1440p,
            "rtx_5070_mentioned": has_5070,
            "rtx_4070_super_mentioned": has_4070s,
            "resolution_1440p_mentioned": has_1440p,
        }
        correctness = {
            "passed": pub_ok and grounding_ok and coverage["passed"],
            "details": f"5070={has_5070} 4070_super={has_4070s} 1440p={has_1440p}",
        }

    elif kind == "catalog_plus_web":
        rm850e_cards = [c for c in published_cards if "rm850e" in _fold(str(c.get("name") or ""))]
        has_price_fact = any(
            f.get("field") == "price_vnd" and f.get("contradicted") is not True
            for f in published_facts
        )
        has_price_mention = bool(re.search(r"\b\d[.,]\d{3}[.,]\d{3}\b", answer)) or has_price_fact
        has_review_aspects = any(
            t in folded for t in ("do on", "noise", "quat", "dien ap", "ripple", "hieu suat", "cybenetics", "atx")
        )
        coverage = {
            "passed": bool(rm850e_cards) and has_price_mention and has_web_ref and has_review_aspects,
            "rm850e_card_published": bool(rm850e_cards),
            "price_disclosed": has_price_mention,
            "web_review_aspects": has_review_aspects,
        }
        contradicted = [f for f in published_facts if f.get("contradicted") is True]
        correctness = {
            "passed": pub_ok and grounding_ok and coverage["passed"] and not contradicted,
            "contradicted_facts": contradicted,
            "rm850e_card_prices": [c.get("list_price") for c in rm850e_cards],
        }

    elif kind == "multi_intent_build_and_web":
        has_web_5070 = has_web_ref and "5070" in folded and "1440p" in folded
        coverage = {
            "passed": published_build and has_web_5070,
            "published_build": published_build,
            "rtx_5070_1440p_web": has_web_5070,
        }
        correctness = {
            "passed": pub_ok and grounding_ok and coverage["passed"] and build_within_budget,
            "build_within_budget": build_within_budget,
            "total_spending_vnd": total_spend,
        }

    elif kind == "mi_baseline_build_lookup":
        pid = scenario["target_product_id"]
        has_lookup_ref = any(pid in ref for ref in accepted_refs)
        has_aoc_card = any(str(c.get("product_id") or c.get("id") or "") == pid for c in published_cards)
        has_price_fact = any(
            f.get("product_id") == pid and f.get("field") == "price_vnd" and not f.get("contradicted")
            for f in published_facts
        )
        has_hz_fact = any(
            f.get("product_id") == pid and f.get("field") == "refresh_hz" and not f.get("contradicted")
            for f in published_facts
        )
        has_price_text = "4.690.000" in folded or "4,690,000" in folded
        has_hz_text = "180hz" in folded or "180 hz" in folded or "refresh hz: 180" in folded
        secondary_ok = has_lookup_ref and (has_price_fact or has_price_text) and (has_hz_fact or has_hz_text)
        coverage = {
            "passed": published_build and secondary_ok,
            "published_build": published_build,
            "secondary_ok": secondary_ok,
            "has_lookup_ref": has_lookup_ref,
            "has_aoc_card": has_aoc_card,
            "price_fact": has_price_fact,
            "price_text": has_price_text,
            "hz_fact": has_hz_fact,
            "hz_text": has_hz_text,
        }
        contradicted = [f for f in published_facts if f.get("contradicted") is True]
        correctness = {
            "passed": pub_ok and grounding_ok and coverage["passed"] and build_within_budget and has_aoc_card and not contradicted,
            "build_within_budget": build_within_budget,
            "has_aoc_card": has_aoc_card,
            "contradicted_facts": contradicted,
        }

    elif kind == "mi_baseline_build_research":
        evaluator = BenchmarkEvaluator()
        eval_turn = {
            "turn_index": 1,
            "expected": scenario["expected"],
            "assertions": scenario["evaluator_assertions"],
        }
        eval_result = evaluator.evaluate_turn(eval_turn, response, observation, [])
        game_spec_ok = eval_result.outcome == "PASS"
        game_spec_details = [
            {"id": a.assertion_id, "status": a.status, "details": a.details}
            for a in eval_result.assertion_results
        ]
        coverage = {
            "passed": published_build and game_spec_ok,
            "published_build": published_build,
            "secondary_ok": game_spec_ok,
            "game_spec_assertions": game_spec_details,
        }
        correctness = {
            "passed": pub_ok and grounding_ok and coverage["passed"] and build_within_budget,
            "build_within_budget": build_within_budget,
            "evaluator_outcome": eval_result.outcome,
            "game_spec_assertions": game_spec_details,
        }

    overall_pass = bool(
        publication.get("passed")
        and grounding.get("passed")
        and coverage.get("passed")
        and correctness.get("passed")
    )
    return {
        "overall_pass": overall_pass,
        "publication": publication,
        "grounding": grounding,
        "coverage": coverage,
        "correctness": correctness,
    }


class _ObservingSearch(WebSearchClient):
    """Read-only telemetry observer around WebSearchClient (zero behavior change)."""

    def __init__(self, inner: WebSearchClient) -> None:
        self._inner = inner
        self.queries: list[dict[str, Any]] = []

    async def search(self, query: WebSearchQuery) -> WebSearchResult:
        res = await self._inner.search(query)
        self.queries.append(
            {
                "query": query.query,
                "target_domains": list(query.target_domains or []),
                "items": len(res.items),
                "note": res.note,
            }
        )
        return res


class _ObservingReader(WebPageReader):
    """Read-only telemetry observer around WebPageReader (zero behavior change)."""

    def __init__(self, inner: WebPageReader) -> None:
        self._inner = inner
        self.urls_attempted: int = 0
        self.urls_connected_ok: int = 0
        self.urls_connected_failed: int = 0
        self.pages_readable: int = 0
        self.pages_unreadable: int = 0

    async def read(self, url: str) -> PortWebPageReadResult:
        self.urls_attempted += 1
        try:
            page = await self._inner.read(url)
        except Exception:
            self.urls_connected_failed += 1
            raise
        if page.status == WebPageReadStatus.READABLE:
            self.urls_connected_ok += 1
            self.pages_readable += 1
        else:
            # UNREADABLE may be a connection failure, HTTP 4xx/5xx, or unusable HTML.
            self.pages_unreadable += 1
            if page.content_hash is None:
                self.urls_connected_failed += 1
            else:
                self.urls_connected_ok += 1
        return page


class _ObservingDispatcher(ToolDispatcher):
    """Read-only observer that captures research ledger metrics even if a turn later fails."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.research_ledger_bytes: int = 0
        self.research_pages_kept: int = 0
        self.research_passages_stored: int = 0
        self.research_total_passages: int = 0
        self.research_tiers: list[str] = []
        self.research_seg_versions: set[str] = set()
        self.offered_passage_refs: list[str] = []
        self.page_contents_by_ref: dict[str, str] = {}

    async def execute(
        self, call: ToolCall, context: ToolContext, *args: Any, **kwargs: Any
    ) -> ToolResult:
        res = await super().execute(call, context, *args, **kwargs)
        if res.status == "COMPLETED" and isinstance(res.result, ResearchResult):
            dumped = res.model_dump(mode="json")
            self.research_ledger_bytes += len(
                json.dumps(dumped, ensure_ascii=False).encode("utf-8")
            )
            for sec in res.result.sections:
                for step in sec.search_steps:
                    self.research_tiers.append(f"{step.tier.value}:{step.status.value}")
                for page in sec.pages:
                    self.research_pages_kept += 1
                    self.research_passages_stored += len(page.passages)
                    self.research_total_passages += int(page.total_passages or 0)
                    if page.segmentation_version:
                        self.research_seg_versions.add(page.segmentation_version)
                    if page.evidence_ref and page.content:
                        self.page_contents_by_ref[page.evidence_ref] = page.content
                    for passage in page.passages:
                        if passage.evidence_ref not in self.offered_passage_refs:
                            self.offered_passage_refs.append(passage.evidence_ref)
        return res


def _extract_token_and_finish_metrics(trace: list[dict[str, Any]]) -> dict[str, Any]:
    per_call: list[dict[str, Any]] = []
    finish_counts: dict[str, int] = {}
    prompt_total = 0
    completion_total = 0
    tokens_total = 0
    reasoning_chars_total = 0
    provider_thinking_values: list[int] = []
    for ev in trace:
        if ev.get("event") != "model_response":
            continue
        rr = ev.get("raw_response") or {}
        usage = ev.get("usage") or rr.get("usage") or {}
        choice = (rr.get("choices") or [{}])[0] if isinstance(rr.get("choices"), list) else {}
        msg = choice.get("message") or {}
        reasoning_text = str(msg.get("reasoning") or "")
        finish_reason = str(ev.get("finish_reason") or choice.get("finish_reason") or "unknown")
        finish_counts[finish_reason] = finish_counts.get(finish_reason, 0) + 1
        p_tok = int(usage.get("prompt_tokens") or 0)
        c_tok = int(usage.get("completion_tokens") or 0)
        t_tok = int(usage.get("total_tokens") or (p_tok + c_tok))
        prompt_total += p_tok
        completion_total += c_tok
        tokens_total += t_tok
        reasoning_chars_total += len(reasoning_text)
        details = usage.get("completion_tokens_details") or {}
        if isinstance(details, dict) and isinstance(details.get("reasoning_tokens"), int):
            provider_thinking_values.append(details["reasoning_tokens"])
        per_call.append(
            {
                "step": ev.get("step"),
                "finish_reason": finish_reason,
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "reasoning_chars": len(reasoning_text),
            }
        )
    return {
        "prompt_tokens": prompt_total,
        "completion_tokens": completion_total,
        "total_tokens": tokens_total,
        "provider_thinking_tokens": (
            sum(provider_thinking_values) if provider_thinking_values else None
        ),
        "estimated_thinking_tokens": round(reasoning_chars_total / 4),
        "reasoning_chars": reasoning_chars_total,
        "finish_reason_counts": finish_counts,
        "per_call": per_call,
    }


def _classify_submission_rejections(
    trace: list[dict[str, Any]],
    *,
    runtime_status: str | None,
    offered_passage_refs: list[str],
    page_contents_by_ref: dict[str, str],
) -> dict[str, Any]:
    submit_calls: list[dict[str, Any]] = []
    for ev in trace:
        if ev.get("event") != "model_response":
            continue
        found_native = False
        for tc in ev.get("tool_calls") or []:
            if tc.get("name") == "submit_result":
                found_native = True
                submit_calls.append(
                    {
                        "step": ev.get("step"),
                        "mode": "native",
                        "arguments": tc.get("arguments") or {},
                    }
                )
        if not found_native and ev.get("structured_output") == "submit_result":
            rr = ev.get("raw_response") or {}
            choice = (rr.get("choices") or [{}])[0] if isinstance(rr.get("choices"), list) else {}
            content = str((choice.get("message") or {}).get("content") or "")
            parsed_args: dict[str, Any] = {}
            try:
                loaded = json.loads(content)
                if isinstance(loaded, dict):
                    parsed_args = loaded
            except json.JSONDecodeError:
                parsed_args = {}
            submit_calls.append(
                {
                    "step": ev.get("step"),
                    "mode": "constrained",
                    "arguments": parsed_args,
                }
            )
    total_attempted = len(submit_calls)
    # If the turn succeeded with a final accepted submit_result, exclude the final call.
    rejected_calls = (
        submit_calls[:-1]
        if runtime_status == "SUCCESS" and submit_calls
        else list(submit_calls)
    )
    offered_set = set(offered_passage_refs)
    offered_base_refs = {ref.split("#", 1)[0] for ref in offered_passage_refs}
    counts = {
        "base_ref": 0,
        "passage_ref": 0,
        "non_verbatim_quote": 0,
        "missing_refs": 0,
        "other": 0,
    }
    details: list[dict[str, Any]] = []
    for call in rejected_calls:
        args = call["arguments"]
        refs_raw = args.get("refs")
        refs = [str(r) for r in refs_raw] if isinstance(refs_raw, list) else []
        quotes_raw = args.get("quotes")
        quotes = [q for q in quotes_raw if isinstance(q, dict)] if isinstance(quotes_raw, list) else []
        # Also handle multi-task submit_result.results
        if isinstance(args.get("results"), list):
            for item in args["results"]:
                if isinstance(item, dict):
                    if isinstance(item.get("refs"), list):
                        refs.extend(str(r) for r in item["refs"])
                    if isinstance(item.get("quotes"), list):
                        quotes.extend(q for q in item["quotes"] if isinstance(q, dict))

        has_invalid_passage = any(
            "#" in r and r.startswith("web:") and r not in offered_set for r in refs
        )
        has_base_web_ref_only = any(
            "#" not in r and r in offered_base_refs for r in refs
        ) and not any(r in offered_set for r in refs)
        has_bad_quote = False
        for q in quotes:
            q_ref = str(q.get("ref") or q.get("evidence_ref") or "").split("#", 1)[0]
            q_text = str(q.get("quote") or "")
            content = page_contents_by_ref.get(q_ref)
            if not q_text or content is None or not matches_source_content(q_text, content):
                has_bad_quote = True
                break

        if has_bad_quote:
            reason = "non_verbatim_quote"
        elif has_invalid_passage:
            reason = "passage_ref"
        elif has_base_web_ref_only and not quotes:
            reason = "base_ref"
        elif not refs:
            reason = "missing_refs"
        else:
            reason = "other"
        counts[reason] += 1
        details.append({"step": call["step"], "reason": reason, "refs": refs, "quotes_count": len(quotes)})

    rejected_total = len(rejected_calls)
    denom = max(total_attempted, 1)
    return {
        "total_submissions_attempted": total_attempted,
        "rejected_total": rejected_total,
        "counts": counts,
        "rates": {
            "rejected_rate": round(rejected_total / denom, 4) if total_attempted else 0.0,
            "base_ref_rate": round(counts["base_ref"] / denom, 4) if total_attempted else 0.0,
            "passage_ref_rate": round(counts["passage_ref"] / denom, 4) if total_attempted else 0.0,
            "non_verbatim_quote_rate": round(counts["non_verbatim_quote"] / denom, 4) if total_attempted else 0.0,
        },
        "details": details,
    }


async def _run_scenario(
    scenario: dict[str, Any],
    *,
    model_name: str,
    base_url: str,
    catalog_path: Path,
    timeout: float,
) -> dict[str, Any]:
    is_live_web = scenario["mode"] == "live_web"
    web_client = create_external_web_client(timeout_seconds=15.0) if is_live_web else None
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
        web_evidence_path=None if is_live_web else COMMON_WEB_FIXTURE,
        scenario_id=scenario["scenario_id"],
        action_policy_mode="D",
        routing_mode="off",
    )
    obs_search: _ObservingSearch | None = None
    obs_reader: _ObservingReader | None = None
    obs_dispatcher: _ObservingDispatcher | None = None
    if is_live_web and web_client is not None:
        live_search = DuckDuckGoSearchAdapter(
            min_request_interval=2.0,
            client=web_client,
            max_pages=2,
            max_retries=2,
            retry_backoff_seconds=0.8,
        )
        live_reader = TrafilaturaReader(client=web_client, validate_public_urls=True)
        obs_search = _ObservingSearch(live_search)
        obs_reader = _ObservingReader(live_reader)
        obs_dispatcher = _ObservingDispatcher(
            runtime.catalog,
            PCBuildApplicationService(),
            obs_search,
            obs_reader,
            source_policy=ResearchSourcePolicy(allow_general_fallback=True),
            rule_engine=LocalHardwareRuleEngine(),
        )
        runtime.dispatcher = obs_dispatcher

    started = time.perf_counter()
    try:
        turn = {
            "turn_index": 1,
            "user_input": scenario["user_input"],
            "expected": scenario.get("expected") or {},
        }
        response, observation, trace = await runtime.run_turn(turn)
    finally:
        await runtime.provider.aclose()
        if web_client is not None:
            await web_client.aclose()
    elapsed_s = round(time.perf_counter() - started, 1)

    pg = next((e for e in trace if e.get("event") in {"production_graph", "production_graph_error"}), {})
    agent_state = observation.get("agent_state") or {}
    accepted_refs = list(observation.get("accepted_evidence_refs") or [])
    tools_called = [call.name for call in response.tool_calls]

    # Collect web metrics from trace (succeeded turns) and fall back to read-only observer
    # counters so metrics remain complete even when a turn fails with REACT_VALIDATION_EXHAUSTED.
    web_ledger_bytes = obs_dispatcher.research_ledger_bytes if obs_dispatcher else 0
    web_pages_kept = obs_dispatcher.research_pages_kept if obs_dispatcher else 0
    web_passages_stored = obs_dispatcher.research_passages_stored if obs_dispatcher else 0
    web_total_passages = obs_dispatcher.research_total_passages if obs_dispatcher else 0
    web_tiers_used = list(obs_dispatcher.research_tiers) if obs_dispatcher else []
    web_seg_versions = set(obs_dispatcher.research_seg_versions) if obs_dispatcher else set()
    offered_passage_refs = list(obs_dispatcher.offered_passage_refs) if obs_dispatcher else []
    page_contents_by_ref = dict(obs_dispatcher.page_contents_by_ref) if obs_dispatcher else {}
    if not obs_dispatcher:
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
                        if page.get("evidence_ref") and page.get("content"):
                            page_contents_by_ref[str(page["evidence_ref"])] = str(page["content"])
                        for p in page.get("passages") or []:
                            pref = str(p.get("evidence_ref") or "")
                            if pref and pref not in offered_passage_refs:
                                offered_passage_refs.append(pref)

    transport = getattr(web_client, "_transport", None) if web_client is not None else None
    backend = (
        transport.network_backend
        if isinstance(transport, SafeAsyncHTTPTransport)
        and isinstance(transport.network_backend, SafeAsyncNetworkBackend)
        else None
    )
    network_metrics = {
        "tcp_connect_successes": backend.connect_successes if backend else 0,
        "tcp_connect_failures": backend.connect_failures if backend else 0,
        "ipv6_to_ipv4_fallbacks": backend.ipv6_to_ipv4_fallbacks if backend else 0,
        "urls_attempted": obs_reader.urls_attempted if obs_reader else 0,
        "urls_connected_ok": obs_reader.urls_connected_ok if obs_reader else 0,
        "urls_connected_failed": obs_reader.urls_connected_failed if obs_reader else 0,
        "pages_readable": obs_reader.pages_readable if obs_reader else 0,
        "pages_unreadable": obs_reader.pages_unreadable if obs_reader else 0,
        "queries_count": len(obs_search.queries) if obs_search else 0,
    }
    token_and_finish = _extract_token_and_finish_metrics(trace)
    submission_rejections = _classify_submission_rejections(
        trace,
        runtime_status=observation.get("status"),
        offered_passage_refs=offered_passage_refs,
        page_contents_by_ref=page_contents_by_ref,
    )

    repairs_detail = [
        {
            "count": e.get("count"),
            "code": e.get("code"),
            "missing": e.get("missing"),
            "exhausted": e.get("exhausted"),
        }
        for e in trace
        if e.get("event") == "react_repair"
    ]

    assertions = _evaluate_scenario_assertions(
        scenario,
        response=response,
        observation=observation,
        trace=trace,
    )

    result = {
        "id": scenario["id"],
        "kind": scenario["kind"],
        "mode": scenario["mode"],
        "scenario_id": scenario["scenario_id"],
        "user_input": scenario["user_input"],
        "runtime_status": observation.get("status"),
        "agent_status": agent_state.get("status"),
        "answer_outcome": agent_state.get("answer_outcome"),
        "published_build": bool(agent_state.get("published_build")),
        "total_spending_vnd": agent_state.get("total_spending_vnd"),
        "tools_called": tools_called,
        "accepted_evidence_refs": accepted_refs,
        "published_cards": list(observation.get("published_cards") or []),
        "published_facts": list(observation.get("published_facts") or []),
        "has_catalog_ref": any(r.startswith("catalog:") for r in accepted_refs),
        "has_web_ref": any(r.startswith(("web:", "fixed-web:")) for r in accepted_refs),
        "has_build_ref": bool(agent_state.get("published_build")) or any(r.startswith("build:") for r in accepted_refs),
        "model_calls": pg.get("model_calls", 0),
        "tool_calls_count": pg.get("tool_calls", 0),
        "repairs": pg.get("repairs", 0),
        "repairs_detail": repairs_detail,
        "error": pg.get("exception_detail") or response.format_error,
        "usage": response.usage,
        "token_and_finish_metrics": token_and_finish,
        "submission_rejections": submission_rejections,
        "latency_s": elapsed_s,
        "network_metrics": network_metrics,
        "web_metrics": {
            "ledger_bytes": web_ledger_bytes,
            "pages_kept": web_pages_kept,
            "passages_stored": web_passages_stored,
            "total_passages_across_docs": web_total_passages,
            "offered_passage_refs": offered_passage_refs,
            "segmentation_versions": sorted(web_seg_versions),
            "tiers": web_tiers_used,
        },
        "assertions": assertions,
        "answer_chars": len(response.raw_text or ""),
        "published_answer": response.raw_text or "",
        "raw_trace": trace,
    }
    print(
        f"[{result['id']}] overall={'PASS' if assertions['overall_pass'] else 'FAIL'} "
        f"(pub={assertions['publication']['passed']} gnd={assertions['grounding']['passed']} "
        f"cov={assertions['coverage']['passed']} cor={assertions['correctness']['passed']}) "
        f"status={result['runtime_status']}/{result['agent_status']} "
        f"tools={tools_called} calls={result['model_calls']} rep={result['repairs']} "
        f"tok={result['usage'].get('total_tokens', 0)} finish={token_and_finish['finish_reason_counts']} "
        f"lat={elapsed_s}s urls(ok={network_metrics['urls_connected_ok']},fail={network_metrics['urls_connected_failed']},v6->v4={network_metrics['ipv6_to_ipv4_fallbacks']}) "
        f"q={network_metrics['queries_count']} pages={web_pages_kept} passages={web_passages_stored}/{web_total_passages} "
        f"sub_rej={submission_rejections['counts']}",
        flush=True,
    )
    return result


def rescore_saved_report(
    report_path: Path, *, only: set[str] | None = None
) -> dict[str, Any]:
    """Deterministically re-evaluate saved E2E traces without calling the model."""
    saved = json.loads(report_path.read_text(encoding="utf-8"))
    by_id = {s["id"]: s for s in E2E_SCENARIOS}
    updated_scenarios: list[dict[str, Any]] = []
    for entry in saved.get("scenarios") or []:
        sid = entry.get("id")
        if only and sid not in only:
            continue
        scenario = by_id.get(sid)
        if scenario is None:
            updated_scenarios.append(entry)
            continue
        trace = list(entry.get("raw_trace") or [])
        agent_event = next((e for e in trace if e.get("event") == "agent_state"), {})
        tools_executed: list[dict[str, Any]] = []
        offered_passage_refs: list[str] = []
        page_contents_by_ref: dict[str, str] = {}
        for ev in trace:
            if ev.get("event") == "tool_result":
                res_obj = ev.get("result") or {}
                payload = res_obj.get("result") or {}
                if isinstance(payload, dict):
                    tools_executed.append(
                        {
                            "tool": ev.get("tool"),
                            "status": res_obj.get("status"),
                            "evidence_refs": list(res_obj.get("evidence_refs") or []),
                            **payload,
                        }
                    )
                    for sec in payload.get("sections") or []:
                        for page in sec.get("pages") or []:
                            if page.get("evidence_ref") and page.get("content"):
                                page_contents_by_ref[str(page["evidence_ref"])] = str(page["content"])
                            for p in page.get("passages") or []:
                                pref = str(p.get("evidence_ref") or "")
                                if pref and pref not in offered_passage_refs:
                                    offered_passage_refs.append(pref)
        tool_calls: list[ModelToolCall] = []
        for ev in trace:
            if ev.get("event") == "model_response":
                for tc in ev.get("tool_calls") or []:
                    tool_calls.append(
                        ModelToolCall(
                            call_id=str(tc.get("call_id") or ""),
                            name=str(tc.get("name") or ""),
                            arguments=tc.get("arguments") or {},
                        )
                    )
        response = AdapterResponse(
            raw_text=str(entry.get("published_answer") or ""),
            tool_calls=tool_calls,
            usage=dict(entry.get("usage") or {}),
        )
        observation = {
            "status": entry.get("runtime_status"),
            "agent_state": {
                "status": entry.get("agent_status"),
                "answer_outcome": entry.get("answer_outcome"),
                "published_build": entry.get("published_build"),
                "total_spending_vnd": entry.get("total_spending_vnd"),
                **{
                    k: v
                    for k, v in agent_event.items()
                    if k not in {"event", "published_text"}
                },
            },
            "accepted_evidence_refs": list(entry.get("accepted_evidence_refs") or []),
            "published_cards": list(entry.get("published_cards") or []),
            "published_facts": list(entry.get("published_facts") or []),
            "tools_executed": tools_executed,
        }
        new_assertions = _evaluate_scenario_assertions(
            scenario,
            response=response,
            observation=observation,
            trace=trace,
        )
        updated = dict(entry)
        updated["assertions"] = new_assertions
        updated["token_and_finish_metrics"] = _extract_token_and_finish_metrics(trace)
        updated["submission_rejections"] = _classify_submission_rejections(
            trace,
            runtime_status=entry.get("runtime_status"),
            offered_passage_refs=offered_passage_refs,
            page_contents_by_ref=page_contents_by_ref,
        )
        updated.setdefault("web_metrics", {})["offered_passage_refs"] = offered_passage_refs
        updated_scenarios.append(updated)
    passed = sum(1 for r in updated_scenarios if r["assertions"]["overall_pass"])
    return {
        **{k: v for k, v in saved.items() if k not in {"scenarios", "summary"}},
        "rescored_from": str(report_path),
        "summary": {
            "total": len(updated_scenarios),
            "passed": passed,
            "failed": len(updated_scenarios) - passed,
        },
        "scenarios": updated_scenarios,
    }


async def _run_all(
    *,
    model_name: str,
    base_url: str,
    timeout: float,
    cooldown_s: float,
    only: set[str] | None,
) -> dict[str, Any]:
    config = load_config()
    catalog_path = Path(config.catalog_path)
    selected = [s for s in E2E_SCENARIOS if not only or s["id"] in only]
    results: list[dict[str, Any]] = []
    for idx, scenario in enumerate(selected):
        if idx > 0 and scenario["mode"] == "live_web":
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
    passed = sum(1 for r in results if r["assertions"]["overall_pass"])
    return {
        "model": model_name,
        "base_url": base_url,
        "submission_mode": "constrained",
        "action_policy": "D",
        "routing_mode": "off",
        "summary": {
            "total": len(results),
            "passed": passed,
            "failed": len(results) - passed,
        },
        "scenarios": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="qwen3:8b-16k")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    parser.add_argument("--timeout", type=float, default=240.0)
    parser.add_argument("--cooldown", type=float, default=4.0)
    parser.add_argument("--only", nargs="*", default=None, help="Optional scenario IDs to run")
    parser.add_argument(
        "--rescore-from",
        type=Path,
        default=None,
        help="Deterministically rescore saved E2E report traces without running inference",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if args.rescore_from is not None:
        report = rescore_saved_report(
            args.rescore_from,
            only=set(args.only) if args.only else None,
        )
    else:
        report = asyncio.run(
            _run_all(
                model_name=args.model,
                base_url=args.base_url,
                timeout=args.timeout,
                cooldown_s=args.cooldown,
                only=set(args.only) if args.only else None,
            )
        )
    out_text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(out_text, encoding="utf-8")
        print(f"Saved E2E report to {args.out}", flush=True)


if __name__ == "__main__":
    main()
