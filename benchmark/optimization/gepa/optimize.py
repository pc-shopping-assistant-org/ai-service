"""Run explicitly from ai-service. Only synthetic training examples reach reflection."""

import argparse
import asyncio
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from time import monotonic

import gepa
import httpx

from benchmark.runner.adapters.base import AdapterResponse
from benchmark.runner.adapters.qwen_adapter import QwenAdapter

from .adapter import (
    COMPONENT,
    EXPERIMENT_SEED,
    MAX_INSTRUCTION_BYTES,
    ORIGINAL,
    SEED,
    Budget,
    BudgetExceeded,
    SelectionAdapter,
    request,
)
from .dataset import HOLDOUT, TRAIN, VALIDATION

MINIBATCH = 2
MAX_REQUESTS = 44
MAX_SECONDS = 1800
RESULTS = Path(__file__).parent / "results"


class OllamaReflection(QwenAdapter):
    async def generate_turn(self, messages, tools=None, system_prompt=None):
        async with httpx.AsyncClient(timeout=self.timeout) as http:
            response = await http.post(
                self.base_url.removesuffix("/v1") + "/api/chat",
                headers={"Authorization": f"Bearer {self.api_key}"}
                if self.api_key
                else {},
                json={
                    "model": self.model_name,
                    "messages": messages,
                    "stream": False,
                    "think": False,
                    "options": {
                        "temperature": 0,
                        "num_predict": self.kwargs["max_tokens"],
                    },
                },
            )
            response.raise_for_status()
            data = response.json()
        if not data.get("done") or data["message"].get("thinking"):
            raise RuntimeError("Incomplete or thinking-enabled reflection")
        return AdapterResponse(
            raw_text=data["message"]["content"],
            finish_reason=data["done_reason"],
            usage={
                "prompt_tokens": data["prompt_eval_count"],
                "completion_tokens": data["eval_count"],
            },
        )


def check_reflection(adapter):
    response = asyncio.run(
        adapter._generate(
            adapter.reflector,
            [
                {
                    "role": "user",
                    "content": f"Write one short English instruction distinguishing catalog for store inventory and web tools for technical research. Return only that sentence, under {MAX_INSTRUCTION_BYTES} bytes.",
                }
            ],
        )
    )
    text = (response.raw_text or "").strip()
    if (
        not response.is_valid_format
        or response.tool_calls
        or response.finish_reason != "stop"
        or not text
        or len(text.encode()) > MAX_INSTRUCTION_BYTES
        or "catalog" not in text.lower()
        or "web" not in text.lower()
    ):
        raise RuntimeError("Reflection preflight failed. Skipping optimization.")
    return {"instruction": text, "usage": response.usage}


def preflight():
    messages = set()
    for example in TRAIN + VALIDATION + HOLDOUT:
        key = " ".join(example.message.casefold().split())
        if key in messages:
            raise ValueError("Duplicate optimization input")
        messages.add(key)
        _, tools = request(example.message, SEED)
        if example.expected != "RESPOND" and example.expected.value not in {t["function"]["name"] for t in tools}:
            raise ValueError(f"Ineligible action for {example.message}")


def optimize(adapter: SelectionAdapter, reserve: int = 0):
    budget = adapter.budget

    # Reserve a whole minibatch pair and full validation before another iteration.
    def stop(state):
        needed = 2 * MINIBATCH + len(VALIDATION)
        return (
            adapter.consecutive_duplicates >= 3
            or budget.evaluated + needed + reserve > budget.metrics
            or budget.used + needed + 1 + reserve > budget.requests
            or monotonic() >= budget.deadline
        )

    return gepa.optimize(
        seed_candidate={COMPONENT: SEED},
        adapter=adapter,
        trainset=list(TRAIN),
        valset=list(VALIDATION),
        reflection_minibatch_size=MINIBATCH,
        max_metric_calls=budget.metrics,
        stop_callbacks=[stop],
        seed=EXPERIMENT_SEED,
        use_merge=False,
        raise_on_exception=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--check-reflection", action="store_true")
    parser.add_argument("--ollama-reflection", action="store_true")
    parser.add_argument("--metrics", type=int, default=36)
    parser.add_argument("--requests", type=int, default=MAX_REQUESTS)
    parser.add_argument("--seconds", type=int, default=MAX_SECONDS)
    args = parser.parse_args()
    preflight()
    print(f"Qwen tool selection: {len(TRAIN)} train, {len(VALIDATION)} validation")
    if not args.execute and not args.check_reflection:
        print("Preflight only. No inference.")
        return
    if (
        args.metrics < 2 * (len(TRAIN) + len(VALIDATION) + len(HOLDOUT) + MINIBATCH)
        or args.requests < args.metrics + 2
        or args.requests > MAX_REQUESTS
        or not 1 <= args.seconds <= MAX_SECONDS
    ):
        parser.error("Allow one full iteration and reflection within 44 requests and 1800 seconds.")
    target = QwenAdapter(
        "qwen3:8b-16k",
        os.getenv("BENCHMARK_QWEN_BASE_URL", "http://127.0.0.1:11434/v1"),
        os.getenv("BENCHMARK_QWEN_API_KEY", ""),
        timeout=180,
        temperature=0,
        top_p=0.95,
        max_tokens=2048,
    )
    reflector = (OllamaReflection if args.ollama_reflection else QwenAdapter)(
        os.environ["GEPA_REFLECTION_MODEL"],
        os.environ["GEPA_REFLECTION_BASE_URL"].rstrip("/"),
        os.getenv("GEPA_REFLECTION_API_KEY", ""),
        max_tokens=512,
    )
    started = monotonic()
    budget = Budget(args.metrics, args.requests, started + args.seconds)
    adapter = SelectionAdapter(target, reflector, budget)
    if args.check_reflection:
        print(check_reflection(adapter))
        return
    out = RESULTS / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True, exist_ok=False)
    report = {
        "target": target.model_name,
        "reflection": reflector.model_name,
        "original": ORIGINAL,
        "seed_instruction": SEED,
        "holdout": [e.message for e in HOLDOUT],
        "limits": vars(args),
        "train": [e.message for e in TRAIN],
        "validation": [e.message for e in VALIDATION],
        "status": "interrupted",
        "recommendation": "keep_original",
        "instruction_limit_bytes": MAX_INSTRUCTION_BYTES,
    }
    try:
        def compare(batch, instruction):
            return [adapter.evaluate(list(batch), {COMPONENT: text}).scores
                    for text in (ORIGINAL, instruction)]

        report["ab"] = compare(TRAIN, SEED)
        print("A/B:", report["ab"])
        report["reflection_preflight"] = check_reflection(adapter)
        result = optimize(adapter, reserve=2 * len(HOLDOUT))
        report.update(
            candidates=result.candidates,
            validation_scores=result.val_aggregate_scores,
            best_index=result.best_idx,
        )
        best = result.best_idx
        report["duplicate_stop"] = adapter.consecutive_duplicates >= 3
        if not report["duplicate_stop"]:
            scores = compare(HOLDOUT, result.candidates[best][COMPONENT])
            report["independent"] = scores
            if mean(scores[1]) > mean(scores[0]) and all(
                b >= a for a, b in zip(*scores, strict=True)
            ):
                report["recommendation"] = "review_candidate"
        report["status"] = "finished"
    except (BudgetExceeded, TimeoutError):
        report.update(status="budget_stop")
    finally:
        report.update(
            requests=budget.used, evaluations=budget.evaluated, traces=adapter.log,
            elapsed_seconds=monotonic() - started, request_usage=adapter.requests,
            proposals=adapter.proposals,
        )
        (out / "result.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2)
        )
        print(out / "result.json")


if __name__ == "__main__":
    main()
