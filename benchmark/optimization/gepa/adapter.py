"""Score single Qwen decisions with request-scoped caching and no publication."""

import asyncio
import hashlib
import json
from dataclasses import dataclass, field
from time import monotonic
from uuid import UUID

from gepa.core.adapter import EvaluationBatch

from ai_service.capabilities.assistant.react.action_policy import (
    ActionOffer,
    is_read_request,
    relevant_offer,
    turn_intents,
)
from ai_service.capabilities.assistant.react.contracts import ToolContext
from ai_service.capabilities.assistant.react.control_actions import allowed_controls
from ai_service.capabilities.assistant.react.tools import allowed_tools
from ai_service.capabilities.assistant.requirements.contracts import (
    CanonicalRequirementState,
)
from ai_service.infrastructure.providers.react_model import (
    REACT_SYSTEM_PROMPT,
    build_react_request,
)
from benchmark.runner.adapters.base import AdapterResponse
from benchmark.runner.adapters.qwen_adapter import QwenAdapter
from benchmark.runner.evaluator import BenchmarkEvaluator
from benchmark.runner.production_runtime import _message_payload

from .dataset import Example
from .feedback import argument_error, assess

COMPONENT = "tool_selection"
MAX_INSTRUCTION_BYTES = 250
EXPERIMENT_SEED = 42
SEED = (
    "Use search_catalog for shop price/stock, research_hardware for official specs, "
    "research_driver for drivers, research_compatibility for fit, research_workload for "
    "app/game requirements. Answer general concepts and greetings directly."
)
ORIGINAL = REACT_SYSTEM_PROMPT[
    REACT_SYSTEM_PROMPT.index("Answer brief greetings") : REACT_SYSTEM_PROMPT.index(
        "A conversational reply does not complete"
    )
].strip()


def instruction_key(instruction: str) -> str:
    return " ".join(instruction.split()).casefold()


def request(message: str, instruction: str):
    if not instruction.strip() or len(instruction.encode()) > MAX_INSTRUCTION_BYTES:
        raise ValueError("Instruction exceeds the UTF-8 budget or is empty")
    ctx = ToolContext(
        account_id=UUID(int=1),
        conversation_id=UUID(int=2),
        run_id=UUID(int=3),
        requirements=CanonicalRequirementState(),
        task_message=message,
        execution_allowed=True,
        read_catalog_allowed=True,
        read_only_turn=is_read_request(message),
    )
    offer = relevant_offer(
        ActionOffer(
            step=1,
            tools=allowed_tools(ctx, []),
            controls=allowed_controls([], ctx, None),
        ),
        turn_intents(message, ctx, []),
    )
    ctx.offered_controls = offer.controls
    messages, schemas = build_react_request(
        message, [], offer.tools, None, ctx, provider_name="qwen"
    )
    wire = [_message_payload(m) for m in messages]
    if not wire[0]["content"].startswith(REACT_SYSTEM_PROMPT):
        raise ValueError("Serving prompt changed; check the optimization boundary")
    wire[0]["content"] = wire[0]["content"].replace(ORIGINAL, instruction, 1)
    return wire, [{"type": "function", "function": s} for s in schemas]


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Budget:
    metrics: int
    requests: int
    deadline: float
    used: int = 0
    evaluated: int = 0

    def reserve(self, *, target: bool) -> float:
        remaining = self.deadline - monotonic()
        if (
            remaining <= 0
            or self.used >= self.requests
            or (target and self.evaluated >= self.metrics)
        ):
            raise BudgetExceeded("Experiment budget exhausted")
        self.used += 1
        self.evaluated += int(target)
        return remaining


@dataclass
class SelectionAdapter:
    target: QwenAdapter
    reflector: QwenAdapter
    budget: Budget
    evaluator: BenchmarkEvaluator = field(default_factory=BenchmarkEvaluator)
    log: list[dict] = field(default_factory=list)
    requests: list[dict] = field(default_factory=list)
    proposals: list[dict] = field(default_factory=list)
    seen: set[str] = field(
        default_factory=lambda: {instruction_key(s) for s in (ORIGINAL, SEED)}
    )
    cache: dict[str, AdapterResponse] = field(default_factory=dict)
    consecutive_duplicates: int = 0

    def cache_key(self, instruction, messages, tools):
        config = [
            getattr(self.target, k, None) for k in ("model_name", "base_url", "kwargs")
        ]
        data = [instruction, messages, tools, config, EXPERIMENT_SEED]
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()

    async def _generate(self, client, messages, tools=None):
        async with asyncio.timeout(self.budget.reserve(target=client is self.target)):
            response = await client.generate_turn(messages, tools=tools)
        self.requests.append(
            {
                "role": "target" if client is self.target else "reflection",
                "usage": response.usage,
                "finish": response.finish_reason,
            }
        )
        if response.provider_error:
            raise RuntimeError(response.format_error or "Provider failed")
        return response

    def evaluate(
        self,
        batch: list[Example],
        candidate: dict[str, str],
        capture_traces=False,
        *,
        stability=False,
    ):
        outputs, scores, traces = [], [], []
        before = self.budget.evaluated
        for example in batch:
            messages, tools = request(example.message, candidate[COMPONENT])
            offered = {t["function"]["name"] for t in tools}
            if example.expected != "RESPOND" and example.expected not in offered:
                raise ValueError("Expected action is not eligible")
            key = self.cache_key(candidate[COMPONENT], messages, tools)
            cached = not stability and key in self.cache
            if cached:
                response = self.cache[key]
            else:
                response = asyncio.run(self._generate(self.target, messages, tools))
                if not stability:
                    self.cache[key] = response
            score, reason = assess(self.evaluator, example, response, offered)
            selection = score
            arguments = None
            if selection and example.expected != "RESPOND":
                issue = argument_error(example, response)
                arguments = int(issue is None)
                score = (selection + arguments) / 2
                reason = issue or "Correct selection and checked arguments."
            names = [c.name for c in response.tool_calls]
            trace = {
                "input": example.message,
                "offered": sorted(offered),
                "chosen": names,
                "arguments": [c.arguments for c in response.tool_calls],
                "expected_arguments": example.expected_arguments,
                "tool_selection": selection,
                "tool_arguments": arguments,
                "feedback": reason,
                "finish_reason": response.finish_reason,
            }
            self.log.append(
                dict(
                    **trace,
                    stability=stability,
                    cache_hit=cached,
                    cache_key=key,
                    score=score,
                    instruction=candidate[COMPONENT],
                    usage={} if cached else response.usage,
                    latency_ms=0 if cached else response.latency_ms,
                )
            )
            outputs.append(names)
            traces.append(trace)
            scores.append(score)
        return EvaluationBatch(
            num_metric_calls=self.budget.evaluated - before,
            outputs=outputs,
            scores=scores,
            trajectories=traces if capture_traces else None,
        )

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        return {COMPONENT: eval_batch.trajectories}

    def propose_new_texts(self, candidate, reflective_dataset, components_to_update):
        prompt = (
            "Rewrite only tool selection and argument guidance. Generalize from these synthetic training "
            "observations. No product examples, case IDs or markdown. Return only the revised English instruction. "
            "Change the instruction to correct observed mistakes. Preserve greetings and general concepts. "
            f"Use at most {MAX_INSTRUCTION_BYTES} UTF-8 bytes."
        )
        response = asyncio.run(
            self._generate(
                self.reflector,
                [
                    {"role": "system", "content": prompt},
                    {
                        "role": "user",
                        "content": json.dumps(
                            {
                                "instruction": candidate[COMPONENT],
                                "observations": reflective_dataset[COMPONENT],
                            },
                            ensure_ascii=False,
                        ),
                    },
                ],
            )
        )
        text = (response.raw_text or "").strip()
        if (
            not text
            or response.finish_reason == "length"
            or not response.is_valid_format
            or response.tool_calls
            or len(text.encode()) > MAX_INSTRUCTION_BYTES
        ):
            self.consecutive_duplicates = 0
            self.proposals.append({"text": text, "status": "invalid"})
            return {}
        key = instruction_key(text)
        if key in self.seen:
            self.consecutive_duplicates += 1
            self.proposals.append({"text": text, "status": "duplicate"})
            return {}
        self.seen.add(key)
        self.consecutive_duplicates = 0
        self.proposals.append({"text": text, "status": "evaluated"})
        return {COMPONENT: text}
