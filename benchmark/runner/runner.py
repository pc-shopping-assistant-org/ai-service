"""Paired controlled-benchmark runner with auditable raw traces."""

from __future__ import annotations

import argparse
import asyncio
import copy
import csv
import hashlib
import importlib.util
import json
import re
import sys
from collections import Counter
from dataclasses import asdict, replace
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import jsonschema

from benchmark.evaluators.catalog_oracle import CatalogOracle

from .action_policy_metrics import action_policy_summary
from .adapters.base import AdapterResponse, BaseModelAdapter, ModelToolCall
from .adapters.gemini_adapter import GeminiAdapter
from .adapters.openai_compatible import OpenAICompatibleAdapter
from .adapters.qwen_adapter import QwenAdapter
from .config import BenchmarkConfig, load_config
from .live_catalog import LiveCatalog
from .evaluator import (
    EVALUATOR_VERSION,
    AssertionResult,
    BenchmarkEvaluator,
    TestCaseEvaluation,
    TurnEvaluation,
)
from .failure_reporter import generate_failure_analysis
from .mock_engine import MockToolEngine
from .production_contract import canonical_tool_name, load_production_contract

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


VIETNAM_TZ = timezone(timedelta(hours=7))


def _report_name(adapter: BaseModelAdapter) -> str:
    return adapter.report_name if isinstance(adapter, GeminiAdapter) else adapter.model_name


def _sanitize_slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-.")
    return slug or "model"


def _default_run_id(config: BenchmarkConfig) -> str:
    stamp = datetime.now(VIETNAM_TZ).strftime("%d%m%Y-%H%M%S")
    models = config.target_models
    if len(models) == 1:
        key = models[0]
        raw_model = (
            config.gemini_model
            if key == "gemini"
            else config.qwen_model
            if key == "qwen"
            else key
        )
    elif models:
        raw_model = "-".join(models)
    else:
        raw_model = "run"
    base = f"{stamp}-{_sanitize_slug(raw_model)}"
    candidate = base
    suffix = 2
    while (config.output_dir / candidate).exists():
        candidate = f"{base}-{suffix}"
        suffix += 1
    return candidate


def _resolve_model_output_dir(
    base_dir: Path,
    model_key: str,
    *,
    multi_model: bool,
    explicit_output_dir: bool,
) -> Path:
    if explicit_output_dir:
        return base_dir / model_key if multi_model else base_dir
    if base_dir.name in ("gemini", "qwen", "runs"):
        return base_dir.parent / model_key
    return base_dir / model_key


def _safe_exception_detail(exc: Exception) -> str:
    """Keep benchmark failures actionable without writing secrets to artifacts."""
    if hasattr(exc, "errors"):
        entries = []
        for error in exc.errors():
            location = ".".join(str(item) for item in error.get("loc", ())) or "root"
            entries.append(f"{location}:{error.get('type', 'validation_error')}")
        if entries:
            return ", ".join(entries[:20])
    detail = " ".join(str(exc).split()) or type(exc).__name__
    detail = re.sub(r"(?i)bearer\s+\S+", "Bearer [REDACTED]", detail)
    detail = re.sub(r"\bsk-[A-Za-z0-9_-]{8,}\b", "[REDACTED_API_KEY]", detail)
    return detail[:500]


def _web_fixture_coverage(path: Path) -> tuple[set[str], dict[str, dict[str, Any]]]:
    """Return scenarios with documents and declared deterministic behaviors."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    documents = payload.get("documents") or []
    documented = {
        scenario
        for document in documents
        if isinstance(document, dict)
        for scenario in document.get("scenarios") or []
        if isinstance(scenario, str)
    }
    behaviors = {
        scenario: behavior
        for scenario, behavior in (payload.get("scenario_behaviors") or {}).items()
        if isinstance(scenario, str) and isinstance(behavior, dict)
    }
    return documented, behaviors


def _extract_control_text(arguments: dict[str, Any]) -> str:
    direct = arguments.get("text") or arguments.get("question")
    if isinstance(direct, str):
        return direct
    texts: list[str] = []
    for result in arguments.get("results") or []:
        if isinstance(result, dict):
            for key in ("text", "explanation", "summary"):
                if isinstance(result.get(key), str):
                    texts.append(result[key])
    return "\n".join(texts)


def _admit_requirement_items(
    items: list[dict[str, Any]], state: dict[str, Any]
) -> None:
    for item in items:
        predicate = item.get("predicate")
        value = item.get("value")
        operation = item.get("operation", "SET")
        if not predicate:
            continue
        key = {
            "budget": "budget",
            "use_case": "profile",
            "brand": f"{str(item.get('subject', '')).casefold()}_brand",
            "identity": f"{str(item.get('subject', '')).casefold()}_identity",
        }.get(predicate, predicate)
        if operation == "CLEAR":
            state.pop(key, None)
        elif value is not None:
            state[key] = value


def _requirements_from_history(messages: list[dict[str, Any]]) -> dict[str, Any]:
    state: dict[str, Any] = {}
    for message in messages:
        if (
            message.get("role") != "tool"
            or message.get("name") != "propose_requirements"
        ):
            continue
        try:
            payload = json.loads(message.get("content") or "{}")
        except json.JSONDecodeError:
            continue
        _admit_requirement_items(payload.get("items") or [], state)
    return state


def _compact_product(product: dict[str, Any]) -> dict[str, Any]:
    compact = {
        key: product.get(key)
        for key in (
            "product_id",
            "variant_id",
            "sku",
            "name",
            "brand",
            "category",
            "price",
            "in_stock",
            "status",
        )
        if key in product
    }
    specifications = product.get("specifications")
    if isinstance(specifications, dict):
        compact["specifications"] = {
            key: value[:3] if isinstance(value, list) else value
            for key, value in list(specifications.items())[:24]
        }
    return compact


def _compact_tool_result(result: dict[str, Any]) -> dict[str, Any]:
    """Bound conversation context while raw trace retains complete evidence."""
    compact = dict(result)
    for key in ("products", "comparison"):
        if isinstance(compact.get(key), list):
            compact[key] = [
                _compact_product(product)
                for product in compact[key][:10]
                if isinstance(product, dict)
            ]
    if isinstance(compact.get("product"), dict):
        compact["product"] = _compact_product(compact["product"])
    if isinstance(compact.get("components"), dict):
        compact["components"] = {
            slot: _compact_product(product)
            for slot, product in compact["components"].items()
            if isinstance(product, dict)
        }
    return compact


def _evaluation_from_dict(data: dict[str, Any]) -> TestCaseEvaluation:
    turns = []
    for raw_turn in data.get("turn_evaluations", []):
        assertions = [
            AssertionResult(**raw_assertion)
            for raw_assertion in raw_turn.get("assertion_results", [])
        ]
        turns.append(
            TurnEvaluation(
                **{
                    **raw_turn,
                    "assertion_results": assertions,
                }
            )
        )
    return TestCaseEvaluation(**{**data, "turn_evaluations": turns})


def _dataset_identity(config: BenchmarkConfig) -> dict[str, Any]:
    """Which dataset version a run used, so results stay reproducible (v1 baseline vs v2)."""
    manifest = Path(config.dataset_dir) / "MANIFEST.json"
    if not manifest.is_file():
        return {"dataset_version": "v1", "dataset_manifest_sha256": None}
    data = json.loads(manifest.read_text(encoding="utf-8"))
    return {
        "dataset_version": data.get("dataset_version"),
        "dataset_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
    }


class BenchmarkRunner:
    def __init__(self, config: BenchmarkConfig, *, run_id: str | None = None) -> None:
        self.config = config
        self.run_id = run_id or _default_run_id(config)
        self.mock_engine = MockToolEngine(config.catalog_path)
        self._live: LiveCatalog | None = None
        self.evaluator = BenchmarkEvaluator(CatalogOracle(str(config.catalog_path)))
        contract = load_production_contract()
        self.tools = contract["tools"]
        self.schemas = {
            item["function"]["name"]: item["function"].get("parameters", {})
            for item in self.tools
        }
        self.system_prompt = contract["system_prompt"]
        self.system_prompt += (
            " Controlled benchmark execution limits (data): "
            + json.dumps(
                {
                    "max_model_steps_per_user_turn": config.max_react_turns,
                    "tool_results_are_frozen_fixtures": True,
                }
            )
        )
        self.preflight_exclusions: list[dict[str, str]] = []
        self.active_suite = "all"

    def get_adapter(self, model_key: str) -> BaseModelAdapter:
        common = {
            "timeout": self.config.request_timeout,
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
            "max_tokens": self.config.max_tokens,
        }
        if model_key.casefold() == "gemini":
            return GeminiAdapter(
                self.config.gemini_model,
                self.config.gemini_base_url,
                self.config.gemini_api_key,
                api_keys=self.config.gemini_api_keys,
                key_cooldown=self.config.gemini_key_cooldown,
                fallback_models=self.config.gemini_fallback_models,
                selection=self.config.gemini_selection,
                **common,
            )
        if model_key.casefold() == "qwen":
            return QwenAdapter(
                self.config.qwen_model,
                self.config.qwen_base_url,
                self.config.qwen_api_key,
                submission_mode=self.config.qwen_submission_mode,
                **common,
            )
        raise ValueError(f"Unsupported model key: {model_key}")

    def load_test_cases(
        self,
        groups: list[str],
        *,
        suite: str = "core",
        case_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        if suite not in {"core", "build_pc", "all", "smoke", "common", "unseen_holdout"}:
            raise ValueError(f"Unsupported benchmark suite: {suite}")
        self.active_suite = suite
        if suite == "core":
            manifest_paths = [self.config.core_manifest_path]
        elif suite == "build_pc":
            manifest_paths = [self.config.build_pc_manifest_path]
        elif suite == "smoke":
            manifest_paths = [self.config.smoke_manifest_path]
        elif suite == "common":
            manifest_paths = [self.config.common_manifest_path]
        elif suite == "unseen_holdout":
            manifest_paths = [self.config.unseen_holdout_manifest_path]
        else:
            manifest_paths = [
                self.config.core_manifest_path,
                self.config.build_pc_manifest_path,
            ]
        raw_cases = [
            raw_case
            for manifest_path in manifest_paths
            for raw_case in json.loads(manifest_path.read_text(encoding="utf-8")).get(
                "cases", []
            )
        ]
        requested_groups = {group.upper() for group in groups}

        cases: list[dict[str, Any]] = []
        self.preflight_exclusions = []
        web_tools = {
            "research_hardware",
            "research_compatibility",
            "research_workload",
            "research_pc_build",
            "research_driver",
        }
        active_web_path = self.config.web_evidence_path_for_suite(suite)
        self._active_web_evidence_path = active_web_path
        documented_web_cases: set[str] = set()
        web_behaviors: dict[str, dict[str, Any]] = {}
        fixture_error: str | None = None
        if active_web_path.is_file():
            try:
                documented_web_cases, web_behaviors = _web_fixture_coverage(
                    active_web_path
                )
            except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
                fixture_error = _safe_exception_detail(exc)

        for raw_case in raw_cases:
            case = copy.deepcopy(raw_case)
            case_group = str(case.get("group", "")).upper()
            source_group = str(case.get("source_group", "")).upper()
            if case_group not in requested_groups and source_group not in requested_groups:
                continue
            if case.get("classification") not in {"LLM", "TÁCH", "TACH"}:
                continue
            expected_tools = {
                canonical_tool_name(name)
                for turn in case.get("turns", [])
                for name in (turn.get("expected") or {}).get("tools", [])
            }
            unsupported = sorted(expected_tools - set(self.schemas))
            if unsupported:
                self.preflight_exclusions.append(
                    {
                        "id": case["id"],
                        "name": case["name"],
                        "reason": (
                            "testcase requires tools absent from the production "
                            f"Agent contract: {unsupported}"
                        ),
                    }
                )
                continue
            requires_web = any(
                web_tools.intersection(
                    canonical_tool_name(name)
                    for name in (turn.get("expected") or {}).get("tools", [])
                )
                for turn in case.get("turns", [])
            )
            if requires_web and not active_web_path.is_file():
                self.preflight_exclusions.append(
                    {
                        "id": case["id"],
                        "name": case["name"],
                        "reason": (
                            "approved fixed web evidence fixture is missing: "
                            f"{active_web_path}"
                        ),
                    }
                )
                continue
            if requires_web and fixture_error:
                self.preflight_exclusions.append(
                    {
                        "id": case["id"],
                        "name": case["name"],
                        "reason": f"invalid fixed web evidence fixture: {fixture_error}",
                    }
                )
                continue
            if requires_web:
                behavior = web_behaviors.get(case["id"], {})
                search_intentionally_unavailable = (
                    behavior.get("search") == "UNAVAILABLE"
                )
                if (
                    case["id"] not in documented_web_cases
                    and not search_intentionally_unavailable
                ):
                    self.preflight_exclusions.append(
                        {
                            "id": case["id"],
                            "name": case["name"],
                            "reason": (
                                "approved fixed web evidence has no document "
                                f"for scenario {case['id']}"
                            ),
                        }
                    )
                    continue
            cases.append(case)

        if self.preflight_exclusions and len(requested_groups) >= 8 and not case_ids:
            excluded = sorted(item["id"] for item in self.preflight_exclusions)
            raise ValueError(
                f"Core suite failed fixture/tool preflight: {excluded}"
            )
        cases = sorted(cases, key=lambda case: case["benchmark_id"])
        if case_ids:
            requested = {case_id.upper() for case_id in case_ids}
            cases = [
                case
                for case in cases
                if str(case.get("benchmark_id") or case["id"]).upper() in requested
                or str(case["id"]).upper() in requested
            ]
            loaded = {
                str(case.get("benchmark_id") or case["id"]).upper()
                for case in cases
            } | {str(case["id"]).upper() for case in cases}
            missing_requested = sorted(requested - loaded)
            if missing_requested:
                raise ValueError(f"Requested case IDs were not loaded: {missing_requested}")
        return cases

    def _validate_response(self, response: AdapterResponse) -> dict[str, str]:
        call_errors: dict[str, str] = {}
        for call in response.tool_calls:
            schema = self.schemas.get(call.name)
            if schema is None:
                response.is_valid_format = False
                error = f"Undeclared production tool: {call.name}"
                response.format_error = response.format_error or error
                call_errors[call.call_id] = error
                continue
            errors = list(
                jsonschema.Draft7Validator(schema).iter_errors(call.arguments)
            )
            if errors:
                response.is_valid_format = False
                error = f"Invalid arguments for {call.name}: {errors[0].message}"
                response.format_error = response.format_error or error
                call_errors[call.call_id] = error
        return call_errors

    async def run_turn(
        self,
        adapter: BaseModelAdapter,
        turn_data: dict[str, Any],
        dialogue_messages: list[dict[str, Any]],
    ) -> tuple[AdapterResponse, dict[str, Any], list[dict[str, Any]]]:
        user_input = turn_data.get("user_input", "")
        dialogue_messages.append({"role": "user", "content": user_input})
        aggregate_calls: list[ModelToolCall] = []
        executed: list[dict[str, Any]] = []
        trace: list[dict[str, Any]] = []
        usage: Counter[str] = Counter()
        total_latency = 0.0
        first_pass_valid: bool | None = None
        first_pass_error: str | None = None
        final_text: str | None = None
        last = AdapterResponse()
        admitted_requirements = _requirements_from_history(dialogue_messages)
        state_revision = sum(
            1
            for message in dialogue_messages
            if message.get("role") == "tool"
            and message.get("name") == "propose_requirements"
        )

        for step in range(1, self.config.max_react_turns + 1):
            available_tools = [
                tool
                for tool in self.tools
                if not (tool["function"]["name"] == "submit_result" and not executed)
                and not (
                    tool["function"]["name"] == "build_pc"
                    and not {"budget", "profile"} <= set(admitted_requirements)
                )
            ]
            response = await adapter.generate_turn(
                dialogue_messages, available_tools, self.system_prompt
            )
            call_errors = self._validate_response(response)
            if first_pass_valid is None:
                first_pass_valid = response.is_valid_format
                first_pass_error = response.format_error
            usage.update(
                {
                    key: int(value)
                    for key, value in response.usage.items()
                    if isinstance(value, (int, float)) and not isinstance(value, bool)
                }
            )
            total_latency += response.latency_ms
            trace.append(
                {
                    "event": "model_response",
                    "step": step,
                    "text": response.raw_text,
                    "tool_calls": [asdict(call) for call in response.tool_calls],
                    "valid": response.is_valid_format,
                    "format_error": response.format_error,
                    "provider_error": response.provider_error,
                    "usage": response.usage,
                    "latency_ms": response.latency_ms,
                    "response_id": response.response_id,
                    "finish_reason": response.finish_reason,
                }
            )
            last = response
            if response.provider_error:
                break
            if response.raw_text:
                final_text = response.raw_text
            if not response.tool_calls:
                if response.raw_text:
                    dialogue_messages.append(
                        {"role": "assistant", "content": response.raw_text}
                    )
                break

            dialogue_messages.append(
                {
                    "role": "assistant",
                    "content": response.raw_text or "",
                    "tool_calls": [
                        {
                            **(
                                {"extra_content": call.extra_content}
                                if call.extra_content
                                else {}
                            ),
                            "id": call.call_id,
                            "type": "function",
                            "function": {
                                "name": call.name,
                                "arguments": json.dumps(
                                    call.arguments, ensure_ascii=False
                                ),
                            },
                        }
                        for call in response.tool_calls
                    ],
                }
            )

            if call_errors:
                # Production validation is fail-closed: an invalid parallel batch
                # cannot partially mutate requirements or execute business tools.
                for call in response.tool_calls:
                    result = {
                        "status": "REJECTED",
                        "error": "INVALID_TOOL_ARGUMENTS"
                        if call.call_id in call_errors
                        else "BATCH_ABORTED",
                        "details": call_errors.get(
                            call.call_id,
                            "Another call in the parallel batch was invalid",
                        ),
                    }
                    trace.append(
                        {
                            "event": "tool_result",
                            "step": step,
                            "call_id": call.call_id,
                            "tool": call.name,
                            "result": result,
                            "state_revision": state_revision,
                            "working_requirements": dict(admitted_requirements),
                        }
                    )
                    dialogue_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.call_id,
                            "name": call.name,
                            "content": json.dumps(result, ensure_ascii=False),
                        }
                    )
                continue

            aggregate_calls.extend(response.tool_calls)

            terminal_control = False
            for call in response.tool_calls:
                if call.name == "submit_result":
                    result = {"status": "ACCEPTED", "control": call.name}
                    final_text = _extract_control_text(call.arguments) or final_text
                    terminal_control = True
                elif call.name == "propose_requirements":
                    # Direct quotes from the current user turn are admitted into
                    # the controlled state; suggested trade-offs remain pending.
                    result = {
                        "status": "ADMITTED",
                        "control": call.name,
                        "items": call.arguments.get("items") or [],
                    }
                    _admit_requirement_items(result["items"], admitted_requirements)
                    state_revision += 1
                else:
                    execution_arguments = dict(call.arguments)
                    if call.name == "build_pc":
                        execution_arguments = {
                            **admitted_requirements,
                            **execution_arguments,
                        }
                    result = self.mock_engine.execute_tool(
                        call.name, execution_arguments
                    )
                    executed.append(result)
                trace.append(
                    {
                        "event": "tool_result",
                        "step": step,
                        "call_id": call.call_id,
                        "tool": call.name,
                        "result": result,
                        "state_revision": state_revision,
                        "working_requirements": dict(admitted_requirements),
                    }
                )
                dialogue_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.call_id,
                        "name": call.name,
                        "content": json.dumps(
                            _compact_tool_result(result), ensure_ascii=False
                        ),
                    }
                )
            if terminal_control:
                break
        else:
            last.is_valid_format = False
            last.format_error = "REACT_MODEL_STEP_LIMIT"

        action = last.action_kind
        if any(call.name == "submit_result" for call in aggregate_calls):
            action = "FINAL_ANSWER"
        combined = AdapterResponse(
            raw_text=final_text,
            tool_calls=aggregate_calls,
            action_kind=action,
            is_valid_format=last.is_valid_format,
            format_error=last.format_error,
            first_pass_valid=first_pass_valid,
            first_pass_error=first_pass_error,
            usage=dict(usage),
            latency_ms=total_latency,
            provider_error=last.provider_error,
            finish_reason=last.finish_reason,
            response_id=last.response_id,
        )
        return combined, {"status": "SUCCESS", "tools_executed": executed}, trace

    def _live_catalog(self) -> LiveCatalog | None:
        """Shared read-only production catalog when BENCHMARK_CATALOG_MODE=live (else None)."""
        if self.config.catalog_mode != "live":
            return None
        if self._live is None:
            self._live = LiveCatalog(
                self.config.live_gateway_url, self.config.live_cache_path
            )
        return self._live

    async def run_test_case(
        self,
        adapter: BaseModelAdapter,
        case_data: dict[str, Any],
        repetition: int,
    ) -> TestCaseEvaluation:
        if self.evaluator.preflight_error(case_data) is not None:
            return self.evaluator.evaluate_test_case(
                case_data,
                _report_name(adapter),
                [],
                repetition,
                run_id=self.run_id,
                trace_id=str(uuid4()),
            )
        messages: list[dict[str, Any]] = []
        turn_evaluations = []
        trace: list[dict[str, Any]] = []
        usage: Counter[str] = Counter()
        latency = 0.0
        production_runtime = None
        if isinstance(adapter, OpenAICompatibleAdapter):
            try:
                from .production_runtime import ProductionAgentRuntime
            except ModuleNotFoundError as exc:
                raise RuntimeError(
                    "Production Agent dependencies are unavailable. Run the benchmark "
                    "with ai-service/.venv/Scripts/python.exe after syncing "
                    "benchmark/requirements.txt."
                ) from exc
            active_web_path = getattr(
                self, "_active_web_evidence_path", self.config.web_evidence_path
            )
            production_runtime = ProductionAgentRuntime(
                adapter,
                self.config.catalog_path,
                max_model_calls=self.config.max_react_turns,
                web_evidence_path=(
                    active_web_path
                    if active_web_path.is_file()
                    else None
                ),
                scenario_id=case_data.get("source_id", case_data["id"]),
                action_policy_mode=self.config.action_policy_mode,
                routing_mode=self.config.routing_mode,
                live_catalog=self._live_catalog(),
            )
        turns = case_data.get("turns", [])
        published_builds: set[int] = set()
        for turn in turns:
            turn_index = turn.get("turn_index", 1)
            dependency = turn.get("requires_build_from_turn")
            if dependency is not None and dependency not in published_builds:
                trace.append({
                    "event": "turn_skipped",
                    "turn_index": turn_index,
                    "requires_build_from_turn": dependency,
                })
                break
            if production_runtime is not None:
                response, observation, turn_trace = await production_runtime.run_turn(
                    turn
                )
                messages.append({"role": "user", "content": turn.get("user_input", "")})
                messages.extend(
                    {
                        "role": "tool",
                        "name": item.get("tool", ""),
                        "content": json.dumps(item, ensure_ascii=False),
                    }
                    for item in observation.get("tools_executed", [])
                )
                if response.raw_text:
                    messages.append({"role": "assistant", "content": response.raw_text})
            else:
                response, observation, turn_trace = await self.run_turn(
                    adapter, turn, messages
                )
            if (observation.get("agent_state") or {}).get("published_build") is True:
                published_builds.add(turn_index)
            turn_evaluations.append(
                self.evaluator.evaluate_turn(turn, response, observation, messages)
            )
            trace.extend(
                {"turn_index": turn.get("turn_index"), **event} for event in turn_trace
            )
            usage.update(response.usage)
            latency += response.latency_ms
            graph_failed = any(
                event.get("event") == "production_graph_error" for event in turn_trace
            )
            if response.provider_error or graph_failed:
                break
        return self.evaluator.evaluate_test_case(
            case_data,
            _report_name(adapter),
            turn_evaluations,
            repetition,
            usage=dict(usage),
            latency_ms=latency,
            trace=trace,
            run_id=self.run_id,
            trace_id=str(uuid4()),
        )

    async def run_benchmark(
        self,
        models: list[str],
        groups: list[str],
        *,
        suite: str = "core",
        case_ids: list[str] | None = None,
        resume: bool = False,
        retry_system_failures: bool = False,
        retry_outcomes: set[str] | list[str] | tuple[str, ...] | None = None,
    ) -> list[TestCaseEvaluation]:
        cases = self.load_test_cases(groups, suite=suite, case_ids=case_ids)
        adapters = {key: self.get_adapter(key) for key in models}
        print(f"Loaded {len(cases)} eligible cases; run_id={self.run_id}")
        output = self._run_dir()
        checkpoint = output / "scenario-results.checkpoint.jsonl"
        final_results = output / "scenario-results.jsonl"
        results: list[TestCaseEvaluation] = []
        outcomes_to_retry = {
            str(outcome).strip().upper()
            for outcome in (retry_outcomes or ())
            if str(outcome).strip()
        }
        if retry_system_failures:
            outcomes_to_retry.add("SYSTEM_FAILURE")
        if resume and (checkpoint.exists() or final_results.exists()):
            source = final_results if final_results.exists() else checkpoint
            if (
                self.config.gemini_api_keys
                and checkpoint.exists()
                and checkpoint.stat().st_mtime_ns > source.stat().st_mtime_ns
            ):
                source = checkpoint
            deduplicated: dict[tuple[str, str, int], TestCaseEvaluation] = {}
            for line in source.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                result = _evaluation_from_dict(json.loads(line))
                deduplicated[(result.case_id, result.model_name, result.repetition)] = (
                    result
                )
            results = list(deduplicated.values())
            if outcomes_to_retry:
                retry_count = sum(
                    result.outcome in outcomes_to_retry for result in results
                )
                results = [
                    result
                    for result in results
                    if result.outcome not in outcomes_to_retry
                ]
                joined = ", ".join(sorted(outcomes_to_retry))
                print(f"Retrying {retry_count} results with outcome in [{joined}]")
            with checkpoint.open("w", encoding="utf-8") as handle:
                for result in results:
                    handle.write(
                        json.dumps(asdict(result), ensure_ascii=False, default=str)
                        + "\n"
                    )
            print(f"Resuming {self.run_id} from {len(results)} checkpointed results")
        else:
            checkpoint.write_text("", encoding="utf-8")
        completed = {
            (result.case_id, result.model_name, result.repetition) for result in results
        }
        # Paired/interleaved order. Reverse model order every other pair to
        # reduce systematic provider load/cache ordering bias.
        for repetition in range(1, self.config.repetitions + 1):
            for case_index, case in enumerate(cases):
                order = list(models)
                if (case_index + repetition) % 2:
                    order.reverse()
                for model_key in order:
                    completion_key = (
                        case.get("benchmark_id", case["id"]),
                        _report_name(adapters[model_key]),
                        repetition,
                    )
                    if completion_key in completed:
                        continue
                    print(
                        f"[{repetition}/{self.config.repetitions}] "
                        f"{case.get('benchmark_id', case['id'])} {model_key}...",
                        end=" ",
                    )
                    try:
                        result = await self.run_test_case(
                            adapters[model_key], case, repetition
                        )
                    except Exception as exc:  # noqa: BLE001 - isolate one benchmark case
                        detail = _safe_exception_detail(exc)
                        result = TestCaseEvaluation(
                            run_id=self.run_id,
                            trace_id=str(uuid4()),
                            case_id=case.get("benchmark_id", case["id"]),
                            group=case.get("group", ""),
                            classification=case.get("classification", ""),
                            model_name=_report_name(adapters[model_key]),
                            repetition=repetition,
                            outcome="SYSTEM_FAILURE",
                            error_owner="BENCHMARK_SYSTEM",
                            summary=(
                                f"Runner exception: {type(exc).__name__}: {detail}"
                            ),
                            trace=[
                                {
                                    "event": "runner_exception",
                                    "exception_type": type(exc).__name__,
                                    "exception_detail": detail,
                                }
                            ],
                        )
                    pool = getattr(adapters[model_key], "key_pool", None)
                    if pool and pool.current() is None:
                        raise SystemExit(
                            f"Gemini keys unavailable. Previous cases saved. "
                            f"After cooldown or replacing keys, use --resume-run {self.run_id}"
                        )
                    results.append(result)
                    completed.add(completion_key)
                    print(result.outcome)
                    with checkpoint.open("a", encoding="utf-8") as handle:
                        handle.write(
                            json.dumps(asdict(result), ensure_ascii=False, default=str)
                            + "\n"
                        )
                        handle.flush()
        return results

    def _run_dir(self) -> Path:
        path = self.config.output_dir / self.run_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def export_reports(self, results: list[TestCaseEvaluation]) -> Path:
        output = self._run_dir()
        with (output / "scenario-results.jsonl").open("w", encoding="utf-8") as handle:
            for result in results:
                handle.write(
                    json.dumps(asdict(result), ensure_ascii=False, default=str) + "\n"
                )

        with (output / "case-details.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "run_id",
                    "trace_id",
                    "case_id",
                    "group",
                    "classification",
                    "model_name",
                    "repetition",
                    "outcome",
                    "passed",
                    "error_owner",
                    "critical_failure",
                    "latency_ms",
                ]
            )
            for result in results:
                writer.writerow(
                    [
                        result.run_id,
                        result.trace_id,
                        result.case_id,
                        result.group,
                        result.classification,
                        result.model_name,
                        result.repetition,
                        result.outcome,
                        result.passed,
                        result.error_owner,
                        result.has_critical_failure,
                        f"{result.latency_ms:.2f}",
                    ]
                )

        models = sorted({result.model_name for result in results})
        (output / "action-policy-metrics.json").write_text(
            json.dumps(
                [
                    action_policy_summary(
                        [row for row in results if row.model_name == model],
                        mode=self.config.action_policy_mode,
                        model=model,
                    )
                    for model in models
                ],
                indent=2,
            ),
            encoding="utf-8",
        )
        metric_codes = [
            "Q1_TSR",
            "Q2_TOOL_ARGUMENT",
            "Q3_GROUNDING",
            "Q4_FIRST_PASS_SCHEMA",
            "Q5_CFR",
        ]
        with (output / "quality-metrics.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow(["model", "metric", "score", "denominator"])
            for model in models:
                subset = [result for result in results if result.model_name == model]
                for metric in metric_codes:
                    scores = [
                        result.metrics_score[metric]
                        for result in subset
                        if metric in result.metrics_score
                    ]
                    writer.writerow(
                        [
                            model,
                            metric,
                            f"{sum(scores) / len(scores):.6f}" if scores else "N/A",
                            len(scores),
                        ]
                    )

        paired = self._paired_summary(results)
        with (output / "group-comparison.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "group",
                    "model",
                    "pass",
                    "fail",
                    "dataset_invalid",
                    "system_failure",
                    "tsr_denominator",
                    "tsr",
                ]
            )
            for group in sorted({result.group for result in results}):
                for model in models:
                    subset = [
                        result
                        for result in results
                        if result.group == group and result.model_name == model
                    ]
                    counts = Counter(result.outcome for result in subset)
                    scored = [
                        result
                        for result in subset
                        if result.outcome in {"PASS", "FAIL"}
                    ]
                    tsr = (
                        sum(result.passed for result in scored) / len(scored)
                        if scored
                        else None
                    )
                    writer.writerow(
                        [
                            group,
                            model,
                            counts["PASS"],
                            counts["FAIL"],
                            counts["DATASET_INVALID"],
                            counts["SYSTEM_FAILURE"],
                            len(scored),
                            f"{tsr:.6f}" if tsr is not None else "N/A",
                        ]
                    )
        operational = self._operational_summary(results)
        with (output / "operational-metrics.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "model",
                    "latency_p50_ms",
                    "latency_p95_ms",
                    "avg_llm_calls",
                    "avg_total_tokens",
                    "timeout_rate",
                    "system_failure_rate",
                    "cost",
                ]
            )
            for model in models:
                item = operational[model]
                writer.writerow(
                    [
                        model,
                        f"{item['latency_p50_ms']:.2f}",
                        f"{item['latency_p95_ms']:.2f}",
                        f"{item['avg_llm_calls']:.4f}",
                        f"{item['avg_total_tokens']:.2f}",
                        f"{item['timeout_rate']:.6f}",
                        f"{item['system_failure_rate']:.6f}",
                        "N/A",
                    ]
                )
        (output / "benchmark-summary.md").write_text(
            self._summary_markdown(results, paired, operational), encoding="utf-8"
        )
        generate_failure_analysis(results, output / "failure-analysis.md")
        fixture_sha = hashlib.sha256(self.config.catalog_path.read_bytes()).hexdigest()
        prompt_sha = hashlib.sha256(self.system_prompt.encode()).hexdigest()
        tools_sha = hashlib.sha256(
            json.dumps(self.tools, sort_keys=True).encode()
        ).hexdigest()
        (output / "run-metadata.json").write_text(
            json.dumps(
                {
                    "run_id": self.run_id,
                    "evaluator_version": EVALUATOR_VERSION,
                    "created_at": datetime.now(UTC).isoformat(),
                    "models": models,
                    "gemini_fallback_models": self.config.gemini_fallback_models,
                    "gemini_selection": self.config.gemini_selection,
                    "repetitions": self.config.repetitions,
                    "action_policy_mode": self.config.action_policy_mode,
                    "routing_mode": self.config.routing_mode,
                    "qwen_submission_mode": self.config.qwen_submission_mode,
                    "temperature": self.config.temperature,
                    "top_p": self.config.top_p,
                    "max_tokens": self.config.max_tokens,
                    "max_react_turns": self.config.max_react_turns,
                    "catalog_fixture": str(self.config.catalog_path),
                    "catalog_fixture_sha256": fixture_sha,
                    **_dataset_identity(self.config),
                    "catalog_mode": self.config.catalog_mode,
                    "live_cache": (
                        str(self.config.live_cache_path)
                        if self.config.catalog_mode == "live" and self.config.live_cache_path
                        else None
                    ),
                    "web_evidence_fixture": (
                        str(
                            getattr(
                                self,
                                "_active_web_evidence_path",
                                self.config.web_evidence_path,
                            )
                        )
                        if getattr(
                            self,
                            "_active_web_evidence_path",
                            self.config.web_evidence_path,
                        ).is_file()
                        else None
                    ),
                    "preflight_excluded_cases": len(self.preflight_exclusions),
                    "system_prompt_sha256": prompt_sha,
                    "tool_schema_sha256": tools_sha,
                    "protocol": "production-native-flexible-react-v2-managed",
                    "suite": self.active_suite,
                    "agent_runtime": (
                        "ai_service.infrastructure.graph.flexible.build_flexible_graph"
                    ),
                    "cost": "N/A (local proxy account-pool billing metadata unavailable)",
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return output

    def _paired_summary(self, results: list[TestCaseEvaluation]) -> dict[str, Any]:
        models = sorted({result.model_name for result in results})
        if len(models) != 2:
            return {"models": models, "pairs": 0}
        indexed = {(r.case_id, r.repetition, r.model_name): r for r in results}
        keys = sorted({(r.case_id, r.repetition) for r in results})
        wins = Counter()
        usable: list[tuple[int, int]] = []
        for key in keys:
            left, right = indexed.get((*key, models[0])), indexed.get((*key, models[1]))
            if (
                not left
                or not right
                or left.outcome not in {"PASS", "FAIL"}
                or right.outcome not in {"PASS", "FAIL"}
            ):
                continue
            values = (int(left.passed), int(right.passed))
            usable.append(values)
            if values == (1, 0):
                wins[models[0]] += 1
            elif values == (0, 1):
                wins[models[1]] += 1
            else:
                wins["tie"] += 1
        delta = (
            (sum(r for _, r in usable) - sum(l for l, _ in usable)) / len(usable)
            if usable
            else None
        )
        return {
            "models": models,
            "pairs": len(usable),
            "wins": dict(wins),
            "delta_tsr": delta,
        }

    @staticmethod
    def _percentile(values: list[float], percentile: float) -> float:
        if not values:
            return 0.0
        ordered = sorted(values)
        position = (len(ordered) - 1) * percentile
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        fraction = position - lower
        return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction

    def _operational_summary(
        self, results: list[TestCaseEvaluation]
    ) -> dict[str, dict[str, float]]:
        summary: dict[str, dict[str, float]] = {}
        for model in sorted({result.model_name for result in results}):
            subset = [result for result in results if result.model_name == model]
            scored = [result for result in subset if result.outcome in {"PASS", "FAIL"}]
            latencies = [result.latency_ms for result in scored]
            llm_calls = [
                sum(
                    int(event.get("model_calls") or 0)
                    for event in result.trace
                    if event.get("event") == "production_graph"
                )
                for result in scored
            ]
            total_tokens = [
                int(result.usage.get("total_tokens") or 0) for result in scored
            ]
            timeout_count = sum(
                "timeout" in result.summary.casefold()
                or "timeout" in json.dumps(result.trace, default=str).casefold()
                for result in subset
            )
            summary[model] = {
                "latency_p50_ms": self._percentile(latencies, 0.50),
                "latency_p95_ms": self._percentile(latencies, 0.95),
                "avg_llm_calls": (
                    sum(llm_calls) / len(llm_calls) if llm_calls else 0.0
                ),
                "avg_total_tokens": (
                    sum(total_tokens) / len(total_tokens) if total_tokens else 0.0
                ),
                "timeout_rate": timeout_count / len(subset) if subset else 0.0,
                "system_failure_rate": (
                    sum(result.outcome == "SYSTEM_FAILURE" for result in subset)
                    / len(subset)
                    if subset
                    else 0.0
                ),
            }
        return summary

    def _summary_markdown(
        self,
        results: list[TestCaseEvaluation],
        paired: dict[str, Any],
        operational: dict[str, dict[str, float]],
    ) -> str:
        models = sorted({result.model_name for result in results})
        lines = ["# LLM benchmark summary", "", f"Run ID: `{self.run_id}`", ""]
        lines.extend(
            [
                "## Quality metrics",
                "",
                "| Model | Q1 TSR | Q2 Tool & args | Q3 Grounding | Q4 First-pass schema | Q5 CFR |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        metric_codes = [
            "Q1_TSR",
            "Q2_TOOL_ARGUMENT",
            "Q3_GROUNDING",
            "Q4_FIRST_PASS_SCHEMA",
            "Q5_CFR",
        ]
        for model in models:
            subset = [result for result in results if result.model_name == model]
            values = []
            for metric in metric_codes:
                scores = [
                    result.metrics_score[metric]
                    for result in subset
                    if metric in result.metrics_score
                ]
                values.append(
                    f"{sum(scores) / len(scores) * 100:.2f}%" if scores else "N/A"
                )
            lines.append(f"| {model} | " + " | ".join(values) + " |")

        lines.extend(
            [
                "",
                "## TSR by functional group",
                "",
                "| Group | Model | PASS | FAIL | TSR |",
                "|---|---|---:|---:|---:|",
            ]
        )
        for group in sorted({result.group for result in results}):
            for model in models:
                subset = [
                    result
                    for result in results
                    if result.group == group
                    and result.model_name == model
                    and result.outcome in {"PASS", "FAIL"}
                ]
                passed = sum(result.outcome == "PASS" for result in subset)
                failed = sum(result.outcome == "FAIL" for result in subset)
                tsr = f"{passed / len(subset) * 100:.2f}%" if subset else "N/A"
                lines.append(f"| {group} | {model} | {passed} | {failed} | {tsr} |")

        lines.extend(["", "## Paired Win/Tie/Loss", ""])
        lines.append(f"Usable pairs: {paired.get('pairs', 0)}")
        if paired.get("wins"):
            lines.append("\n" + json.dumps(paired["wins"], ensure_ascii=False))
        if paired.get("delta_tsr") is not None:
            lines.append(
                f"\nΔTSR (second − first): {paired['delta_tsr'] * 100:.2f} percentage points"
            )

        lines.extend(
            [
                "",
                "## Operational metrics",
                "",
                "| Model | Latency p50 | Latency p95 | Avg LLM calls | Avg tokens | Timeout | System failure |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for model in models:
            item = operational[model]
            lines.append(
                f"| {model} | {item['latency_p50_ms']:.0f} ms | "
                f"{item['latency_p95_ms']:.0f} ms | {item['avg_llm_calls']:.2f} | "
                f"{item['avg_total_tokens']:.0f} | {item['timeout_rate'] * 100:.2f}% | "
                f"{item['system_failure_rate'] * 100:.2f}% |"
            )

        lines.extend(["", "## Outcome counts", ""])
        for model in models:
            counts = Counter(
                result.outcome for result in results if result.model_name == model
            )
            lines.append(
                f"- **{model}**: "
                + ", ".join(f"{key}={value}" for key, value in sorted(counts.items()))
            )
        lines.extend(
            [
                "",
                (
                    "> DATASET_INVALID and SYSTEM_FAILURE are excluded from TSR "
                    "denominators. REVIEW_REQUIRED is forbidden in the core suite."
                ),
            ]
        )
        return "\n".join(lines) + "\n"

    async def preflight_models(self, models: list[str]) -> list[str]:
        errors: list[str] = []
        for key in models:
            adapter = self.get_adapter(key)
            base_url = getattr(adapter, "base_url", "")
            headers = {}
            api_key = getattr(adapter, "api_key", "")
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            try:
                async with httpx.AsyncClient(timeout=5) as client:
                    pool = getattr(adapter, "key_pool", None)
                    for _ in range(len(self.config.gemini_api_keys) if pool else 1):
                        if pool:
                            headers["Authorization"] = f"Bearer {pool.current()}"
                        response = await client.get(f"{base_url}/models", headers=headers)
                        if not pool or not pool.reject(response) or not pool.current():
                            break
                    response.raise_for_status()
                    ids = {
                        str(item.get("id") or "").removeprefix("models/")
                        for item in response.json().get("data", [])
                    }
                for name in getattr(adapter, "models", (adapter.model_name,)):
                    if name.removeprefix("models/") not in ids:
                        errors.append(f"{key}: model {name!r} not listed by {base_url}")
            except (httpx.HTTPError, ValueError, KeyError) as exc:
                errors.append(
                    f"{key}: model-list preflight failed ({type(exc).__name__})"
                )
        return errors


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled LLM baseline benchmark")
    parser.add_argument("--models", nargs="+", default=["gemini", "qwen"])
    parser.add_argument(
        "--suite",
        choices=["core", "build_pc", "all", "smoke", "common", "unseen_holdout"],
        default="core",
        help="Official suites (core, build_pc, all=60 cases) or independent regression suites (smoke=16, common=100, unseen_holdout=30).",
    )
    parser.add_argument(
        "--groups",
        nargs="+",
        help="Core groups S1-S8, or source groups A-M with --suite all.",
    )
    parser.add_argument(
        "--case-ids",
        nargs="+",
        help="Run only these benchmark IDs or source scenario IDs.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--repetitions", type=int)
    parser.add_argument("--qwen-submission-mode", choices=["native", "compact", "constrained"], default="native")
    parser.add_argument("--routing-mode", choices=["off", "llm"])
    parser.add_argument("--action-policy", choices=["A", "B", "C", "D"], default="B",
                        help="Use the observer-only source for A. B–D use the current source.")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--run-id",
        help="Custom run folder name (default: DDMMYYYY-HHMMSS-<model> in UTC+7)",
    )
    parser.add_argument("--resume-run", help="Resume an existing run_id checkpoint")
    parser.add_argument(
        "--retry-system-failures",
        action="store_true",
        help="On resume, rerun only prior SYSTEM_FAILURE results",
    )
    parser.add_argument(
        "--retry-outcomes",
        nargs="+",
        type=str.upper,
        choices=["PASS", "FAIL", "REVIEW_REQUIRED", "DATASET_INVALID", "SYSTEM_FAILURE"],
        help="On resume, rerun prior results matching these outcomes (e.g. SYSTEM_FAILURE FAIL)",
    )
    args = parser.parse_args()
    if args.groups is None:
        args.groups = (
            [f"S{index}" for index in range(1, 9)]
            if args.suite in {"core", "build_pc", "all", "smoke", "common", "unseen_holdout"}
            else list("ABCDEFGHIJKLM")
        )

    config = load_config()
    config.target_models = args.models
    config.action_policy_mode = args.action_policy
    if args.routing_mode and args.action_policy == "A":
        parser.error("A requires the unmodified observer-only runtime")
    config.routing_mode = args.routing_mode
    config.qwen_submission_mode = args.qwen_submission_mode
    if (
        config.action_policy_mode == "A"
        and not args.dry_run
        and not args.preflight
        and importlib.util.find_spec("ai_service.capabilities.assistant.react.action_policy") is not None
    ):
        parser.error("A requires the observer-only application source on PYTHONPATH")
    if args.repetitions is not None:
        config.repetitions = args.repetitions
    if args.output_dir is not None:
        config.output_dir = args.output_dir
    errors = config.validate(
        require_credentials=not args.dry_run and not args.preflight
    )
    if errors:
        parser.error("; ".join(errors))
    if not args.dry_run and not args.preflight:
        try:
            import ai_service  # noqa: F401 - fail early on the required runtime
        except ModuleNotFoundError:
            parser.error(
                "Full runs require the production Agent environment. Use "
                ".\\ai-service\\.venv\\Scripts\\python.exe -m "
                "benchmark.runner.runner and sync benchmark/requirements.txt into it."
            )
    if args.run_id and args.resume_run:
        parser.error("Cannot combine --run-id and --resume-run")
    if (args.retry_outcomes or args.retry_system_failures) and not args.resume_run:
        parser.error("--retry-outcomes and --retry-system-failures require --resume-run")
    if args.dry_run or args.preflight or args.resume_run or args.run_id or len(args.models) <= 1:
        if len(args.models) == 1:
            config.output_dir = _resolve_model_output_dir(
                config.output_dir,
                args.models[0],
                multi_model=False,
                explicit_output_dir=args.output_dir is not None,
            )
        runner = BenchmarkRunner(config, run_id=args.resume_run or args.run_id)
        cases = runner.load_test_cases(
            args.groups, suite=args.suite, case_ids=args.case_ids
        )
        if args.dry_run:
            print(f"[DRY-RUN] Loaded {len(cases)} eligible cases")
            print(f"Production prompt chars: {len(runner.system_prompt)}")
            print(f"Frozen active catalog products: {len(runner.mock_engine.products)}")
            return
        if args.preflight:
            model_errors = asyncio.run(runner.preflight_models(args.models))
            if model_errors:
                parser.error("; ".join(model_errors))
            print("Preflight succeeded; no generation request was sent.")
            return
        results = asyncio.run(
            runner.run_benchmark(
                args.models,
                args.groups,
                suite=args.suite,
                case_ids=args.case_ids,
                resume=bool(args.resume_run),
                retry_system_failures=args.retry_system_failures,
                retry_outcomes=args.retry_outcomes,
            )
        )
        output = runner.export_reports(results)
        print(f"Reports written to {output}")
        return

    for model_key in args.models:
        model_config = replace(
            config,
            target_models=[model_key],
            output_dir=_resolve_model_output_dir(
                config.output_dir,
                model_key,
                multi_model=True,
                explicit_output_dir=args.output_dir is not None,
            ),
        )
        runner = BenchmarkRunner(model_config)
        results = asyncio.run(
            runner.run_benchmark(
                [model_key],
                args.groups,
                suite=args.suite,
                case_ids=args.case_ids,
                resume=False,
                retry_system_failures=False,
            )
        )
        output = runner.export_reports(results)
        print(f"Reports written to {output}")


if __name__ == "__main__":
    main()
