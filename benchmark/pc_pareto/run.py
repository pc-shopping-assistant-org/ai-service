"""Benchmark: Brute Force vs Constrained Search (Pareto OFF) vs Constrained Search (Pareto ON).

    cd ai-service
    uv run python -m benchmark.pc_pareto.run correctness   # oracle comparison on small catalogs
    uv run python -m benchmark.pc_pareto.run real          # pruning ON/OFF on the real catalog snapshot
    uv run python -m benchmark.pc_pareto.run sensitivity   # CPU-GPU penalty threshold / GPU weight neighbourhood
    uv run python -m benchmark.pc_pareto.run all

No LLM, network or database access. Raw results go to ``results/`` as JSON and CSV.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import platform
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from ai_service.application.ports.hardware import ComponentCategory as C
from ai_service.application.ports.hardware import ComponentSpec
from ai_service.capabilities.pc_builder import optimizer as optimizer_module
from ai_service.capabilities.pc_builder import pruning as pruning_module
from ai_service.capabilities.pc_builder.errors import NoFeasibleBuildError
from ai_service.capabilities.pc_builder.optimizer import DeterministicPCOptimizer
from ai_service.capabilities.pc_builder.profiles import get_profile_spec
from ai_service.capabilities.pc_builder.schemas import (
    BuildObjective,
    OptimizationResult,
    OwnedComponent,
    PCBuildConstraints,
    UseCaseProfile,
)

from . import datasets as ds
from .oracle import TIE_TOLERANCE, OracleResult, brute_force, violations

RESULTS = Path(__file__).resolve().parent / "results"
OBJECTIVES = tuple(BuildObjective)
METHODS = ("B_pruning_off", "C_pruning_on", "C0_pre_fix_balance_defect")


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def percentile(values: list[float], pct: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    index = (len(ordered) - 1) * pct / 100.0
    low, high = int(index), min(int(index) + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (index - low)


@contextmanager
def pre_fix_balance_defect() -> Iterator[None]:
    """Disable only the CPU-GPU penalty proof, reproducing the original defect (other guards stay)."""
    original = pruning_module._preserves_cpu_gpu_balance
    pruning_module._preserves_cpu_gpu_balance = lambda *_a, **_k: True  # type: ignore[assignment]
    try:
        yield
    finally:
        pruning_module._preserves_cpu_gpu_balance = original  # type: ignore[assignment]


def environment() -> dict[str, Any]:
    cpu = "unknown"
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass

    def git(*args: str) -> str:
        try:
            return subprocess.check_output(["git", *args], cwd=ds.ROOT, text=True).strip()
        except Exception:  # noqa: BLE001
            return "unknown"

    return {
        "python": sys.version.split()[0], "platform": platform.platform(), "cpu": cpu,
        "logical_cpus": __import__("os").cpu_count(), "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain", "--", "src", "benchmark/pc_pareto")),
        "default_max_evaluations": DeterministicPCOptimizer().max_evaluations,
        "tie_tolerance": TIE_TOLERANCE,
    }


@dataclasses.dataclass
class MethodRun:
    status: str
    evaluated: int
    pruned: int
    complete: bool
    seconds: list[float]
    scores: dict[str, float | None]
    parts: dict[str, dict[str, str]]
    violations: list[str]
    pool_sizes: dict[str, int]


def run_method(
    constraints: PCBuildConstraints,
    catalog: list[ComponentSpec],
    *,
    pruning: bool,
    repeats: int,
    warmup: int,
    max_evaluations: int | None = None,
) -> MethodRun:
    opt = DeterministicPCOptimizer(
        enable_pruning=pruning, **({} if max_evaluations is None else {"max_evaluations": max_evaluations})
    )
    result: OptimizationResult | None = None
    status = "OK"

    def once() -> float:
        nonlocal result, status
        started = time.perf_counter()
        try:
            result = opt.optimize(constraints, catalog)
            status = "OK"
        except NoFeasibleBuildError as exc:
            result, status = exc.result if hasattr(exc, "result") else None, "NO_FEASIBLE"
        except Exception as exc:  # noqa: BLE001 - metadata errors are a legitimate "no build"
            result, status = getattr(exc, "result", None), type(exc).__name__
        return time.perf_counter() - started

    for _ in range(warmup):
        once()
    seconds = [once() for _ in range(max(1, repeats))]
    scores: dict[str, float | None] = dict.fromkeys(o.value for o in OBJECTIVES)
    parts: dict[str, dict[str, str]] = {}
    problems: list[str] = []
    if result is not None:
        for obj, build in result.builds.items():
            scores[obj.value] = build.objective_score
            parts[obj.value] = {cat.value: part.name for cat, part in build.parts.items()}
            problems += [f"{obj.value}:{p}" for p in violations(constraints, build.parts)]
    trace = result.search_trace if result is not None else None
    return MethodRun(
        status=status,
        evaluated=result.candidates_evaluated if result is not None else 0,
        pruned=result.pruned_count if result is not None else 0,
        complete=bool(trace.enumeration_complete) if trace is not None else True,
        seconds=seconds, scores=scores, parts=parts, violations=problems,
        pool_sizes={c.value: len(ids) for c, ids in (trace.pool_variant_ids if trace is not None else {}).items()},
    )


def same(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= TIE_TOLERANCE


def dump_repro(case: ds.Case, detail: dict[str, Any]) -> str:
    folder = RESULTS / "mismatches"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{case.case_id}.json"
    path.write_text(json.dumps({
        "case_id": case.case_id, "detail": detail,
        "constraints": case.constraints.model_dump(mode="json"),
        "catalog": [c.model_dump(mode="json") for c in case.catalog],
    }, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return str(path.relative_to(ds.ROOT))


def evaluate_case(case: ds.Case, *, repeats: int = 3, warmup: int = 1, with_oracle: bool = True) -> dict[str, Any]:
    constraints = case.constraints
    record: dict[str, Any] = {
        "case_id": case.case_id, "family": case.family, "profile": constraints.use_case.value.value,
        "budget": constraints.target_budget_vnd.value,
    }
    oracle: OracleResult | None = brute_force(constraints, case.catalog) if with_oracle else None
    if oracle is not None:
        record.update(
            theoretical=oracle.theoretical_combinations, oracle_enumerated=oracle.enumerated,
            oracle_within_budget=oracle.within_budget, oracle_feasible=oracle.feasible,
            oracle_seconds=oracle.seconds,
            oracle_scores={o.value: oracle.best_score[o] for o in OBJECTIVES},
            oracle_ties={o.value: oracle.best_ties[o] for o in OBJECTIVES},
        )
    runs = {
        "B_pruning_off": run_method(constraints, case.catalog, pruning=False, repeats=repeats, warmup=warmup),
        "C_pruning_on": run_method(constraints, case.catalog, pruning=True, repeats=repeats, warmup=warmup),
    }
    with pre_fix_balance_defect():
        runs["C0_pre_fix_balance_defect"] = run_method(constraints, case.catalog, pruning=True, repeats=1, warmup=0)

    mismatches: list[str] = []
    for name, run in runs.items():
        entry = dataclasses.asdict(run)
        entry["seconds_median"] = statistics.median(run.seconds)
        if oracle is not None:
            entry["found_optimum"] = {o.value: same(run.scores[o.value], oracle.best_score[o]) for o in OBJECTIVES}
            entry["gap_pct"] = {
                o.value: (
                    0.0 if oracle.best_score[o] in (None, 0) or run.scores[o.value] is None and oracle.best_score[o] is None
                    else (oracle.best_score[o] - (run.scores[o.value] or 0.0)) / oracle.best_score[o] * 100.0  # type: ignore[operator]
                )
                for o in OBJECTIVES
            }
            if name != "C0_pre_fix_balance_defect" and not all(entry["found_optimum"].values()):
                mismatches.append(name)
        record[name] = entry
    if mismatches:
        record["mismatch_methods"] = mismatches
        record["repro"] = dump_repro(case, {"methods": mismatches, "oracle": record.get("oracle_scores")})
    return record


# --------------------------------------------------------------------------------------
# Case families
# --------------------------------------------------------------------------------------
GAMING = (UseCaseProfile.GAMING_1440P, UseCaseProfile.GAMING_ESPORTS, UseCaseProfile.STREAMING_GAMING)
CORE_PROFILES = (*GAMING, UseCaseProfile.CONTENT_CREATION_3D, UseCaseProfile.OFFICE_BUDGET)


def random_cases(count: int) -> Iterator[ds.Case]:
    for seed in range(1, count + 1):
        catalog = ds.random_catalog(seed)
        for profile in CORE_PROFILES:
            for i, budget in enumerate(ds.budgets_for(catalog)):
                yield ds.Case(f"rand-{seed:03d}-{profile.value}-b{i}", "random", catalog,
                              ds.make_constraints(profile, budget))


def all_profile_cases(count: int = 24) -> Iterator[ds.Case]:
    for seed in range(101, 101 + count):
        catalog = ds.random_catalog(seed)
        budget = ds.budgets_for(catalog, (0.45,))[0]
        for profile in UseCaseProfile:
            yield ds.Case(f"allprof-{seed}-{profile.value}", "all_profiles", catalog,
                          ds.make_constraints(profile, budget))


def edge_cases(per_mode: int = 30) -> Iterator[ds.Case]:
    for mode in ds.EDGE_MODES[1:]:
        for seed in range(1, per_mode + 1):
            catalog = ds.random_catalog(1000 * (ds.EDGE_MODES.index(mode)) + seed, mode)
            for profile in (UseCaseProfile.GAMING_1440P, UseCaseProfile.STREAMING_GAMING):
                for i, budget in enumerate(ds.budgets_for(catalog)):
                    yield ds.Case(f"edge-{mode}-{seed:03d}-{profile.value}-b{i}", f"edge_{mode}", catalog,
                                  ds.make_constraints(profile, budget))


def penalty_cases(count: int = 60) -> Iterator[ds.Case]:
    profiles = (UseCaseProfile.GAMING_1080P, UseCaseProfile.GAMING_1440P, UseCaseProfile.GAMING_4K,
                UseCaseProfile.GAMING_ESPORTS, UseCaseProfile.STREAMING_GAMING)
    for seed in range(1, count + 1):
        catalog = ds.penalty_catalog(seed)
        for profile in profiles:
            yield ds.Case(f"penalty-{seed:03d}-{profile.value}", "edge_cpu_gpu_penalty", catalog,
                          ds.make_constraints(profile, 40_000_000))


def constraint_cases(count: int = 40) -> Iterator[ds.Case]:
    profile = UseCaseProfile.GAMING_1440P
    for seed in range(201, 201 + count):
        catalog = ds.random_catalog(seed)
        budget = ds.budgets_for(catalog, (0.5,))[0]
        cpu = next(c for c in catalog if c.category == C.CPU)
        gpu = next(c for c in catalog if c.category == C.GPU)
        variants: dict[str, PCBuildConstraints] = {
            "lock_nvidia": ds.make_constraints(profile, budget, gpu_brand="NVIDIA", gpu_brand_locked=True),
            "lock_amd_cpu": ds.make_constraints(profile, budget, cpu_brand="AMD", cpu_brand_locked=True),
            "pin_cpu": ds.make_constraints(profile, budget, pinned={C.CPU: cpu.id}),
            "owned_gpu": ds.make_constraints(profile, budget, owned=[OwnedComponent(category=C.GPU, component=gpu)]),
            "lock_matx": ds.make_constraints(profile, budget, form_factor="Micro-ATX", form_factor_locked=True),
            "soft_nvidia": ds.make_constraints(profile, budget, gpu_brand="NVIDIA"),
            "secondary": ds.make_constraints(profile, budget, secondary=UseCaseProfile.CONTENT_CREATION_3D),
        }
        for tag, constraints in variants.items():
            yield ds.Case(f"constraint-{seed}-{tag}", f"constraint_{tag}", catalog, constraints)


def real_sub_cases(count: int, *, scored: bool) -> Iterator[ds.Case]:
    base = ds.real_catalog()
    catalog_all = ds.proxy_scores(base) if scored else base
    tag = "real_scored" if scored else "real_unscored"
    for seed in range(1, count + 1):
        catalog = ds.real_subsample(catalog_all, seed)
        for profile in (UseCaseProfile.GAMING_1440P, UseCaseProfile.OFFICE_BUDGET):
            for i, budget in enumerate(ds.budgets_for(catalog, (0.4, 0.7))):
                yield ds.Case(f"{tag}-{seed:03d}-{profile.value}-b{i}", tag, catalog,
                              ds.make_constraints(profile, budget))


# --------------------------------------------------------------------------------------
# Summaries
# --------------------------------------------------------------------------------------
def summarise(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-family and overall metric table (all numbers computed from the raw records)."""
    families: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        families.setdefault(rec["family"], []).append(rec)
    families["ALL"] = records
    out: dict[str, Any] = {}
    for family, recs in families.items():
        row: dict[str, Any] = {"cases": len(recs)}
        row["theoretical_total"] = sum(r.get("theoretical", 0) for r in recs)
        row["feasible_cases"] = sum(1 for r in recs if r.get("oracle_feasible", 0) > 0)
        for stage in ("oracle_enumerated", "oracle_feasible"):
            row[stage] = sum(r.get(stage, 0) for r in recs)
        oracle_times = [r["oracle_seconds"] for r in recs if "oracle_seconds" in r]
        row["brute_force"] = {
            "fully_evaluated": row["oracle_enumerated"], "median_s": statistics.median(oracle_times) if oracle_times else None,
            "p95_s": percentile(oracle_times, 95), "found_optimum_rate": 1.0, "gap_pct_mean": 0.0, "violations": 0,
        }
        for name in METHODS:
            entries = [r[name] for r in recs]
            objective_checks = [
                (o, e["found_optimum"][o], e["gap_pct"][o]) for e in entries for o in e.get("found_optimum", {})
            ]
            medians = [e["seconds_median"] for e in entries]
            row[name] = {
                "fully_evaluated": sum(e["evaluated"] for e in entries),
                "candidates_removed": sum(e["pruned"] for e in entries),
                "incomplete_enumerations": sum(1 for e in entries if not e["complete"]),
                "median_s": statistics.median(medians), "p95_s": percentile(medians, 95), "total_s": sum(medians),
                "objective_checks": len(objective_checks),
                "optimum_found": sum(1 for _, ok, _ in objective_checks if ok),
                "found_optimum_rate": (sum(1 for _, ok, _ in objective_checks if ok) / len(objective_checks)) if objective_checks else None,
                "gap_pct_mean": statistics.fmean(g for _, _, g in objective_checks) if objective_checks else None,
                "gap_pct_max": max((g for _, _, g in objective_checks), default=None),
                "violations": sum(len(e["violations"]) for e in entries),
                "cases_with_miss": sum(1 for e in entries if e.get("found_optimum") and not all(e["found_optimum"].values())),
            }
        off, on = row["B_pruning_off"], row["C_pruning_on"]
        theory = max(1, row["theoretical_total"])
        row["reduction"] = {
            "constraint_cutting_vs_theoretical": 1 - off["fully_evaluated"] / theory,
            "pareto_on_top_of_cutting": 1 - on["fully_evaluated"] / max(1, off["fully_evaluated"]),
            "total_vs_theoretical": 1 - on["fully_evaluated"] / theory,
            "speedup_total_time": off["total_s"] / on["total_s"] if on["total_s"] else None,
            "speedup_median_per_case": statistics.median(
                r["B_pruning_off"]["seconds_median"] / r["C_pruning_on"]["seconds_median"] for r in recs
                if r["C_pruning_on"]["seconds_median"] > 0
            ),
        }
        out[family] = row
    return out


def write_csv(records: list[dict[str, Any]], path: Path) -> None:
    columns = ["case_id", "family", "profile", "budget", "theoretical", "oracle_feasible", "oracle_seconds"]
    for name in METHODS:
        columns += [f"{name}.{field}" for field in ("evaluated", "pruned", "complete", "seconds_median", "status")]
        columns += [f"{name}.{field}.{o.value}" for field in ("score", "found_optimum", "gap_pct") for o in OBJECTIVES]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for rec in records:
            row: dict[str, Any] = {k: rec.get(k) for k in columns[:7]}
            for name in METHODS:
                e = rec[name]
                for field in ("evaluated", "pruned", "complete", "seconds_median", "status"):
                    row[f"{name}.{field}"] = e[field]
                for o in OBJECTIVES:
                    row[f"{name}.score.{o.value}"] = e["scores"][o.value]
                    row[f"{name}.found_optimum.{o.value}"] = e.get("found_optimum", {}).get(o.value)
                    row[f"{name}.gap_pct.{o.value}"] = e.get("gap_pct", {}).get(o.value)
            writer.writerow(row)


def progress(label: str, total: int | None, index: int) -> None:
    if index % 100 == 0:
        print(f"[{label}] {index}/{total if total is not None else '?'}", flush=True)


# --------------------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------------------
def command_correctness(args: argparse.Namespace) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    generators: list[Iterator[ds.Case]] = [
        random_cases(args.datasets), all_profile_cases(), edge_cases(), penalty_cases(),
        constraint_cases(), real_sub_cases(args.real_sub, scored=True), real_sub_cases(args.real_sub, scored=False),
    ]
    records: list[dict[str, Any]] = []
    index = 0
    for generator in generators:
        for case in generator:
            records.append(evaluate_case(case, repeats=args.repeats))
            index += 1
            progress("correctness", None, index)
    (RESULTS / "correctness_raw.json").write_text(json.dumps(records, indent=1, default=str), encoding="utf-8")
    write_csv(records, RESULTS / "correctness_raw.csv")
    summary = {"environment": environment(), "table": summarise(records)}
    (RESULTS / "correctness_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    mism = [r["case_id"] for r in records if r.get("mismatch_methods")]
    print(f"cases={len(records)} mismatches(B/C)={len(mism)} {mism[:10]}")


def command_real(args: argparse.Namespace) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    base = ds.real_catalog()
    catalogs = {"real_unscored": base, "real_proxy_scored": ds.proxy_scores(base)}
    rows: list[dict[str, Any]] = []
    for name, catalog in catalogs.items():
        for profile in (UseCaseProfile.GAMING_1440P, UseCaseProfile.OFFICE_BUDGET):
            for budget in (15_000_000, 25_000_000, 40_000_000):
                constraints = ds.make_constraints(profile, budget)
                case = ds.Case(f"{name}-{profile.value}-{budget}", name, catalog, constraints)
                row = evaluate_case(case, repeats=args.repeats, warmup=1, with_oracle=False)
                counts = {c.value: sum(1 for p in catalog if p.category == c) for c in C}
                row["catalog_counts"] = counts
                row["theoretical"] = 1
                for v in counts.values():
                    row["theoretical"] *= v
                off, on = row["B_pruning_off"], row["C_pruning_on"]
                row["scores_equal_when_both_complete"] = (
                    all(same(off["scores"][o.value], on["scores"][o.value]) for o in OBJECTIVES)
                    if off["complete"] and on["complete"] else None
                )
                row["score_gap_pct_on_vs_off"] = {
                    o.value: (
                        (off["scores"][o.value] - (on["scores"][o.value] or 0.0)) / off["scores"][o.value] * 100.0
                        if off["scores"][o.value] else None
                    ) for o in OBJECTIVES
                }
                row["speedup_median"] = off["seconds_median"] / on["seconds_median"] if on["seconds_median"] else None
                rows.append(row)
                print(f"[real] {case.case_id} off={off['seconds_median']:.2f}s on={on['seconds_median']:.2f}s "
                      f"eval {off['evaluated']}->{on['evaluated']} pruned={on['pruned']}", flush=True)
    (RESULTS / "real_catalog.json").write_text(
        json.dumps({"environment": environment(), "rows": rows}, indent=1, default=str), encoding="utf-8")


def command_uncapped(args: argparse.Namespace) -> None:
    """Real catalog with a raised evaluation cap: does the search finish, and does pruning change the answer?"""
    RESULTS.mkdir(parents=True, exist_ok=True)
    catalog = ds.proxy_scores(ds.real_catalog())
    rows: list[dict[str, Any]] = []
    for profile, budget in ((UseCaseProfile.GAMING_1440P, args.uncapped_budget),):
        constraints = ds.make_constraints(profile, budget)
        entry: dict[str, Any] = {"profile": profile.value, "budget": budget, "cap": args.cap}
        for name, pruning in (("C_pruning_on", True), ("B_pruning_off", False)):
            run = run_method(constraints, catalog, pruning=pruning, repeats=1, warmup=0, max_evaluations=args.cap)
            entry[name] = dataclasses.asdict(run)
            print(f"[uncapped] {name} eval={run.evaluated} complete={run.complete} {run.seconds[0]:.1f}s "
                  f"scores={run.scores}", flush=True)
        rows.append(entry)
    (RESULTS / "real_uncapped.json").write_text(
        json.dumps({"environment": environment(), "rows": rows}, indent=1, default=str), encoding="utf-8")


def with_spec(spec_factory: Callable[[Any], Any]) -> Callable[[], None]:
    """Patch the optimizer's effective-spec resolution (benchmark-only; production registry is untouched)."""
    original = optimizer_module.resolve_effective_profile_spec

    def patched(profile: UseCaseProfile, secondary: Any = None, weight: float = 0.3) -> Any:
        return spec_factory(original(profile, secondary, weight))

    optimizer_module.resolve_effective_profile_spec = patched  # type: ignore[assignment]
    return lambda: setattr(optimizer_module, "resolve_effective_profile_spec", original)


def shifted_weights(weights: dict[BuildObjective, dict[str, float]], delta: float) -> dict[BuildObjective, dict[str, float]]:
    """Move ``delta`` of weight from cpu_perf to gpu_perf in every objective (sum stays 1.0)."""
    out: dict[BuildObjective, dict[str, float]] = {}
    for objective, w in weights.items():
        new = dict(w)
        new["gpu_perf"] = round(new.get("gpu_perf", 0.0) + delta, 6)
        new["cpu_perf"] = round(new.get("cpu_perf", 0.0) - delta, 6)
        out[objective] = new
    return out


def command_sensitivity(args: argparse.Namespace) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    profile = UseCaseProfile.GAMING_1440P
    base_spec = get_profile_spec(profile)
    catalog = ds.proxy_scores(ds.real_catalog())
    rows: list[dict[str, Any]] = []
    baseline: dict[int, dict[str, Any]] = {}
    for budget in (20_000_000, 30_000_000, 40_000_000, 60_000_000):
        for threshold in (20.0, 25.0, 30.0):
            for delta in (-0.10, -0.05, 0.0, 0.05, 0.10):
                restore = with_spec(lambda s, t=threshold, d=delta: dataclasses.replace(
                    s, bottleneck_threshold=t, scoring_weights=shifted_weights(s.scoring_weights, d)))
                try:
                    run = run_method(ds.make_constraints(profile, budget), catalog, pruning=True, repeats=1, warmup=0)
                finally:
                    restore()
                row: dict[str, Any] = {"budget": budget, "threshold": threshold, "gpu_weight_shift": delta,
                                       "status": run.status, "builds": {}}
                for obj in OBJECTIVES:
                    parts = run.parts.get(obj.value)
                    if not parts:
                        continue
                    comp = {p.category.value: p for p in catalog if p.name == parts[p.category.value] and p.category.value in parts}
                    cpu, gpu = comp.get("CPU"), comp.get("GPU")
                    total = sum(comp[c].price for c in comp) if len(comp) == 8 else None
                    row["builds"][obj.value] = {
                        "parts": parts, "score": run.scores[obj.value], "total_price": total,
                        "cpu_perf": cpu.performance_score if cpu else None, "gpu_perf": gpu.performance_score if gpu else None,
                        "gap": abs((gpu.performance_score or 0) - (cpu.performance_score or 0)) if cpu and gpu else None,
                        "gpu_share": (gpu.price / total) if gpu and total else None,
                        "cpu_share": (cpu.price / total) if cpu and total else None,
                    }
                rows.append(row)
                if threshold == 25.0 and delta == 0.0:
                    baseline[budget] = row
                print(f"[sens] budget={budget} thr={threshold} d={delta} -> "
                      f"{ {o: b['parts'].get('GPU') for o, b in row['builds'].items()} }", flush=True)
    for row in rows:
        base = baseline[row["budget"]]
        row["same_as_baseline"] = {
            obj: row["builds"].get(obj, {}).get("parts") == base["builds"].get(obj, {}).get("parts")
            for obj in (o.value for o in OBJECTIVES)
        }
    (RESULTS / "sensitivity.json").write_text(json.dumps({
        "environment": environment(), "profile": profile.value,
        "baseline": {"threshold": base_spec.bottleneck_threshold, "slope": base_spec.bottleneck_slope,
                     "max_penalty": base_spec.bottleneck_max_penalty,
                     "weights": {o.value: w for o, w in base_spec.scoring_weights.items()}},
        "rows": rows}, indent=1, default=str), encoding="utf-8")


def command_sensitivity_synthetic(args: argparse.Namespace) -> None:
    """Penalty-binding catalogs: where the CPU-GPU gap crosses the threshold, how much do choices move?"""
    RESULTS.mkdir(parents=True, exist_ok=True)
    profile = UseCaseProfile.GAMING_1440P
    rows: list[dict[str, Any]] = []
    for seed in range(1, 61):
        catalog = ds.penalty_catalog(seed)
        for threshold in (20.0, 25.0, 30.0):
            for delta in (-0.10, -0.05, 0.0, 0.05, 0.10):
                restore = with_spec(lambda sp, t=threshold, d=delta: dataclasses.replace(
                    sp, bottleneck_threshold=t, scoring_weights=shifted_weights(sp.scoring_weights, d)))
                try:
                    run = run_method(ds.make_constraints(profile, 40_000_000), catalog, pruning=True, repeats=1, warmup=0)
                finally:
                    restore()
                rows.append({"seed": seed, "threshold": threshold, "gpu_weight_shift": delta,
                             "choice": {o: (run.parts.get(o) or {}).get("GPU") for o in (x.value for x in OBJECTIVES)},
                             "cpu": {o: (run.parts.get(o) or {}).get("CPU") for o in (x.value for x in OBJECTIVES)}})
    (RESULTS / "sensitivity_synthetic.json").write_text(
        json.dumps({"environment": environment(), "rows": rows}, indent=1), encoding="utf-8")
    print("synthetic sensitivity rows:", len(rows))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["correctness", "real", "sensitivity", "sensitivity_synthetic", "uncapped", "all"])
    parser.add_argument("--datasets", type=int, default=100, help="random seeded catalogs (default 100)")
    parser.add_argument("--real-sub", type=int, default=30, help="real-catalog subsamples per score mode")
    parser.add_argument("--cap", type=int, default=30_000_000, help="max_evaluations for the uncapped experiment")
    parser.add_argument("--uncapped-budget", type=int, default=25_000_000)
    parser.add_argument("--repeats", type=int, default=3, help="timed runs per method after 1 warmup run")
    args = parser.parse_args()
    if args.command in ("correctness", "all"):
        command_correctness(args)
    if args.command in ("real", "all"):
        command_real(args)
    if args.command in ("sensitivity", "all"):
        command_sensitivity(args)
    if args.command in ("sensitivity_synthetic", "all"):
        command_sensitivity_synthetic(args)
    if args.command == "uncapped":
        command_uncapped(args)


if __name__ == "__main__":
    main()
