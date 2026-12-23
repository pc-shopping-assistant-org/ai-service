"""Independent brute-force oracle for the PC builder optimizer (ground truth).

The oracle enumerates the FULL Cartesian product of all eight component categories.
It never prunes by dominance, never cuts a branch by price/compatibility before the
combination is complete, and has no evaluation cap or timeout. It deliberately does not
import the optimizer's enumeration, candidate pools, pruning or case/cooler reduction.

It shares only the business rules every method must obey:
  - ``check_compatibility_status``  (hard physical/electrical compatibility)
  - ``calculate_power_estimate``    (PSU sizing)
  - ``score_build`` / ``apply_soft_preferences`` (the scoring policy under test)
plus ``synthetic_igpu_for_cpu`` and the stock-cooler definition, which are part of the
option space of a CPU (a CPU with integrated graphics offers a free iGPU; a CPU with a
stock cooler offers a free cooler), not of the search strategy.
"""

# ruff: noqa: SIM102
from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass, field
from uuid import NAMESPACE_URL, uuid5

from ai_service.application.ports.hardware import ComponentCategory, ComponentSpec
from ai_service.capabilities.pc_builder.optimizer import (
    apply_soft_preferences,
    calculate_power_estimate,
    check_compatibility_status,
    score_build,
    synthetic_igpu_for_cpu,
)
from ai_service.capabilities.pc_builder.profiles import (
    ProfileSpec,
    resolve_effective_profile_spec,
)
from ai_service.capabilities.pc_builder.schemas import (
    BuildObjective,
    CompatibilityStatus,
    PCBuildConstraints,
)

CATEGORIES = tuple(ComponentCategory)
TIE_TOLERANCE = 1e-6


@dataclass
class OracleResult:
    theoretical_combinations: int
    enumerated: int = 0
    within_budget: int = 0
    feasible: int = 0
    seconds: float = 0.0
    best_score: dict[BuildObjective, float | None] = field(default_factory=dict)
    best_parts: dict[BuildObjective, dict[ComponentCategory, ComponentSpec]] = field(default_factory=dict)
    best_ties: dict[BuildObjective, int] = field(default_factory=dict)


def _matches_brand(item: ComponentSpec, wanted: str) -> bool:
    wanted_up = wanted.upper()
    return wanted_up in (item.brand or "").upper() or wanted_up in item.name.upper()


def option_space(
    constraints: PCBuildConstraints, catalog: list[ComponentSpec]
) -> dict[ComponentCategory, list[ComponentSpec]]:
    """Raw per-category options after the user's hard constraints (owned, pinned, locked brand/form factor).

    No budget filtering and no dominance filtering happens here.
    """
    owned = {part.category: part for part in constraints.owned_parts}
    options: dict[ComponentCategory, list[ComponentSpec]] = {cat: [] for cat in CATEGORIES}
    for cat in CATEGORIES:
        if cat in owned and owned[cat].component is not None:
            options[cat] = [owned[cat].component]  # type: ignore[list-item]
            continue
        for item in (part for part in catalog if part.category == cat):
            pin = constraints.pinned_parts.get(cat)
            if pin is not None and item.id != pin:
                continue
            brand_gpu, brand_cpu = constraints.preferred_gpu_brand, constraints.preferred_cpu_brand
            if cat == ComponentCategory.GPU and brand_gpu.locked and brand_gpu.value:
                if not _matches_brand(item, brand_gpu.value):
                    continue
            if cat == ComponentCategory.CPU and brand_cpu.locked and brand_cpu.value:
                if not _matches_brand(item, brand_cpu.value):
                    continue
            form = constraints.form_factor_preference
            if form.locked and form.value:
                wanted = form.value.upper().replace(" ", "").replace("-", "")
                if cat == ComponentCategory.MAINBOARD and item.form_factor:
                    if item.form_factor.upper().replace(" ", "").replace("-", "") != wanted:
                        continue
                if cat == ComponentCategory.CASE and item.supported_form_factors:
                    supported = {v.upper().replace(" ", "").replace("-", "") for v in item.supported_form_factors}
                    if wanted not in supported:
                        continue
            options[cat].append(item)
    return options


def theoretical_combinations(options: dict[ComponentCategory, list[ComponentSpec]]) -> int:
    """Size of the plain Cartesian product of the catalog options (iGPU / stock cooler options excluded)."""
    return math.prod(max(1, len(options[cat])) for cat in CATEGORIES)


def _stock_cooler(cpu: ComponentSpec) -> ComponentSpec:
    return ComponentSpec(
        id=uuid5(NAMESPACE_URL, f"oracle:{cpu.id or cpu.name}:stock"),
        name=f"stock cooler of {cpu.name}",
        category=ComponentCategory.COOLER,
        price=0,
        cooler_height_mm=cpu.stock_cooler_height_mm,
        performance_score=cpu.stock_cooler_score,
        tdp_watts=cpu.stock_cooler_tdp_watts,
        supported_sockets=[cpu.socket] if cpu.socket else [],
        brand=cpu.brand,
    )


def brute_force(constraints: PCBuildConstraints, catalog: list[ComponentSpec]) -> OracleResult:
    """Score every complete combination; return the true optimum per objective."""
    started = time.perf_counter()
    budget = constraints.target_budget_vnd.value
    profile = constraints.use_case.value
    spec: ProfileSpec = resolve_effective_profile_spec(
        profile, constraints.secondary_use_case, constraints.secondary_use_case_weight
    )
    owned = {part.category: part for part in constraints.owned_parts}
    options = option_space(constraints, catalog)
    result = OracleResult(theoretical_combinations=theoretical_combinations(options))
    result.best_score = dict.fromkeys(BuildObjective)
    result.best_ties = dict.fromkeys(BuildObjective, 0)

    def price(cat: ComponentCategory, comp: ComponentSpec) -> int:
        return 0 if cat in owned and owned[cat].exclude_from_budget else comp.price

    gpu_locked = constraints.preferred_gpu_brand.locked and constraints.preferred_gpu_brand.value
    gpu_fixed = ComponentCategory.GPU in owned or ComponentCategory.GPU in constraints.pinned_parts
    cooler_fixed = ComponentCategory.COOLER in owned or ComponentCategory.COOLER in constraints.pinned_parts

    for cpu in options[ComponentCategory.CPU]:
        gpus = list(options[ComponentCategory.GPU])
        igpu = None if gpu_fixed else synthetic_igpu_for_cpu(cpu)
        if igpu is not None and (not gpu_locked or _matches_brand(igpu, constraints.preferred_gpu_brand.value or "")):
            gpus.append(igpu)
        coolers = list(options[ComponentCategory.COOLER])
        if not cooler_fixed and cpu.includes_stock_cooler:
            coolers.append(_stock_cooler(cpu))

        for mb, ram, gpu, case, cooler, storage, psu in itertools.product(
            options[ComponentCategory.MAINBOARD],
            options[ComponentCategory.RAM],
            gpus,
            options[ComponentCategory.CASE],
            coolers,
            options[ComponentCategory.STORAGE],
            options[ComponentCategory.PSU],
        ):
            result.enumerated += 1
            parts = {
                ComponentCategory.CPU: cpu,
                ComponentCategory.MAINBOARD: mb,
                ComponentCategory.RAM: ram,
                ComponentCategory.GPU: gpu,
                ComponentCategory.CASE: case,
                ComponentCategory.COOLER: cooler,
                ComponentCategory.STORAGE: storage,
                ComponentCategory.PSU: psu,
            }
            spend = sum(price(cat, comp) for cat, comp in parts.items())
            if spend > budget:
                continue
            result.within_budget += 1
            try:
                power = calculate_power_estimate(
                    {ComponentCategory.CPU: cpu, ComponentCategory.GPU: gpu}, profile
                )
            except ValueError:
                continue
            if check_compatibility_status(parts, power.minimum_capacity_watts) != CompatibilityStatus.COMPATIBLE:
                continue
            result.feasible += 1
            for objective in BuildObjective:
                breakdown = score_build(
                    parts, objective, profile, budget, power, None,
                    total_spending=spend, profile_spec=spec,
                )
                if breakdown.total_score < 0.0:
                    continue
                score = apply_soft_preferences(breakdown, parts, constraints).total_score
                best = result.best_score[objective]
                if best is None or score > best + TIE_TOLERANCE:
                    result.best_score[objective] = score
                    result.best_parts[objective] = parts
                    result.best_ties[objective] = 1
                elif abs(score - best) <= TIE_TOLERANCE:
                    result.best_ties[objective] += 1
    result.seconds = time.perf_counter() - started
    return result


def violations(
    constraints: PCBuildConstraints, parts: dict[ComponentCategory, ComponentSpec]
) -> list[str]:
    """Independent re-check of a returned build against budget, compatibility and user constraints."""
    problems: list[str] = []
    owned = {part.category: part for part in constraints.owned_parts}
    spend = sum(
        0 if cat in owned and owned[cat].exclude_from_budget else comp.price for cat, comp in parts.items()
    )
    if spend > constraints.target_budget_vnd.value:
        problems.append("OVER_BUDGET")
    if set(parts) != set(CATEGORIES):
        problems.append("MISSING_CATEGORY")
        return problems
    try:
        power = calculate_power_estimate(
            {ComponentCategory.CPU: parts[ComponentCategory.CPU], ComponentCategory.GPU: parts[ComponentCategory.GPU]},
            constraints.use_case.value,
        )
    except ValueError:
        problems.append("POWER_UNKNOWN")
        return problems
    if check_compatibility_status(parts, power.minimum_capacity_watts) != CompatibilityStatus.COMPATIBLE:
        problems.append("INCOMPATIBLE")
    for cat, comp in parts.items():
        if cat in owned and owned[cat].component is not None and comp != owned[cat].component:
            problems.append(f"OWNED_{cat}_REPLACED")
        pin = constraints.pinned_parts.get(cat)
        if pin is not None and comp.id != pin:
            problems.append(f"PIN_{cat}_VIOLATED")
    if constraints.preferred_gpu_brand.locked and constraints.preferred_gpu_brand.value:
        if not _matches_brand(parts[ComponentCategory.GPU], constraints.preferred_gpu_brand.value):
            problems.append("GPU_BRAND_LOCK_VIOLATED")
    if constraints.preferred_cpu_brand.locked and constraints.preferred_cpu_brand.value:
        if not _matches_brand(parts[ComponentCategory.CPU], constraints.preferred_cpu_brand.value):
            problems.append("CPU_BRAND_LOCK_VIOLATED")
    return problems
