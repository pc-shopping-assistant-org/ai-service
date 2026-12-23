"""Deterministic Combinatorial PC Optimizer (Multiple-Choice Knapsack with Compatibility Constraints).

Pure mathematical and constraint optimization logic.
No LLM, no agent dependencies, 100% reproducible and testable.
"""

from __future__ import annotations

from typing import Any
from uuid import UUID, uuid5

from ai_service.application.ports.hardware import ComponentCategory, ComponentSpec
from ai_service.capabilities.pc_builder.compatibility import (
    case_supported_form_factors,
    check_case_form_factor,
    check_ram_ecc_compatibility,
)
from ai_service.capabilities.pc_builder.errors import (
    CaseSupportMetadataError,
    NoFeasibleBuildError,
)
from ai_service.capabilities.pc_builder.preferences import apply_preferences
from ai_service.capabilities.pc_builder.profiles import (
    SCORING_POLICIES,
    ProfileSpec,
    get_profile_spec,
    resolve_effective_profile_spec,
)
from ai_service.capabilities.pc_builder.pruning import (
    get_candidate_pool,
    is_nvidia_gpu,
    pareto_prune_all_objectives,
    partner_performance_scores,
    resolve_component_metric,
)
from ai_service.capabilities.pc_builder.schemas import (
    BuildObjective,
    CompatibilityStatus,
    FeasibleBuild,
    MetricEvidence,
    OptimizationResult,
    OptimizerSearchTrace,
    PCBuildConstraints,
    PowerEstimate,
    RankedBuild,
    ScoreBreakdown,
    ScoreDimension,
    UseCaseProfile,
)

SYNTHETIC_NAMESPACE = UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")
SOFT_PREFERENCE_BONUS = 3.0

STANDARD_PSU_SIZES = [450, 500, 550, 600, 650, 750, 850, 1000, 1200]
POWER_SIZING_POLICY_VERSION = "eng-power-sizing-v1"

FORM_FACTOR_RANKS: dict[str, int] = {
    "MINIITX": 1,
    "MINI-ITX": 1,
    "ITX": 1,
    "MICROATX": 2,
    "MICRO-ATX": 2,
    "MATX": 2,
    "ATX": 3,
    "EATX": 4,
    "E-ATX": 4,
}

DEFAULT_PLATFORM_POLICY: dict[str, float] = {
    "AM5": 100.0,
    "LGA1851": 90.0,
    "AM4": 40.0,
    "LGA1700": 40.0,
}

FIXED_CATEGORY_ORDER = (
    ComponentCategory.CPU,
    ComponentCategory.MAINBOARD,
    ComponentCategory.RAM,
    ComponentCategory.GPU,
    ComponentCategory.CASE,
    ComponentCategory.COOLER,
    ComponentCategory.STORAGE,
    ComponentCategory.PSU,
)

def _norm(val: str | None) -> str:
    return (val or "").strip().upper().replace(" ", "").replace("-", "")


def stable_component_id(comp: ComponentSpec) -> str:
    """Return a deterministic string identity for tie-breaking and sorting."""
    if comp.id is not None:
        return str(comp.id)
    fingerprint = (
        comp.category.value,
        comp.brand or "",
        comp.name,
        comp.price,
        comp.socket or "",
        comp.ram_type or "",
        comp.ram_slots or 0,
        comp.form_factor or "",
        ",".join(sorted(comp.supported_form_factors or ())),
        comp.performance_score or 0.0,
        comp.tdp_watts or 0,
        comp.wattage or 0,
        comp.vram_gb or 0,
        comp.capacity_gb or 0,
        comp.psu_tier or "",
        comp.efficiency_rating or "",
        comp.gpu_length_mm or 0,
        comp.max_gpu_length_mm or 0,
        comp.cooler_height_mm or 0,
        comp.max_cooler_height_mm or 0,
        comp.radiator_mm or 0,
        comp.max_radiator_mm or 0,
        comp.m2_slots or 0,
        comp.interface or "",
        int(bool(comp.has_integrated_graphics)),
        comp.integrated_graphics_score or 0.0,
        comp.integrated_graphics_power_watts or 0,
        int(bool(comp.includes_stock_cooler)),
        comp.stock_cooler_height_mm or 0,
        comp.stock_cooler_tdp_watts or 0,
        comp.stock_cooler_score or 0.0,
        int(bool(comp.is_integrated)),
        ",".join(sorted(comp.supported_sockets or ())),
    )
    return "|".join(str(x) for x in fingerprint)


def synthetic_igpu_for_cpu(cpu: ComponentSpec) -> ComponentSpec | None:
    """Build the canonical 0-VND integrated GPU spec when a CPU has integrated graphics.

    CPU package ``tdp_watts`` already covers the integrated graphics die; when the
    catalog does not publish a separate ``integrated_graphics_power_watts`` add-on,
    incremental GPU power defaults to 0W instead of blocking iGPU builds.
    """
    if not cpu.has_integrated_graphics:
        return None
    igpu_power = (
        cpu.integrated_graphics_power_watts
        if cpu.integrated_graphics_power_watts is not None
        else 0
    )
    return ComponentSpec(
        id=uuid5(SYNTHETIC_NAMESPACE, f"{stable_component_id(cpu)}:igpu"),
        name=f"Đồ họa tích hợp {cpu.name} (iGPU)",
        category=ComponentCategory.GPU,
        price=0,
        tdp_watts=igpu_power,
        performance_score=cpu.integrated_graphics_score,
        is_integrated=True,
        brand=cpu.brand,
    )


def _score_unranked_feasible_build(
    parts: dict[ComponentCategory, ComponentSpec],
    spec: ProfileSpec,
    power: PowerEstimate,
    budget: int,
    platform_policy: dict[str, float],
    objective: BuildObjective | None = None,
) -> float:
    """Order UNRANKED feasible builds using only physical specs present in the catalog.

    Never fabricates benchmark scores or converts an UNRANKED build into RANKED.
    Purely deterministic and independent of catalog iteration order.
    """
    weights = spec.scoring_weights[objective or spec.default_objective]
    cpu = parts.get(ComponentCategory.CPU)
    gpu = parts.get(ComponentCategory.GPU)
    ram = parts.get(ComponentCategory.RAM)
    storage = parts.get(ComponentCategory.STORAGE)
    mb = parts.get(ComponentCategory.MAINBOARD)
    psu = parts.get(ComponentCategory.PSU)

    is_igpu = (
        (gpu is None or gpu.is_integrated)
        and cpu is not None
        and cpu.has_integrated_graphics
    )

    weighted_sum = 0.0
    total_weight = 0.0

    def _add(dim_score: float, weight: float) -> None:
        nonlocal weighted_sum, total_weight
        if weight > 0:
            weighted_sum += max(0.0, min(100.0, dim_score)) * weight
            total_weight += weight

    if ram is not None and ram.capacity_gb is not None:
        _add(
            (float(ram.capacity_gb) / spec.ram_saturation_gb) * 100.0,
            max(weights.get("ram_capacity", 0.0), 0.14),
        )
    if storage is not None and storage.capacity_gb is not None:
        _add(
            (float(storage.capacity_gb) / spec.storage_saturation_gb) * 100.0,
            max(weights.get("storage_capacity", 0.0), 0.10),
        )
    if gpu is not None and not gpu.is_integrated and gpu.vram_gb is not None:
        vram_w = max(
            weights.get("gpu_vram", 0.0),
            0.12 if not spec.allow_igpu_only else 0.0,
        )
        _add((float(gpu.vram_gb) / 24.0) * 100.0, vram_w)
    if psu is not None:
        pq = resolve_component_metric(psu, "psu_quality")
        if pq is not None:
            _add(pq, max(weights.get("psu_quality", 0.0), 0.08))
        if psu.wattage:
            headroom_ratio = max(
                0.0,
                (float(psu.wattage) - power.estimated_sustained_peak_watts)
                / float(psu.wattage),
            )
            _add((headroom_ratio / 0.50) * 100.0, weights.get("psu_headroom", 0.0))
    if mb is not None and mb.socket:
        _add(
            platform_policy.get(_norm(mb.socket), 50.0),
            weights.get("platform_longevity", 0.0),
        )
    if mb is not None and mb.ram_slots is not None:
        _add(100.0 if mb.ram_slots >= 4 else 50.0, weights.get("ram_slots", 0.0))

    # When benchmark performance_score is absent on catalog parts, align CPU/GPU
    # selection with the profile's target budget envelope instead of defaulting to
    # the cheapest possible entry-level components.
    if budget > 0:
        gpu_w = weights.get("gpu_perf", 0.0)
        if gpu_w > 0 and gpu is not None and not gpu.is_integrated and gpu.performance_score is None:
            gpu_env = spec.envelopes.get(ComponentCategory.GPU)
            target_gpu = budget * (gpu_env.preferred_max if gpu_env else 0.40)
            if target_gpu > 0:
                _add((float(gpu.price) / target_gpu) * 100.0, gpu_w)
        cpu_w = weights.get("cpu_perf", 0.0)
        if cpu_w > 0 and cpu is not None and cpu.performance_score is None:
            cpu_env = spec.envelopes.get(ComponentCategory.CPU)
            target_cpu = budget * (cpu_env.preferred_max if cpu_env else 0.25)
            cpu_cores = resolve_component_metric(cpu, "core_count")
            core_score = (
                min(100.0, (float(cpu_cores) / 16.0) * 100.0)
                if cpu_cores is not None
                else None
            )
            price_score = (
                min(100.0, (float(cpu.price) / target_cpu) * 100.0)
                if target_cpu > 0
                else 0.0
            )
            _add(
                0.5 * core_score + 0.5 * price_score
                if core_score is not None
                else price_score,
                cpu_w,
            )

    score = (weighted_sum / total_weight) if total_weight > 0 else 0.0

    if spec.allow_igpu_only:
        if is_igpu:
            score += max(spec.igpu_bonus * 2.5, 6.0)
    elif is_igpu:
        score -= 35.0

    if spec.cuda_bonus > 0 and is_nvidia_gpu(gpu):
        score += spec.cuda_bonus

    if spec.multicore_max_bonus > 0 and cpu is not None:
        cpu_cores = resolve_component_metric(cpu, "core_count")
        if cpu_cores is not None and cpu_cores >= 8:
            mc_ratio = min(1.0, (cpu_cores - 6.0) / 10.0)
            score += spec.multicore_max_bonus * mc_ratio

    return round(score, 4)


def build_tie_key(parts: dict[ComponentCategory, ComponentSpec], total_price: int) -> tuple[Any, ...]:
    """Deterministic tie-breaking key: lower price first, then lexicographical component identity."""
    return (
        total_price,
        tuple(stable_component_id(parts[cat]) for cat in FIXED_CATEGORY_ORDER if cat in parts),
    )


def round_up_psu(target: float) -> int:
    """Find the smallest standard commercial PSU capacity >= target load.

    Raises:
        ValueError: If target exceeds the maximum supported commercial size (1200W).
    """
    for size in STANDARD_PSU_SIZES:
        if size >= target:
            return size
    raise ValueError(
        f"Required PSU capacity {target:.0f}W exceeds maximum supported standard commercial size ({STANDARD_PSU_SIZES[-1]}W)."
    )


def calculate_power_estimate(
    parts: dict[ComponentCategory, ComponentSpec],
    profile: UseCaseProfile,
) -> PowerEstimate:
    """Calculate sustained peak power and commercial PSU requirements without fake fallback defaults."""
    cpu = parts.get(ComponentCategory.CPU)
    gpu = parts.get(ComponentCategory.GPU)

    if cpu is not None and cpu.tdp_watts is None:
        raise ValueError(f"CPU '{cpu.name}' is missing required specification 'tdp_watts'.")
    if gpu is not None and gpu.tdp_watts is None:
        raise ValueError(f"GPU '{gpu.name}' is missing required specification 'tdp_watts'.")

    cpu_tdp = float(cpu.tdp_watts) if (cpu and cpu.tdp_watts is not None) else 65.0
    cpu_peak = cpu_tdp * (1.20 if cpu_tdp >= 105 else 1.10)

    gpu_tdp = float(gpu.tdp_watts) if (gpu and gpu.tdp_watts is not None) else 20.0
    gpu_peak = gpu_tdp * 1.0

    platform_watts = 65.0
    sustained_peak = cpu_peak + gpu_peak + platform_watts

    if gpu is not None and gpu.is_integrated:
        transient_factor = 0.0
    elif gpu_tdp >= 280:
        transient_factor = 0.30
    elif gpu_tdp >= 180:
        transient_factor = 0.20
    else:
        transient_factor = 0.12

    transient_allowance = gpu_peak * transient_factor

    # Minimum safe capacity incorporates 10% operational margin above sustained load
    min_target = sustained_peak * 1.10
    min_psu = round_up_psu(min_target)

    rec_target = sustained_peak + transient_allowance + 50.0
    rec_psu = round_up_psu(rec_target)

    rationale = (
        f"Sustained peak load: {sustained_peak:.0f}W (CPU {cpu_peak:.0f}W, GPU {gpu_peak:.0f}W, Platform {platform_watts:.0f}W). "
        f"Transient allowance: +{transient_allowance:.0f}W. "
        f"Minimum capacity: {min_psu}W, Recommended capacity: {rec_psu}W."
    )

    return PowerEstimate(
        cpu_estimated_peak_watts=round(cpu_peak, 1),
        gpu_estimated_peak_watts=round(gpu_peak, 1),
        platform_estimated_watts=round(platform_watts, 1),
        estimated_sustained_peak_watts=round(sustained_peak, 1),
        transient_allowance_watts=round(transient_allowance, 1),
        minimum_capacity_watts=min_psu,
        recommended_capacity_watts=rec_psu,
        sizing_rationale=rationale,
    )


def check_compatibility_status(
    parts: dict[ComponentCategory, ComponentSpec],
    min_psu_watts: int,
) -> CompatibilityStatus:
    """Enforce strict hard physical and electrical compatibility constraints.

    Returns:
        COMPATIBLE: All required specs are known and strictly compatible.
        INCOMPATIBLE: A known mismatch or physical clearance/power violation occurs.
        UNKNOWN: A critical specification is missing.
    """
    cpu = parts.get(ComponentCategory.CPU)
    mb = parts.get(ComponentCategory.MAINBOARD)
    ram = parts.get(ComponentCategory.RAM)
    gpu = parts.get(ComponentCategory.GPU)
    case = parts.get(ComponentCategory.CASE)
    cooler = parts.get(ComponentCategory.COOLER)
    psu = parts.get(ComponentCategory.PSU)

    # 1. CPU vs Mainboard Socket: must be known and matching
    if cpu and mb:
        if not cpu.socket or not mb.socket:
            return CompatibilityStatus.UNKNOWN
        if _norm(cpu.socket) != _norm(mb.socket):
            return CompatibilityStatus.INCOMPATIBLE

    # 2. Mainboard vs RAM Type: must be known and matching
    if mb and ram:
        if not mb.ram_type or not ram.ram_type:
            return CompatibilityStatus.UNKNOWN
        if _norm(mb.ram_type) != _norm(ram.ram_type):
            return CompatibilityStatus.INCOMPATIBLE
        if (
            mb.ram_slots is not None
            and ram.kit_modules is not None
            and ram.kit_modules > mb.ram_slots
        ):
            return CompatibilityStatus.INCOMPATIBLE
        if check_ram_ecc_compatibility(mb, ram, cpu) != CompatibilityStatus.COMPATIBLE:
            return CompatibilityStatus.INCOMPATIBLE

    # 3. Mainboard Form Factor vs Case: must be known and supported
    if mb and case:
        case_status = check_case_form_factor(mb, case)
        if case_status != CompatibilityStatus.COMPATIBLE:
            return case_status

    # 4. GPU Length vs Case Max GPU Length (dedicated GPU only)
    if gpu and case and not gpu.is_integrated:
        if gpu.gpu_length_mm is not None and case.max_gpu_length_mm is not None:
            if gpu.gpu_length_mm > case.max_gpu_length_mm:
                return CompatibilityStatus.INCOMPATIBLE
        elif gpu.gpu_length_mm is None or case.max_gpu_length_mm is None:
            return CompatibilityStatus.UNKNOWN

    # 5. Cooler Clearance vs Case (Radiator for AIO, Height for Air)
    if cooler and case:
        if cooler.radiator_mm is not None:
            if case.max_radiator_mm is None:
                return CompatibilityStatus.UNKNOWN
            if case.max_radiator_mm == 0 or cooler.radiator_mm > case.max_radiator_mm:
                return CompatibilityStatus.INCOMPATIBLE
        elif cooler.cooler_height_mm is not None:
            if case.max_cooler_height_mm is None:
                return CompatibilityStatus.UNKNOWN
            if cooler.cooler_height_mm > case.max_cooler_height_mm:
                return CompatibilityStatus.INCOMPATIBLE
        else:
            return CompatibilityStatus.UNKNOWN

    # 6. PSU Rated Wattage vs Minimum System Required Wattage
    if psu:
        if psu.wattage is None:
            return CompatibilityStatus.UNKNOWN
        if psu.wattage < min_psu_watts:
            return CompatibilityStatus.INCOMPATIBLE

    # 7. Cooler vs CPU Socket & Thermal Capacity (TDP)
    if cooler and cpu:
        if cooler.supported_sockets:
            if not cpu.socket:
                return CompatibilityStatus.UNKNOWN
            if _norm(cpu.socket) not in [_norm(s) for s in cooler.supported_sockets]:
                return CompatibilityStatus.INCOMPATIBLE
        elif cooler.socket:
            if not cpu.socket:
                return CompatibilityStatus.UNKNOWN
            if _norm(cpu.socket) != _norm(cooler.socket):
                return CompatibilityStatus.INCOMPATIBLE
        else:
            return CompatibilityStatus.UNKNOWN

        if (
            cooler.tdp_watts is not None
            and cpu.tdp_watts is not None
            and cooler.tdp_watts < cpu.tdp_watts
        ):
            return CompatibilityStatus.INCOMPATIBLE

    # 8. Storage vs Mainboard M.2 Interface
    storage = parts.get(ComponentCategory.STORAGE)
    if storage and mb:
        s_iface = storage.interface
        s_ff = storage.form_factor
        is_m2 = (s_iface and "NVME" in _norm(s_iface)) or (s_ff and "M.2" in str(s_ff).upper())
        if is_m2 and mb.m2_slots is not None and mb.m2_slots == 0:
            return CompatibilityStatus.INCOMPATIBLE

    return CompatibilityStatus.COMPATIBLE


def check_compatibility(
    parts: dict[ComponentCategory, ComponentSpec],
    min_psu_watts: int,
) -> bool:
    """Convenience predicate for hard compatibility. Only COMPATIBLE returns True."""
    return check_compatibility_status(parts, min_psu_watts) == CompatibilityStatus.COMPATIBLE


def score_build(
    parts: dict[ComponentCategory, ComponentSpec],
    objective: BuildObjective,
    profile: UseCaseProfile,
    budget: int,
    power: PowerEstimate,
    platform_policy: dict[str, float] | None = None,
    total_spending: int | None = None,
    profile_spec: ProfileSpec | None = None,
) -> ScoreBreakdown:
    """Multi-attribute utility scoring strictly normalized to [0.0, 100.0] under (profile, objective).

    Policy-driven validation: If any dimension with weight > 0 lacks underlying data, returns -1.0 breakdown.
    """
    spending = total_spending if total_spending is not None else sum(p.price for p in parts.values())
    if spending > budget:
        return ScoreBreakdown(total_score=-1.0, dimensions=[])

    policy_map = platform_policy or DEFAULT_PLATFORM_POLICY
    if profile_spec is None and (profile, objective) not in SCORING_POLICIES:
        raise ValueError(f"No scoring policy registered for ({profile}, {objective}).")
    spec = profile_spec if profile_spec is not None else get_profile_spec(profile)
    weights = spec.scoring_weights[objective]

    gpu = parts.get(ComponentCategory.GPU)
    cpu = parts.get(ComponentCategory.CPU)
    ram = parts.get(ComponentCategory.RAM)
    storage = parts.get(ComponentCategory.STORAGE)
    mb = parts.get(ComponentCategory.MAINBOARD)
    psu = parts.get(ComponentCategory.PSU)

    is_igpu = (
        (gpu is None or gpu.is_integrated)
        and cpu is not None
        and cpu.has_integrated_graphics
    )

    # 1. Policy-driven validation: fail-safe rejection if any required metric is missing
    for dim, weight in weights.items():
        if weight <= 0:
            continue
        if dim == "gpu_perf" and (gpu is None or gpu.performance_score is None):
            return ScoreBreakdown(total_score=-1.0, dimensions=[])
        if dim == "gpu_vram" and (gpu is None or gpu.vram_gb is None):
            return ScoreBreakdown(total_score=-1.0, dimensions=[])
        if dim == "cpu_perf" and (cpu is None or cpu.performance_score is None):
            return ScoreBreakdown(total_score=-1.0, dimensions=[])
        if dim == "ram_capacity" and (ram is None or ram.capacity_gb is None):
            return ScoreBreakdown(total_score=-1.0, dimensions=[])
        if dim == "storage_capacity" and (storage is None or storage.capacity_gb is None):
            return ScoreBreakdown(total_score=-1.0, dimensions=[])
        if dim == "platform_longevity" and (mb is None or not mb.socket):
            return ScoreBreakdown(total_score=-1.0, dimensions=[])
        if dim == "ram_slots" and (mb is None or mb.ram_slots is None):
            return ScoreBreakdown(total_score=-1.0, dimensions=[])
        if dim == "psu_quality" and (psu is None or resolve_component_metric(psu, "psu_quality") is None):
            return ScoreBreakdown(total_score=-1.0, dimensions=[])
        if dim == "psu_headroom" and (psu is None or psu.wattage is None):
            return ScoreBreakdown(total_score=-1.0, dimensions=[])
        if dim == "cost_efficiency":
            igpu_only_ok = spec.allow_igpu_only and is_igpu
            if cpu is None or cpu.performance_score is None:
                return ScoreBreakdown(total_score=-1.0, dimensions=[])
            if not igpu_only_ok and (gpu is None or gpu.performance_score is None):
                return ScoreBreakdown(total_score=-1.0, dimensions=[])

    # 2. Compute exact normalized dimension scores [0.0, 100.0]
    dimension_scores: dict[str, float] = {}
    raw_values: dict[str, float | int | str] = {}

    if gpu and gpu.performance_score is not None:
        dimension_scores["gpu_perf"] = max(0.0, min(100.0, float(gpu.performance_score)))
        raw_values["gpu_perf"] = float(gpu.performance_score)

    if gpu and gpu.vram_gb is not None:
        dimension_scores["gpu_vram"] = max(0.0, min(100.0, (float(gpu.vram_gb) / 24.0) * 100.0))
        raw_values["gpu_vram"] = int(gpu.vram_gb)

    if cpu and cpu.performance_score is not None:
        dimension_scores["cpu_perf"] = max(0.0, min(100.0, float(cpu.performance_score)))
        raw_values["cpu_perf"] = float(cpu.performance_score)

    if ram and ram.capacity_gb is not None:
        dimension_scores["ram_capacity"] = max(0.0, min(100.0, (float(ram.capacity_gb) / spec.ram_saturation_gb) * 100.0))
        raw_values["ram_capacity"] = int(ram.capacity_gb)

    if storage and storage.capacity_gb is not None:
        dimension_scores["storage_capacity"] = max(0.0, min(100.0, (float(storage.capacity_gb) / spec.storage_saturation_gb) * 100.0))
        raw_values["storage_capacity"] = int(storage.capacity_gb)

    if mb and mb.socket:
        dimension_scores["platform_longevity"] = policy_map.get(_norm(mb.socket), 50.0)
        raw_values["platform_longevity"] = mb.socket

    if mb and mb.ram_slots is not None:
        dimension_scores["ram_slots"] = 100.0 if mb.ram_slots >= 4 else 50.0
        raw_values["ram_slots"] = int(mb.ram_slots)

    if psu:
        pq = resolve_component_metric(psu, "psu_quality")
        if pq is not None:
            dimension_scores["psu_quality"] = pq
            raw_values["psu_quality"] = pq
        if psu.wattage:
            psu_watts = float(psu.wattage)
            headroom_ratio = max(0.0, (psu_watts - power.estimated_sustained_peak_watts) / psu_watts)
            dimension_scores["psu_headroom"] = max(0.0, min(100.0, (headroom_ratio / 0.50) * 100.0))
            raw_values["psu_headroom"] = round(psu_watts - power.estimated_sustained_peak_watts, 1)

    if "cpu_perf" in dimension_scores and (
        "gpu_perf" in dimension_scores or (spec.allow_igpu_only and is_igpu)
    ):
        price_millions = max(1.0, spending / 1_000_000.0)
        gpu_contrib = (
            dimension_scores["gpu_perf"]
            if "gpu_perf" in dimension_scores
            else float(cpu.integrated_graphics_score or 0.0) if cpu is not None else 0.0
        )
        # Sqrt price scaling rewards value-for-money without unfairly penalizing higher-budget builds
        # and stays independent of target_budget (preserving budget monotonicity).
        raw_efficiency = (gpu_contrib + dimension_scores["cpu_perf"]) / (price_millions**0.5)
        dimension_scores["cost_efficiency"] = max(0.0, min(100.0, (raw_efficiency / 50.0) * 100.0))
        raw_values["cost_efficiency"] = round(raw_efficiency, 2)

    # 3. Transparent ScoreBreakdown with individual dimensions and contributions
    dimensions: list[ScoreDimension] = []
    total_score = 0.0

    for dim, weight in weights.items():
        if dim in dimension_scores:
            norm_s = round(dimension_scores[dim], 4)
            contrib = round(norm_s * weight, 4)
            raw_v = raw_values.get(dim, norm_s)
            dimensions.append(
                ScoreDimension(
                    name=dim,
                    raw_value=raw_v,
                    normalized_score=norm_s,
                    weight=weight,
                    contribution=contrib,
                )
            )
            total_score += contrib

    # 4. Data-driven profile guardrails & bonuses (bounded within [0.0, 100.0])
    if spec.bottleneck_threshold is not None and "gpu_perf" in dimension_scores and "cpu_perf" in dimension_scores:
        gap = abs(dimension_scores["gpu_perf"] - dimension_scores["cpu_perf"])
        if gap > spec.bottleneck_threshold:
            penalty = spec.balance_penalty(dimension_scores["gpu_perf"], dimension_scores["cpu_perf"])
            total_score = max(0.0, total_score - penalty)
            dimensions.append(
                ScoreDimension(
                    name="balance_penalty",
                    raw_value=round(gap, 1),
                    normalized_score=-penalty,
                    weight=1.0,
                    contribution=-penalty,
                )
            )

    if spec.cuda_bonus > 0 and is_nvidia_gpu(gpu):
        total_score = min(100.0, total_score + spec.cuda_bonus)
        dimensions.append(
            ScoreDimension(
                name="cuda_ecosystem",
                raw_value="NVIDIA",
                normalized_score=100.0,
                weight=round(spec.cuda_bonus / 100.0, 4),
                contribution=spec.cuda_bonus,
            )
        )

    if spec.multicore_max_bonus > 0:
        cpu_cores = resolve_component_metric(cpu, "core_count") if cpu is not None else None
        if cpu_cores is not None and cpu_cores >= 8:
            mc_ratio = min(1.0, (cpu_cores - 6.0) / 10.0)
            mc_bonus = round(spec.multicore_max_bonus * mc_ratio, 4)
            total_score = min(100.0, total_score + mc_bonus)
            dimensions.append(
                ScoreDimension(
                    name="cpu_multicore",
                    raw_value=int(cpu_cores),
                    normalized_score=round(mc_ratio * 100.0, 4),
                    weight=round(spec.multicore_max_bonus / 100.0, 4),
                    contribution=mc_bonus,
                )
            )

    if spec.igpu_bonus > 0 and is_igpu:
        total_score = min(100.0, total_score + spec.igpu_bonus)
        dimensions.append(
            ScoreDimension(
                name="igpu_office_fit",
                raw_value="iGPU",
                normalized_score=100.0,
                weight=round(spec.igpu_bonus / 100.0, 4),
                contribution=spec.igpu_bonus,
            )
        )

    return ScoreBreakdown(
        total_score=round(total_score, 4),
        dimensions=dimensions,
    )


def apply_soft_preferences(
    breakdown: ScoreBreakdown,
    parts: dict[ComponentCategory, ComponentSpec],
    constraints: PCBuildConstraints,
) -> ScoreBreakdown:
    """Award bounded soft preference bonuses when brand or form-factor preferences are unlocked."""
    if breakdown.total_score < 0.0:
        return breakdown

    extra_dims: list[ScoreDimension] = []
    score = breakdown.total_score

    gpu_pref = constraints.preferred_gpu_brand
    gpu = parts.get(ComponentCategory.GPU)
    if not gpu_pref.locked and gpu_pref.value and gpu is not None and not gpu.is_integrated:
        pref_b = gpu_pref.value.upper()
        if pref_b in (gpu.brand or "").upper() or pref_b in gpu.name.upper():
            score = min(100.0, score + SOFT_PREFERENCE_BONUS)
            extra_dims.append(
                ScoreDimension(
                    name="soft_pref_gpu_brand",
                    raw_value=gpu_pref.value,
                    normalized_score=100.0,
                    weight=round(SOFT_PREFERENCE_BONUS / 100.0, 4),
                    contribution=SOFT_PREFERENCE_BONUS,
                )
            )

    cpu_pref = constraints.preferred_cpu_brand
    cpu = parts.get(ComponentCategory.CPU)
    if not cpu_pref.locked and cpu_pref.value and cpu is not None:
        pref_c = cpu_pref.value.upper()
        if pref_c in (cpu.brand or "").upper() or pref_c in cpu.name.upper():
            score = min(100.0, score + SOFT_PREFERENCE_BONUS)
            extra_dims.append(
                ScoreDimension(
                    name="soft_pref_cpu_brand",
                    raw_value=cpu_pref.value,
                    normalized_score=100.0,
                    weight=round(SOFT_PREFERENCE_BONUS / 100.0, 4),
                    contribution=SOFT_PREFERENCE_BONUS,
                )
            )

    ff_pref = constraints.form_factor_preference
    mb = parts.get(ComponentCategory.MAINBOARD)
    if (
        not ff_pref.locked
        and ff_pref.value
        and mb is not None
        and mb.form_factor
        and _norm(mb.form_factor) == _norm(ff_pref.value)
    ):
            score = min(100.0, score + SOFT_PREFERENCE_BONUS)
            extra_dims.append(
                ScoreDimension(
                    name="soft_pref_form_factor",
                    raw_value=ff_pref.value,
                    normalized_score=100.0,
                    weight=round(SOFT_PREFERENCE_BONUS / 100.0, 4),
                    contribution=SOFT_PREFERENCE_BONUS,
                )
            )

    if not extra_dims:
        return breakdown
    return ScoreBreakdown(
        total_score=round(score, 4),
        dimensions=[*breakdown.dimensions, *extra_dims],
    )


def _generate_factual_evidence(
    parts: dict[ComponentCategory, ComponentSpec],
    objective: BuildObjective | None,
    power: PowerEstimate,
    score: float | None,
    breakdown: ScoreBreakdown | None = None,
) -> list[MetricEvidence]:
    """Generate factual metric evidence strictly computed from component specifications and sizing formulas."""
    gpu = parts.get(ComponentCategory.GPU)
    cpu = parts.get(ComponentCategory.CPU)
    mb = parts.get(ComponentCategory.MAINBOARD)
    psu = parts.get(ComponentCategory.PSU)

    evidence: list[MetricEvidence] = [
        MetricEvidence(
            metric="objective_score",
            raw_value=score,
            normalized_score=score,
            unit="/100",
            label=f"Điểm tối ưu ({objective})",
            source="scoring_engine",
        ),
    ] if score is not None else []

    if breakdown:
        for dim in breakdown.dimensions:
            evidence.append(
                MetricEvidence(
                    metric=f"score_dim_{dim.name}",
                    raw_value=dim.raw_value,
                    normalized_score=dim.normalized_score,
                    weight=dim.weight,
                    contribution=dim.contribution,
                    label=f"Thành phần điểm: {dim.name}",
                    source="scoring_breakdown",
                )
            )

    evidence.extend([
        MetricEvidence(
            metric="sustained_peak_watts",
            raw_value=power.estimated_sustained_peak_watts,
            unit="W",
            label="Công suất tiêu thụ tối đa (Full load)",
            source="power_calculator",
        ),
        MetricEvidence(
            metric="psu_capacity_watts",
            raw_value=psu.wattage if psu and psu.wattage else power.minimum_capacity_watts,
            unit="W",
            label="Công suất bộ nguồn",
            source="component_spec",
        ),
    ])

    if gpu:
        evidence.append(MetricEvidence(metric="gpu_name", raw_value=gpu.name, label="Card đồ họa", source="catalog"))
        if gpu.vram_gb:
            evidence.append(MetricEvidence(metric="gpu_vram", raw_value=gpu.vram_gb, unit="GB", label="Bộ nhớ VRAM", source="spec"))
        if gpu.performance_score:
            evidence.append(MetricEvidence(metric="gpu_score", raw_value=gpu.performance_score, unit="/100", label="Điểm Benchmark GPU", source="benchmark"))

    if cpu:
        evidence.append(MetricEvidence(metric="cpu_name", raw_value=cpu.name, label="Bộ vi xử lý", source="catalog"))
        if cpu.socket:
            evidence.append(MetricEvidence(metric="cpu_socket", raw_value=cpu.socket, label="Chuẩn Socket", source="spec"))
        if cpu.performance_score:
            evidence.append(MetricEvidence(metric="cpu_score", raw_value=cpu.performance_score, unit="/100", label="Điểm Benchmark CPU", source="benchmark"))

    if mb and mb.socket:
        evidence.append(MetricEvidence(metric="mainboard_socket", raw_value=mb.socket, label="Socket Bo mạch chủ", source="spec"))

    return evidence


class DeterministicPCOptimizer:
    """Pure mathematical and constraint optimization engine for PC component builds."""

    def __init__(
        self,
        platform_policy: dict[str, float] | None = None,
        enable_pruning: bool = True,
        max_evaluations: int = 250_000,
    ) -> None:
        self.platform_policy = platform_policy or DEFAULT_PLATFORM_POLICY
        self.enable_pruning = enable_pruning
        self.max_evaluations = max(1, max_evaluations)

    def optimize(
        self,
        constraints: PCBuildConstraints,
        catalog: list[ComponentSpec],
        *,
        requested_objective: BuildObjective | None = None,
    ) -> OptimizationResult:
        """Run deterministic constrained enumeration with early feasibility pruning."""
        budget = constraints.target_budget_vnd.value
        profile = constraints.use_case.value
        effective_spec = resolve_effective_profile_spec(
            profile,
            constraints.secondary_use_case,
            constraints.secondary_use_case_weight,
        )
        rejected_candidates: list[str] = []
        missing_case_support = False
        metadata_rejections = 0
        scoring_rejections = 0

        owned_map: dict[ComponentCategory, Any] = {
            op.category: op for op in constraints.owned_parts
        }

        def get_spending_price(cat: ComponentCategory, comp: ComponentSpec) -> int:
            if cat in owned_map and owned_map[cat].exclude_from_budget:
                return 0
            return comp.price

        # 1. Partition catalog by category and filter by locked user brand and form factor preferences
        categorized: dict[ComponentCategory, list[ComponentSpec]] = {cat: [] for cat in ComponentCategory}
        for item in catalog:
            if item.category in categorized:
                pin = constraints.pinned_parts.get(item.category)
                if pin is not None and item.id != pin:
                    continue
                if item.category in {ComponentCategory.CPU, ComponentCategory.GPU} and item.tdp_watts is None:
                    metadata_rejections += 1
                    rejected_candidates.append(f"{item.name}: missing tdp_watts")
                    continue
                if (
                    constraints.preferred_gpu_brand.locked
                    and constraints.preferred_gpu_brand.value
                    and item.category == ComponentCategory.GPU
                ):
                    pref_b = constraints.preferred_gpu_brand.value.upper()
                    if pref_b not in (item.brand or "").upper() and pref_b not in item.name.upper():
                        continue
                if (
                    constraints.preferred_cpu_brand.locked
                    and constraints.preferred_cpu_brand.value
                    and item.category == ComponentCategory.CPU
                ):
                    pref_c = constraints.preferred_cpu_brand.value.upper()
                    if pref_c not in (item.brand or "").upper() and pref_c not in item.name.upper():
                        continue
                if (
                    constraints.form_factor_preference.locked
                    and constraints.form_factor_preference.value
                ):
                    pref_ff = _norm(constraints.form_factor_preference.value)
                    if (
                        item.category == ComponentCategory.MAINBOARD
                        and item.form_factor
                        and _norm(item.form_factor) != pref_ff
                    ):
                        continue
                    if item.category == ComponentCategory.CASE:
                        supported = case_supported_form_factors(item)
                        if supported is not None and pref_ff not in supported:
                            continue

                categorized[item.category].append(item)

        # 2. Candidate retrieval: partition into preferred envelope and all affordable
        # Apply profile- and objective-aware Pareto pruning across all objectives
        pruned_pools: dict[ComponentCategory, list[ComponentSpec]] = {}
        preferred_pools: dict[ComponentCategory, list[ComponentSpec]] = {}
        total_pruned_candidates = 0

        def balance_partner_scores(cat: ComponentCategory) -> list[float] | None:
            """Benchmark scores a CPU/GPU candidate can be paired with (balance-penalty proof)."""
            partner = {
                ComponentCategory.CPU: ComponentCategory.GPU,
                ComponentCategory.GPU: ComponentCategory.CPU,
            }.get(cat)
            if partner is None:
                return None
            if partner in owned_map:
                owned_part = owned_map[partner].component
                return partner_performance_scores([owned_part] if owned_part is not None else [])
            return partner_performance_scores(
                item for item in categorized.get(partner, []) if item.price <= budget
            )

        for cat, items in categorized.items():
            if cat in owned_map:
                owned_comp = owned_map[cat].component
                if owned_comp is not None:
                    pruned_pools[cat] = [owned_comp]
                    preferred_pools[cat] = [owned_comp]
                    continue
                else:
                    raise ValueError(f"Owned part for category '{cat}' must specify a valid ComponentSpec.")

            if cat in constraints.pinned_parts:
                # Hard pins bypass dominance pruning, not budget/compatibility rules.
                pinned_affordable = [item for item in items if item.price <= budget]
                pruned_pools[cat] = pinned_affordable
                preferred_pools[cat] = pinned_affordable
                if not pruned_pools[cat]:
                    rejected_candidates.append(f"{cat}: pinned variant unavailable or over budget")
                continue

            pool = get_candidate_pool(items, budget, cat, profile, profile_spec=effective_spec)
            has_pref_scores = any(
                constraints.preference_scores.get(part.id, 0) if part.id else 0 for part in pool.all_affordable
            )
            has_soft_pref = (
                (cat == ComponentCategory.GPU and not constraints.preferred_gpu_brand.locked and bool(constraints.preferred_gpu_brand.value))
                or (cat == ComponentCategory.CPU and not constraints.preferred_cpu_brand.locked and bool(constraints.preferred_cpu_brand.value))
                or (cat in {ComponentCategory.MAINBOARD, ComponentCategory.CASE} and not constraints.form_factor_preference.locked and bool(constraints.form_factor_preference.value))
            )
            if self.enable_pruning and not has_pref_scores and not has_soft_pref:
                non_dominated = pareto_prune_all_objectives(
                    pool.all_affordable,
                    profile,
                    profile_spec=effective_spec,
                    partner_scores=balance_partner_scores(cat),
                )
                total_pruned_candidates += len(pool.all_affordable) - len(non_dominated)
                preferred_set = {stable_component_id(p) for p in pool.preferred}
                preferred_non_dominated = [c for c in non_dominated if stable_component_id(c) in preferred_set] or non_dominated
            else:
                non_dominated = list(pool.all_affordable)
                preferred_base = list(pool.preferred) or non_dominated
                if has_pref_scores:
                    preferred_ids = {stable_component_id(p) for p in preferred_base}
                    preferred_non_dominated = list(preferred_base)
                    for cand in non_dominated:
                        if (
                            cand.id is not None
                            and constraints.preference_scores.get(cand.id, 0) > 0
                            and stable_component_id(cand) not in preferred_ids
                        ):
                            preferred_non_dominated.append(cand)
                            preferred_ids.add(stable_component_id(cand))
                else:
                    preferred_non_dominated = preferred_base

            # Sort globally by (spending_price asc, stable_id asc)
            non_dominated.sort(key=lambda c: (get_spending_price(cat, c), stable_component_id(c)))
            preferred_non_dominated.sort(key=lambda c: (get_spending_price(cat, c), stable_component_id(c)))
            pruned_pools[cat] = non_dominated
            preferred_pools[cat] = preferred_non_dominated

        # Estimate core search space (excluding CASE/COOLER which are algebraically reduced per (cpu, mb, gpu))
        estimated_core_space = (
            max(1, len(pruned_pools.get(ComponentCategory.CPU, [])))
            * max(1, len(pruned_pools.get(ComponentCategory.MAINBOARD, [])))
            * max(1, len(pruned_pools.get(ComponentCategory.RAM, [])))
            * max(1, len(pruned_pools.get(ComponentCategory.GPU, [])))
            * max(1, len(pruned_pools.get(ComponentCategory.STORAGE, [])))
            * max(1, len(pruned_pools.get(ComponentCategory.PSU, [])))
        )

        # Use envelope-focused pools first only when the full catalog would exceed the evaluation budget
        use_envelope_first = estimated_core_space > self.max_evaluations
        has_any_positive_pref = any(
            score > 0 for score in constraints.preference_scores.values()
        )
        search_passes: list[dict[ComponentCategory, list[ComponentSpec]]] = (
            [preferred_pools, pruned_pools] if use_envelope_first else [pruned_pools]
        )
        if use_envelope_first and has_any_positive_pref:
            focused_pools: dict[ComponentCategory, list[ComponentSpec]] = {}
            for cat in ComponentCategory:
                pref_only = [
                    part
                    for part in pruned_pools.get(cat, [])
                    if part.id is not None
                    and constraints.preference_scores.get(part.id, 0) > 0
                ]
                focused_pools[cat] = pref_only or preferred_pools.get(cat, [])
            search_passes = [focused_pools, *search_passes]

        best_builds: dict[
            BuildObjective,
            tuple[float, tuple[Any, ...], dict[ComponentCategory, ComponentSpec], PowerEstimate, ScoreBreakdown] | None,
        ] = {
            BuildObjective.PERFORMANCE: None,
            BuildObjective.BALANCED: None,
            BuildObjective.UPGRADE_FRIENDLY: None,
        }

        evaluated_combinations = 0
        enumeration_complete = True
        feasible_record: (
            tuple[
                tuple[float, float, tuple[Any, ...]],
                dict[ComponentCategory, ComponentSpec],
                PowerEstimate,
            ]
            | None
        ) = None

        case_or_cooler_has_prefs = any(
            (part.id is not None and constraints.preference_scores.get(part.id, 0) != 0)
            for cat in (ComponentCategory.CASE, ComponentCategory.COOLER)
            for part in pruned_pools.get(cat, [])
        )

        def _is_m2_storage(storage: ComponentSpec) -> bool:
            s_iface = storage.interface
            s_ff = storage.form_factor
            return bool((s_iface and "NVME" in _norm(s_iface)) or (s_ff and "M.2" in str(s_ff).upper()))

        def _select_case_cooler_pairs(
            mb: ComponentSpec,
            gpu: ComponentSpec,
            cases_list: list[ComponentSpec],
            coolers_list: list[ComponentSpec],
            max_pair_budget: int,
        ) -> list[tuple[ComponentSpec, ComponentSpec, int]]:
            """Find compatible (case, cooler) pairs; when no CASE/COOLER preference exists,
            exact algebraic decomposition keeps only the single cheapest compatible pair."""
            nonlocal missing_case_support, metadata_rejections
            pairs: list[tuple[ComponentSpec, ComponentSpec, int]] = []
            best_pair: tuple[int, str, str, ComponentSpec, ComponentSpec] | None = None

            for case in cases_list:
                case_price = get_spending_price(ComponentCategory.CASE, case)
                if case_price > max_pair_budget:
                    break
                if best_pair is not None and case_price > best_pair[0]:
                    break

                case_status = check_case_form_factor(mb, case)
                if case_supported_form_factors(case) is None:
                    missing_case_support = True
                    rejected_candidates.append(f"{case.name}: CASE_SUPPORT_METADATA_REQUIRED")
                if case_status != CompatibilityStatus.COMPATIBLE:
                    if case_status == CompatibilityStatus.UNKNOWN:
                        metadata_rejections += 1
                    continue

                if not gpu.is_integrated:
                    if gpu.gpu_length_mm is None or case.max_gpu_length_mm is None:
                        metadata_rejections += 1
                        continue
                    if gpu.gpu_length_mm > case.max_gpu_length_mm:
                        continue

                for cooler in coolers_list:
                    pair_price = case_price + get_spending_price(ComponentCategory.COOLER, cooler)
                    if pair_price > max_pair_budget:
                        break
                    if best_pair is not None and pair_price > best_pair[0]:
                        break

                    if cooler.radiator_mm is not None:
                        if case.max_radiator_mm is None:
                            metadata_rejections += 1
                            continue
                        if case.max_radiator_mm == 0 or cooler.radiator_mm > case.max_radiator_mm:
                            continue
                    elif cooler.cooler_height_mm is not None:
                        if case.max_cooler_height_mm is None:
                            metadata_rejections += 1
                            continue
                        if cooler.cooler_height_mm > case.max_cooler_height_mm:
                            continue
                    else:
                        metadata_rejections += 1
                        continue

                    if case_or_cooler_has_prefs:
                        pairs.append((case, cooler, pair_price))
                    else:
                        candidate_key = (
                            pair_price,
                            stable_component_id(case),
                            stable_component_id(cooler),
                        )
                        if best_pair is None or candidate_key < best_pair[:3]:
                            best_pair = (*candidate_key, case, cooler)
                        # Coolers are sorted by price asc; first valid cooler for this case is cheapest
                        break

            if case_or_cooler_has_prefs:
                pairs.sort(key=lambda item: (item[2], stable_component_id(item[0]), stable_component_id(item[1])))
                return pairs
            if best_pair is not None:
                return [(best_pair[3], best_pair[4], best_pair[0])]
            return []

        for active_pools in search_passes:
            cpus = active_pools.get(ComponentCategory.CPU, [])
            mainboards = active_pools.get(ComponentCategory.MAINBOARD, [])
            rams = active_pools.get(ComponentCategory.RAM, [])
            catalog_gpus = active_pools.get(ComponentCategory.GPU, [])
            cases = active_pools.get(ComponentCategory.CASE, [])
            catalog_coolers = active_pools.get(ComponentCategory.COOLER, [])
            storages = active_pools.get(ComponentCategory.STORAGE, [])
            psus = active_pools.get(ComponentCategory.PSU, [])

            if not (cpus and mainboards and rams and cases and storages and psus):
                continue

            min_storage_price = get_spending_price(ComponentCategory.STORAGE, storages[0])
            min_psu_price = get_spending_price(ComponentCategory.PSU, psus[0])
            min_ram_price = get_spending_price(ComponentCategory.RAM, rams[0])
            min_case_price = get_spending_price(ComponentCategory.CASE, cases[0])
            min_tail_after_gpu = min_ram_price + min_case_price + min_storage_price + min_psu_price

            budget_hit = False

            # Deterministic constrained enumeration with exact algebraic reduction & suffix-price pruning
            for cpu in cpus:
                if budget_hit:
                    break
                if cpu.includes_stock_cooler and cpu.stock_cooler_height_mm is None:
                    metadata_rejections += 1

                # Build GPU options: dedicated catalog GPUs plus iGPU when CPU has integrated graphics
                # (scoring & igpu_bonus remain governed by profile_spec.allow_igpu_only / igpu_bonus).
                if ComponentCategory.GPU in owned_map or ComponentCategory.GPU in constraints.pinned_parts:
                    available_gpus = list(catalog_gpus)
                else:
                    available_gpus = list(catalog_gpus)
                    igpu_spec = synthetic_igpu_for_cpu(cpu)
                    if igpu_spec is not None:
                        brand = constraints.preferred_gpu_brand
                        if not (brand.locked and brand.value) or brand.value.upper() in (igpu_spec.brand or "").upper():
                            available_gpus.append(igpu_spec)

                if not available_gpus:
                    continue

                available_gpus.sort(key=lambda c: (get_spending_price(ComponentCategory.GPU, c), stable_component_id(c)))

                # Build Cooler options: aftermarket catalog coolers + stock cooler, pre-filtered for CPU socket & TDP
                if ComponentCategory.COOLER in owned_map or ComponentCategory.COOLER in constraints.pinned_parts:
                    raw_coolers = list(catalog_coolers)
                else:
                    raw_coolers = list(catalog_coolers)
                    if (
                        cpu.includes_stock_cooler
                        and cpu.stock_cooler_height_mm is not None
                        and (cpu.stock_cooler_tdp_watts is None or cpu.stock_cooler_tdp_watts >= (cpu.tdp_watts or 65))
                    ):
                        stock_cooler = ComponentSpec(
                            id=uuid5(SYNTHETIC_NAMESPACE, f"{stable_component_id(cpu)}:stock_cooler"),
                            name=f"Tản nhiệt kèm theo CPU {cpu.name} (Stock Cooler)",
                            category=ComponentCategory.COOLER,
                            price=0,
                            cooler_height_mm=cpu.stock_cooler_height_mm,
                            performance_score=cpu.stock_cooler_score,
                            tdp_watts=cpu.stock_cooler_tdp_watts,
                            supported_sockets=[cpu.socket] if cpu.socket else [],
                            brand=cpu.brand,
                        )
                        raw_coolers.append(stock_cooler)

                cpu_coolers: list[ComponentSpec] = []
                for cooler in raw_coolers:
                    if cooler.supported_sockets:
                        if not cpu.socket:
                            metadata_rejections += 1
                            continue
                        if _norm(cpu.socket) not in [_norm(s) for s in cooler.supported_sockets]:
                            continue
                    elif cooler.socket:
                        if not cpu.socket:
                            metadata_rejections += 1
                            continue
                        if _norm(cpu.socket) != _norm(cooler.socket):
                            continue
                    else:
                        metadata_rejections += 1
                        continue
                    if (
                        cooler.tdp_watts is not None
                        and cpu.tdp_watts is not None
                        and cooler.tdp_watts < cpu.tdp_watts
                    ):
                        continue
                    cpu_coolers.append(cooler)

                if not cpu_coolers:
                    continue

                cpu_coolers.sort(key=lambda c: (get_spending_price(ComponentCategory.COOLER, c), stable_component_id(c)))
                min_gpu_price = get_spending_price(ComponentCategory.GPU, available_gpus[0])
                min_cooler_price = get_spending_price(ComponentCategory.COOLER, cpu_coolers[0])
                cpu_price = get_spending_price(ComponentCategory.CPU, cpu)

                for mb in mainboards:
                    if budget_hit:
                        break
                    if not cpu.socket or not mb.socket:
                        metadata_rejections += 1
                    if not cpu.socket or not mb.socket or _norm(cpu.socket) != _norm(mb.socket):
                        continue
                    sub_cpu_mb = cpu_price + get_spending_price(ComponentCategory.MAINBOARD, mb)
                    if sub_cpu_mb + min_gpu_price + min_cooler_price + min_tail_after_gpu > budget:
                        break

                    # Pre-filter compatible RAMs and Storages once per Mainboard
                    mb_rams = [
                        r
                        for r in rams
                        if mb.ram_type
                        and r.ram_type
                        and _norm(mb.ram_type) == _norm(r.ram_type)
                        and not (
                            mb.ram_slots is not None
                            and r.kit_modules is not None
                            and r.kit_modules > mb.ram_slots
                        )
                        and check_ram_ecc_compatibility(mb, r, cpu)
                        == CompatibilityStatus.COMPATIBLE
                    ]
                    if not mb_rams:
                        if not mb.ram_type:
                            metadata_rejections += 1
                        continue
                    mb_min_ram_price = get_spending_price(ComponentCategory.RAM, mb_rams[0])

                    mb_storages = [
                        s
                        for s in storages
                        if not (_is_m2_storage(s) and mb.m2_slots is not None and mb.m2_slots == 0)
                    ]
                    if not mb_storages:
                        continue
                    mb_min_storage_price = get_spending_price(ComponentCategory.STORAGE, mb_storages[0])

                    for gpu in available_gpus:
                        if budget_hit:
                            break
                        sub_cpu_mb_gpu = sub_cpu_mb + get_spending_price(ComponentCategory.GPU, gpu)
                        max_cc_budget = budget - sub_cpu_mb_gpu - mb_min_ram_price - mb_min_storage_price - min_psu_price
                        if max_cc_budget < min_case_price + min_cooler_price:
                            break

                        try:
                            power = calculate_power_estimate(
                                {ComponentCategory.CPU: cpu, ComponentCategory.GPU: gpu},
                                profile,
                            )
                        except ValueError as exc:
                            metadata_rejections += 1
                            rejected_candidates.append(str(exc))
                            continue

                        valid_psus = [
                            p
                            for p in psus
                            if p.wattage is not None and p.wattage >= power.minimum_capacity_watts
                        ]
                        if not valid_psus:
                            continue
                        gpu_min_psu_price = get_spending_price(ComponentCategory.PSU, valid_psus[0])
                        max_cc_budget = budget - sub_cpu_mb_gpu - mb_min_ram_price - mb_min_storage_price - gpu_min_psu_price
                        if max_cc_budget < min_case_price + min_cooler_price:
                            continue

                        cc_pairs = _select_case_cooler_pairs(mb, gpu, cases, cpu_coolers, max_cc_budget)
                        if not cc_pairs:
                            continue

                        for case, cooler, cc_price in cc_pairs:
                            if budget_hit:
                                break
                            sub_cc = sub_cpu_mb_gpu + cc_price
                            if sub_cc + mb_min_ram_price + mb_min_storage_price + gpu_min_psu_price > budget:
                                break

                            for ram in mb_rams:
                                if budget_hit:
                                    break
                                sub_ram = sub_cc + get_spending_price(ComponentCategory.RAM, ram)
                                if sub_ram + mb_min_storage_price + gpu_min_psu_price > budget:
                                    break

                                for storage in mb_storages:
                                    if budget_hit:
                                        break
                                    sub_storage = sub_ram + get_spending_price(ComponentCategory.STORAGE, storage)
                                    if sub_storage + gpu_min_psu_price > budget:
                                        break

                                    for psu in valid_psus:
                                        total_spending = sub_storage + get_spending_price(ComponentCategory.PSU, psu)
                                        if total_spending > budget:
                                            break

                                        if evaluated_combinations >= self.max_evaluations:
                                            enumeration_complete = False
                                            budget_hit = True
                                            break

                                        full_parts = {
                                            ComponentCategory.CPU: cpu,
                                            ComponentCategory.MAINBOARD: mb,
                                            ComponentCategory.RAM: ram,
                                            ComponentCategory.GPU: gpu,
                                            ComponentCategory.CASE: case,
                                            ComponentCategory.COOLER: cooler,
                                            ComponentCategory.STORAGE: storage,
                                            ComponentCategory.PSU: psu,
                                        }

                                        evaluated_combinations += 1
                                        tie_key = build_tie_key(full_parts, total_spending)
                                        pref_sum = (
                                            round(
                                                sum(
                                                    constraints.preference_scores.get(part.id, 0.0)
                                                    for part in full_parts.values()
                                                    if part.id is not None
                                                ),
                                                6,
                                            )
                                            if constraints.preference_scores
                                            else 0.0
                                        )
                                        unranked_utility = _score_unranked_feasible_build(
                                            full_parts,
                                            effective_spec,
                                            power,
                                            budget,
                                            self.platform_policy,
                                            objective=requested_objective,
                                        )
                                        feasible_key = (-pref_sum, -unranked_utility, tie_key)
                                        if feasible_record is None or feasible_key < feasible_record[0]:
                                            feasible_record = (feasible_key, full_parts, power)

                                        # Score for all three objectives
                                        for obj in BuildObjective:
                                            breakdown = score_build(
                                                full_parts,
                                                obj,
                                                profile,
                                                budget,
                                                power,
                                                self.platform_policy,
                                                total_spending=total_spending,
                                                profile_spec=effective_spec,
                                            )
                                            if breakdown.total_score < 0.0:
                                                scoring_rejections += 1
                                                continue

                                            breakdown = apply_preferences(breakdown, full_parts, constraints.preference_scores)
                                            breakdown = apply_soft_preferences(breakdown, full_parts, constraints)
                                            score_val = breakdown.total_score
                                            current_record = best_builds[obj]
                                            if (
                                                current_record is None
                                                or score_val > current_record[0]
                                                or (abs(score_val - current_record[0]) < 1e-6 and tie_key < current_record[1])
                                            ):
                                                best_builds[obj] = (score_val, tie_key, full_parts, power, breakdown)

            # If envelope-first pass already produced ranked builds for all objectives
            # (or a feasible build when no benchmark scores exist), stop early.
            if use_envelope_first and (
                all(best_builds[obj] is not None for obj in BuildObjective)
                or (
                    all(best_builds[obj] is None for obj in BuildObjective)
                    and feasible_record is not None
                )
            ):
                enumeration_complete = False
                break

        # Build output structures
        ranked_builds: dict[BuildObjective, RankedBuild] = {}
        for obj in BuildObjective:
            record = best_builds[obj]
            if record is not None:
                score_val, _, parts, p_est, breakdown = record
                evidence = _generate_factual_evidence(parts, obj, p_est, score_val, breakdown)
                spending = sum(get_spending_price(cat, p) for cat, p in parts.items())
                ranked_builds[obj] = RankedBuild(
                    objective=obj,
                    objective_score=score_val,
                    total_price=spending,
                    parts=parts,
                    power_estimate=p_est,
                    evidence=evidence,
                    compatibility_status=CompatibilityStatus.COMPATIBLE,
                    owned_categories=list(owned_map),
                    spending_prices={cat: get_spending_price(cat, part) for cat, part in parts.items()},
                )

        feasible_build = None
        if not ranked_builds and feasible_record is not None:
            _, parts, p_est = feasible_record
            feasible_build = FeasibleBuild(
                total_price=sum(get_spending_price(cat, part) for cat, part in parts.items()),
                parts=parts,
                power_estimate=p_est,
                evidence=_generate_factual_evidence(parts, None, p_est, None),
                compatibility_status=CompatibilityStatus.COMPATIBLE,
                owned_categories=list(owned_map),
                spending_prices={cat: get_spending_price(cat, part) for cat, part in parts.items()},
            )
        result = OptimizationResult(
            target_budget_vnd=budget,
            use_case=profile,
            builds=ranked_builds,
            feasible_build=feasible_build,
            candidates_evaluated=evaluated_combinations,
            pruned_count=total_pruned_candidates,
            rejected_candidates=list(dict.fromkeys(rejected_candidates)),
            search_trace=OptimizerSearchTrace(
                enumeration_complete=enumeration_complete,
                pruned_candidates=total_pruned_candidates,
                metadata_rejections=metadata_rejections,
                scoring_rejections=scoring_rejections,
                pool_variant_ids={cat: [part.id for part in parts] for cat, parts in pruned_pools.items()},
            ),
        )
        if not ranked_builds and feasible_build is None:
            if missing_case_support:
                raise CaseSupportMetadataError(result)
            raise NoFeasibleBuildError(result)
        return result


__all__ = [
    "DEFAULT_PLATFORM_POLICY",
    "FIXED_CATEGORY_ORDER",
    "FORM_FACTOR_RANKS",
    "SCORING_POLICIES",
    "SYNTHETIC_NAMESPACE",
    "CompatibilityStatus",
    "DeterministicPCOptimizer",
    "build_tie_key",
    "calculate_power_estimate",
    "check_compatibility",
    "check_compatibility_status",
    "round_up_psu",
    "score_build",
    "stable_component_id",
    "synthetic_igpu_for_cpu",
]
