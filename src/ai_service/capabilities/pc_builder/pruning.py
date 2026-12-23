"""Pareto pruning and adaptive budget envelopes for the Multiple-Choice Knapsack Problem with Pairwise Compatibility Constraints.

Prunes candidates that are provably dominated across all objective-relevant dimensions
while strictly preserving compatibility feasibility and exact search coverage.

INVARIANT:
Every feature used by score_build(...) or check_compatibility(...) must either:
1. participate in dominance dimensions for that category and objective, or
2. be proven equivalent/irrelevant prior to pruning.
Otherwise, dominance cannot be asserted and dominates() must return False.

Pure Python, 100% deterministic, no external network or LLM dependencies.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from ai_service.application.ports.hardware import ComponentCategory, ComponentSpec
from ai_service.capabilities.pc_builder.compatibility import (
    case_supported_form_factors,
    is_registered_ecc_ram,
    supports_registered_ecc_ram,
)
from ai_service.capabilities.pc_builder.profiles import (
    DEFAULT_ENVELOPES,
    EnvelopeRange,
    ProfileSpec,
    get_profile_spec,
)
from ai_service.capabilities.pc_builder.schemas import BuildObjective, UseCaseProfile


@dataclass(frozen=True, slots=True)
class CandidatePool:
    """Two-tier candidate pool for search ordering without excluding affordable options."""

    category: ComponentCategory
    preferred: list[ComponentSpec]
    all_affordable: list[ComponentSpec]


def get_candidate_pool(
    candidates: list[ComponentSpec],
    budget: int,
    category: ComponentCategory,
    profile: UseCaseProfile,
    min_viable_preferred: int = 2,
    profile_spec: ProfileSpec | None = None,
) -> CandidatePool:
    """Partition candidates into preferred envelope (for prioritized exploration) and all affordable.

    Guarantees that exact search retains full access to all affordable candidates so
    no globally optimal combination is excluded.
    """
    affordable = [c for c in candidates if c.price <= budget]
    if not affordable:
        return CandidatePool(category=category, preferred=[], all_affordable=[])

    profile_envelopes = (
        profile_spec.envelopes
        if profile_spec is not None
        else DEFAULT_ENVELOPES.get(profile, DEFAULT_ENVELOPES[UseCaseProfile.GAMING_1080P])
    )
    envelope = profile_envelopes.get(category, EnvelopeRange(0.0, 1.0, 0.0, 1.0))

    pref_min = int(budget * envelope.preferred_min)
    pref_max = int(budget * envelope.preferred_max)
    preferred = [c for c in affordable if pref_min <= c.price <= pref_max]

    if len(preferred) >= min_viable_preferred:
        return CandidatePool(category=category, preferred=preferred, all_affordable=affordable)

    # Adaptive expansion to absolute envelope
    abs_min = int(budget * envelope.absolute_min)
    abs_max = int(budget * envelope.absolute_max)
    expanded = [c for c in affordable if abs_min <= c.price <= abs_max]

    if len(expanded) >= min_viable_preferred:
        return CandidatePool(category=category, preferred=expanded, all_affordable=affordable)

    # Fallback preferred to all affordable
    return CandidatePool(category=category, preferred=list(affordable), all_affordable=affordable)


def _norm_str(val: str | None) -> str:
    """Normalize string by uppercasing and stripping whitespace and hyphens."""
    return (val or "").strip().upper().replace(" ", "").replace("-", "")


def preserves_cpu_optional_capabilities(better: ComponentSpec, worse: ComponentSpec) -> bool:
    """Ensure CPU 'better' does not lose feasibility-enabling capabilities provided by 'worse'.

    A CPU with iGPU or stock cooler cannot be dominated by a CPU without them, as
    losing them requires adding separate components (GPU or cooler), altering feasibility.
    """
    if worse.has_integrated_graphics:
        if not better.has_integrated_graphics:
            return False
        # If both have iGPU, better must not be worse in benchmark or power
        if worse.integrated_graphics_score is not None:
            if better.integrated_graphics_score is None:
                return False
            if better.integrated_graphics_score < worse.integrated_graphics_score:
                return False
        if worse.integrated_graphics_power_watts is not None:
            if better.integrated_graphics_power_watts is None:
                return False
            if better.integrated_graphics_power_watts > worse.integrated_graphics_power_watts:
                return False

    if worse.includes_stock_cooler:
        if not better.includes_stock_cooler:
            return False
        # If both include stock cooler, better must not have worse clearance, cooling TDP or score
        if worse.stock_cooler_height_mm is not None:
            if better.stock_cooler_height_mm is None:
                return False
            if better.stock_cooler_height_mm > worse.stock_cooler_height_mm:
                return False
        if worse.stock_cooler_tdp_watts is not None:
            if better.stock_cooler_tdp_watts is None:
                return False
            if better.stock_cooler_tdp_watts < worse.stock_cooler_tdp_watts:
                return False
        if worse.stock_cooler_score is not None:
            if better.stock_cooler_score is None:
                return False
            if better.stock_cooler_score < worse.stock_cooler_score:
                return False

    return True


def stable_component_key(c: ComponentSpec) -> tuple[Any, ...]:
    """Stable tuple identity for deduplication and deterministic sorting."""
    if c.id is not None:
        return (str(c.id),)
    return (
        c.category.value,
        c.brand or "",
        c.name,
        c.price,
        c.socket or "",
        c.ram_type or "",
        c.ram_slots or 0,
        c.form_factor or "",
        tuple(sorted(c.supported_form_factors or ())),
        c.performance_score or 0.0,
        c.tdp_watts or 0,
        c.wattage or 0,
        c.vram_gb or 0,
        c.capacity_gb or 0,
        c.psu_tier or "",
        c.efficiency_rating or "",
        c.gpu_length_mm or 0,
        c.max_gpu_length_mm or 0,
        c.cooler_height_mm or 0,
        c.max_cooler_height_mm or 0,
        bool(c.has_integrated_graphics),
        c.integrated_graphics_score or 0.0,
        c.integrated_graphics_power_watts or 0,
        bool(c.includes_stock_cooler),
        c.stock_cooler_height_mm or 0,
        c.stock_cooler_tdp_watts or 0,
        c.stock_cooler_score or 0.0,
        bool(c.is_integrated),
        tuple(sorted(c.supported_sockets or ())),
    )


_NVIDIA_MARKERS = ("NVIDIA", "GEFORCE", "RTX", "GTX", "QUADRO")
_AMD_GPU_MARKERS = ("AMD", "RADEON", "RX ", "RX-", "RX5", "RX6", "RX7", "RX9")
_INTEL_GPU_MARKERS = ("INTEL", "ARC ")
_PSU_EFFICIENCY_QUALITY: tuple[tuple[str, float], ...] = (
    ("TITANIUM", 100.0),
    ("PLATINUM", 95.0),
    ("GOLD", 90.0),
    ("SILVER", 80.0),
    ("BRONZE", 75.0),
    ("WHITE", 60.0),
    ("STANDARD", 60.0),
    ("80PLUS", 60.0),
    ("80 PLUS", 60.0),
)


def _gpu_vendor_haystack(comp: ComponentSpec) -> str:
    chip = comp.extra_specs.get("gpu_chip")
    chip_str = chip if isinstance(chip, str) else ""
    return f"{comp.brand or ''} {chip_str} {comp.name}".upper()


def is_nvidia_gpu(comp: ComponentSpec | None) -> bool:
    """Detect whether a GPU belongs to the NVIDIA CUDA ecosystem from brand, chip, or name."""
    if comp is None or comp.category != ComponentCategory.GPU:
        return False
    haystack = _gpu_vendor_haystack(comp)
    return any(marker in haystack for marker in _NVIDIA_MARKERS)


def is_amd_gpu(comp: ComponentSpec | None) -> bool:
    """Detect whether a GPU belongs to the AMD Radeon ecosystem."""
    if comp is None or comp.category != ComponentCategory.GPU or is_nvidia_gpu(comp):
        return False
    haystack = _gpu_vendor_haystack(comp)
    return any(marker in haystack for marker in _AMD_GPU_MARKERS)


def is_intel_gpu(comp: ComponentSpec | None) -> bool:
    """Detect whether a GPU belongs to the Intel Arc/integrated ecosystem."""
    if (
        comp is None
        or comp.category != ComponentCategory.GPU
        or is_nvidia_gpu(comp)
        or is_amd_gpu(comp)
    ):
        return False
    haystack = _gpu_vendor_haystack(comp)
    return any(marker in haystack for marker in _INTEL_GPU_MARKERS)


def resolve_component_metric(comp: ComponentSpec, key: str) -> float | None:
    """Resolve metric value for Pareto dominance and scoring using canonical definitions."""
    if key == "nvidia_cuda":
        return 1.0 if is_nvidia_gpu(comp) else 0.0

    if key == "psu_quality":
        if comp.psu_tier:
            tier_map = {"A": 100.0, "B": 85.0, "C": 70.0, "D": 50.0}
            return tier_map.get(comp.psu_tier.upper())
        if comp.performance_score is not None:
            return float(comp.performance_score)
        if comp.efficiency_rating:
            eff_upper = comp.efficiency_rating.strip().upper()
            for label, quality in _PSU_EFFICIENCY_QUALITY:
                if label in eff_upper:
                    return quality
        return None

    if key == "performance_score":
        return float(comp.performance_score) if comp.performance_score is not None else None

    # Standard numeric fields
    val = getattr(comp, key, None)
    if val is not None and isinstance(val, (int, float)):
        return float(val)

    extra = comp.extra_specs.get(key)
    if extra is not None and isinstance(extra, (int, float)):
        return float(extra)

    return None


def _clamp_score(value: float) -> float:
    """Clamp a benchmark score exactly like the 0-100 dimension scores in score_build."""
    return max(0.0, min(100.0, float(value)))


def partner_performance_scores(components: Iterable[ComponentSpec]) -> list[float]:
    """Clamped benchmark scores of the components a CPU/GPU candidate may be paired with.

    Components without a score are skipped: score_build never applies the balance
    penalty to a build that lacks either benchmark score.
    """
    return [
        _clamp_score(component.performance_score)
        for component in components
        if component.performance_score is not None
    ]


# Absorbs float noise only; a strictly negative margin always keeps the candidate.
_BALANCE_TOLERANCE = 1e-9


def _preserves_cpu_gpu_balance(
    better: ComponentSpec,
    worse: ComponentSpec,
    objective: BuildObjective,
    spec: ProfileSpec,
    partner_scores: Sequence[float] | None,
) -> bool:
    """Prove that swapping ``worse`` for ``better`` cannot lower the score after the balance penalty.

    score_build subtracts ``penalty(|gpu_perf - cpu_perf|)`` (threshold, slope, cap). Raising
    a CPU or GPU benchmark can widen that gap, so a higher ``performance_score`` is not
    automatically an improvement. Writing ``w`` for the objective weight of the swapped
    dimension, the swap is safe for a partner score ``p`` when

        w * (better - worse) >= penalty(better, p) - penalty(worse, p)

    (all other score terms are non-decreasing: cost efficiency, bonuses, headroom; the
    final max(0, .) and min(100, .) clamps are monotone). Because the penalty is
    ``slope``-Lipschitz in the gap, ``w >= slope`` proves it for every partner. Otherwise it
    is checked against each partner score in the candidate pool; with unknown partners the
    candidate is kept.
    """
    if spec.bottleneck_threshold is None:
        return True
    if better.category not in {ComponentCategory.CPU, ComponentCategory.GPU}:
        return True
    if better.performance_score is None or worse.performance_score is None:
        return False

    weights = spec.scoring_weights[objective]
    better_perf = _clamp_score(better.performance_score)
    worse_perf = _clamp_score(worse.performance_score)

    if better.category == ComponentCategory.CPU and worse.has_integrated_graphics:
        # The iGPU is a GPU option that always pairs with its own CPU.
        if worse.integrated_graphics_score is None:
            if better.integrated_graphics_score is not None:
                return False
        elif better.integrated_graphics_score is None:
            return False
        else:
            better_igpu = _clamp_score(better.integrated_graphics_score)
            worse_igpu = _clamp_score(worse.integrated_graphics_score)
            gain = (
                weights.get("cpu_perf", 0.0) * (better_perf - worse_perf)
                + weights.get("gpu_perf", 0.0) * (better_igpu - worse_igpu)
            )
            loss = spec.balance_penalty(better_igpu, better_perf) - spec.balance_penalty(worse_igpu, worse_perf)
            if gain + _BALANCE_TOLERANCE < loss:
                return False

    if better.category == ComponentCategory.GPU and better.is_integrated:
        return better_perf == worse_perf
    if better_perf == worse_perf:
        return True

    is_gpu = better.category == ComponentCategory.GPU
    weight = weights.get("gpu_perf" if is_gpu else "cpu_perf", 0.0)
    if weight >= spec.bottleneck_slope:
        return True
    if partner_scores is None:
        return False

    gain = weight * (better_perf - worse_perf)
    for partner in partner_scores:
        if is_gpu:
            loss = spec.balance_penalty(better_perf, partner) - spec.balance_penalty(worse_perf, partner)
        else:
            loss = spec.balance_penalty(partner, better_perf) - spec.balance_penalty(partner, worse_perf)
        if gain + _BALANCE_TOLERANCE < loss:
            return False
    return True


def get_dominance_dimensions(
    category: ComponentCategory,
    profile: UseCaseProfile,
    objective: BuildObjective,
    profile_spec: ProfileSpec | None = None,
) -> list[str]:
    """Return relevant comparison dimensions for a category under specific profile and objective.

    Prefix with '-' indicates lower-is-better (e.g. '-tdp_watts', '-gpu_length_mm').
    Positive indicates higher-is-better (e.g. 'performance_score', 'vram_gb').
    """
    spec = profile_spec if profile_spec is not None else get_profile_spec(profile)

    if category == ComponentCategory.GPU:
        dims = ["performance_score", "-tdp_watts", "-gpu_length_mm"]
        if spec.uses_vram:
            dims.append("vram_gb")
        if spec.cuda_bonus > 0:
            dims.append("nvidia_cuda")
        return dims

    if category == ComponentCategory.CPU:
        dims = ["performance_score", "-tdp_watts"]
        if spec.multicore_max_bonus > 0:
            dims.append("core_count")
        return dims

    if category == ComponentCategory.MAINBOARD:
        # Conservative policy: do not prune motherboards purely on price without comprehensive
        # VRM/PCIe/M.2/connectivity specifications.
        return []

    if category == ComponentCategory.RAM:
        dims = ["capacity_gb"]
        if objective in {BuildObjective.PERFORMANCE, BuildObjective.BALANCED}:
            dims.append("performance_score")
        return dims

    if category == ComponentCategory.STORAGE:
        dims = ["capacity_gb"]
        if objective in {BuildObjective.PERFORMANCE, BuildObjective.BALANCED}:
            dims.append("performance_score")
        return dims

    if category == ComponentCategory.PSU:
        # Minimum quality requirement across all objectives: wattage and canonical psu_quality
        return ["wattage", "psu_quality"]

    if category == ComponentCategory.COOLER:
        return ["performance_score", "-cooler_height_mm"]

    if category == ComponentCategory.CASE:
        return ["max_gpu_length_mm", "max_cooler_height_mm"]

    return []


def dominates(
    better: ComponentSpec,
    worse: ComponentSpec,
    profile: UseCaseProfile,
    objective: BuildObjective,
    profile_spec: ProfileSpec | None = None,
    partner_scores: Sequence[float] | None = None,
) -> bool:
    """Check if component 'better' Pareto-dominates 'worse' under a specific profile and objective.

    Conservative Pareto rules:
    1. 'better' cannot be more expensive than 'worse'.
    2. Must share identical interface constraints (socket, RAM standard, form factor).
    3. In ALL profile- and objective-relevant dimensions: 'better' is NOT worse than 'worse'.
    4. In AT LEAST ONE dimension (price or a metric): 'better' is STRICTLY superior.
    5. Fail-Safe: If any relevant metric is None on either component, returns False (never prune on missing data).
    6. Non-empty dimensions: If no quality dimensions exist for this category, returns False (never prune purely on price).
    7. CPU/GPU balance: when the profile penalizes CPU-GPU imbalance, a higher benchmark only dominates if
       the weighted gain provably covers any extra penalty (see ``_preserves_cpu_gpu_balance``).
       ``partner_scores`` are the benchmark scores of the opposite component class in the candidate pool;
       when omitted the check is conservative.
    """
    if better.category != worse.category:
        return False

    # 1. Price constraint: better must not be more expensive
    if better.price > worse.price:
        return False

    # 2. Interface matching: socket
    if _norm_str(better.socket) != _norm_str(worse.socket):
        return False

    # CPU feasibility capability preservation (iGPU, stock cooler)
    if better.category == ComponentCategory.CPU and not preserves_cpu_optional_capabilities(better, worse):
        return False

    # RAM standard, ECC Registered/RDIMM compatibility, and module-count matching
    if _norm_str(better.ram_type) != _norm_str(worse.ram_type):
        return False
    if better.category == ComponentCategory.RAM and is_registered_ecc_ram(better) != is_registered_ecc_ram(worse):
        return False
    if better.category == ComponentCategory.RAM:
        # Module type (UDIMM/SO-DIMM/RDIMM...) is checked against the mainboard's supported types.
        if better.dimm_type != worse.dimm_type:
            return False
        # Kit size is checked against the mainboard slots: an unknown size is not provably as small.
        if (better.kit_modules is None) != (worse.kit_modules is None):
            return False
        if (
            better.kit_modules is not None
            and worse.kit_modules is not None
            and better.kit_modules > worse.kit_modules
        ):
            return False

    # CPU RDIMM/ECC support is part of RAM-CPU compatibility
    if (
        better.category == ComponentCategory.CPU
        and supports_registered_ecc_ram(worse)
        and not supports_registered_ecc_ram(better)
    ):
        return False

    # Mainboard form factor matching
    if better.category == ComponentCategory.MAINBOARD and _norm_str(better.form_factor) != _norm_str(worse.form_factor):
        return False

    # GPU integrated vs dedicated matching: dedicated cannot be dominated by iGPU and vice versa
    if better.category == ComponentCategory.GPU and better.is_integrated != worse.is_integrated:
        return False

    # Cooler compatibility preservation: AIO vs Air, radiator size, TDP rating, and supported sockets
    if better.category == ComponentCategory.COOLER:
        if (better.radiator_mm is not None) != (worse.radiator_mm is not None):
            return False
        if worse.radiator_mm is not None and (
            better.radiator_mm is None or better.radiator_mm > worse.radiator_mm
        ):
            return False
        if worse.tdp_watts is None:
            # No rated TDP means no CPU-TDP check; a rated cooler may be too weak for the CPU.
            if better.tdp_watts is not None:
                return False
        elif better.tdp_watts is None or better.tdp_watts < worse.tdp_watts:
            return False
        if worse.supported_sockets:
            w_sockets = {_norm_str(s) for s in worse.supported_sockets}
            b_sockets = {_norm_str(s) for s in better.supported_sockets}
            if not w_sockets.issubset(b_sockets):
                return False

    # Case compatibility preservation: supported form factors & max radiator support
    if better.category == ComponentCategory.CASE:
        w_supported = case_supported_form_factors(worse)
        b_supported = case_supported_form_factors(better)
        if w_supported is None or b_supported is None or not w_supported.issubset(b_supported):
            return False
        if worse.max_radiator_mm is not None and (
            better.max_radiator_mm is None or better.max_radiator_mm < worse.max_radiator_mm
        ):
            return False

    # Storage interface preservation: M.2/NVMe cannot dominate non-M.2 (e.g. SATA on boards with 0 M.2 slots)
    if better.category == ComponentCategory.STORAGE:
        b_is_m2 = bool(
            (better.interface and "NVME" in _norm_str(better.interface))
            or (better.form_factor and "M.2" in str(better.form_factor).upper())
        )
        w_is_m2 = bool(
            (worse.interface and "NVME" in _norm_str(worse.interface))
            or (worse.form_factor and "M.2" in str(worse.form_factor).upper())
        )
        if b_is_m2 and not w_is_m2:
            return False

    # 3. Dimensions evaluation
    dimensions = get_dominance_dimensions(better.category, profile, objective, profile_spec=profile_spec)
    if not dimensions:
        # Conservative fail-safe: cannot assert dominance without quality dimensions
        return False

    strictly_better_count = 0
    if better.price < worse.price:
        strictly_better_count += 1

    for dim in dimensions:
        is_lower_better = dim.startswith("-")
        key = dim[1:] if is_lower_better else dim

        val_better = resolve_component_metric(better, key)
        val_worse = resolve_component_metric(worse, key)

        # Fail-safe: missing data on either component strictly invalidates dominance proof
        if val_better is None or val_worse is None:
            return False

        if is_lower_better:
            # Lower is better (e.g. TDP, physical length)
            if val_better > val_worse:
                return False  # 'better' has worse power/clearance
            if val_better < val_worse:
                strictly_better_count += 1
        else:
            # Higher is better (e.g. benchmark score, VRAM, capacity)
            if val_better < val_worse:
                return False  # 'better' has worse score/capacity
            if val_better > val_worse:
                strictly_better_count += 1

    if strictly_better_count == 0:
        return False

    spec = profile_spec if profile_spec is not None else get_profile_spec(profile)
    return _preserves_cpu_gpu_balance(better, worse, objective, spec, partner_scores)


def pareto_prune(
    candidates: list[ComponentSpec],
    profile: UseCaseProfile,
    objective: BuildObjective,
    profile_spec: ProfileSpec | None = None,
    partner_scores: Sequence[float] | None = None,
) -> list[ComponentSpec]:
    """Prune dominated candidates for a specific objective.

    Maintains deterministic identity-based comparisons and ordering.
    """
    if len(candidates) <= 1:
        return list(candidates)

    non_dominated: list[ComponentSpec] = []

    for candidate in candidates:
        is_dominated = False
        for other in candidates:
            # Check identity: don't compare a component with itself
            if candidate is other or stable_component_key(candidate) == stable_component_key(other):
                continue

            if dominates(
                other, candidate, profile, objective, profile_spec=profile_spec, partner_scores=partner_scores
            ):
                is_dominated = True
                break

        if not is_dominated:
            non_dominated.append(candidate)

    return non_dominated


def pareto_prune_all_objectives(
    candidates: list[ComponentSpec],
    profile: UseCaseProfile,
    profile_spec: ProfileSpec | None = None,
    partner_scores: Sequence[float] | None = None,
) -> list[ComponentSpec]:
    """Retain candidates that are non-dominated under AT LEAST ONE objective.

    Preserves viable candidates across PERFORMANCE, BALANCED, and UPGRADE_FRIENDLY.
    """
    if len(candidates) <= 1:
        return list(candidates)

    retained_keys: set[tuple[Any, ...]] = set()
    retained_candidates: list[ComponentSpec] = []

    for obj in BuildObjective:
        pruned = pareto_prune(
            candidates, profile, obj, profile_spec=profile_spec, partner_scores=partner_scores
        )
        for c in pruned:
            c_key = stable_component_key(c)
            if c_key not in retained_keys:
                retained_keys.add(c_key)
                retained_candidates.append(c)

    # Sort deterministically by price, then stable component key
    retained_candidates.sort(key=lambda c: (c.price, stable_component_key(c)))
    return retained_candidates


__all__ = [
    "DEFAULT_ENVELOPES",
    "CandidatePool",
    "EnvelopeRange",
    "dominates",
    "get_candidate_pool",
    "get_dominance_dimensions",
    "is_amd_gpu",
    "is_intel_gpu",
    "is_nvidia_gpu",
    "pareto_prune",
    "pareto_prune_all_objectives",
    "partner_performance_scores",
    "preserves_cpu_optional_capabilities",
    "resolve_component_metric",
    "stable_component_key",
]
