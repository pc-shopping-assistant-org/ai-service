"""Pareto pruning must never discard a solution that the exhaustive search would choose.

Counterexample from the audit (ISSUE-207): with a CPU scored 60 and two GPUs scored 85
and 95 at the same price, the 95-point GPU raises the CPU-GPU gap above the profile's
balance threshold. Its penalty outweighs the extra performance under BALANCED and
UPGRADE_FRIENDLY, so pruning the 85-point GPU changes the optimum.
"""

from __future__ import annotations

import pytest

from ai_service.application.ports.hardware import ComponentCategory as C
from ai_service.application.ports.hardware import ComponentSpec
from ai_service.capabilities.pc_builder.optimizer import DeterministicPCOptimizer
from ai_service.capabilities.pc_builder.profiles import get_profile_spec
from ai_service.capabilities.pc_builder.pruning import (
    dominates,
    pareto_prune_all_objectives,
)
from ai_service.capabilities.pc_builder.schemas import (
    BuildObjective,
    ConstraintSource,
    ConstraintValue,
    PCBuildConstraints,
    UseCaseProfile,
)

PROFILE = UseCaseProfile.GAMING_1440P


def _constraints(budget: int = 40_000_000) -> PCBuildConstraints:
    return PCBuildConstraints(
        target_budget_vnd=ConstraintValue[int](value=budget, source=ConstraintSource.USER, locked=True),
        use_case=ConstraintValue[UseCaseProfile](value=PROFILE, source=ConstraintSource.USER),
    )


def _gpu(name: str, perf: float, price: int = 8_000_000, **kw: object) -> ComponentSpec:
    base: dict[str, object] = {
        "name": name, "category": C.GPU, "price": price, "tdp_watts": 200,
        "gpu_length_mm": 280, "vram_gb": 12, "performance_score": perf, "brand": "NVIDIA",
    }
    base.update(kw)
    return ComponentSpec(**base)  # type: ignore[arg-type]


def _cpu(name: str, perf: float, price: int = 4_000_000, **kw: object) -> ComponentSpec:
    base: dict[str, object] = {
        "name": name, "category": C.CPU, "price": price, "socket": "AM5", "tdp_watts": 65,
        "performance_score": perf, "brand": "AMD",
    }
    base.update(kw)
    return ComponentSpec(**base)  # type: ignore[arg-type]


def _chassis(**overrides: ComponentSpec) -> list[ComponentSpec]:
    parts = {
        "mb": ComponentSpec(name="B650", category=C.MAINBOARD, price=2_000_000, socket="AM5",
                            ram_type="DDR5", form_factor="ATX", ram_slots=4),
        "ram": ComponentSpec(name="RAM 32", category=C.RAM, price=1_500_000, ram_type="DDR5",
                             capacity_gb=32, performance_score=80),
        "case": ComponentSpec(name="Case", category=C.CASE, price=1_100_000, form_factor="ATX",
                              supported_form_factors=["ATX"], max_gpu_length_mm=350, max_cooler_height_mm=165),
        "cooler": ComponentSpec(name="Cooler", category=C.COOLER, price=450_000, cooler_height_mm=148,
                                performance_score=75, supported_sockets=["AM5"]),
        "ssd": ComponentSpec(name="SSD", category=C.STORAGE, price=1_600_000, capacity_gb=1000,
                             performance_score=75),
        "psu": ComponentSpec(name="PSU 750", category=C.PSU, price=2_400_000, wattage=750,
                             psu_tier="A", performance_score=94),
    }
    return [overrides.get(key, part) for key, part in parts.items()]


@pytest.mark.parametrize("gpu_scores", [(85, 95), (95, 85), (80, 92), (70, 100)])
def test_cpu_gpu_balance_penalty_does_not_change_optimum(gpu_scores: tuple[float, float]) -> None:
    catalog = [
        _cpu("CPU 60", 60),
        _gpu("GPU low", gpu_scores[0]),
        _gpu("GPU high", gpu_scores[1]),
        *_chassis(),
    ]
    exhaustive = DeterministicPCOptimizer(enable_pruning=False).optimize(_constraints(), catalog)
    pruned = DeterministicPCOptimizer(enable_pruning=True).optimize(_constraints(), catalog)

    assert set(pruned.builds) == set(exhaustive.builds)
    for objective in BuildObjective:
        assert pruned.builds[objective].objective_score == pytest.approx(
            exhaustive.builds[objective].objective_score, abs=1e-6
        ), objective


def test_penalty_counterexample_keeps_lower_gpu_when_penalty_outweighs_gain() -> None:
    gpu_85 = _gpu("GPU 85", 85)
    gpu_95 = _gpu("GPU 95", 95)
    cpu = _cpu("CPU 60", 60)
    spec = get_profile_spec(PROFILE)

    # Gap 35 vs 25 -> penalty 4.0 vs 0.0; BALANCED gains only 0.35 * 10 = 3.5.
    assert not dominates(gpu_95, gpu_85, PROFILE, BuildObjective.BALANCED, profile_spec=spec, partner_scores=[60])
    assert not dominates(gpu_95, gpu_85, PROFILE, BuildObjective.UPGRADE_FRIENDLY, profile_spec=spec, partner_scores=[60])
    retained = pareto_prune_all_objectives(
        [gpu_85, gpu_95], PROFILE, profile_spec=spec, partner_scores=[cpu.performance_score or 0.0]
    )
    assert {part.name for part in retained} == {"GPU 85", "GPU 95"}


def test_dominance_is_kept_when_gap_stays_inside_threshold() -> None:
    spec = get_profile_spec(PROFILE)
    gpu_85, gpu_95 = _gpu("GPU 85", 85), _gpu("GPU 95", 95)
    # Partner CPU 80: gaps 5 and 15, both below the 25-point threshold, so no penalty either way.
    for objective in BuildObjective:
        assert dominates(gpu_95, gpu_85, PROFILE, objective, profile_spec=spec, partner_scores=[80])
    assert [p.name for p in pareto_prune_all_objectives(
        [gpu_85, gpu_95], PROFILE, profile_spec=spec, partner_scores=[80]
    )] == ["GPU 95"]


def test_unknown_partners_are_conservative_for_penalised_profiles() -> None:
    spec = get_profile_spec(PROFILE)
    gpu_85, gpu_95 = _gpu("GPU 85", 85), _gpu("GPU 95", 95)
    assert not dominates(gpu_95, gpu_85, PROFILE, BuildObjective.BALANCED, profile_spec=spec)
    # PERFORMANCE weight (0.5) >= slope (0.4): provably safe without partner knowledge.
    assert dominates(gpu_95, gpu_85, PROFILE, BuildObjective.PERFORMANCE, profile_spec=spec)


def test_profiles_without_balance_penalty_keep_pure_dominance() -> None:
    gpu_85, gpu_95 = _gpu("GPU 85", 85), _gpu("GPU 95", 95)
    assert dominates(gpu_95, gpu_85, UseCaseProfile.AI_DATA_SCIENCE, BuildObjective.BALANCED)


def test_cpu_perf_dominance_respects_balance_penalty() -> None:
    spec = get_profile_spec(PROFILE)
    cpu_60, cpu_90 = _cpu("CPU 60", 60), _cpu("CPU 90", 90)
    # Dedicated GPU scored 60: CPU 90 widens the gap 0 -> 30 (penalty 2.0); BALANCED gains 0.2 * 30 = 6.
    assert dominates(cpu_90, cpu_60, PROFILE, BuildObjective.BALANCED, profile_spec=spec, partner_scores=[60])
    # Partner GPU 30: CPU 90 widens gap 30 -> 60 -> penalty 14 capped at 12; gain 6 < 12.
    assert not dominates(cpu_90, cpu_60, PROFILE, BuildObjective.BALANCED, profile_spec=spec, partner_scores=[30])


def test_cpu_igpu_pair_is_checked_against_its_own_cpu() -> None:
    spec = get_profile_spec(PROFILE)
    weak = _cpu("CPU iGPU 40", 40, has_integrated_graphics=True, integrated_graphics_score=40)
    strong = _cpu("CPU iGPU 95", 95, has_integrated_graphics=True, integrated_graphics_score=40)
    # iGPU 40 pairs with CPU 40 (gap 0) or CPU 95 (gap 55 -> penalty capped at 12); BALANCED gain 0.2 * 55 = 11.
    assert not dominates(strong, weak, PROFILE, BuildObjective.BALANCED, profile_spec=spec, partner_scores=[])


def test_ram_dimm_type_must_match() -> None:
    udimm = ComponentSpec(name="UDIMM", category=C.RAM, price=1_000_000, ram_type="DDR5",
                          capacity_gb=32, performance_score=70, extra_specs={"dimm_type": "UDIMM"})
    sodimm = ComponentSpec(name="SODIMM", category=C.RAM, price=1_500_000, ram_type="DDR5",
                           capacity_gb=32, performance_score=80, extra_specs={"dimm_type": "SO-DIMM"})
    assert not dominates(udimm, sodimm, PROFILE, BuildObjective.BALANCED)


def test_ram_unknown_kit_modules_cannot_be_replaced_by_known_larger_kit() -> None:
    unknown_kit = ComponentSpec(name="Unknown kit", category=C.RAM, price=1_500_000, ram_type="DDR5",
                                capacity_gb=32, performance_score=70)
    four_stick = ComponentSpec(name="4 sticks", category=C.RAM, price=1_000_000, ram_type="DDR5",
                               capacity_gb=32, performance_score=80, extra_specs={"kit_modules": 4})
    assert not dominates(four_stick, unknown_kit, PROFILE, BuildObjective.BALANCED)


def test_cpu_must_keep_registered_ecc_support() -> None:
    ecc = _cpu("ECC CPU", 70, price=5_000_000, supported_dimm_types=["RDIMM", "UDIMM"])
    plain = _cpu("Plain CPU", 80, price=4_000_000, supported_dimm_types=["UDIMM"])
    assert not dominates(plain, ecc, PROFILE, BuildObjective.PERFORMANCE,
                         partner_scores=[70])


def test_cooler_with_unbounded_tdp_cannot_be_dominated_by_rated_cooler() -> None:
    unrated = ComponentSpec(name="Unrated", category=C.COOLER, price=900_000, cooler_height_mm=150,
                            performance_score=70, supported_sockets=["AM5"])
    rated = ComponentSpec(name="Rated 65W", category=C.COOLER, price=800_000, cooler_height_mm=140,
                          performance_score=80, tdp_watts=65, supported_sockets=["AM5"])
    assert not dominates(rated, unrated, PROFILE, BuildObjective.BALANCED)
