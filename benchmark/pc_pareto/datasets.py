"""Deterministic datasets for the Pareto pruning benchmark.

Everything is generated from fixed seeds, so every number in the report is reproducible.
Three families:
  * ``random_catalog``       seeded synthetic catalogs small enough for exhaustive search,
                             with modes that stress one interaction at a time (edge cases);
  * ``penalty_catalog``      the CPU-GPU balance-penalty counterexample family;
  * ``real_catalog`` / ``real_subsample``  the repository's real catalog snapshot
                             (prices and specifications are real; see ``proxy_scores``).
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import UUID, uuid5

from ai_service.application.ports.hardware import ComponentCategory as C
from ai_service.application.ports.hardware import ComponentSpec
from ai_service.capabilities.pc_builder.schemas import (
    ConstraintSource,
    ConstraintValue,
    OwnedComponent,
    PCBuildConstraints,
    UseCaseProfile,
)

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = ROOT / "benchmark" / "fixtures" / "catalog_snapshot.json"
_NS = UUID("6f0c3b7e-0d3a-4d6e-9d57-3c1b3f1a9a10")

EDGE_MODES = ("default", "socket_mix", "ram_edge", "psu_tight", "size_edge")


def _round(value: float, step: int = 10_000) -> int:
    return max(step, round(value / step) * step)


def _id(seed: int, tag: str) -> UUID:
    return uuid5(_NS, f"{seed}:{tag}")


# --------------------------------------------------------------------------------------
# Synthetic catalogs
# --------------------------------------------------------------------------------------
def random_catalog(seed: int, mode: str = "default") -> list[ComponentSpec]:
    """Seeded catalog with correlated price/performance plus noise (so some parts are dominated)."""
    rng = random.Random(seed)
    sockets = ["AM5", "LGA1700", "AM4"] if mode == "socket_mix" else rng.sample(["AM5", "LGA1700", "AM4"], 2)
    ddr_for = {"AM5": ["DDR5"], "AM4": ["DDR4"], "LGA1700": ["DDR4", "DDR5"]}
    parts: list[ComponentSpec] = []

    for i in range(rng.randint(3, 5)):
        perf = round(rng.uniform(35, 98), 1)
        tdp = rng.choice([65, 65, 88, 105, 125, 170])
        has_igpu = rng.random() < 0.4
        stock = rng.random() < 0.45
        parts.append(ComponentSpec(
            id=_id(seed, f"cpu{i}"), name=f"CPU-{seed}-{i}", category=C.CPU,
            price=_round(perf * 100_000 * rng.uniform(0.6, 1.5)), socket=rng.choice(sockets),
            tdp_watts=tdp, performance_score=perf, brand=rng.choice(["AMD", "Intel"]),
            core_count=rng.choice([4, 6, 8, 12, 16]),
            has_integrated_graphics=has_igpu,
            integrated_graphics_score=round(rng.uniform(8, 40), 1) if has_igpu else None,
            integrated_graphics_power_watts=rng.choice([0, 10, 15]) if has_igpu else None,
            includes_stock_cooler=stock,
            stock_cooler_height_mm=rng.choice([45, 55, 70]) if stock else None,
            stock_cooler_tdp_watts=tdp + rng.choice([0, 0, 25, -20]) if stock else None,
            stock_cooler_score=round(rng.uniform(30, 55), 1) if stock else None,
            supported_dimm_types=["UDIMM"] if (mode == "ram_edge" and rng.random() < 0.3) else [],
        ))

    for i in range(rng.randint(3, 5)):
        perf = round(rng.uniform(25, 98), 1)
        brand = rng.choice(["NVIDIA", "AMD", "Intel"])
        parts.append(ComponentSpec(
            id=_id(seed, f"gpu{i}"), name=f"{'GeForce RTX' if brand == 'NVIDIA' else brand} GPU-{seed}-{i}",
            category=C.GPU, price=_round(perf * 160_000 * rng.uniform(0.6, 1.5)),
            tdp_watts=int(75 + perf * 2.6 * rng.uniform(0.8, 1.2)),
            gpu_length_mm=rng.choice([180, 210, 250, 280, 310, 340]),
            vram_gb=rng.choice([4, 8, 8, 12, 16, 24]), performance_score=perf, brand=brand,
        ))

    for i in range(rng.randint(3, 4)):
        socket = rng.choice(sockets)
        parts.append(ComponentSpec(
            id=_id(seed, f"mb{i}"), name=f"MB-{seed}-{i}", category=C.MAINBOARD,
            price=_round(rng.uniform(1_500_000, 6_000_000)), socket=socket,
            ram_type=rng.choice(ddr_for[socket]),
            form_factor=rng.choice(["ATX", "Micro-ATX", "Mini-ITX"]),
            ram_slots=rng.choice([2, 2, 4]) if mode == "ram_edge" else rng.choice([2, 4, 4]),
            m2_slots=rng.choice([0, 1, 2]),
            supported_dimm_types=rng.choice([["UDIMM"], ["UDIMM", "RDIMM"], []]) if mode == "ram_edge" else [],
        ))

    for i in range(rng.randint(2, 4)):
        capacity = rng.choice([8, 16, 32, 64])
        dimm = rng.choice([None, "UDIMM", "SO-DIMM", "RDIMM"]) if mode == "ram_edge" else None
        parts.append(ComponentSpec(
            id=_id(seed, f"ram{i}"), name=f"RAM-{seed}-{i}", category=C.RAM,
            price=_round(capacity * rng.uniform(35_000, 90_000)),
            ram_type=rng.choice(["DDR4", "DDR5"]), capacity_gb=capacity,
            performance_score=round(rng.uniform(55, 95), 1),
            kit_modules=rng.choice([None, 1, 2, 2, 4]) if mode == "ram_edge" else rng.choice([None, 2, 2]),
            dimm_type=dimm,
        ))

    for i in range(rng.randint(2, 3)):
        gpu_len = rng.choice([200, 240, 280, 320, 360]) if mode == "size_edge" else rng.choice([245, 330, 365, 400])
        supported = rng.choice([["ATX", "Micro-ATX", "Mini-ITX"], ["Micro-ATX", "Mini-ITX"], ["ATX", "Micro-ATX"], ["Mini-ITX"]])
        parts.append(ComponentSpec(
            id=_id(seed, f"case{i}"), name=f"Case-{seed}-{i}", category=C.CASE,
            price=_round(rng.uniform(800_000, 3_000_000)), form_factor=supported[0],
            supported_form_factors=supported, max_gpu_length_mm=gpu_len,
            max_cooler_height_mm=rng.choice([150, 160, 165, 175, 185]),
            max_radiator_mm=rng.choice([0, 240, 360, None]),
        ))

    for i in range(rng.randint(2, 3)):
        aio = rng.random() < 0.3
        parts.append(ComponentSpec(
            id=_id(seed, f"cooler{i}"), name=f"Cooler-{seed}-{i}", category=C.COOLER,
            price=_round(rng.uniform(300_000, 3_500_000)), performance_score=round(rng.uniform(50, 95), 1),
            cooler_height_mm=None if aio else rng.choice([120, 148, 158, 165]),
            radiator_mm=rng.choice([240, 360]) if aio else None,
            tdp_watts=rng.choice([95, 150, 250, None]),
            supported_sockets=rng.sample(["AM5", "LGA1700", "AM4"], rng.randint(2, 3)),
        ))

    for i in range(rng.randint(2, 3)):
        capacity = rng.choice([256, 500, 1000, 2000])
        nvme = rng.random() < 0.7
        parts.append(ComponentSpec(
            id=_id(seed, f"ssd{i}"), name=f"SSD-{seed}-{i}", category=C.STORAGE,
            price=_round(capacity * rng.uniform(1_200, 2_600)), capacity_gb=capacity,
            performance_score=round(rng.uniform(55, 95), 1),
            interface="NVMe" if nvme else "SATA", form_factor="M.2" if nvme else "2.5",
        ))

    watt_choices = [450, 500, 550, 650] if mode == "psu_tight" else [450, 550, 650, 750, 850, 1000]
    for i in range(rng.randint(2, 4)):
        watts = rng.choice(watt_choices)
        parts.append(ComponentSpec(
            id=_id(seed, f"psu{i}"), name=f"PSU-{seed}-{i}", category=C.PSU,
            price=_round(watts * rng.uniform(1_400, 3_800)), wattage=watts,
            psu_tier=rng.choice(["A", "B", "C", "D"]), performance_score=round(rng.uniform(60, 95), 1),
        ))
    return parts


def penalty_catalog(seed: int) -> list[ComponentSpec]:
    """CPU-GPU balance family: few CPUs/GPUs with equal prices and scores straddling the gap threshold."""
    rng = random.Random(seed)
    cpu_perf = float(rng.randint(30, 80))
    low = min(100.0, cpu_perf + rng.randint(5, 30))
    high = min(100.0, low + rng.randint(5, 25))
    gpu_price = _round(rng.uniform(6_000_000, 12_000_000))
    parts = [
        ComponentSpec(id=_id(seed, "cpu"), name="CPU", category=C.CPU, price=_round(rng.uniform(3e6, 8e6)),
                      socket="AM5", tdp_watts=65, performance_score=cpu_perf, brand="AMD"),
        ComponentSpec(id=_id(seed, "cpu2"), name="CPU2", category=C.CPU, price=_round(rng.uniform(3e6, 8e6)),
                      socket="AM5", tdp_watts=65, performance_score=min(100.0, cpu_perf + rng.randint(5, 25)),
                      brand="AMD"),
    ]
    for tag, perf, delta in (("gpu-low", low, 0), ("gpu-high", high, rng.choice([0, 0, -200_000])),
                             ("gpu-mid", (low + high) / 2, rng.choice([0, 300_000]))):
        parts.append(ComponentSpec(
            id=_id(seed, tag), name=tag, category=C.GPU, price=gpu_price + delta, tdp_watts=200,
            gpu_length_mm=280, vram_gb=12, performance_score=perf, brand="NVIDIA"))
    parts += [
        ComponentSpec(id=_id(seed, "mb"), name="MB", category=C.MAINBOARD, price=2_000_000, socket="AM5",
                      ram_type="DDR5", form_factor="ATX", ram_slots=4, m2_slots=2),
        ComponentSpec(id=_id(seed, "ram"), name="RAM", category=C.RAM, price=1_500_000, ram_type="DDR5",
                      capacity_gb=32, performance_score=80),
        ComponentSpec(id=_id(seed, "case"), name="Case", category=C.CASE, price=1_100_000, form_factor="ATX",
                      supported_form_factors=["ATX"], max_gpu_length_mm=350, max_cooler_height_mm=165,
                      max_radiator_mm=240),
        ComponentSpec(id=_id(seed, "cooler"), name="Cooler", category=C.COOLER, price=450_000,
                      cooler_height_mm=148, performance_score=75, supported_sockets=["AM5"]),
        ComponentSpec(id=_id(seed, "ssd"), name="SSD", category=C.STORAGE, price=1_600_000, capacity_gb=1000,
                      performance_score=75, interface="NVMe"),
        ComponentSpec(id=_id(seed, "psu"), name="PSU", category=C.PSU, price=2_400_000, wattage=750,
                      psu_tier="A", performance_score=94),
    ]
    return parts


# --------------------------------------------------------------------------------------
# Constraints
# --------------------------------------------------------------------------------------
def make_constraints(
    profile: UseCaseProfile,
    budget: int,
    *,
    gpu_brand: str | None = None,
    gpu_brand_locked: bool = False,
    cpu_brand: str | None = None,
    cpu_brand_locked: bool = False,
    form_factor: str | None = None,
    form_factor_locked: bool = False,
    pinned: dict[C, UUID] | None = None,
    owned: list[OwnedComponent] | None = None,
    secondary: UseCaseProfile | None = None,
) -> PCBuildConstraints:
    def val(v: Any, locked: bool = False) -> ConstraintValue[Any]:
        return ConstraintValue[Any](value=v, source=ConstraintSource.USER, locked=locked)

    return PCBuildConstraints(
        target_budget_vnd=ConstraintValue[int](value=budget, source=ConstraintSource.USER, locked=True),
        use_case=ConstraintValue[UseCaseProfile](value=profile, source=ConstraintSource.USER),
        secondary_use_case=secondary,
        preferred_gpu_brand=val(gpu_brand, gpu_brand_locked),
        preferred_cpu_brand=val(cpu_brand, cpu_brand_locked),
        form_factor_preference=val(form_factor, form_factor_locked),
        pinned_parts=pinned or {},
        owned_parts=owned or [],
    )


def budgets_for(catalog: list[ComponentSpec], fractions: tuple[float, ...] = (0.3, 0.55)) -> list[int]:
    """Budgets spread between the cheapest and the most expensive complete selection (dataset-relative)."""
    low = sum(min(p.price for p in catalog if p.category == cat) for cat in C)
    high = sum(max(p.price for p in catalog if p.category == cat) for cat in C)
    return [_round(low + frac * (high - low), 100_000) for frac in fractions]


# --------------------------------------------------------------------------------------
# Real catalog
# --------------------------------------------------------------------------------------
_CATEGORY_MAP = {
    "CPU": C.CPU, "Mainboard": C.MAINBOARD, "RAM": C.RAM, "Card đồ họa": C.GPU,
    "Nguồn máy tính": C.PSU, "Vỏ case": C.CASE, "Tản nhiệt nước AIO": C.COOLER,
    "Tản nhiệt khí": C.COOLER, "Ổ cứng SSD": C.STORAGE, "Ổ cứng HDD": C.STORAGE,
}


def real_catalog() -> list[ComponentSpec]:
    """Active in-stock variants of the repository's catalog snapshot, mapped like the benchmark runtime."""
    rows: list[ComponentSpec] = []
    for source in json.loads(SNAPSHOT.read_text(encoding="utf-8")):
        category = _CATEGORY_MAP.get(source.get("category_name"))
        if source.get("product_status") != "ACTIVE" or category is None:
            continue
        for variant in source.get("variants") or []:
            if variant.get("status") != "ACTIVE" or (variant.get("quantity") or 0) <= 0 or (variant.get("price") or 0) <= 0:
                continue
            specs = dict(source.get("specifications") or {})
            rows.append(ComponentSpec.model_validate({
                **specs, "id": variant["variant_id"], "name": variant.get("model") or source["product_name"],
                "category": category, "price": variant["price"], "brand": source.get("brand_name"),
                "extra_specs": specs,
            }))
    return rows


def _percentile_scores(items: list[ComponentSpec], raw: Callable[[ComponentSpec], float | None]) -> dict[UUID, float]:
    scored = sorted(((raw(c), c.id) for c in items if raw(c) is not None and c.id is not None),
                    key=lambda pair: (pair[0], str(pair[1])))
    count = len(scored)
    return {cid: round(30.0 + 68.0 * (rank / max(1, count - 1)), 1) for rank, (_, cid) in enumerate(scored)}  # type: ignore[misc]


def proxy_scores(catalog: list[ComponentSpec]) -> list[ComponentSpec]:
    """Attach spec-derived percentile scores (30..98) because the production catalog stores no benchmark score.

    PROXY ONLY: CPU = cores x boost clock, GPU = VRAM-weighted boost clock x memory bus, RAM = speed,
    storage = read throughput. Prices and every compatibility spec are untouched real data. Components
    missing the raw spec keep ``performance_score=None`` (pruning then correctly refuses to prune them).
    """
    def num(c: ComponentSpec, key: str) -> float | None:
        value = c.extra_specs.get(key)
        return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None

    def cpu_raw(c: ComponentSpec) -> float | None:
        cores, clock = num(c, "cores"), num(c, "boost_clock_ghz")
        return cores * clock if cores is not None and clock is not None else None

    def gpu_raw(c: ComponentSpec) -> float | None:
        clock, bus, vram = num(c, "boost_clock_mhz"), num(c, "memory_bus_bit"), c.vram_gb
        return clock * bus * (vram or 1) ** 0.5 if clock is not None and bus is not None else None

    raws: dict[C, Callable[[ComponentSpec], float | None]] = {
        C.CPU: cpu_raw, C.GPU: gpu_raw,
        C.RAM: lambda c: num(c, "speed_mhz"), C.STORAGE: lambda c: num(c, "read_mbps"),
    }
    maps = {cat: _percentile_scores([c for c in catalog if c.category == cat], fn) for cat, fn in raws.items()}
    out: list[ComponentSpec] = []
    for comp in catalog:
        score = maps.get(comp.category, {}).get(comp.id) if comp.id is not None else None
        out.append(comp.model_copy(update={"performance_score": score}) if score is not None else comp)
    return out


def real_subsample(catalog: list[ComponentSpec], seed: int, sizes: dict[C, int] | None = None) -> list[ComponentSpec]:
    """Random sub-catalog of real parts small enough for exhaustive search; socket/DDR-biased so builds exist."""
    rng = random.Random(seed)
    sizes = sizes or {C.CPU: 4, C.MAINBOARD: 3, C.RAM: 3, C.GPU: 4, C.CASE: 3, C.COOLER: 3, C.STORAGE: 3, C.PSU: 3}
    by_cat = {cat: [c for c in catalog if c.category == cat] for cat in C}
    socket = rng.choice(sorted({c.socket for c in by_cat[C.CPU] if c.socket} & {c.socket for c in by_cat[C.MAINBOARD] if c.socket}))
    cpus = [c for c in by_cat[C.CPU] if c.socket == socket and c.tdp_watts is not None]
    mbs = [c for c in by_cat[C.MAINBOARD] if c.socket == socket]
    chosen = {C.CPU: rng.sample(cpus, min(sizes[C.CPU], len(cpus))),
              C.MAINBOARD: rng.sample(mbs, min(sizes[C.MAINBOARD], len(mbs)))}
    ddr = {m.ram_type for m in chosen[C.MAINBOARD]}
    rams = [c for c in by_cat[C.RAM] if c.ram_type in ddr] or by_cat[C.RAM]
    chosen[C.RAM] = rng.sample(rams, min(sizes[C.RAM], len(rams)))
    gpus = [c for c in by_cat[C.GPU] if c.tdp_watts is not None]
    chosen[C.GPU] = rng.sample(gpus, min(sizes[C.GPU], len(gpus)))
    for cat in (C.CASE, C.COOLER, C.STORAGE, C.PSU):
        pool = by_cat[cat]
        if cat == C.COOLER:
            pool = [c for c in pool if socket in [s.upper() for s in c.supported_sockets] or not c.supported_sockets] or pool
        chosen[cat] = rng.sample(pool, min(sizes[cat], len(pool)))
    return [c for cat in C for c in chosen[cat]]


@dataclass(frozen=True)
class Case:
    case_id: str
    family: str
    catalog: list[ComponentSpec]
    constraints: PCBuildConstraints
