"""Real-catalog-shape regression suite for PC build optimization, compiler, and ReAct loop.

Uses ComponentSpec fixtures matching production catalog_seed.json (no performance_score,
no psu_tier, no integrated_graphics_power_watts, AIB GPU brands, real efficiency_rating,
cpu_vendor, gpu_chip, and core_count) so production regressions are caught offline.
"""

from datetime import UTC, datetime
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage
from test_native_tool_batches import Budget, Catalog, Provider, context

from ai_service.application.ports.hardware import ComponentCategory, ComponentSpec
from ai_service.capabilities.assistant.provenance import CatalogRowV1
from ai_service.capabilities.assistant.react.contracts import (
    CompletionRequirement,
    ReactLimits,
    ToolCall,
    ToolName,
)
from ai_service.capabilities.assistant.react.control_actions import normalize_control
from ai_service.capabilities.assistant.react.tools import ToolDispatcher
from ai_service.capabilities.assistant.requirements.build import (
    optimize_requirements,
    verify_receipt,
)
from ai_service.capabilities.assistant.requirements.compiler import compile_requirements
from ai_service.capabilities.assistant.requirements.contracts import (
    CanonicalRequirementState,
    Evidence,
    QuantityValue,
    Requirement,
    TextValue,
)
from ai_service.capabilities.assistant.requirements.merge import merge_requirements
from ai_service.capabilities.assistant.requirements.resolver import resolve_draft
from ai_service.capabilities.pc_builder.application.service import (
    PCBuildApplicationService,
)
from ai_service.capabilities.pc_builder.schemas import UseCaseProfile
from ai_service.infrastructure.commerce.hardware_catalog import (
    BackendRequirementCatalog,
    HardwareCatalogMapping,
    HardwareDetail,
)
from ai_service.infrastructure.graph.flexible import build_flexible_graph
from ai_service.infrastructure.providers.react_model import NativeFlexibleModel


def _row(spec: ComponentSpec, *, sku: str) -> CatalogRowV1:
    return CatalogRowV1(
        variant_id=spec.id,
        sku=sku,
        product_status="ACTIVE",
        variant_status="ACTIVE",
        quantity=5,
        component=spec,
        retrieved_at=datetime.now(UTC),
        evidence_refs=[f"catalog:variant:{spec.id}:test"],
    )


def _real_catalog_rows() -> list[CatalogRowV1]:
    """Catalog shaped like catalog_seed.json: real physical specs, NO synthetic scores."""
    specs = [
        # CPUs — note NO performance_score and NO integrated_graphics_power_watts!
        ComponentSpec(
            id=uuid4(),
            name="CPU Intel Core i3-10105F",
            category=ComponentCategory.CPU,
            price=1_699_000,
            brand="Intel",
            socket="LGA1200",
            tdp_watts=65,
            has_integrated_graphics=False,
            extra_specs={"core_count": 4, "cpu_vendor": "Intel"},
        ),
        ComponentSpec(
            id=uuid4(),
            name="CPU Intel Core i3-12100",
            category=ComponentCategory.CPU,
            price=2_700_000,
            brand="Intel",
            socket="LGA1700",
            tdp_watts=60,
            has_integrated_graphics=True,
            extra_specs={"core_count": 4, "cpu_vendor": "Intel"},
        ),
        ComponentSpec(
            id=uuid4(),
            name="CPU Intel Core i5-14400",
            category=ComponentCategory.CPU,
            price=5_900_000,
            brand="Intel",
            socket="LGA1700",
            tdp_watts=65,
            has_integrated_graphics=True,
            extra_specs={"core_count": 10, "cpu_vendor": "Intel"},
        ),
        ComponentSpec(
            id=uuid4(),
            name="CPU AMD Ryzen 5 7600",
            category=ComponentCategory.CPU,
            price=4_900_000,
            brand="AMD",
            socket="AM5",
            tdp_watts=65,
            has_integrated_graphics=True,
            extra_specs={"core_count": 6, "cpu_vendor": "AMD"},
        ),
        ComponentSpec(
            id=uuid4(),
            name="CPU Intel Core i5-14600K",
            category=ComponentCategory.CPU,
            price=6_990_000,
            brand="Intel",
            socket="LGA1700",
            tdp_watts=125,
            has_integrated_graphics=True,
            extra_specs={"core_count": 14, "cpu_vendor": "Intel"},
        ),
        # Mainboards
        ComponentSpec(
            id=uuid4(),
            name="Mainboard H510M DDR4",
            category=ComponentCategory.MAINBOARD,
            price=1_450_000,
            brand="ASUS",
            socket="LGA1200",
            ram_type="DDR4",
            ram_slots=2,
            form_factor="Micro-ATX",
            extra_specs={"m2_slots": 1},
        ),
        ComponentSpec(
            id=uuid4(),
            name="Mainboard H610M DDR4",
            category=ComponentCategory.MAINBOARD,
            price=1_900_000,
            brand="Gigabyte",
            socket="LGA1700",
            ram_type="DDR4",
            ram_slots=2,
            form_factor="Micro-ATX",
            extra_specs={"m2_slots": 1},
        ),
        ComponentSpec(
            id=uuid4(),
            name="Mainboard B760M DDR4 4-Slot",
            category=ComponentCategory.MAINBOARD,
            price=2_900_000,
            brand="MSI",
            socket="LGA1700",
            ram_type="DDR4",
            ram_slots=4,
            form_factor="Micro-ATX",
            extra_specs={"m2_slots": 2},
        ),
        ComponentSpec(
            id=uuid4(),
            name="Mainboard B650M AM5 DDR5",
            category=ComponentCategory.MAINBOARD,
            price=3_600_000,
            brand="MSI",
            socket="AM5",
            ram_type="DDR5",
            ram_slots=4,
            form_factor="Micro-ATX",
            extra_specs={"m2_slots": 2},
        ),
        # RAM
        ComponentSpec(
            id=uuid4(),
            name="RAM TeamGroup 8GB DDR4 3200",
            category=ComponentCategory.RAM,
            price=550_000,
            brand="TeamGroup",
            ram_type="DDR4",
            capacity_gb=8,
            extra_specs={"kit_modules": 1},
        ),
        ComponentSpec(
            id=uuid4(),
            name="RAM Kingston 16GB DDR4 3200",
            category=ComponentCategory.RAM,
            price=1_100_000,
            brand="Kingston",
            ram_type="DDR4",
            capacity_gb=16,
            extra_specs={"kit_modules": 2},
        ),
        ComponentSpec(
            id=uuid4(),
            name="RAM Corsair 32GB DDR4 3200",
            category=ComponentCategory.RAM,
            price=2_200_000,
            brand="Corsair",
            ram_type="DDR4",
            capacity_gb=32,
            extra_specs={"kit_modules": 2},
        ),
        ComponentSpec(
            id=uuid4(),
            name="RAM G.Skill 64GB DDR4 3200",
            category=ComponentCategory.RAM,
            price=4_300_000,
            brand="G.Skill",
            ram_type="DDR4",
            capacity_gb=64,
            extra_specs={"kit_modules": 2},
        ),
        ComponentSpec(
            id=uuid4(),
            name="RAM Kingston 32GB DDR5 5600",
            category=ComponentCategory.RAM,
            price=2_700_000,
            brand="Kingston",
            ram_type="DDR5",
            capacity_gb=32,
            extra_specs={"kit_modules": 2},
        ),
        # GPUs — AIB partner brands (MSI, Sapphire, ZOTAC, Colorful), NO "NVIDIA" brand!
        ComponentSpec(
            id=uuid4(),
            name="VGA MSI GTX 1050Ti 4GT OCV1",
            category=ComponentCategory.GPU,
            price=4_899_000,
            brand="MSI",
            tdp_watts=75,
            vram_gb=4,
            gpu_length_mm=215,
            extra_specs={"gpu_chip": "GTX 1050 Ti"},
        ),
        ComponentSpec(
            id=uuid4(),
            name="VGA ZOTAC GeForce RTX 3060 12GB Twin Edge",
            category=ComponentCategory.GPU,
            price=7_500_000,
            brand="ZOTAC",
            tdp_watts=170,
            vram_gb=12,
            gpu_length_mm=224,
            extra_specs={"gpu_chip": "RTX 3060"},
        ),
        ComponentSpec(
            id=uuid4(),
            name="VGA Sapphire Pulse RX 7700 XT 12GB",
            category=ComponentCategory.GPU,
            price=9_900_000,
            brand="Sapphire",
            tdp_watts=245,
            vram_gb=12,
            gpu_length_mm=280,
            extra_specs={"gpu_chip": "RX 7700 XT"},
        ),
        ComponentSpec(
            id=uuid4(),
            name="VGA Colorful iGame RTX 5060 Ti Ultra W OC 16GB",
            category=ComponentCategory.GPU,
            price=18_990_000,
            brand="Colorful",
            tdp_watts=180,
            vram_gb=16,
            gpu_length_mm=300,
            extra_specs={"gpu_chip": "RTX 5060 Ti"},
        ),
        # Storage
        ComponentSpec(
            id=uuid4(),
            name="SSD VSP 256GB SATA",
            category=ComponentCategory.STORAGE,
            price=600_000,
            brand="VSP",
            capacity_gb=256,
            extra_specs={"interface": "SATA", "storage_media": "SSD"},
        ),
        ComponentSpec(
            id=uuid4(),
            name="SSD Kingston NV2 500GB NVMe",
            category=ComponentCategory.STORAGE,
            price=1_000_000,
            brand="Kingston",
            capacity_gb=500,
            extra_specs={"interface": "NVMe", "storage_media": "SSD"},
        ),
        ComponentSpec(
            id=uuid4(),
            name="SSD Samsung 990 EVO 1TB NVMe",
            category=ComponentCategory.STORAGE,
            price=2_100_000,
            brand="Samsung",
            capacity_gb=1000,
            extra_specs={"interface": "NVMe", "storage_media": "SSD"},
        ),
        ComponentSpec(
            id=uuid4(),
            name="SSD Samsung 990 Pro 2TB NVMe",
            category=ComponentCategory.STORAGE,
            price=4_200_000,
            brand="Samsung",
            capacity_gb=2000,
            extra_specs={"interface": "NVMe", "storage_media": "SSD"},
        ),
        # PSUs — NO psu_tier, only real efficiency_rating!
        ComponentSpec(
            id=uuid4(),
            name="PSU Gamdias 550W White",
            category=ComponentCategory.PSU,
            price=640_000,
            brand="Gamdias",
            wattage=550,
            efficiency_rating="white",
        ),
        ComponentSpec(
            id=uuid4(),
            name="PSU MSI MAG A650BN 650W Bronze",
            category=ComponentCategory.PSU,
            price=1_350_000,
            brand="MSI",
            wattage=650,
            efficiency_rating="bronze",
        ),
        ComponentSpec(
            id=uuid4(),
            name="PSU Asus ROG Strix 750W Gold",
            category=ComponentCategory.PSU,
            price=2_900_000,
            brand="ASUS",
            wattage=750,
            efficiency_rating="gold",
        ),
        # Case & Cooler
        ComponentSpec(
            id=uuid4(),
            name="Case Xigmatek Mid Tower",
            category=ComponentCategory.CASE,
            price=700_000,
            brand="Xigmatek",
            form_factor="Micro-ATX",
            supported_form_factors=["Micro-ATX", "ATX", "Mini-ITX"],
            max_gpu_length_mm=340,
            max_cooler_height_mm=165,
            extra_specs={"max_radiator_mm": 240},
        ),
        ComponentSpec(
            id=uuid4(),
            name="Cooler ID-COOLING SE-214-XT",
            category=ComponentCategory.COOLER,
            price=450_000,
            brand="ID-COOLING",
            cooler_height_mm=150,
            tdp_watts=180,
            supported_sockets=["LGA1200", "LGA1700", "AM4", "AM5"],
        ),
    ]
    return [_row(spec, sku=f"SKU-{idx:03d}") for idx, spec in enumerate(specs, 1)]


def _req(
    subject: str,
    predicate: str,
    value: QuantityValue | TextValue,
    *,
    operator: str = "EQ",
    strength: str = "HARD",
) -> Requirement:
    return Requirement(
        id=uuid4(),
        subject=subject,
        predicate=predicate,
        operator=operator,
        value=value,
        strength=strength,
        evidence=Evidence(message_id=uuid4(), start=0, end=4, quote="test"),
    )


def _state(
    budget: int,
    profile: UseCaseProfile,
    *extra_reqs: Requirement,
) -> CanonicalRequirementState:
    g_budget = _req(
        "SETUP",
        "budget",
        QuantityValue(amount=budget, unit="VND"),
        operator="LTE",
    )
    g_use = _req("WORKLOAD", "use_case", TextValue(text=profile.value))
    return CanonicalRequirementState(
        goals={g_budget.id: g_budget, g_use.id: g_use},
        requirements={r.id: r for r in extra_reqs},
    )


def test_real_catalog_office_10m_and_software_dev_24m_use_igpu_and_verify():
    catalog = _real_catalog_rows()
    service = PCBuildApplicationService()

    # SC-084: 10M OFFICE_BUDGET succeeds with synthetic iGPU (0 VND) despite missing integrated_graphics_power_watts
    office_state = _state(10_000_000, UseCaseProfile.OFFICE_BUDGET)
    office_receipt = optimize_requirements(office_state, catalog, service)
    assert office_receipt.outcome == "BUILT"
    assert office_receipt.build is not None
    assert office_receipt.build.ranking_status == "UNRANKED"
    assert office_receipt.build.parts[ComponentCategory.GPU].is_integrated is True
    assert office_receipt.build.spending_prices[ComponentCategory.GPU] == 0
    assert office_receipt.build.total_price <= 10_000_000
    assert verify_receipt(office_state, office_receipt, catalog).hard_satisfied

    # SC-082: 24M SOFTWARE_DEV prefers iGPU + multi-core CPU + high RAM instead of wasting 4.9M on GTX 1050Ti
    dev_state = _state(24_000_000, UseCaseProfile.SOFTWARE_DEV)
    dev_receipt = optimize_requirements(dev_state, catalog, service)
    assert dev_receipt.outcome == "BUILT"
    assert dev_receipt.build is not None
    assert dev_receipt.build.parts[ComponentCategory.GPU].is_integrated is True
    assert dev_receipt.build.parts[ComponentCategory.RAM].capacity_gb >= 32
    assert verify_receipt(dev_state, dev_receipt, catalog).hard_satisfied


def test_real_catalog_gaming_18m_and_ai_58m_avoid_cheapest_unranked_trap():
    catalog = _real_catalog_rows()
    service = PCBuildApplicationService()

    # SC-073: 18M GAMING_1080P chooses discrete GPU (RTX 3060) + >=16GB RAM, not 12.6M i3 + 1050Ti + 8GB
    gaming_state = _state(18_000_000, UseCaseProfile.GAMING_1080P)
    gaming_receipt = optimize_requirements(gaming_state, catalog, service)
    assert gaming_receipt.outcome == "BUILT"
    assert gaming_receipt.build is not None
    assert gaming_receipt.build.ranking_status == "UNRANKED"
    assert gaming_receipt.build.parts[ComponentCategory.GPU].is_integrated is False
    assert gaming_receipt.build.parts[ComponentCategory.GPU].vram_gb >= 12
    assert gaming_receipt.build.parts[ComponentCategory.RAM].capacity_gb >= 16
    assert verify_receipt(gaming_state, gaming_receipt, catalog).hard_satisfied

    # Deterministic regardless of catalog order
    reversed_receipt = optimize_requirements(gaming_state, list(reversed(catalog)), service)
    assert reversed_receipt.build == gaming_receipt.build

    # SC-081: 58M AI_DATA_SCIENCE picks high-VRAM NVIDIA GPU + >=32GB RAM + >=1TB SSD
    ai_state = _state(58_000_000, UseCaseProfile.AI_DATA_SCIENCE)
    ai_receipt = optimize_requirements(ai_state, catalog, service)
    assert ai_receipt.outcome == "BUILT"
    assert ai_receipt.build is not None
    assert "RTX 5060 Ti" in ai_receipt.build.parts[ComponentCategory.GPU].name
    assert ai_receipt.build.parts[ComponentCategory.RAM].capacity_gb >= 32
    assert ai_receipt.build.parts[ComponentCategory.STORAGE].capacity_gb >= 1000
    assert verify_receipt(ai_state, ai_receipt, catalog).hard_satisfied


def test_real_catalog_gpu_vendor_hard_lock_and_exclusion():
    catalog = _real_catalog_rows()
    service = PCBuildApplicationService()

    # SC-101: "NVIDIA GeForce" hard lock matches AIB NVIDIA cards (ZOTAC/Colorful/MSI) instead of pool_gpu=0
    nvidia_lock = _req("GPU", "brand", TextValue(text="NVIDIA GeForce"), operator="EQ")
    nvidia_state = _state(25_000_000, UseCaseProfile.GAMING_1080P, nvidia_lock)
    nvidia_receipt = optimize_requirements(nvidia_state, catalog, service)
    assert nvidia_receipt.outcome == "BUILT"
    assert nvidia_receipt.build is not None
    assert "RX 7700" not in nvidia_receipt.build.parts[ComponentCategory.GPU].name
    assert verify_receipt(nvidia_state, nvidia_receipt, catalog).hard_satisfied

    # Symmetric NEQ: excluding NVIDIA selects AMD Radeon card (Sapphire RX 7700 XT)
    no_nvidia = _req("GPU", "brand", TextValue(text="NVIDIA"), operator="NEQ")
    amd_state = _state(25_000_000, UseCaseProfile.GAMING_1080P, no_nvidia)
    amd_receipt = optimize_requirements(amd_state, catalog, service)
    assert amd_receipt.outcome == "BUILT"
    assert amd_receipt.build is not None
    assert "RX 7700 XT" in amd_receipt.build.parts[ComponentCategory.GPU].name
    assert verify_receipt(amd_state, amd_receipt, catalog).hard_satisfied


def test_sc109_budget_eq_cpu_model_eq_and_repeated_quote_in_message():
    catalog = _real_catalog_rows()
    service = PCBuildApplicationService()

    # Repeated "28 triệu" + default EQ operator on budget + HARD CPU.model EQ "Ryzen 5 7600"
    msg = "Build giúp mình bộ PC 28 triệu chơi game, ngân sách 28 triệu, giữ cố định CPU AMD Ryzen 5 7600 của shop."
    call = ToolCall(
        call_id="p1",
        name="propose_requirements",
        arguments={
            "items": [
                {
                    "subject": "SETUP",
                    "predicate": "budget",
                    "value": 28_000_000,
                    "unit": "VND",
                    "operator": "EQ",
                    "quote": "28 triệu",
                },
                {
                    "subject": "WORKLOAD",
                    "predicate": "use_case",
                    "value": "GAMING_1080P",
                    "quote": "chơi game",
                },
                {
                    "subject": "CPU",
                    "predicate": "model",
                    "value": "Ryzen 5 7600",
                    "operator": "EQ",
                    "quote": "Ryzen 5 7600",
                },
            ]
        },
    )
    decision = normalize_control(call, [], msg, context())
    draft = decision.action.draft
    assert draft.items[0].operator == "LTE"

    msg_id = uuid4()
    resolved = resolve_draft(
        draft,
        message_id=msg_id,
        message=msg,
        state=CanonicalRequirementState(),
        catalog=catalog,
    )
    assert resolved.patch is not None
    merged = merge_requirements(CanonicalRequirementState(), resolved.patch, {msg_id: msg})
    receipt = optimize_requirements(merged, catalog, service)
    assert receipt.outcome == "BUILT"
    assert receipt.build is not None
    assert "Ryzen 5 7600" in receipt.build.parts[ComponentCategory.CPU].name
    assert receipt.build.total_price <= 28_000_000
    assert verify_receipt(merged, receipt, catalog).hard_satisfied


def test_sc106_owned_resource_binds_automatically_and_unlisted_part_pauses():
    catalog = _real_catalog_rows()
    service = PCBuildApplicationService()

    # 1. In-catalog owned GPU via single RESOURCE item auto-binds use_resource & costs 0 VND
    msg_in = "Mình có sẵn VGA ZOTAC GeForce RTX 3060 12GB Twin Edge, còn 12 triệu mua 7 món còn lại chơi game."
    call_in = ToolCall(
        call_id="r1",
        name="propose_requirements",
        arguments={
            "items": [
                {
                    "target": "RESOURCE",
                    "subject": "GPU",
                    "predicate": "use_resource",
                    "value": "VGA ZOTAC GeForce RTX 3060 12GB Twin Edge",
                    "quote": "VGA ZOTAC GeForce RTX 3060 12GB Twin Edge",
                },
                {
                    "subject": "SETUP",
                    "predicate": "budget",
                    "value": 12_000_000,
                    "unit": "VND",
                    "operator": "LTE",
                    "quote": "12 triệu",
                },
                {
                    "subject": "WORKLOAD",
                    "predicate": "use_case",
                    "value": "GAMING_1080P",
                    "quote": "chơi game",
                },
            ]
        },
    )
    dec_in = normalize_control(call_in, [], msg_in, context())
    msg_id = uuid4()
    res_in = resolve_draft(
        dec_in.action.draft,
        message_id=msg_id,
        message=msg_in,
        state=CanonicalRequirementState(),
        catalog=catalog,
    )
    assert res_in.patch is not None
    merged = merge_requirements(CanonicalRequirementState(), res_in.patch, {msg_id: msg_in})
    compiled = compile_requirements(merged, catalog)
    assert compiled.ready
    assert len(compiled.optimizer_input.constraints.owned_parts) == 1
    receipt = optimize_requirements(merged, catalog, service)
    assert receipt.outcome == "BUILT"
    assert receipt.build is not None
    assert "RTX 3060" in receipt.build.parts[ComponentCategory.GPU].name
    assert receipt.build.spending_prices[ComponentCategory.GPU] == 0
    assert receipt.build.total_price <= 12_000_000
    assert verify_receipt(merged, receipt, catalog).hard_satisfied

    # 2. Out-of-catalog owned GPU (RTX 3070 not sold by shop) pauses cleanly with VARIANT_NOT_FOUND
    msg_out = "Mình có sẵn RTX 3070 ở nhà, còn 18 triệu mua 7 món còn lại."
    call_out = ToolCall(
        call_id="r2",
        name="propose_requirements",
        arguments={
            "items": [
                {
                    "target": "RESOURCE",
                    "subject": "GPU",
                    "predicate": "use_resource",
                    "value": "RTX 3070",
                    "quote": "RTX 3070",
                },
                {
                    "subject": "SETUP",
                    "predicate": "budget",
                    "value": 18_000_000,
                    "unit": "VND",
                    "operator": "LTE",
                    "quote": "18 triệu",
                },
            ]
        },
    )
    dec_out = normalize_control(call_out, [], msg_out, context())
    res_out = resolve_draft(
        dec_out.action.draft,
        message_id=uuid4(),
        message=msg_out,
        state=CanonicalRequirementState(),
        catalog=catalog,
    )
    assert res_out.patch is None
    assert any(p.reason == "VARIANT_NOT_FOUND" for p in res_out.pending)


def test_hardware_catalog_lifts_real_vendor_and_chip_specs():
    mapper = BackendRequirementCatalog(
        client=None,  # type: ignore[arg-type]
        base_url="http://catalog.test",
        attempts=None,  # type: ignore[arg-type]
        mapping=HardwareCatalogMapping(),
    )
    gpu_id = uuid4()
    variant_id = uuid4()
    detail = HardwareDetail.model_validate(
        {
            "id": str(gpu_id),
            "name": "MSI RTX 3060 VENTUS 2X OC 12GB",
            "status": "ACTIVE",
            "categoryId": str(uuid4()),
            "hardwareType": "GPU",
            "brandName": "MSI",
            "specifications": {
                "gpu_chip": "RTX 3060",
                "vram_gb": 12,
                "tdp_watts": 170,
                "gpu_length_mm": 235,
            },
            "variants": [
                {
                    "id": str(variant_id),
                    "productId": str(gpu_id),
                    "sku": "GPU-3060",
                    "price": 7_500_000,
                    "quantity": 3,
                    "status": "ACTIVE",
                }
            ],
        }
    )
    rows = mapper._map(detail)
    assert len(rows) == 1
    assert rows[0].component.extra_specs["gpu_chip"] == "RTX 3060"
    assert rows[0].component.vram_gb == 12


@pytest.mark.asyncio
async def test_parallel_batch_tool_budget_overflow_repairs_to_synthesis_instead_of_crashing():
    products, provider = Catalog(), Provider(AIMessage(content=""))
    calls_seen = []

    async def invoke(messages):
        calls_seen.append(messages)
        if len(calls_seen) == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {"id": "c1", "name": "search_catalog", "args": {"query": "GPU"}}
                ],
            )
        if len(calls_seen) == 2:
            # Overflow remaining budget (1 + 2 = 3 > max_tool_calls=2) when evidence already exists
            return AIMessage(
                content="",
                tool_calls=[
                    {"id": "c2", "name": "search_catalog", "args": {"query": "CPU"}},
                    {"id": "c3", "name": "search_catalog", "args": {"query": "RAM"}},
                ],
            )
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "sub",
                    "name": "submit_result",
                    "args": {
                        "results": [
                            {
                                "explanation": "Đây là mẫu GPU phù hợp trong shop.",
                                "refs": [products.product.evidence_ref],
                            }
                        ]
                    },
                }
            ],
        )

    provider.model.ainvoke = invoke
    graph = build_flexible_graph(
        NativeFlexibleModel(provider),
        ToolDispatcher(products, PCBuildApplicationService()),
        context(),
        [CompletionRequirement(kind="ANSWER")],
        Budget(),
        conversation_revision=0,
        limits=ReactLimits(max_tool_calls=2),
    )
    result = await graph.ainvoke({"message": "Tìm GPU giúp mình"})
    assert result["phase"] == "READY_TO_PUBLISH"
    assert products.calls == 1


@pytest.mark.asyncio
async def test_pure_build_turn_locks_exposed_tools_after_build_succeeds():
    catalog = _real_catalog_rows()
    products, provider = Catalog(), Provider(
        AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "sub",
                    "name": "submit_result",
                    "args": {
                        "results": [
                            {
                                "explanation": "Cấu hình văn phòng 10 triệu dùng iGPU tiết kiệm.",
                                "calls": ["build"],
                            }
                        ]
                    },
                }
            ],
        )
    )
    trusted = context().model_copy(
        update={
            "requirements": _state(10_000_000, UseCaseProfile.OFFICE_BUDGET),
            "catalog": catalog,
            "catalog_ready": True,
        }
    )
    graph = build_flexible_graph(
        NativeFlexibleModel(provider),
        ToolDispatcher(products, PCBuildApplicationService()),
        trusted,
        [CompletionRequirement(kind="BUILD", constraints_revision=0)],
        Budget(),
        conversation_revision=0,
    )
    result = await graph.ainvoke({"message": "Build PC văn phòng 10 triệu"})
    assert result["phase"] == "READY_TO_PUBLISH"
    bound_names = {tool["name"] for tool in provider.model.tools}
    assert ToolName.SEARCH_CATALOG.value not in bound_names
    assert ToolName.RESEARCH_PC_BUILD.value in bound_names
