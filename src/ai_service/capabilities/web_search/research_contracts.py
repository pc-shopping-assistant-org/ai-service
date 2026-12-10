"""Strict research requests. Names and conditions are search subjects, not facts."""

from enum import StrEnum
from typing import Annotated
from uuid import UUID

from pydantic import Field, StrictInt, model_validator

from ai_service.application.ports.hardware import ComponentCategory
from ai_service.capabilities.assistant.stateful_contracts import Contract, Text

DEFAULT_RESEARCH_SOURCES = 1
MAX_RESEARCH_SOURCES = 2
RESEARCH_PAGE_CHARS = 2000
MAX_BUILD_RESEARCH_PARTS = len(ComponentCategory)
MAX_WORKLOAD_HARDWARE = 3
MAX_RESEARCH_SUBJECTS = MAX_WORKLOAD_HARDWARE + 1
MAX_RESEARCH_SEARCH_RESULTS = 5
MAX_RESEARCH_SOURCE_TIERS = 3

type ResearchSubject = Annotated[Text, Field(max_length=300)]
type ResearchQuestion = Annotated[Text, Field(max_length=500)]
type ResearchCondition = Annotated[Text, Field(max_length=100)]


class ResearchSourceStatus(StrEnum):
    READABLE = "READABLE"
    NO_RESULTS = "NO_RESULTS"
    UNREADABLE = "UNREADABLE"
    UNAVAILABLE = "UNAVAILABLE"
    SOURCE_UNRESOLVED = "SOURCE_UNRESOLVED"


class ResearchMode(StrEnum):
    BENCHMARK = "BENCHMARK"
    REQUIREMENTS = "REQUIREMENTS"


class WorkloadBenchmarkKind(StrEnum):
    GAMING = "GAMING"
    PRODUCTIVITY = "PRODUCTIVITY"


class SoftwareType(StrEnum):
    VGA_DRIVER = "VGA_DRIVER"
    BIOS_UPDATE = "BIOS_UPDATE"
    CHIPSET_DRIVER = "CHIPSET_DRIVER"
    RGB_CONTROL = "RGB_CONTROL"


class BenchmarkCondition(StrEnum):
    HARDWARE = "hardware"
    RESOLUTION = "resolution"
    PRESET = "preset"
    UPSCALING = "upscaling"


class HardwareResearchFocus(StrEnum):
    GENERAL = "GENERAL"
    PERFORMANCE = "PERFORMANCE"
    PRODUCTIVITY = "PRODUCTIVITY"
    THERMAL_NOISE = "THERMAL_NOISE"
    MOTHERBOARD = "MOTHERBOARD"
    MEMORY = "MEMORY"
    STORAGE = "STORAGE"
    PSU_QUALITY = "PSU_QUALITY"
    PSU_TIER = "PSU_TIER"
    CASE_AIRFLOW = "CASE_AIRFLOW"
    KNOWN_ISSUES = "KNOWN_ISSUES"
    OFFICIAL_SPECS = "OFFICIAL_SPECS"


class ResearchHardwareArgs(Contract):
    """Search and read external manufacturer spec sheets and independent hardware reviews/benchmarks (thermals, noise, power draw, real-world performance) of an exact model. Use catalog tools instead for store price, stock, or side-by-side store product comparison."""

    model: ResearchSubject
    focus: HardwareResearchFocus = Field(
        default=HardwareResearchFocus.GENERAL,
        description=(
            "Hardware evaluation aspect: THERMAL_NOISE (thermals, fan noise, power draw), "
            "PERFORMANCE (gaming frame rates), PRODUCTIVITY (content creation, rendering, video editing), "
            "MOTHERBOARD (VRM power delivery and board features), MEMORY (timings, bandwidth, XMP/EXPO stability), "
            "STORAGE (drive throughput, sustained writes, endurance), CASE_AIRFLOW (chassis ventilation and cooling), "
            "PSU_TIER (tier list ranking), PSU_QUALITY (electrical testing, ripple, component quality), "
            "KNOWN_ISSUES (hardware defects and stability advisories), "
            "OFFICIAL_SPECS (manufacturer physical dimensions and interfaces), "
            "GENERAL (overall strengths and weaknesses)."
        ),
    )
    question: ResearchQuestion | None = Field(
        default=None,
        description=(
            "Optional concise technical keyword phrase for a specific metric or named advisory. "
            "Omit for broad evaluations of the chosen focus."
        ),
    )
    max_sources: StrictInt = Field(
        default=DEFAULT_RESEARCH_SOURCES,
        ge=1,
        le=MAX_RESEARCH_SOURCES,
        description="Maximum pages per source tier (official, independent review).",
    )


class ResearchCompatibilityArgs(Contract):
    """Check compatibility between a pair of PC components (physical fit, clearance, socket/BIOS support, or power connectors)."""

    part_a: ResearchSubject = Field(
        description="First physical hardware component to evaluate for compatibility.",
    )
    part_b: ResearchSubject = Field(
        description="Second physical hardware component to evaluate for compatibility. Must be a physical hardware model."
    )
    concern: ResearchQuestion | None = Field(
        default=None,
        description="Specific compatibility concern: physical dimensions, clearance, socket support, or power cabling.",
    )
    max_sources: StrictInt = Field(
        default=DEFAULT_RESEARCH_SOURCES,
        ge=1,
        le=MAX_RESEARCH_SOURCES,
        description="Maximum pages per source tier.",
    )


class ResearchWorkloadArgs(Contract):
    """Read game/application requirements or benchmark performance. For REQUIREMENTS mode, omit hardware and test conditions. For BENCHMARK mode, hardware must be specified."""

    workload: ResearchSubject = Field(
        description="Name of the software application or game title.",
    )
    mode: ResearchMode = ResearchMode.BENCHMARK
    benchmark_kind: WorkloadBenchmarkKind = WorkloadBenchmarkKind.GAMING
    hardware: list[ResearchSubject] = Field(
        default_factory=list,
        max_length=MAX_WORKLOAD_HARDWARE,
        description="Target hardware model (GPU or CPU) being benchmarked.",
    )
    resolution: ResearchCondition | None = Field(
        default=None,
        description="Display resolution condition for benchmark tests.",
    )
    preset: ResearchCondition | None = Field(
        default=None,
        description="Graphics quality preset condition for benchmark tests.",
    )
    upscaling: ResearchCondition | None = Field(
        default=None,
        description="Upscaling technology condition for benchmark tests.",
    )
    max_sources: StrictInt = Field(
        default=DEFAULT_RESEARCH_SOURCES,
        ge=1,
        le=MAX_RESEARCH_SOURCES,
        description="Maximum pages per source tier.",
    )

    @model_validator(mode="after")
    def require_hardware_for_benchmark(self) -> "ResearchWorkloadArgs":
        if self.mode == ResearchMode.BENCHMARK and not self.hardware:
            raise ValueError(
                "BENCHMARK mode requires at least one hardware model; "
                "use mode='REQUIREMENTS' for minimum or recommended system requirements"
            )
        return self


class ResearchPCBuildArgs(Contract):
    """Research each selected PC part. Select a current build_ref, or omit for the saved build."""

    build_ref: UUID | None = None
    slots: list[ComponentCategory] | None = Field(
        default=None, min_length=1, max_length=MAX_BUILD_RESEARCH_PARTS
    )
    question: ResearchQuestion | None = None

    @model_validator(mode="after")
    def distinct_slots(self) -> "ResearchPCBuildArgs":
        if self.slots and len(set(self.slots)) != len(self.slots):
            raise ValueError("Research slots must be distinct")
        return self


class ResearchDriverArgs(Contract):
    """Read official manufacturer driver/BIOS/support pages. Never download or install software."""

    component_name: ResearchSubject
    software_type: SoftwareType = SoftwareType.VGA_DRIVER
    operating_system: ResearchCondition | None = None
    version: ResearchCondition | None = None
    max_sources: StrictInt = Field(
        default=DEFAULT_RESEARCH_SOURCES, ge=1, le=MAX_RESEARCH_SOURCES
    )
