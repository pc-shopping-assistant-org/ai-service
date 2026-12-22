"""Strict research requests. Names and conditions are search subjects, not facts."""

from enum import StrEnum
from typing import Annotated, Literal
from uuid import UUID

from pydantic import Field, StrictInt, model_validator

from ai_service.application.ports.hardware import ComponentCategory
from ai_service.capabilities.assistant.stateful_contracts import Contract, Text

DEFAULT_RESEARCH_SOURCES = 1
MAX_RESEARCH_SOURCES = 3
RESEARCH_PAGE_CHARS = 16_000
# A search hit is only a pointer to a page to read; ranking uses the full snippet before it is stored.
RESEARCH_STORED_SNIPPET_CHARS = 200
MAX_BUILD_RESEARCH_PARTS = len(ComponentCategory)
MAX_WORKLOAD_HARDWARE = 3
MAX_RESEARCH_SUBJECTS = MAX_WORKLOAD_HARDWARE + 1
MAX_RESEARCH_SEARCH_RESULTS = 10
MAX_RESEARCH_SOURCE_TIERS = 3
MAX_CONCURRENT_WEB_READS = 4
MAX_PER_HOST_WEB_READS = 2
MAX_PAGES_PER_RESEARCH_CALL = 8
MAX_RESEARCH_CALLS_PER_TURN = 4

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
    """Search and read external manufacturer spec sheets and independent product reviews/benchmarks for one or more exact model names (GPU, CPU, PSU, headset, keyboard, mouse, monitor, etc.). Supports single-product reviews and direct multi-product comparisons. Use catalog tools instead for store price, stock, or store-catalog comparison."""

    subjects: list[ResearchSubject] = Field(
        default_factory=list,
        max_length=MAX_RESEARCH_SUBJECTS,
        description=(
            "One or more exact product/model names to research or compare "
            '(e.g. ["HyperX Cloud III Wired"] or ["RTX 5070", "RTX 4070 Super"]).'
        ),
    )
    model: ResearchSubject | None = Field(
        default=None,
        description="Single product/model name (alias for a 1-item subjects list).",
    )
    query: ResearchQuestion | None = Field(
        default=None,
        description=(
            "Targeted search query or evaluation aspects chosen by the model "
            '(e.g. "overall review sound quality comfort microphone" or '
            '"1440p gaming performance comparison").'
        ),
    )
    focus: HardwareResearchFocus = Field(
        default=HardwareResearchFocus.GENERAL,
        description=(
            "Optional domain preset (default GENERAL). Set PSU_TIER, PSU_QUALITY, KNOWN_ISSUES, "
            "STORAGE, PRODUCTIVITY, or OFFICIAL_SPECS when specialized source domains apply; "
            "still provide `query` for specific aspects."
        ),
    )
    question: ResearchQuestion | None = Field(
        default=None,
        description="Optional alias for `query`.",
    )
    source_preference: Literal["AUTO", "OFFICIAL", "REVIEWS"] = Field(
        default="AUTO",
        description="AUTO (official + independent reviews), OFFICIAL (manufacturer specs), or REVIEWS (independent reviews/tests).",
    )
    max_sources: StrictInt = Field(
        default=DEFAULT_RESEARCH_SOURCES,
        ge=1,
        le=MAX_RESEARCH_SOURCES,
        description="Maximum relevant pages per source tier.",
    )

    @model_validator(mode="after")
    def normalize_subjects_and_query(self) -> "ResearchHardwareArgs":
        cleaned = [s.strip() for s in self.subjects if s and s.strip()]
        if self.model and self.model.strip():
            m = self.model.strip()
            if m not in cleaned:
                cleaned.insert(0, m)
        if not cleaned:
            raise ValueError("Research requires at least one product in `subjects` or `model`")
        if len(cleaned) > MAX_RESEARCH_SUBJECTS:
            raise ValueError(f"At most {MAX_RESEARCH_SUBJECTS} products may be researched together")
        self.subjects = cleaned
        self.model = cleaned[0]
        if self.query is None and self.question is not None:
            self.query = self.question
        elif self.question is None and self.query is not None:
            self.question = self.query
        return self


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
