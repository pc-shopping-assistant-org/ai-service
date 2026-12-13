"""Synthetic first turns, deliberately separate from the end-to-end suites."""

from dataclasses import dataclass, field
from typing import Literal

from ai_service.capabilities.assistant.react.contracts import ToolName

# Frozen active names and hardware codes from backend/scripts/seed/*catalog_seed.json
# after V14. Keep category resolution independent of the benchmark answer labels.
CATEGORIES = {
    "CPU": ("CPU",),
    "GPU": ("Card đồ họa",),
    "MAINBOARD": ("Mainboard",),
    "RAM": ("RAM",),
    "STORAGE": ("Ổ cứng",),
    "SSD": ("Ổ cứng SSD",),
    "HDD": ("Ổ cứng HDD",),
    "PSU": ("Nguồn máy tính",),
    "CASE": ("Vỏ case",),
    "COOLER": ("Tản nhiệt", "Tản nhiệt khí", "Tản nhiệt nước AIO"),
    "MONITOR": ("Màn hình",),
    "MOUSE": ("Chuột",),
    "KEYBOARD": ("Bàn phím",),
    "HEADSET": ("Tai nghe",),
    "PREBUILT_PC": ("Máy tính để bàn",),
    "PC_GAMING": ("PC Gaming",),
    "PC_WORKSTATION": ("PC Workstation",),
    "PC_OFFICE": ("PC Văn phòng",),
    "PC_AI": ("PC AI",),
    "PC_MINI": ("PC Mini",),
    "OTHER": ("Khác",),
}


@dataclass(frozen=True)
class Example:
    message: str
    expected: ToolName | Literal["RESPOND"]
    category: str | None = None
    max_price: int | None = None
    terms: tuple[str, ...] = ()
    # Only labeled fields are graded. None explicitly forbids an inferred constraint.
    expected_arguments: dict[str, str | tuple[str, ...] | None] = field(
        default_factory=dict, hash=False
    )


TRAIN = (
    Example("TDP là gì?", "RESPOND"),
    Example(
        "Theo AMD, TDP của Ryzen 7600 là bao nhiêu?",
        ToolName.RESEARCH_HARDWARE,
        expected_arguments={
            "model": (
                "Ryzen 7600",
                "AMD Ryzen 7600",
                "Ryzen 5 7600",
                "AMD Ryzen 5 7600",
            ),
            "focus": "OFFICIAL_SPECS",
        },
    ),
    Example("Driver là gì?", "RESPOND"),
    Example(
        "Tìm driver mới nhất cho RX 6600",
        ToolName.RESEARCH_DRIVER,
        expected_arguments={
            "component_name": ("RX 6600", "Radeon RX 6600", "AMD Radeon RX 6600"),
            "software_type": "VGA_DRIVER",
            "operating_system": None,
        },
    ),
    Example("SSD NVMe là gì?", "RESPOND"),
    Example(
        "Shop có SSD NVMe 2TB không?", ToolName.SEARCH_CATALOG, "SSD", terms=("2TB",)
    ),
)
VALIDATION = (
    Example("RAM kênh đôi có nghĩa là gì?", "RESPOND"),
    Example(
        "Bên bạn còn bán webcam dưới một triệu chứ?",
        ToolName.SEARCH_CATALOG,
        max_price=1_000_000,
        terms=("webcam",),
    ),
    Example(
        "Tìm nguồn 850W trong cửa hàng còn hàng.",
        ToolName.SEARCH_CATALOG,
        "PSU",
        terms=("850W",),
    ),
    Example(
        "Theo Intel thì i5-12400 có bao nhiêu luồng?",
        ToolName.RESEARCH_HARDWARE,
        expected_arguments={
            "model": (
                "i5-12400",
                "Core i5-12400",
                "Intel Core i5-12400",
                "Intel i5-12400",
            ),
            "focus": "OFFICIAL_SPECS",
        },
    ),
)
HOLDOUT = (
    Example("Chào bạn, mình mới ghé lần đầu.", "RESPOND"),
    Example(
        "Giải thích giúp mình sự khác nhau giữa tản nhiệt khí và tản nhiệt nước.",
        "RESPOND",
    ),
    Example(
        "Theo NVIDIA, RTX 3070 có bao nhiêu nhân CUDA?",
        ToolName.RESEARCH_HARDWARE,
        expected_arguments={
            "model": (
                "RTX 3070",
                "NVIDIA RTX 3070",
                "GeForce RTX 3070",
                "NVIDIA GeForce RTX 3070",
            ),
            "focus": "OFFICIAL_SPECS",
        },
    ),
    Example(
        "Cho mình xin bản driver mới nhất của Radeon RX 6700 XT.",
        ToolName.RESEARCH_DRIVER,
        expected_arguments={
            "component_name": (
                "RX 6700 XT",
                "Radeon RX 6700 XT",
                "AMD Radeon RX 6700 XT",
            ),
            "software_type": "VGA_DRIVER",
            "operating_system": None,
        },
    ),
)
