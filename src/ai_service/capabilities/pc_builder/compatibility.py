"""Explicit compatibility helpers shared by checking, enumeration and pruning."""

import re

from ai_service.application.ports.hardware import ComponentSpec
from ai_service.capabilities.pc_builder.schemas import CompatibilityStatus

_REGISTERED_DIMM_TYPES = frozenset({"RDIMM", "LRDIMM"})
_UNBUFFERED_DIMM_TYPES = frozenset({"UDIMM", "SO-DIMM", "SODIMM", "CUDIMM", "CSODIMM"})
# Legacy fallbacks for catalog rows whose DB specifications omit dimm_type / supported_dimm_types.
_REGISTERED_ECC_NAME_RE = re.compile(
    r"\b(?:ecc\s+reg(?:istered)?|reg(?:istered)?\s+ecc|rdimm|lrdimm)\b",
    re.IGNORECASE,
)
_SERVER_WORKSTATION_PLATFORM_RE = re.compile(
    r"\b(?:rdimm|lrdimm|ecc\s+reg(?:istered)?|workstation|server|"
    r"xeon|epyc|threadripper|"
    r"lga\s*(?:2011|2066|3647|4189|4677)|str[45]|sp[35]|swrx8|"
    r"[cx](?:612|621|741|79|99|299)|w(?:680|790)|(?:trx|wrx)[4589]0)\b",
    re.IGNORECASE,
)


def is_registered_ecc_ram(ram: ComponentSpec) -> bool:
    """Return True for Registered ECC (RDIMM/LRDIMM) modules.

    Prefers explicit structured ``dimm_type`` / ``extra_specs`` metadata and
    falls back to product name only when structured metadata is absent.
    """
    if ram.dimm_type is not None:
        if ram.dimm_type in _UNBUFFERED_DIMM_TYPES:
            return False
        if ram.dimm_type in _REGISTERED_DIMM_TYPES:
            return True
    specs = ram.extra_specs or {}
    for key in ("ecc_registered", "registered", "is_registered", "is_ecc_registered"):
        val = specs.get(key)
        if isinstance(val, bool):
            return val
        if isinstance(val, str) and val.strip().lower() in {"true", "yes", "1", "rdimm", "lrdimm"}:
            return True
    for key in ("memory_form", "module_type", "ecc_type"):
        val = specs.get(key)
        if isinstance(val, str):
            upper = val.strip().upper()
            if upper in _UNBUFFERED_DIMM_TYPES:
                return False
            if any(tok in val.casefold() for tok in ("rdimm", "lrdimm", "registered")):
                return True
    return bool(_REGISTERED_ECC_NAME_RE.search(ram.name or ""))


def supports_registered_ecc_ram(component: ComponentSpec) -> bool:
    """Return True when a mainboard or CPU supports RDIMM/LRDIMM modules."""
    if component.supported_dimm_types:
        return bool(_REGISTERED_DIMM_TYPES.intersection(component.supported_dimm_types))
    specs = component.extra_specs or {}
    for key in ("supports_rdimm", "supports_ecc_registered", "registered_ecc"):
        val = specs.get(key)
        if isinstance(val, bool):
            return val
    haystack = " ".join(
        str(v)
        for v in (
            component.name,
            component.socket,
            specs.get("socket"),
            specs.get("chipset"),
            specs.get("form"),
            specs.get("memory_types"),
        )
        if v
    )
    return bool(_SERVER_WORKSTATION_PLATFORM_RE.search(haystack))


def check_ram_ecc_compatibility(
    mb: ComponentSpec,
    ram: ComponentSpec,
    cpu: ComponentSpec | None = None,
) -> CompatibilityStatus:
    """Check DIMM module compatibility (structured dimm_type first, RDIMM/desktop fallback)."""
    if (
        ram.dimm_type is not None
        and mb.supported_dimm_types
        and ram.dimm_type not in mb.supported_dimm_types
    ):
        return CompatibilityStatus.INCOMPATIBLE
    if not is_registered_ecc_ram(ram):
        return CompatibilityStatus.COMPATIBLE
    if not supports_registered_ecc_ram(mb):
        return CompatibilityStatus.INCOMPATIBLE
    if cpu is not None and not supports_registered_ecc_ram(cpu):
        return CompatibilityStatus.INCOMPATIBLE
    return CompatibilityStatus.COMPATIBLE


def case_supported_form_factors(case: ComponentSpec) -> frozenset[str] | None:
    supported = frozenset(normalize_form_factor(value) for value in case.supported_form_factors)
    return supported if supported and "" not in supported else None


def normalize_form_factor(value: str | None) -> str:
    return (value or "").strip().upper().replace(" ", "").replace("-", "")


def check_case_form_factor(mainboard: ComponentSpec, case: ComponentSpec) -> CompatibilityStatus:
    form_factor = normalize_form_factor(mainboard.form_factor)
    supported = case_supported_form_factors(case)
    if not form_factor or supported is None:
        return CompatibilityStatus.UNKNOWN
    if form_factor not in supported:
        return CompatibilityStatus.INCOMPATIBLE
    return CompatibilityStatus.COMPATIBLE
