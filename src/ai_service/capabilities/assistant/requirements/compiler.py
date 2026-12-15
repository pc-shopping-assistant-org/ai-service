"""Finite compiler to the existing optimizer. Unsupported semantics stay visible."""

from typing import Literal
from uuid import UUID

from pydantic import Field

from ai_service.application.ports.hardware import ComponentCategory, ComponentSpec
from ai_service.capabilities.assistant.provenance import (
    CatalogRowV1,
    OptimizerInputV1,
    canonical_hash,
)
from ai_service.capabilities.assistant.stateful_contracts import Contract, Text
from ai_service.capabilities.pc_builder.compatibility import (
    case_supported_form_factors,
    normalize_form_factor,
)
from ai_service.capabilities.pc_builder.pruning import (
    is_amd_gpu,
    is_intel_gpu,
    is_nvidia_gpu,
)
from ai_service.capabilities.pc_builder.schemas import (
    BuildObjective,
    ConstraintSource,
    ConstraintValue,
    OwnedComponent,
    PCBuildConstraints,
    UseCaseProfile,
)

from .contracts import (
    CanonicalRequirementState,
    QuantityValue,
    ReferenceValue,
    Requirement,
    TextValue,
)
from .diagnostics import CompilationReason, CompilationStatus
from .setup import SetupPlan, compile_setup

COMPILER_VERSION: Literal["requirements-v2"] = "requirements-v2"
BUDGET_OPERATORS = ("EQ", "LTE")


class Mapping(Contract):
    requirement_id: UUID | None
    status: CompilationStatus
    reason: CompilationReason
    strength: Literal["HARD", "SOFT"] | None = None
    subject: str | None = None
    predicate: str | None = None
    target_bindings: list[UUID] = Field(default_factory=list)


class Compilation(Contract):
    compiler_version: Literal["requirements-v1", "requirements-v2"] = COMPILER_VERSION
    state_hash: Text
    mapping: list[Mapping]
    optimizer_input: OptimizerInputV1 | None = None
    setup: SetupPlan | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @property
    def ready(self) -> bool:
        return self.optimizer_input is not None and all(
            m.status == CompilationStatus.APPLIED for m in self.mapping
        )


_COOLER_TYPE_ALIASES: dict[str, str] = {
    "aio": "aio",
    "liquid": "aio",
    "water": "aio",
    "tannuoc": "aio",
    "nuoc": "aio",
    "air": "air",
    "tankhi": "air",
    "khi": "air",
}

_COLOR_ALIASES: dict[str, str] = {
    "trang": "white",
    "white": "white",
    "den": "black",
    "black": "black",
    "bac": "silver",
    "silver": "silver",
    "xam": "gray",
    "grey": "gray",
    "gray": "gray",
    "hong": "pink",
    "pink": "pink",
}

_TRUTHY_TEXT = frozenset({"true", "yes", "1", "co", "có", "wifi", "modular", "full", "semi"})
_FALSY_TEXT = frozenset({"false", "no", "0", "khong", "không", "none"})

SUPPORTED_COMPONENT_PREDICATES: tuple[str, ...] = (
    "capacity",
    "media",
    "interface",
    "wattage",
    "vram_gb",
    "socket",
    "ram_type",
    "form_factor",
    "cooler_type",
    "efficiency_rating",
    "modular",
    "chipset",
    "wifi",
    "color",
    "brand",
    "model",
    "identity",
)
SUPPORTED_PROPOSAL_PREDICATES: tuple[str, ...] = (
    "budget",
    "accessory_budget",
    "use_case",
    "objective",
    "scope",
    "selection",
    *SUPPORTED_COMPONENT_PREDICATES,
)
SUBJECT_PREDICATE_REGISTRY: dict[str, tuple[str, ...]] = {
    "SETUP": ("budget", "accessory_budget", "objective", "scope"),
    "WORKLOAD": ("use_case", "objective"),
    "ACCESSORY": ("selection", "brand", "identity", "use_resource"),
    "COMPONENT": SUPPORTED_COMPONENT_PREDICATES,
}


def _norm_alnum(value: str) -> str:
    return "".join(char for char in value.casefold() if char.isalnum())


def _compare_numeric(
    actual: int, requested: int, operator: Literal["EQ", "GTE", "LTE", "NEQ"]
) -> bool:
    return {
        "EQ": actual == requested,
        "GTE": actual >= requested,
        "LTE": actual <= requested,
        "NEQ": actual != requested,
    }[operator]


def _normalize_color(value: str) -> str:
    stripped = (
        value.strip()
        .casefold()
        .replace("ắ", "a")
        .replace("ằ", "a")
        .replace("đ", "d")
        .replace("é", "e")
        .replace("è", "e")
        .replace("á", "a")
        .replace("à", "a")
        .replace("ạ", "a")
        .replace("ồ", "o")
        .replace("ô", "o")
    )
    return _COLOR_ALIASES.get(_norm_alnum(stripped), _norm_alnum(value))


def _normalize_cooler_type(value: str) -> str:
    key = (
        value.strip()
        .casefold()
        .replace("ả", "a")
        .replace("ư", "u")
        .replace("ớ", "o")
        .replace("í", "i")
    )
    alnum = _norm_alnum(key)
    for alias, canonical in _COOLER_TYPE_ALIASES.items():
        if alias == alnum or alias in alnum:
            return canonical
    return alnum


def is_supported_component_predicate(requirement: Requirement) -> bool:
    if requirement.subject not in set(ComponentCategory):
        return False
    category = ComponentCategory(requirement.subject)
    v = requirement.value
    if (
        requirement.predicate == "capacity"
        and category in (ComponentCategory.RAM, ComponentCategory.STORAGE)
        and isinstance(v, QuantityValue)
        and v.unit in ("GB", "TB")
    ):
        return True
    if (
        requirement.predicate == "wattage"
        and category == ComponentCategory.PSU
        and isinstance(v, QuantityValue)
        and v.unit == "W"
    ):
        return True
    if (
        requirement.predicate in ("vram", "vram_gb")
        and category == ComponentCategory.GPU
        and isinstance(v, QuantityValue)
        and v.unit == "GB"
    ):
        return True
    if (
        requirement.predicate == "identity"
        and requirement.operator == "NEQ"
        and isinstance(v, ReferenceValue)
    ):
        return True
    if requirement.operator not in ("EQ", "NEQ") or not isinstance(v, TextValue):
        return False
    if requirement.predicate == "model":
        return True
    if requirement.predicate == "brand":
        return True
    if requirement.predicate == "media" and category == ComponentCategory.STORAGE:
        return True
    if requirement.predicate == "interface" and category == ComponentCategory.STORAGE:
        return True
    if requirement.predicate == "socket" and category in (
        ComponentCategory.CPU,
        ComponentCategory.MAINBOARD,
    ):
        return True
    if requirement.predicate == "ram_type" and category in (
        ComponentCategory.RAM,
        ComponentCategory.MAINBOARD,
    ):
        return True
    if requirement.predicate == "form_factor" and category in (
        ComponentCategory.MAINBOARD,
        ComponentCategory.CASE,
    ):
        return True
    if requirement.predicate == "cooler_type" and category == ComponentCategory.COOLER:
        return True
    if (
        requirement.predicate == "efficiency_rating"
        and category == ComponentCategory.PSU
    ):
        return True
    if requirement.predicate == "modular" and category == ComponentCategory.PSU:
        return True
    if (
        requirement.predicate in ("chipset", "wifi")
        and category == ComponentCategory.MAINBOARD
    ):
        return True
    return requirement.predicate == "color" and category == ComponentCategory.CASE


_FORM_FACTOR_ALIASES: dict[str, str] = {
    "MICROATX": "MATX",
    "MINIITX": "ITX",
    "EXTENDEDATX": "EATX",
}


def _canonical_form_factor(value: str | None) -> str:
    norm = normalize_form_factor(value)
    return _FORM_FACTOR_ALIASES.get(norm, norm)


_GPU_VENDOR_ALIASES: dict[str, str] = {
    "nvidia": "nvidia",
    "nvidiageforce": "nvidia",
    "geforce": "nvidia",
    "amd": "amd",
    "amdradeon": "amd",
    "radeon": "amd",
    "intel": "intel",
    "intelarc": "intel",
    "arc": "intel",
}
_CPU_VENDOR_ALIASES: dict[str, str] = {
    "intel": "intel",
    "intelcore": "intel",
    "intelcoreultra": "intel",
    "amd": "amd",
    "amdryzen": "amd",
    "ryzen": "amd",
}


def matches_vendor_or_brand(part: ComponentSpec, requested: str) -> bool | None:
    """Match either silicon vendor (NVIDIA/AMD/Intel) or AIB/component brand."""
    target_norm = _norm_alnum(requested)
    if not target_norm:
        return None
    if part.category == ComponentCategory.GPU:
        gpu_vendor = _GPU_VENDOR_ALIASES.get(target_norm)
        if gpu_vendor == "nvidia":
            return is_nvidia_gpu(part)
        if gpu_vendor == "amd":
            return is_amd_gpu(part)
        if gpu_vendor == "intel":
            return is_intel_gpu(part)
    if part.category == ComponentCategory.CPU:
        cpu_vendor_target = _CPU_VENDOR_ALIASES.get(target_norm)
        if cpu_vendor_target is not None:
            actual_vendor = part.extra_specs.get("cpu_vendor") or part.brand
            if isinstance(actual_vendor, str) and actual_vendor.strip():
                actual_norm = _norm_alnum(actual_vendor)
                return _CPU_VENDOR_ALIASES.get(actual_norm, actual_norm) == cpu_vendor_target
    if isinstance(part.brand, str) and part.brand.strip():
        return part.brand.casefold() == requested.strip().casefold()
    return None


def _predicate_equality_match(
    requirement: Requirement, part: ComponentSpec
) -> bool | None:
    value = requirement.value
    if requirement.predicate == "identity" and isinstance(value, ReferenceValue):
        return part.id == value.variant_id
    if requirement.predicate == "model" and isinstance(value, TextValue):
        # Canonical variant/model name only, not an inferred performance tier.
        needle = _norm_alnum(value.text)
        name = _norm_alnum(part.name)
        return bool(needle) and needle in name
    if requirement.predicate == "brand" and isinstance(value, TextValue):
        return matches_vendor_or_brand(part, value.text)
    if requirement.predicate == "media" and isinstance(value, TextValue):
        actual = part.extra_specs.get("storage_media")
        return (
            actual.casefold() == value.text.casefold()
            if isinstance(actual, str)
            else None
        )
    if requirement.predicate == "socket" and isinstance(value, TextValue):
        if not part.socket:
            return None
        return _norm_alnum(part.socket) == _norm_alnum(value.text)
    if requirement.predicate == "ram_type" and isinstance(value, TextValue):
        if not part.ram_type:
            return None
        return _norm_alnum(part.ram_type) == _norm_alnum(value.text)
    if requirement.predicate == "form_factor" and isinstance(value, TextValue):
        target_ff = _canonical_form_factor(value.text)
        if not target_ff:
            return None
        if part.category == ComponentCategory.CASE:
            supported = case_supported_form_factors(part)
            return (
                target_ff in {_canonical_form_factor(ff) for ff in supported}
                if supported is not None
                else None
            )
        if not part.form_factor:
            return None
        return _canonical_form_factor(part.form_factor) == target_ff
    if requirement.predicate == "cooler_type" and isinstance(value, TextValue):
        actual = part.extra_specs.get("cooler_type")
        if not isinstance(actual, str) or not actual.strip():
            return None
        return _normalize_cooler_type(actual) == _normalize_cooler_type(value.text)
    if requirement.predicate == "efficiency_rating" and isinstance(value, TextValue):
        if not part.efficiency_rating:
            return None
        actual_norm = _norm_alnum(part.efficiency_rating)
        target_norm = _norm_alnum(value.text)
        return bool(target_norm) and (
            actual_norm == target_norm
            or target_norm in actual_norm
            or actual_norm in target_norm
        )
    if requirement.predicate == "chipset" and isinstance(value, TextValue):
        actual = part.extra_specs.get("chipset")
        if not isinstance(actual, str) or not actual.strip():
            return None
        return _norm_alnum(actual) == _norm_alnum(value.text)
    if requirement.predicate == "interface" and isinstance(value, TextValue):
        actual = part.interface
        if not actual:
            return None
        actual_norm = _norm_alnum(actual)
        target_norm = _norm_alnum(value.text)
        return bool(target_norm) and (
            actual_norm == target_norm or target_norm in actual_norm
        )
    if requirement.predicate == "color" and isinstance(value, TextValue):
        actual = part.extra_specs.get("color")
        if not isinstance(actual, str) or not actual.strip():
            return None
        return _normalize_color(actual) == _normalize_color(value.text)
    if requirement.predicate in ("wifi", "modular") and isinstance(value, TextValue):
        actual = part.extra_specs.get(requirement.predicate)
        if actual is None:
            return None
        target_key = value.text.strip().casefold()
        if isinstance(actual, bool):
            if target_key in _TRUTHY_TEXT:
                return actual is True
            if target_key in _FALSY_TEXT:
                return actual is False
            return None
        if isinstance(actual, str) and actual.strip():
            actual_norm = _norm_alnum(actual)
            target_norm = _norm_alnum(value.text)
            if target_key in _TRUTHY_TEXT and target_norm not in ("full", "semi"):
                return actual_norm not in _FALSY_TEXT
            if target_key in _FALSY_TEXT:
                return actual_norm in _FALSY_TEXT
            return bool(target_norm) and (
                actual_norm == target_norm or target_norm in actual_norm
            )
    return None


def predicate_value(requirement: Requirement, part: ComponentSpec) -> bool | None:
    """Known match/known mismatch/unknown; never infer specs from a product name."""
    value = requirement.value
    if requirement.predicate == "capacity" and isinstance(value, QuantityValue):
        if value.unit not in ("GB", "TB") or part.capacity_gb is None:
            return None
        requested = value.amount * (1000 if value.unit == "TB" else 1)
        return _compare_numeric(part.capacity_gb, requested, requirement.operator)
    if requirement.predicate == "wattage" and isinstance(value, QuantityValue):
        if value.unit != "W" or part.wattage is None:
            return None
        return _compare_numeric(part.wattage, value.amount, requirement.operator)
    if requirement.predicate in ("vram", "vram_gb") and isinstance(value, QuantityValue):
        if value.unit != "GB" or part.vram_gb is None:
            return None
        return _compare_numeric(part.vram_gb, value.amount, requirement.operator)
    matched = _predicate_equality_match(requirement, part)
    if matched is None:
        return None
    return (not matched) if requirement.operator == "NEQ" else matched


def compile_requirements(
    state: CanonicalRequirementState,
    catalog: list[CatalogRowV1],
    *,
    preferred_variant_ids: set[UUID] | None = None,
) -> Compilation:
    state = CanonicalRequirementState.model_validate(state.model_dump())
    catalog = [CatalogRowV1.model_validate(row.model_dump()) for row in catalog]
    by_id = {row.variant_id: row for row in catalog}
    if len(by_id) != len(catalog):
        raise ValueError("Duplicate canonical catalog identity")
    mapping: list[Mapping] = []
    budget: int | None = None
    use_case: UseCaseProfile | None = None
    objective: BuildObjective | None = None
    pinned: dict[ComponentCategory, UUID] = {}
    owned: dict[ComponentCategory, UUID] = {}
    predicates: dict[ComponentCategory, list[Requirement]] = {}
    soft: list[Requirement] = []
    setup, setup_decisions, setup_problems = compile_setup(state, catalog)

    def outcome(
        r: Requirement,
        status: CompilationStatus,
        reason: CompilationReason,
    ) -> None:
        mapping.append(
            Mapping(
                requirement_id=r.id,
                status=status,
                reason=reason,
                strength=r.strength,
                subject=r.subject,
                predicate=r.predicate,
                target_bindings=[r.value.variant_id]
                if isinstance(r.value, ReferenceValue)
                else [],
            )
        )

    for r in sorted(
        [*state.goals.values(), *state.requirements.values()], key=lambda r: str(r.id)
    ):
        v = r.value
        if r.id in setup_decisions:
            status, reason = setup_decisions[r.id]
            outcome(r, status, reason)
        elif (
            r.subject in ("SETUP", "WORKLOAD")
            and r.predicate == "objective"
            and r.operator == "EQ"
            and isinstance(v, TextValue)
        ):
            try:
                requested_obj = BuildObjective(v.text.strip().upper())
            except ValueError:
                outcome(
                    r, CompilationStatus.UNSUPPORTED, CompilationReason.UNKNOWN_OBJECTIVE
                )
                continue
            if objective is not None and objective != requested_obj:
                outcome(
                    r,
                    CompilationStatus.CONFLICT,
                    CompilationReason.CONFLICTING_OBJECTIVE,
                )
            else:
                objective = requested_obj
                outcome(
                    r,
                    CompilationStatus.APPLIED,
                    CompilationReason.OBJECTIVE_PREFERENCE,
                )
        elif r.strength == "SOFT":
            supported = r.subject in set(ComponentCategory) and (
                is_supported_component_predicate(r)
                or (
                    r.predicate == "model"
                    and r.operator == "EQ"
                    and isinstance(v, TextValue)
                )
                or (
                    r.predicate == "identity"
                    and r.operator == "EQ"
                    and isinstance(v, ReferenceValue)
                )
            )
            if supported:
                soft.append(r)
                outcome(r, CompilationStatus.APPLIED, CompilationReason.SOFT_UTILITY)
            else:
                outcome(
                    r,
                    CompilationStatus.UNSUPPORTED,
                    CompilationReason.SOFT_PREDICATE_NOT_SUPPORTED,
                )
        elif (
            r.subject == "SETUP"
            and r.predicate == "budget"
            and r.operator in BUDGET_OPERATORS
            and isinstance(v, QuantityValue)
            and v.unit == "VND"
        ):
            budget = min(budget, v.amount) if budget is not None else v.amount
            outcome(r, CompilationStatus.APPLIED, CompilationReason.BUDGET_CAP)
        elif (
            r.subject == "WORKLOAD"
            and r.predicate == "use_case"
            and r.operator == "EQ"
            and isinstance(v, TextValue)
        ):
            try:
                requested = UseCaseProfile(v.text)
            except ValueError:
                outcome(
                    r, CompilationStatus.UNSUPPORTED, CompilationReason.UNKNOWN_WORKLOAD
                )
                continue
            if use_case is not None and use_case != requested:
                outcome(
                    r,
                    CompilationStatus.CONFLICT,
                    CompilationReason.CONFLICTING_WORKLOAD,
                )
            else:
                use_case = requested
                outcome(
                    r, CompilationStatus.APPLIED, CompilationReason.WORKLOAD_PROFILE
                )
        elif r.subject in set(ComponentCategory):
            category = ComponentCategory(r.subject)
            if (
                r.predicate in ("identity", "use_resource")
                and r.operator == "EQ"
                and isinstance(v, ReferenceValue)
            ):
                row = by_id.get(v.variant_id)
                is_owned = r.predicate == "use_resource"
                if row is None:
                    outcome(
                        r,
                        CompilationStatus.NEEDS_CLARIFICATION,
                        CompilationReason.VARIANT_NOT_RESOLVED,
                    )
                elif row.component.category != category:
                    outcome(
                        r,
                        CompilationStatus.CONFLICT,
                        CompilationReason.CATEGORY_MISMATCH,
                    )
                elif is_owned and not any(
                    resource.variant_id == v.variant_id
                    for resource in state.available_resources.values()
                ):
                    outcome(
                        r,
                        CompilationStatus.CONFLICT,
                        CompilationReason.RESOURCE_NOT_AVAILABLE,
                    )
                elif not is_owned and row.quantity == 0:
                    outcome(
                        r,
                        CompilationStatus.NEEDS_CLARIFICATION,
                        CompilationReason.PIN_UNAVAILABLE,
                    )
                elif category in pinned or category in owned:
                    prior = owned.get(category) if is_owned else pinned.get(category)
                    if prior == v.variant_id:
                        outcome(
                            r,
                            CompilationStatus.APPLIED,
                            CompilationReason.IDENTITY_ALREADY_BOUND,
                        )
                    else:
                        outcome(
                            r,
                            CompilationStatus.CONFLICT,
                            CompilationReason.SLOT_BINDING_CONFLICT,
                        )
                else:
                    (owned if is_owned else pinned)[category] = v.variant_id
                    outcome(
                        r,
                        CompilationStatus.APPLIED,
                        CompilationReason.OWNED_BINDING
                        if is_owned
                        else CompilationReason.PINNED_IDENTITY,
                    )
            elif is_supported_component_predicate(r):
                predicates.setdefault(category, []).append(r)
                outcome(
                    r, CompilationStatus.APPLIED, CompilationReason.CANDIDATE_PREDICATE
                )
            else:
                outcome(
                    r,
                    CompilationStatus.UNSUPPORTED,
                    CompilationReason.PREDICATE_NOT_SUPPORTED,
                )
        else:
            outcome(
                r,
                CompilationStatus.UNSUPPORTED,
                CompilationReason.SUBJECT_PREDICATE_NOT_SUPPORTED,
            )

    for identifier, binding in state.resolved_bindings.items():
        requirement = state.requirements[identifier]
        if (
            not isinstance(requirement.value, ReferenceValue)
            or requirement.value.variant_id != binding.variant_id
        ):
            mapping.append(
                Mapping(
                    requirement_id=identifier,
                    status=CompilationStatus.CONFLICT,
                    reason=CompilationReason.BINDING_MISMATCH,
                )
            )
    if budget is None:
        mapping.append(
            Mapping(
                requirement_id=None,
                status=CompilationStatus.NEEDS_CLARIFICATION,
                reason=CompilationReason.BUDGET_REQUIRED,
            )
        )
    if use_case is None:
        mapping.append(
            Mapping(
                requirement_id=None,
                status=CompilationStatus.NEEDS_CLARIFICATION,
                reason=CompilationReason.USE_CASE_REQUIRED,
            )
        )
    if state.unresolved:
        mapping.append(
            Mapping(
                requirement_id=None,
                status=CompilationStatus.NEEDS_CLARIFICATION,
                reason=CompilationReason.UNRESOLVED_REQUIREMENTS,
            )
        )

    usable = [
        row
        for row in catalog
        if isinstance(row.component, ComponentSpec)
        and (row.quantity > 0 or row.variant_id in owned.values())
    ]
    for category, rules in predicates.items():
        candidates = [row for row in usable if row.component.category == category]
        for rule in rules:
            if not candidates or all(
                predicate_value(rule, row.component) is None
                for row in candidates
                if isinstance(row.component, ComponentSpec)
            ):
                mapping = [
                    m.model_copy(
                        update={
                            "status": CompilationStatus.NEEDS_CLARIFICATION,
                            "reason": CompilationReason.METADATA_INSUFFICIENT,
                        }
                    )
                    if m.requirement_id == rule.id
                    else m
                    for m in mapping
                ]
            bound_id = pinned.get(category) or owned.get(category)
            if bound_id is not None and (
                not isinstance(bound_part := by_id[bound_id].component, ComponentSpec)
                or predicate_value(rule, bound_part) is not True
            ):
                mapping = [
                    m.model_copy(
                        update={
                            "status": CompilationStatus.CONFLICT,
                            "reason": CompilationReason.BOUND_PART_VIOLATES_REQUIREMENT,
                        }
                    )
                    if m.requirement_id == rule.id
                    else m
                    for m in mapping
                ]
        usable = [
            row
            for row in usable
            if row.component.category != category
            or (
                isinstance(row.component, ComponentSpec)
                and all(predicate_value(rule, row.component) is True for rule in rules)
            )
        ]
    mapping.extend(
        Mapping(requirement_id=None, status=status, reason=reason)
        for status, reason in setup_problems
    )
    if setup and budget is not None and setup.spending > budget:
        mapping.append(
            Mapping(
                requirement_id=None,
                status=CompilationStatus.CONFLICT,
                reason=CompilationReason.SETUP_BUDGET_EXCEEDED,
            )
        )
    result = Compilation(
        state_hash=canonical_hash(state.model_dump(mode="json")),
        mapping=mapping,
        setup=setup,
    )
    if any(m.status != CompilationStatus.APPLIED for m in mapping):
        return result
    assert budget is not None and use_case is not None
    keep_ids = preferred_variant_ids or set()
    if keep_ids:
        preference_scores: dict[UUID, float] = {}
        for row in usable:
            if not isinstance(row.component, ComponentSpec):
                continue
            soft_ratio = (
                sum(
                    predicate_value(rule, row.component) is True
                    for rule in soft
                    if rule.subject == row.component.category
                )
                / len(soft)
                if soft
                else 0.0
            )
            keep_bonus = (
                0.15
                if (
                    row.variant_id in keep_ids
                    and pinned.get(row.component.category) in {None, row.variant_id}
                )
                else 0.0
            )
            score = min(1.0, round(soft_ratio * 0.8 + keep_bonus, 6))
            if score > 0.0 or soft:
                preference_scores[row.variant_id] = score
    else:
        preference_scores = (
            {
                row.variant_id: sum(
                    predicate_value(rule, row.component) is True
                    for rule in soft
                    if rule.subject == row.component.category
                    and isinstance(row.component, ComponentSpec)
                )
                / len(soft)
                for row in usable
            }
            if soft
            else {}
        )
    constraints = PCBuildConstraints(
        target_budget_vnd=ConstraintValue[int](
            value=budget - (setup.spending if setup else 0),
            source=ConstraintSource.USER,
        ),
        use_case=ConstraintValue[UseCaseProfile](
            value=use_case, source=ConstraintSource.USER
        ),
        pinned_parts=pinned,
        preference_scores=preference_scores,
        owned_parts=[
            OwnedComponent(category=category, component=part)
            for category, identifier in owned.items()
            if isinstance(part := by_id[identifier].component, ComponentSpec)
        ],
    )
    result.optimizer_input = OptimizerInputV1(
        constraints=constraints,
        candidates=[
            row.component for row in usable if isinstance(row.component, ComponentSpec)
        ],
        requested_objective=objective,
        pinned_parts=pinned,
        effective_spending_vnd={
            row.variant_id: 0
            if row.variant_id in owned.values()
            else row.component.price
            for row in usable
        },
    )
    return result
