"""Catalog-owned hardware taxonomy and optional custom attribute mapping."""

import json
from datetime import UTC, datetime
from uuid import UUID

import httpx
from pydantic import BaseModel, Field, JsonValue, StrictBool, model_validator

from ai_service.application.call_attempts import AttemptBoundary
from ai_service.application.errors import BackendUnavailableError
from ai_service.application.ports.accessories import AccessorySpec, AccessoryType
from ai_service.application.ports.hardware import (
    EXTRA_HARDWARE_SPEC_FIELDS,
    ComponentCategory,
    ComponentSpec,
)
from ai_service.capabilities.assistant.limits import (
    HARDWARE_CATALOG_PAGE_SIZE,
    MAX_HARDWARE_CATALOG_PAGES,
    MAX_HARDWARE_CATALOG_ROWS,
)
from ai_service.capabilities.assistant.provenance import CatalogRowV1, canonical_hash
from ai_service.capabilities.assistant.requirements.contracts import (
    CanonicalRequirementState,
)
from ai_service.capabilities.assistant.requirements.resolver import RequirementDraft
from ai_service.capabilities.assistant.stateful_contracts import Contract

from .product_catalog import BackendProductCatalog, QueryParamScalar, Summary, Variant

SPEC_FIELDS = (
    set(ComponentSpec.model_fields) - {"id", "name", "category", "price", "extra_specs"}
) | EXTRA_HARDWARE_SPEC_FIELDS | {"storage_media"}

STORAGE_MASTER_TYPES = frozenset({"SSD", "HDD"})

# Canonical fallback aliases used when catalog products publish equivalent hardware keys
# (e.g. GPU `board_power_w` instead of `tdp_watts`, CPU `cores` instead of `core_count`)
# and no explicit HardwareCatalogMapping.spec_fields override is configured.
_SPEC_FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "tdp_watts": ("board_power_w",),
    "core_count": ("cores",),
}


class HardwareCatalogMapping(Contract):
    version: str = Field(default="catalog-hardware-v1", min_length=1)
    # Destination canonical field -> source product attribute key.
    spec_fields: dict[str, str] = Field(default_factory=dict)
    # Option IDs are stable even though the current backend DTO omits option type.
    # Explicit null means a cosmetic option; missing mapping is an error.
    option_fields: dict[UUID, str | None] = Field(default_factory=dict)

    @model_validator(mode="after")
    def supported_fields(self) -> "HardwareCatalogMapping":
        fields = set(self.spec_fields) | {
            v for v in self.option_fields.values() if v is not None
        }
        if not fields <= SPEC_FIELDS or any(
            not key.strip() for key in self.spec_fields.values()
        ):
            raise ValueError("Unsupported hardware mapping field")
        return self


class HardwareSummary(Summary):
    category_id: UUID = Field(alias="categoryId")
    # The backend owns this taxonomy as master data. The optimizer consumes
    # only the component/accessory subset and must tolerate new catalog codes.
    hardware_type: str | None = Field(alias="hardwareType")


class Option(BaseModel):
    id: UUID
    name: str
    value: str


class HardwareVariant(Variant):
    sku: str = Field(min_length=1)
    model: str | None = None
    options: list[Option] = Field(default_factory=list)


class HardwareDetail(HardwareSummary):
    brand_name: str | None = Field(default=None, alias="brandName")
    specifications: dict[str, JsonValue]
    variants: list[HardwareVariant]


class HardwarePage(BaseModel):
    items: list[HardwareDetail]
    has_next: StrictBool = Field(alias="hasNext")
    next_cursor: UUID | None = Field(default=None, alias="nextCursor")


class BackendRequirementCatalog(BackendProductCatalog):
    def __init__(
        self,
        client: httpx.AsyncClient,
        base_url: str,
        attempts: AttemptBoundary,
        mapping: HardwareCatalogMapping,
        *,
        max_rows: int = MAX_HARDWARE_CATALOG_ROWS,
        max_pages: int = MAX_HARDWARE_CATALOG_PAGES,
    ):
        super().__init__(client, base_url, attempts)
        if max_rows < 1 or max_pages < 1:
            raise ValueError("Catalog bounds must be positive")
        self.mapping = HardwareCatalogMapping.model_validate(mapping.model_dump())
        self.max_rows, self.max_pages = max_rows, max_pages

    async def load(
        self, draft: RequirementDraft, state: CanonicalRequirementState
    ) -> list[CatalogRowV1]:
        # Scan the configured taxonomy completely, not a keyword-ranked shortlist:
        # ambiguity/pins must not become unique merely because another SKU was cut.
        type(draft).model_validate(draft.model_dump())
        CanonicalRequirementState.model_validate(state.model_dump())
        cursor = None
        seen: set[UUID] = set()
        rows: list[CatalogRowV1] = []
        try:
            for _ in range(self.max_pages):
                params: dict[str, QueryParamScalar] = {"limit": HARDWARE_CATALOG_PAGE_SIZE}
                if cursor is not None:
                    params["cursor"] = str(cursor)
                page = HardwarePage.model_validate(
                    await self._get("/products/snapshot", params)
                )
                if len(page.items) > HARDWARE_CATALOG_PAGE_SIZE:
                    raise ValueError("Catalog page bound exceeded")
                for detail in page.items:
                    if detail.id in seen:
                        raise ValueError("Duplicate catalog page identity")
                    seen.add(detail.id)
                    if detail.status != "ACTIVE" or detail.hardware_type is None:
                        continue
                    rows.extend(self._map(detail))
                    if len(rows) > self.max_rows:
                        raise ValueError("Canonical candidate bound exceeded")
                if not page.has_next:
                    return rows
                if (
                    not page.items
                    or page.next_cursor is None
                    or page.next_cursor == cursor
                ):
                    raise ValueError("Catalog pagination cannot advance")
                cursor = page.next_cursor
            raise ValueError("Catalog page bound exceeded")
        except (ValueError, TypeError) as exc:
            from ai_service.application.call_attempts import AttemptRejected

            if isinstance(exc, AttemptRejected):
                raise
            raise BackendUnavailableError(
                f"Hardware catalog mapping/bound invalid: {type(exc).__name__}"
            ) from exc

    def _map(self, detail: HardwareDetail) -> list[CatalogRowV1]:
        category_code = detail.hardware_type
        if category_code is None:
            return []
        category: ComponentCategory | AccessoryType
        try:
            category = (
                ComponentCategory.STORAGE
                if category_code in STORAGE_MASTER_TYPES
                else ComponentCategory(category_code)
            )
        except ValueError:
            try:
                category = AccessoryType(category_code)
            except ValueError:
                # Catalog categories such as PC_GAMING and OTHER are not
                # optimizer slots; their options do not need part mappings.
                return []
        spec_type = (
            ComponentSpec if isinstance(category, ComponentCategory) else AccessorySpec
        )
        fields: dict[str, JsonValue] = {}
        for spec_field in SPEC_FIELDS:
            explicit_key = self.mapping.spec_fields.get(spec_field)
            if explicit_key is not None:
                if explicit_key in detail.specifications:
                    fields[spec_field] = detail.specifications[explicit_key]
                continue
            if spec_field in detail.specifications:
                fields[spec_field] = detail.specifications[spec_field]
                continue
            for alias in _SPEC_FIELD_ALIASES.get(spec_field, ()):
                if alias in detail.specifications:
                    fields[spec_field] = detail.specifications[alias]
                    break
        if category_code in STORAGE_MASTER_TYPES:
            fields["storage_media"] = category_code
        if detail.brand_name is not None:
            fields["brand"] = detail.brand_name
        identities = [variant.id for variant in detail.variants]
        if len(identities) != len(set(identities)) or any(
            v.product_id != detail.id for v in detail.variants
        ):
            raise ValueError("Variant identity mismatch")
        mapped = []
        for variant in detail.variants:
            if variant.status != "ACTIVE":
                continue
            specs = dict(fields)
            used: set[str] = set()
            for option in variant.options:
                if option.id not in self.mapping.option_fields:
                    raise ValueError("Unknown variant option mapping")
                field = self.mapping.option_fields[option.id]
                if field is None:
                    continue
                if field in used:
                    raise ValueError("Duplicate variant option field")
                used.add(field)
                try:
                    specs[field] = json.loads(option.value)
                except json.JSONDecodeError:
                    specs[field] = option.value
            extra = (
                {"storage_media": specs.pop("storage_media")}
                if "storage_media" in specs
                else {}
            )
            component = spec_type.model_validate(
                {
                    **(
                        specs
                        if spec_type is ComponentSpec
                        else {"brand": detail.brand_name}
                    ),
                    "id": variant.id,
                    "name": variant.model or detail.name,
                    "category": category,
                    "price": variant.price,
                    "extra_specs": extra
                    if spec_type is ComponentSpec
                    else detail.specifications,
                },
                strict=True,
            )
            if any(
                isinstance(v, (int, float)) and not isinstance(v, bool) and v < 0
                for v in specs.values()
            ):
                raise ValueError("Negative hardware measurement")
            ref = (
                "catalog:variant:"
                + str(variant.id)
                + ":"
                + canonical_hash(
                    {
                        "product": detail.model_dump(mode="json"),
                        "variant": variant.model_dump(mode="json"),
                        "mapping": self.mapping.model_dump(mode="json"),
                    }
                )
            )
            mapped.append(
                CatalogRowV1(
                    variant_id=variant.id,
                    sku=variant.sku,
                    product_status="ACTIVE",
                    variant_status="ACTIVE",
                    quantity=variant.quantity,
                    component=component,
                    retrieved_at=datetime.now(UTC),
                    evidence_refs=[ref],
                )
            )
        return mapped
