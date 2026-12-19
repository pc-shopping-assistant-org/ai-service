"""Typed catalog identity: backend DTO fields reach ProductEvidence and settle which product
stands for a compared mention without name keywords, extra catalog reads or prompts."""

from datetime import UTC, datetime
from uuid import uuid4

import httpx
import pytest
from test_react_tools import context

from ai_service.application.ports.hardware import is_catalog_part
from ai_service.capabilities.assistant.react.contracts import (
    CatalogResult,
    CompletionRequirement,
    ProductEvidence,
    ToolCall,
    ToolRecord,
    ToolResult,
)
from ai_service.capabilities.assistant.react.evidence_requirements import (
    _models,
    comparison_gaps,
)
from ai_service.capabilities.assistant.react.public_views import public_tool_products
from ai_service.capabilities.assistant.react.tools import ToolDispatcher
from ai_service.capabilities.pc_builder.application.service import (
    PCBuildApplicationService,
)
from ai_service.infrastructure.commerce.product_catalog import BackendProductCatalog
from ai_service.infrastructure.providers.tool_projection import observation_json


def evidence(name, hardware_type, **extra):
    identifier = uuid4()
    return ProductEvidence(
        product_id=identifier,
        name=name,
        price_vnd=1_000_000,
        hardware_type=hardware_type,
        specifications={"cores": 8},
        evidence_ref=f"catalog:product:{identifier}:x",
        retrieved_at=datetime(2026, 1, 1, tzinfo=UTC),
        **extra,
    )


class Budget:
    async def invoke(self, kind, key, digest, dispatch):
        return await dispatch()


@pytest.mark.parametrize(
    ("hardware_type", "expected"),
    [
        ("CPU", True),
        ("GPU", True),
        ("SSD", True),
        ("MONITOR", True),
        ("PC_GAMING", False),
        ("OTHER", False),
        (None, None),
    ],
)
def test_catalog_part_identity_comes_from_the_typed_hardware_type(hardware_type, expected):
    assert is_catalog_part(hardware_type) is expected


@pytest.mark.asyncio
async def test_backend_detail_carries_typed_identity_without_extra_reads():
    product_id = uuid4()
    category_id = uuid4()
    reads = []

    def respond(request):
        reads.append(request.url.path)
        return httpx.Response(
            200,
            json={
                "data": {
                    "id": str(product_id),
                    "name": "CPU AMD Ryzen 9 9950X3D - TRAY NEW",
                    "status": "ACTIVE",
                    "brandName": "AMD",
                    "categoryId": str(category_id),
                    "categoryName": "CPU",
                    "hardwareType": "CPU",
                    "specifications": {"cores": 16},
                    "variants": [
                        {
                            "id": str(uuid4()),
                            "productId": str(product_id),
                            "sku": "CPU-AMD-1389",
                            "price": 18_990_000,
                            "quantity": 3,
                            "status": "ACTIVE",
                        }
                    ],
                },
                "message": "SUCCESS",
                "errors": [],
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        product = await BackendProductCatalog(
            client, "https://catalog.test", Budget()
        ).get(product_id)
    assert product is not None
    assert (
        product.brand_name,
        product.category_name,
        product.hardware_type,
        product.sku,
    ) == ("AMD", "CPU", "CPU", "CPU-AMD-1389")
    assert product.category_id == category_id
    assert len(reads) == 1


@pytest.mark.asyncio
async def test_sku_is_left_unset_when_the_candidate_variants_disagree():
    product_id = uuid4()

    def respond(request):
        variants = [
            {
                "id": str(uuid4()),
                "productId": str(product_id),
                "sku": sku,
                "price": 1,
                "quantity": 1,
                "status": "ACTIVE",
            }
            for sku in ("A-1", "A-2")
        ]
        return httpx.Response(
            200,
            json={
                "data": {
                    "id": str(product_id),
                    "name": "Two variants",
                    "status": "ACTIVE",
                    "variants": variants,
                },
                "message": "SUCCESS",
                "errors": [],
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        product = await BackendProductCatalog(
            client, "https://catalog.test", Budget()
        ).get(product_id)
    assert product is not None and product.sku is None


def test_typed_identity_stays_out_of_the_model_facing_observation():
    product = evidence(
        "CPU AMD Ryzen 7 7700", "CPU", brand_name="AMD", category_name="CPU", sku="S-1"
    )
    assert product.model_dump(mode="json")["sku"] == "S-1"
    plain = evidence("CPU AMD Ryzen 7 7700", None)
    assert "hardware_type" not in plain.model_dump(mode="json")

    from ai_service.capabilities.assistant.react.contracts import (
        ComparisonResult,
        ToolResult,
    )

    other = evidence("CPU AMD Ryzen 7 9700X", "CPU")
    result = ToolResult(
        tool_call_id="c",
        tool="compare_products",
        status="COMPLETED",
        input_hash="0" * 64,
        constraints_revision=0,
        result=ComparisonResult(products=[product, other]),
        evidence_refs=[product.evidence_ref, other.evidence_ref],
    )
    text = observation_json(result, 100_000)
    for field in ("brand_name", "category_name", "hardware_type", "sku", "S-1"):
        assert field not in text

    categorised = evidence("CPU AMD Ryzen 7 7700", "CPU", category_id=uuid4())
    assert "category_id" in categorised.model_dump(mode="json")
    categorised_result = result.model_copy(
        update={"result": ComparisonResult(products=[categorised, other])}
    )
    assert "category_id" not in observation_json(categorised_result, 100_000)


class SearchBy:
    """A catalog whose search ranks bundles first, as the live search service does."""

    def __init__(self, rows):
        self.rows = rows
        self.searches = 0
        self.reads = 0

    async def search(self, query, limit):
        self.searches += 1
        return list(self.rows[query])[:limit]

    async def get(self, product_id):
        self.reads += 1
        return next(
            (p for rows in self.rows.values() for p in rows if p.product_id == product_id),
            None,
        )


async def compare(catalog, queries):
    return await ToolDispatcher(catalog, PCBuildApplicationService()).execute(
        ToolCall(
            call_id="compare", name="compare_products", arguments={"queries": queries}
        ),
        context(),
    )


@pytest.mark.asyncio
async def test_a_part_is_chosen_over_the_prebuilt_pc_that_lists_its_model():
    bundle = evidence("PC AMD GAMING Ryzen 7 9700X - RTX 5070", "PC_GAMING")
    cpu = evidence("CPU AMD Ryzen 7 9700X", "CPU")
    other = evidence("CPU AMD Ryzen 5 9600X", "CPU")
    catalog = SearchBy({"Ryzen 7 9700X": [bundle, cpu], "Ryzen 5 9600X": [other]})
    result = await compare(catalog, ["Ryzen 7 9700X", "Ryzen 5 9600X"])
    assert result.status == "COMPLETED"
    assert [p.product_id for p in result.result.products] == [
        cpu.product_id,
        other.product_id,
    ]
    assert catalog.searches == 2


@pytest.mark.asyncio
async def test_a_mention_that_only_matches_prebuilt_pcs_is_no_stand_in_for_a_part():
    bundles = [
        evidence("PC AMD GAMING Ryzen 7 7700 - RX 7600", "PC_GAMING"),
        evidence("PC MINI AMD Ryzen 7 7700 - RTX 5070", "PC_MINI"),
    ]
    cpu = evidence("CPU AMD Ryzen 7 9700X", "CPU")
    catalog = SearchBy({"Ryzen 7 7700": bundles, "Ryzen 7 9700X": [cpu]})
    result = await compare(catalog, ["Ryzen 7 7700", "Ryzen 7 9700X"])
    assert result.status == "REJECTED"
    assert result.error == "PRODUCT_NOT_FOUND"
    assert catalog.reads == 0


@pytest.mark.asyncio
async def test_prebuilt_pcs_still_compare_with_each_other_and_untyped_rows_are_kept():
    pc_a = evidence("PC GAMING Ryzen 7 7700 - RTX 5070", "PC_GAMING")
    pc_b = evidence("PC GAMING Ryzen 7 9700X - RTX 5070", "PC_GAMING")
    result = await compare(
        SearchBy({"Ryzen 7 7700 RTX 5070": [pc_a], "Ryzen 7 9700X RTX 5070": [pc_b]}),
        ["Ryzen 7 7700 RTX 5070", "Ryzen 7 9700X RTX 5070"],
    )
    assert result.status == "COMPLETED"

    untyped_a = evidence("CPU AMD Ryzen 7 7700", None)
    untyped_b = evidence("CPU AMD Ryzen 7 9700X", None)
    result = await compare(
        SearchBy({"Ryzen 7 7700": [untyped_a], "Ryzen 7 9700X": [untyped_b]}),
        ["Ryzen 7 7700", "Ryzen 7 9700X"],
    )
    assert result.status == "COMPLETED"


def test_x3d_models_are_identified_by_the_catalog_model_ids():
    assert _models("ryzen 9 9950x3d") == {"ryzen99950x3d"}
    assert _models("cpu amd ryzen 9 9950x3d - tray new") == {"ryzen99950x3d"}
    assert _models("ryzen 7 7800x3d") != _models("ryzen 5 7600x3d")
    assert "i914900kf" in _models("intel core i9-14900kf")


def test_an_x3d_subject_needs_the_x3d_part_not_its_x_sibling():
    x3d = evidence("CPU AMD RYZEN 5 7600X3D", "CPU")
    plain = evidence("CPU AMD Ryzen 5 7600X", "CPU")
    other = evidence("CPU Intel Core i9-14900KF", "CPU")
    from ai_service.capabilities.assistant.react.contracts import (
        CatalogResult,
        ToolResult,
    )

    def entry(*products):
        return ToolResult(
            tool_call_id="s",
            tool="search_catalog",
            status="COMPLETED",
            input_hash="0" * 64,
            constraints_revision=0,
            result=CatalogResult(products=list(products)),
            evidence_refs=[p.evidence_ref for p in products],
        )

    subjects = ["Ryzen 5 7600X3D", "Intel Core i9-14900KF"]
    task = CompletionRequirement(kind="COMPARE", subjects=subjects)
    assert task.subjects == subjects
    results = [entry(x3d, other)]
    selected = {p.evidence_ref for p in (x3d, other)}
    assert comparison_gaps(subjects, results, selected) == []
    wrong = [entry(plain, other)]
    assert comparison_gaps(subjects, wrong, {p.evidence_ref for p in (plain, other)}) == [
        "NOT_COVERED: Ryzen 5 7600X3D"
    ]


def test_the_requested_model_gate_accepts_an_x3d_part_and_still_rejects_another_model():
    from ai_service.capabilities.assistant.react.contracts import AnswerCandidate
    from ai_service.capabilities.assistant.react.evidence_requirements import (
        _required_catalog_fields,
    )
    from ai_service.capabilities.assistant.react.outcomes import AnswerValidationError

    message = (
        "Đặt lên bàn cân Ryzen 9 9950X3D và Intel Core i9-14900KF về giá, "
        "số nhân luồng, dung lượng cache, socket và TDP."
    )
    candidate = AnswerCandidate(text="so sánh", evidence_refs=[])
    part = evidence("CPU AMD Ryzen 9 9950X3D - TRAY NEW", "CPU")
    _required_catalog_fields(message, candidate, part, {"cores"})
    wrong = evidence("CPU AMD Ryzen 7 7800X3D", "CPU")
    with pytest.raises(AnswerValidationError):
        _required_catalog_fields(message, candidate, wrong, {"cores"})


def test_published_card_carries_typed_stock_and_category_for_the_client():
    """The client renders stock and category-scoped spec labels from typed fields, not prose."""
    category_id = uuid4()
    stocked = evidence("CPU AMD Ryzen 7 7700", "CPU", category_id=category_id, in_stock=True)
    unknown = evidence("CPU AMD Ryzen 7 9700X", "CPU")
    result = ToolResult(
        tool_call_id="c",
        tool="search_catalog",
        status="COMPLETED",
        input_hash="0" * 64,
        constraints_revision=0,
        result=CatalogResult(products=[stocked, unknown]),
        evidence_refs=[stocked.evidence_ref, unknown.evidence_ref],
    )
    record = ToolRecord(
        call=ToolCall(call_id="c", name="search_catalog", arguments={"query": "ryzen"}),
        result=result,
        origin_run_id=uuid4(),
    )
    first, second = public_tool_products([record], [stocked.evidence_ref, unknown.evidence_ref])
    assert (first.in_stock, first.category_id) == (True, category_id)
    assert (second.in_stock, second.category_id) == (None, None)
