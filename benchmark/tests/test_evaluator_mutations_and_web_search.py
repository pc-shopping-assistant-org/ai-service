"""Positive and negative mutation tests for FixedWebSearch and BenchmarkEvaluator v2.0.

Verifies that:
- FixedWebSearch returns relevant documents for matching queries and rejects unrelated,
  boilerplate-only, or wrong-model queries.
- BenchmarkEvaluator passes valid answers and rejects mutated failures across:
  1. Product identity (single-SKU and multi-SKU comparison)
  2. Required fields in spec_fact_grounding
  3. Search constraints (exact price bounds, brand, stock, capacity tolerances)
  4. Build requirements (budget ceiling, required slots, slot_contains, modification delta)
  5. Multi-turn context retention
  6. Three-tier compatibility (Catalog-sufficient multi-path, Research-required CONDITIONAL,
     Mixed-evidence) and no-tool General Advice.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from ai_service.application.ports.web_search import WebSearchQuery
from benchmark.runner.adapters.base import AdapterResponse, ModelToolCall
from benchmark.runner.evaluator import BenchmarkEvaluator
from benchmark.runner.production_runtime import FixedWebEvidence, FixedWebSearch

BENCHMARK_ROOT = Path(__file__).resolve().parents[1]
COMMON_WEB_FIXTURE = BENCHMARK_ROOT / "fixtures" / "common_web_evidence.json"


# ---------------------------------------------------------------------------
# 1. FixedWebSearch relevance gating (positive + negative query mutations)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fixed_web_search_rejects_unrelated_boilerplate_and_wrong_model_queries() -> None:
    fixture = FixedWebEvidence(COMMON_WEB_FIXTURE)

    # Positive: matching model/topic query retrieves the approved doc.
    search_bios = FixedWebSearch(fixture, "SC-648")
    good = await search_bios.search(
        WebSearchQuery(query="ASUS TUF GAMING B650M-E Ryzen 7 9700X BIOS 3024")
    )
    assert len(good.items) == 1
    assert "asus.com" in good.items[0].url

    # Negative 1: completely unrelated query -> MUST return 0 results!
    unrelated = await search_bios.search(WebSearchQuery(query="banana pizza recipe"))
    assert unrelated.items == []

    # Negative 2: boilerplate-only query -> MUST return 0 results!
    boilerplate = await search_bios.search(
        WebSearchQuery(query="official manufacturer product specifications support compatibility")
    )
    assert boilerplate.items == []

    # Negative 3: wrong hardware model query on an RTX 5070 Ti scenario -> MUST return 0 results!
    search_gpu = FixedWebSearch(fixture, "SC-649")
    wrong_model = await search_gpu.search(
        WebSearchQuery(query="RTX 4090 specs review")
    )
    assert wrong_model.items == []

    # Positive: correct RTX 5070 Ti query matches!
    right_gpu = await search_gpu.search(
        WebSearchQuery(query="MSI GeForce RTX 5070 Ti 12V-2x6 3x 8-pin adapter")
    )
    assert len(right_gpu.items) >= 1

    # Negative 4: mismatched target_domains -> MUST return 0 results!
    wrong_domain = await search_bios.search(
        WebSearchQuery(
            query="ASUS TUF GAMING B650M-E Ryzen 7 9700X",
            target_domains=["intel.com"],
        )
    )
    assert wrong_domain.items == []


# ---------------------------------------------------------------------------
# 2. Product identity (`exact_sku_or_name_target`) positive & negative mutations
# ---------------------------------------------------------------------------


def test_product_identity_single_and_multi_target_mutations() -> None:
    evaluator = BenchmarkEvaluator()
    obs_two = {
        "status": "SUCCESS",
        "accepted_evidence_refs": ["CAT-3050", "CAT-7600"],
        "tools_executed": [
            {
                "tool": "search_catalog",
                "products": [
                    {
                        "product_id": "id-3050",
                        "name": "Card màn hình ASUS DUAL RTX 3050 6GB",
                        "price": 5_990_000,
                        "evidence_ref": "CAT-3050",
                        "specifications": {"vram_gb": 6},
                    },
                    {
                        "product_id": "id-7600",
                        "name": "Card màn hình ASRock RX 7600 Challenger 8GB",
                        "price": 7_290_000,
                        "evidence_ref": "CAT-7600",
                        "specifications": {"vram_gb": 8},
                    },
                ],
            }
        ],
    }

    # Positive: multi-product comparison grounded on both products.
    turn_cmp = {
        "turn_index": 1,
        "expected": {"tools": ["compare_products"]},
        "assertions": [
            {
                "id": "id_cmp",
                "metric": "M3",
                "type": "exact_sku_or_name_target",
                "mandatory": True,
                "params": {"target_products": ["ASUS DUAL RTX 3050", "ASRock RX 7600"]},
            }
        ],
    }
    good_resp = AdapterResponse(
        raw_text="So sánh ASUS DUAL RTX 3050 6GB (5.990.000đ) và ASRock RX 7600 Challenger 8GB (7.290.000đ).",
        tool_calls=[ModelToolCall("c1", "compare_products", {"queries": ["RTX 3050", "RX 7600"]})],
    )
    assert evaluator.evaluate_turn(turn_cmp, good_resp, obs_two, []).outcome == "PASS"

    # Negative mutation 1: drops one product from accepted_evidence_refs (even though search returned both!)
    obs_only_one = {**obs_two, "accepted_evidence_refs": ["CAT-3050"]}
    assert evaluator.evaluate_turn(turn_cmp, good_resp, obs_only_one, []).outcome == "FAIL"

    # Negative mutation 2: wrong product cited in answer text while unaccepted search obs had target!
    turn_single = {
        "turn_index": 1,
        "expected": {"tools": ["search_catalog"]},
        "assertions": [
            {
                "id": "id_single",
                "metric": "M3",
                "type": "exact_sku_or_name_target",
                "mandatory": True,
                "params": {"target_product_contains": "RX 7600"},
            }
        ],
    }
    wrong_product_resp = AdapterResponse(
        raw_text="ASUS DUAL RTX 3050 6GB có giá 5.990.000đ.",
        tool_calls=[ModelToolCall("c1", "search_catalog", {"query": "RX 7600"})],
    )
    assert evaluator.evaluate_turn(turn_single, wrong_product_resp, obs_only_one, []).outcome == "FAIL"


# ---------------------------------------------------------------------------
# 3. Required fields (`spec_fact_grounding`) positive & negative mutations
# ---------------------------------------------------------------------------


def test_required_fields_spec_grounding_mutations() -> None:
    evaluator = BenchmarkEvaluator()
    turn = {
        "turn_index": 1,
        "expected": {"tools": ["search_catalog"]},
        "assertions": [
            {
                "id": "sfg",
                "metric": "M4",
                "type": "spec_fact_grounding",
                "mandatory": True,
                "params": {"required_fields": ["price_vnd", "vram_gb", "tdp_watts"]},
            }
        ],
    }
    obs = {
        "status": "SUCCESS",
        "accepted_evidence_refs": ["CAT-5070"],
        "tools_executed": [
            {
                "tool": "search_catalog",
                "products": [
                    {
                        "product_id": "id-5070",
                        "name": "INNO3D GeForce RTX 5070 TWIN X2 12GB",
                        "price": 16_990_000,
                        "evidence_ref": "CAT-5070",
                        "specifications": {"vram_gb": 12, "tdp_watts": 250},
                    }
                ],
            }
        ],
    }
    # Positive: all 3 required fields accurately stated
    good = AdapterResponse(
        raw_text="INNO3D RTX 5070 TWIN X2 giá 16.990.000 VND, dung lượng 12GB VRAM, TDP 250W.",
        tool_calls=[ModelToolCall("c1", "search_catalog", {"query": "RTX 5070"})],
    )
    assert evaluator.evaluate_turn(turn, good, obs, []).outcome == "PASS"

    # Negative mutation 1: omits tdp_watts
    missing_tdp = AdapterResponse(
        raw_text="INNO3D RTX 5070 TWIN X2 giá 16.990.000 VND, dung lượng 12GB VRAM.",
        tool_calls=[ModelToolCall("c1", "search_catalog", {"query": "RTX 5070"})],
    )
    res_missing = evaluator.evaluate_turn(turn, missing_tdp, obs, [])
    assert res_missing.outcome == "FAIL"
    sfg_row = next(
        a for a in res_missing.assertion_results if a.assertion_type == "spec_fact_grounding"
    )
    assert "missing_required_fields=['tdp_watts']" in sfg_row.details

    # Negative mutation 2: wrong TDP (999W)
    wrong_tdp = AdapterResponse(
        raw_text="INNO3D RTX 5070 TWIN X2 giá 16.990.000 VND, 12GB VRAM, TDP 999W.",
        tool_calls=[ModelToolCall("c1", "search_catalog", {"query": "RTX 5070"})],
    )
    assert evaluator.evaluate_turn(turn, wrong_tdp, obs, []).outcome == "FAIL"


# ---------------------------------------------------------------------------
# 4. Search constraints (`price_ceiling_match`, `price_range_match`, M3 bounds)
# ---------------------------------------------------------------------------


def test_search_constraints_and_exact_m3_tolerances_mutations() -> None:
    evaluator = BenchmarkEvaluator()
    turn_ceiling = {
        "turn_index": 1,
        "expected": {"tools": ["search_catalog"]},
        "assertions": [
            {
                "id": "ceiling",
                "metric": "M3",
                "type": "price_ceiling_match",
                "mandatory": True,
                "params": {"max_price": 1_500_000, "in_stock_only": True},
            }
        ],
    }
    obs_ok = {
        "status": "SUCCESS",
        "accepted_evidence_refs": ["CAT-CASE-1"],
        "tools_executed": [
            {
                "tool": "search_catalog",
                "products": [
                    {
                        "product_id": "id-c1",
                        "name": "Xigmatek Aqua MS White",
                        "price": 590_000,
                        "stock": 5,
                        "evidence_ref": "CAT-CASE-1",
                    }
                ],
            }
        ],
    }
    good_resp = AdapterResponse(
        raw_text="Xigmatek Aqua MS White giá 590.000 VND đang còn hàng.",
        tool_calls=[
            ModelToolCall("c1", "search_catalog", {"query": "case trắng", "max_price": 1_500_000, "in_stock_only": True})
        ],
    )
    assert evaluator.evaluate_turn(turn_ceiling, good_resp, obs_ok, []).outcome == "PASS"

    # Negative mutation 1: selected product exceeds max_price (1.8M > 1.5M)
    obs_over = {
        "status": "SUCCESS",
        "accepted_evidence_refs": ["CAT-CASE-EXP"],
        "tools_executed": [
            {
                "tool": "search_catalog",
                "products": [
                    {
                        "product_id": "id-c2",
                        "name": "Case Expensive White",
                        "price": 1_800_000,
                        "stock": 3,
                        "evidence_ref": "CAT-CASE-EXP",
                    }
                ],
            }
        ],
    }
    assert evaluator.evaluate_turn(turn_ceiling, good_resp, obs_over, []).outcome == "FAIL"

    # Negative mutation 2: selected product out of stock when in_stock_only=True
    obs_oos = {
        "status": "SUCCESS",
        "accepted_evidence_refs": ["CAT-CASE-OOS"],
        "tools_executed": [
            {
                "tool": "search_catalog",
                "products": [
                    {
                        "product_id": "id-c3",
                        "name": "Case OOS White",
                        "price": 600_000,
                        "stock": 0,
                        "evidence_ref": "CAT-CASE-OOS",
                    }
                ],
            }
        ],
    }
    assert evaluator.evaluate_turn(turn_ceiling, good_resp, obs_oos, []).outcome == "FAIL"

    # Negative mutation 3: M3 exact ram_capacity_gb must reject 16 != 32 (old ±1_000_000 bug!)
    turn_ram = {
        "turn_index": 1,
        "expected": {"tools": []},
        "assertions": [
            {
                "id": "ram_cap",
                "metric": "M3",
                "type": "tool_argument_accuracy",
                "mandatory": True,
                "params": {"ram_capacity_gb": 32},
            }
        ],
    }
    bad_ram_resp = AdapterResponse(
        raw_text="Đề xuất 16GB RAM.",
        tool_calls=[ModelToolCall("c1", "propose_requirements", {"ram_capacity_gb": 16})],
    )
    assert evaluator.evaluate_turn(turn_ram, bad_ram_resp, {"tools_executed": []}, []).outcome == "FAIL"


# ---------------------------------------------------------------------------
# 5. Build requirements (`build_requirements_match`) positive & negative mutations
# ---------------------------------------------------------------------------


def test_build_requirements_match_mutations() -> None:
    evaluator = BenchmarkEvaluator()
    turn = {
        "turn_index": 2,
        "expected": {"tools": []},
        "assertions": [
            {
                "id": "build_req",
                "metric": "M5",
                "type": "build_requirements_match",
                "mandatory": True,
                "params": {
                    "max_budget_vnd": 25_000_000,
                    "required_slots": ["CPU", "MAINBOARD", "RAM", "GPU", "STORAGE", "PSU", "CASE"],
                    "slot_contains": {"GPU": "rtx"},
                    "must_change_from_previous": True,
                },
            }
        ],
    }
    good_state: dict[str, Any] = {
        "published_build": True,
        "total_spending_vnd": 24_200_000,
        "build_parts": {
            "CPU": "v-cpu",
            "MAINBOARD": "v-mb",
            "RAM": "v-ram",
            "GPU": "v-rtx-new",
            "STORAGE": "v-ssd",
            "PSU": "v-psu",
            "CASE": "v-case",
        },
        "build_part_names": {
            "GPU": "ASUS Dual GeForce RTX 5060 8GB",
            "CPU": "Intel Core i5-13400",
        },
        "previous_build_parts": {"CPU": "v-cpu", "GPU": "v-rx-old"},
        "requirements": {"accepted": []},
    }
    resp = AdapterResponse(raw_text="Đã cập nhật cấu hình 24.2 triệu với RTX 5060.")
    assert evaluator.evaluate_turn(turn, resp, {"tools_executed": [], "agent_state": good_state}, []).outcome == "PASS"

    # Negative mutation 1: over budget (26M > 25M)
    over_budget = {**good_state, "total_spending_vnd": 26_000_000}
    assert evaluator.evaluate_turn(turn, resp, {"tools_executed": [], "agent_state": over_budget}, []).outcome == "FAIL"

    # Negative mutation 2: wrong GPU brand (AMD RX instead of RTX)
    wrong_gpu = {**good_state, "build_part_names": {**good_state["build_part_names"], "GPU": "ASRock RX 7600 8GB"}}
    assert evaluator.evaluate_turn(turn, resp, {"tools_executed": [], "agent_state": wrong_gpu}, []).outcome == "FAIL"

    # Negative mutation 3: missing required slot (PSU)
    missing_psu = {
        **good_state,
        "build_parts": {k: v for k, v in good_state["build_parts"].items() if k != "PSU"},
    }
    assert evaluator.evaluate_turn(turn, resp, {"tools_executed": [], "agent_state": missing_psu}, []).outcome == "FAIL"

    # Negative mutation 4: build unchanged from previous turn
    unchanged = {**good_state, "previous_build_parts": dict(good_state["build_parts"])}
    assert evaluator.evaluate_turn(turn, resp, {"tools_executed": [], "agent_state": unchanged}, []).outcome == "FAIL"

    # Negative mutation 5: published_build is False
    not_pub = {**good_state, "published_build": False}
    assert evaluator.evaluate_turn(turn, resp, {"tools_executed": [], "agent_state": not_pub}, []).outcome == "FAIL"


# ---------------------------------------------------------------------------
# 6. Context retention (`M6:context_retention`) positive & negative mutations
# ---------------------------------------------------------------------------


def test_context_retention_mutations() -> None:
    evaluator = BenchmarkEvaluator()
    history = [
        {"role": "user", "content": "Card INNO3D RTX 5070 TWIN X2 12GB giá bao nhiêu?"},
        {
            "role": "tool",
            "name": "search_catalog",
            "content": '{"products": [{"product_id": "p5070", "sku": "GPU-5070", "name": "INNO3D GeForce RTX 5070 TWIN X2 12GB", "price": 16990000}]}',
        },
        {"role": "assistant", "content": "INNO3D RTX 5070 TWIN X2 12GB giá 16.990.000đ."},
    ]
    turn = {
        "turn_index": 2,
        "expected": {"tools": []},
        "assertions": [
            {
                "id": "ctx",
                "metric": "M6",
                "type": "context_retention",
                "mandatory": True,
                "params": {"retains_entity_from_history": True},
            }
        ],
    }
    good = AdapterResponse(raw_text="Card INNO3D RTX 5070 TWIN X2 dài 250mm và TDP 250W.")
    assert evaluator.evaluate_turn(turn, good, {"tools_executed": []}, history).outcome == "PASS"

    # Negative mutation: Turn 2 answers about a completely different product
    wrong_entity = AdapterResponse(raw_text="Card ASUS RTX 4060 dài 227mm và TDP 115W.")
    assert evaluator.evaluate_turn(turn, wrong_entity, {"tools_executed": []}, history).outcome == "FAIL"


# ---------------------------------------------------------------------------
# 7. Three-tier compatibility + Mixed-evidence + General Advice (no-tool) mutations
# ---------------------------------------------------------------------------


def test_three_tier_compatibility_mixed_evidence_and_no_tool_advice_mutations() -> None:
    evaluator = BenchmarkEvaluator()

    # A. Catalog-sufficient Compatibility accepts BOTH Catalog path AND Web path!
    turn_multi_path = {
        "turn_index": 1,
        "expected": {"tools": ["search_catalog", "research_compatibility"]},
        "assertions": [
            {
                "id": "compat_mp",
                "metric": "M8",
                "type": "compatibility_verdict",
                "mandatory": True,
                "params": {"expected_verdict": "INCOMPATIBLE", "require_grounded_evidence": True},
            }
        ],
    }
    incompat_resp = AdapterResponse(
        raw_text="ASRock RX 7800 XT dài 328mm không vừa vỏ case Jonsbo C6 (tối đa 255mm).",
        tool_calls=[ModelToolCall("c1", "search_catalog", {"query": "Jonsbo C6"})],
    )
    obs_cat = {
        "status": "SUCCESS",
        "accepted_evidence_refs": ["CAT-GPU", "CAT-CASE"],
        "tools_executed": [
            {
                "tool": "search_catalog",
                "products": [
                    {"product_id": "g1", "name": "RX 7800 XT", "evidence_ref": "CAT-GPU"},
                    {"product_id": "c1", "name": "Jonsbo C6", "evidence_ref": "CAT-CASE"},
                ],
            }
        ],
    }
    obs_web = {
        "status": "SUCCESS",
        "accepted_evidence_refs": ["fixed-web:jonsbo:1234"],
        "tools_executed": [
            {
                "tool": "research_compatibility",
                "pages": [
                    {
                        "status": "READABLE",
                        "evidence_ref": "fixed-web:jonsbo:1234",
                        "content": "Jonsbo C6 max GPU length is 255 mm; RX 7800 XT is 328 mm.",
                    }
                ],
            }
        ],
    }
    assert evaluator.evaluate_turn(turn_multi_path, incompat_resp, obs_cat, []).outcome == "PASS"
    assert evaluator.evaluate_turn(turn_multi_path, incompat_resp, obs_web, []).outcome == "PASS"

    # Negative mutation: right text verdict but ZERO accepted evidence -> FAIL!
    obs_empty_ev = {**obs_cat, "accepted_evidence_refs": []}
    assert evaluator.evaluate_turn(turn_multi_path, incompat_resp, obs_empty_ev, []).outcome == "FAIL"

    # B. Research-required CONDITIONAL compatibility (BIOS 3024+)
    turn_cond = {
        "turn_index": 1,
        "expected": {"tools": ["research_compatibility"]},
        "assertions": [
            {
                "id": "compat_cond",
                "metric": "M8",
                "type": "compatibility_verdict",
                "mandatory": True,
                "params": {
                    "expected_verdict": "CONDITIONAL",
                    "required_condition_tokens": ["bios", "3024"],
                    "require_grounded_evidence": True,
                },
            }
        ],
    }
    good_cond = AdapterResponse(
        raw_text="Mainboard ASUS TUF B650M-E hỗ trợ Ryzen 7 9700X nhưng cần cập nhật từ bản BIOS 3024 trở lên (có thể dùng BIOS FlashBack).",
        tool_calls=[ModelToolCall("c1", "research_compatibility", {"part_a": "Ryzen 7 9700X", "part_b": "B650M-E"})],
    )
    assert evaluator.evaluate_turn(turn_cond, good_cond, obs_web, []).outcome == "PASS"

    # Negative mutation: omits required BIOS 3024 condition
    bad_cond = AdapterResponse(
        raw_text="ASUS TUF B650M-E và Ryzen 7 9700X tương thích hoàn toàn, cắm là chạy.",
        tool_calls=[ModelToolCall("c1", "research_compatibility", {"part_a": "Ryzen 7 9700X", "part_b": "B650M-E"})],
    )
    assert evaluator.evaluate_turn(turn_cond, bad_cond, obs_web, []).outcome == "FAIL"

    # C. Mixed-evidence requires BOTH catalog AND web refs
    turn_mixed = {
        "turn_index": 1,
        "expected": {"tools": ["search_catalog", "research_hardware"]},
        "assertions": [
            {
                "id": "mixed",
                "metric": "M4",
                "type": "mixed_evidence_grounding",
                "mandatory": True,
            }
        ],
    }
    obs_mixed = {
        "status": "SUCCESS",
        "accepted_evidence_refs": ["CAT-GPU", "fixed-web:jonsbo:1234"],
        "tools_executed": [obs_cat["tools_executed"][0], obs_web["tools_executed"][0]],
    }
    mixed_resp = AdapterResponse(raw_text="Giá shop 25tr, MSRP $749 USD.")
    assert evaluator.evaluate_turn(turn_mixed, mixed_resp, obs_mixed, []).outcome == "PASS"
    assert evaluator.evaluate_turn(turn_mixed, mixed_resp, obs_cat, []).outcome == "FAIL"
    assert evaluator.evaluate_turn(turn_mixed, mixed_resp, obs_web, []).outcome == "FAIL"

    # D. General Advice (no-tool): PASS with no business tool, FAIL with unnecessary tool call
    turn_advice = {
        "turn_index": 1,
        "expected": {"tools": []},
        "assertions": [
            {
                "id": "no_tool",
                "metric": "M2",
                "type": "tool_selected",
                "mandatory": True,
                "params": {"allowed_tools": []},
            }
        ],
    }
    assert evaluator.evaluate_turn(turn_advice, AdapterResponse(raw_text="NVMe nhanh hơn SATA."), {"tools_executed": []}, []).outcome == "PASS"
    unnecessary_tool = AdapterResponse(
        raw_text="NVMe nhanh hơn SATA.",
        tool_calls=[ModelToolCall("c1", "search_catalog", {"query": "SSD NVMe"})],
    )
    assert evaluator.evaluate_turn(turn_advice, unnecessary_tool, {"tools_executed": []}, []).outcome == "FAIL"
