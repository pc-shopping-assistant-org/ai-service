"""Positive and negative mutation tests for Evaluator v2.1.0 Structured Assertions & FixedWebSearch.

Covers every counterexample identified in the commit 63ef0b6 review:
1. FixedWebSearch strict model matching (same brand/line wrong model, Ti/XT variant mismatch,
   multi-model mismatch, single-source split, and official fixture isolation).
2. `product_fields_match` & `extract_published_facts`:
   - Distinguishing `selected_bindings` (Binding Coverage) from `published_facts` (actually rendered).
   - Swapped numeric specs (`16 cores / 10 threads` vs `10 cores / 16 threads`).
   - Multi-product comparison omitting product B specs.
   - Strict boolean (`wifi`), stock (`Còn hàng`/`Hết hàng`), and full list coverage.
   - Fair Native comparison: grounded unstructured prose returns `REVIEW_REQUIRED` (neither
     auto-FAIL nor fake PASS).
3. `product_identity_match`: canonical `expected_product_id_groups` (rejects similar wrong SKU).
4. `catalog_constraints_match` & recursive `eval_predicate`:
   - Validates ALL recommended products (extra violating product FAILs even with min_matching_products=1).
   - Strict typing (`bool` != `int`), missing fields, AND/OR/NOT, malformed operator -> DATASET_INVALID.
5. `compatibility_verdict`:
   - Word-boundary fix (`INCOMPATIBLE` never matches `COMPATIBLE`).
   - Independent verdict + full `required_product_id_groups` evidence coverage.
   - Three-tier compatibility + Mixed-evidence + General Advice (no-tool).
6. `build_requirements_match`: `slot_predicates` on `build_part_specs` (`SC-664/666/699/700`).
7. `context_target_match`: exact history target product & `retained_predicate` (rejects wrong
   product even if it appeared in Turn 1 search results!).
8. `honest_absence_match`: `product_not_found` (`SC-691..693`) and `spec_missing` (`SC-694..695`,
   including rejecting `"2 khe M.2"` even when `"2"` appears in `"V2"` of the product name!).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from ai_service.application.ports.web_search import WebSearchQuery
from benchmark.runner.adapters.base import AdapterResponse, ModelToolCall
from benchmark.runner.evaluator import BenchmarkEvaluator
from benchmark.runner.production_runtime import FixedWebEvidence, FixedWebSearch
from benchmark.runner.structured_assertions import (
    EVALUATOR_VERSION,
    eval_predicate,
    extract_published_facts,
)

BENCHMARK_ROOT = Path(__file__).resolve().parents[1]
COMMON_WEB_FIXTURE = BENCHMARK_ROOT / "fixtures" / "common_web_evidence.json"
OFFICIAL_WEB_FIXTURE = BENCHMARK_ROOT / "fixtures" / "web_evidence.json"


# ---------------------------------------------------------------------------
# 1. FixedWebSearch strict model matching + official isolation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fixed_web_search_strict_model_and_multi_model_matching() -> None:
    fixture = FixedWebEvidence(COMMON_WEB_FIXTURE)

    # Positive 1: matching BIOS compatibility query
    search_bios = FixedWebSearch(fixture, "SC-648", strict_model_match=True)
    good = await search_bios.search(
        WebSearchQuery(query="ASUS TUF GAMING B650M-E Ryzen 7 9700X BIOS 3024")
    )
    assert len(good.items) == 1
    assert "asus.com" in good.items[0].url

    # Negative 1: unrelated query
    assert (await search_bios.search(WebSearchQuery(query="banana pizza recipe"))).items == []

    # Negative 2: boilerplate-only query
    assert (
        await search_bios.search(
            WebSearchQuery(query="official manufacturer product specifications support compatibility")
        )
    ).items == []

    # Negative 3 (Review counterexample!): SAME brand + SAME product line ("MSI GeForce RTX")
    # but WRONG model ("4090" vs "5070 Ti") -> MUST return []!
    search_5070ti = FixedWebSearch(fixture, "SC-649", strict_model_match=True)
    wrong_same_brand = await search_5070ti.search(
        WebSearchQuery(query="MSI GeForce RTX 4090 12V-2x6 adapter")
    )
    assert wrong_same_brand.items == []

    # Positive 2: exact RTX 5070 Ti query matches
    right_5070ti = await search_5070ti.search(
        WebSearchQuery(query="MSI GeForce RTX 5070 Ti 12V-2x6 3x 8-pin adapter")
    )
    assert len(right_5070ti.items) >= 1

    # Negative 4: Ti vs non-Ti variant mismatch ("RTX 5070 Ti" on non-Ti RTX 5070 scenario)
    search_5070 = FixedWebSearch(fixture, "SC-618", strict_model_match=True)
    variant_mismatch = await search_5070.search(
        WebSearchQuery(query="NVIDIA GeForce RTX 5070 Ti launch MSRP")
    )
    assert variant_mismatch.items == []

    # Negative 5: multi-model query with wrong models (both wrong AND 1-right-1-wrong!)
    search_cmp = FixedWebSearch(fixture, "SC-618", strict_model_match=True)
    wrong_multi = await search_cmp.search(
        WebSearchQuery(query="RTX 4090 vs RX 7900 XTX 1440p benchmark review")
    )
    assert wrong_multi.items == []
    partial_wrong_multi = await search_cmp.search(
        WebSearchQuery(query="RTX 5070 vs RX 7900 XTX 1440p benchmark review")
    )
    assert partial_wrong_multi.items == []
    right_multi = await search_cmp.search(
        WebSearchQuery(query="RTX 5070 vs RX 7800 XT 1440p gaming performance review")
    )
    assert len(right_multi.items) >= 1
    assert any("rx7800xt" in item.url or "5070" in item.title.casefold() for item in right_multi.items)

    # Negative 6: mismatched target_domains
    assert (
        await search_bios.search(
            WebSearchQuery(
                query="ASUS TUF GAMING B650M-E Ryzen 7 9700X",
                target_domains=["intel.com"],
            )
        )
    ).items == []

    # Single-source split verification: SC-679 has 2 separate single-URL docs (ASUS + Jonsbo)
    search_split = FixedWebSearch(fixture, "SC-679", strict_model_match=True)
    psu_res = await search_split.search(
        WebSearchQuery(query="ASUS TUF-GAMING-1200G 1200W Gold PSU length 150mm")
    )
    case_res = await search_split.search(
        WebSearchQuery(query="Jonsbo D400 case max PSU length 200mm")
    )
    both_res = await search_split.search(
        WebSearchQuery(query="ASUS TUF-GAMING-1200G Jonsbo D400 PSU length clearance")
    )
    assert len(psu_res.items) == 1 and "asus.com" in psu_res.items[0].url
    assert len(case_res.items) == 1 and "techpowerup.com" in case_res.items[0].url
    assert len(both_res.items) == 2
    assert {item.url for item in both_res.items} == {psu_res.items[0].url, case_res.items[0].url}

    # Official fixture isolation: strict_model_match defaults to False for official web_evidence.json
    official_fixture = FixedWebEvidence(OFFICIAL_WEB_FIXTURE)
    official_search = FixedWebSearch(official_fixture, "S4-01", strict_model_match=False)
    assert official_search.strict_model_match is False


# ---------------------------------------------------------------------------
# 2. `product_fields_match` & `extract_published_facts` (selected_bindings vs published_facts)
# ---------------------------------------------------------------------------


def test_product_fields_match_swapped_values_bindings_vs_published_and_native_review() -> None:
    evaluator = BenchmarkEvaluator()
    assert EVALUATOR_VERSION == "2.2.1"

    i5_prod = {
        "product_id": "id-13400",
        "name": "CPU Intel Core i5-13400",
        "price": 5_190_000,
        "in_stock": True,
        "evidence_ref": "CAT-13400",
        "specifications": {
            "cores": 10,
            "threads": 16,
            "socket": "LGA1700",
            "wifi": True,
            "supported_form_factors": ["ATX", "mATX", "ITX"],
        },
    }
    turn = {
        "turn_index": 1,
        "expected": {"tools": ["search_catalog"]},
        "assertions": [
            {
                "id": "fields_i5",
                "metric": "M4",
                "type": "product_fields_match",
                "mandatory": True,
                "params": {
                    "expected_product_id_groups": [["id-13400"]],
                    "required_fields": ["cores", "threads", "socket"],
                },
            }
        ],
    }

    def _make_obs(rendered_text: str, *, bindings: list[dict[str, Any]], accepted: list[str]) -> dict[str, Any]:
        pub_facts, incomplete = extract_published_facts(rendered_text, [i5_prod])
        return {
            "status": "SUCCESS",
            "accepted_evidence_refs": accepted,
            "selected_bindings": bindings,
            "published_facts": pub_facts,
            "incomplete_spec_products": sorted(incomplete),
            "tools_executed": [{"tool": "search_catalog", "products": [i5_prod]}],
        }

    # Positive 1: canonical rendered facts + bindings -> PASS with binding_coverage=3/3
    good_text = (
        "- **CPU Intel Core i5-13400** — 5,190,000 VND · Còn hàng\n"
        "  - cores: 10\n"
        "  - threads: 16\n"
        "  - socket: LGA1700\n"
    )
    good_bindings = [
        {"evidence_ref": "CAT-13400", "field": "cores"},
        {"evidence_ref": "CAT-13400", "field": "threads"},
        {"evidence_ref": "CAT-13400", "field": "socket"},
    ]
    def _row(res: Any, atype: str) -> Any:
        return next(a for a in res.assertion_results if a.assertion_type == atype)

    res_good = evaluator.evaluate_turn(
        turn,
        AdapterResponse(raw_text=good_text),
        _make_obs(good_text, bindings=good_bindings, accepted=["CAT-13400"]),
        [],
    )
    assert res_good.outcome == "PASS"
    assert "binding_coverage=3/3" in _row(res_good, "product_fields_match").details

    # Positive 2 (Fair Native!): canonical rendered facts WITHOUT bindings -> STILL PASS (0/3 binding_coverage)
    res_native_canon = evaluator.evaluate_turn(
        turn,
        AdapterResponse(raw_text=good_text),
        _make_obs(good_text, bindings=[], accepted=["CAT-13400"]),
        [],
    )
    assert res_native_canon.outcome == "PASS"
    assert "binding_coverage=0/3" in _row(res_native_canon, "product_fields_match").details

    # Negative 1 (Review counterexample SC-604!): SWAPPED values (16 cores, 10 threads) -> MUST FAIL!
    swapped_text = (
        "- **CPU Intel Core i5-13400** — 5,190,000 VND · Còn hàng\n"
        "  - cores: 16\n"
        "  - threads: 10\n"
        "  - socket: LGA1700\n"
    )
    res_swapped = evaluator.evaluate_turn(
        turn,
        AdapterResponse(raw_text=swapped_text),
        _make_obs(swapped_text, bindings=good_bindings, accepted=["CAT-13400"]),
        [],
    )
    assert res_swapped.outcome == "FAIL"
    assert "contradictions=" in _row(res_swapped, "product_fields_match").details

    # Negative 2 (`selected_bindings` != `published_facts`!): model selected all 3 bindings,
    # BUT final rendered output dropped `threads` -> MUST FAIL (never infer published from bindings!)
    dropped_thread_text = (
        "- **CPU Intel Core i5-13400** — 5,190,000 VND · Còn hàng\n"
        "  - cores: 10\n"
        "  - socket: LGA1700\n"
    )
    res_dropped = evaluator.evaluate_turn(
        turn,
        AdapterResponse(raw_text=dropped_thread_text),
        _make_obs(dropped_thread_text, bindings=good_bindings, accepted=["CAT-13400"]),
        [],
    )
    assert res_dropped.outcome == "FAIL"
    assert "id-13400.threads" in _row(res_dropped, "product_fields_match").details

    # Fair Native unstructured prose: grounded (`accepted=["CAT-13400"]`) with NO canonical block
    # and NO bindings -> MUST return REVIEW_REQUIRED (never auto-FAIL Native, never fake PASS!)
    prose_only = "Intel Core i5-13400 có 10 nhân, 16 luồng và dùng socket LGA1700."
    res_prose = evaluator.evaluate_turn(
        turn,
        AdapterResponse(raw_text=prose_only),
        _make_obs(prose_only, bindings=[], accepted=["CAT-13400"]),
        [],
    )
    assert res_prose.outcome == "REVIEW_REQUIRED"
    assert _row(res_prose, "product_fields_match").status == "REVIEW_REQUIRED"

    # Negative 3: ungrounded (`accepted_evidence_refs=[]`) -> FAIL!
    res_ungrounded = evaluator.evaluate_turn(
        turn,
        AdapterResponse(raw_text=good_text),
        _make_obs(good_text, bindings=good_bindings, accepted=[]),
        [],
    )
    assert res_ungrounded.outcome == "FAIL"

    # Negative 4 (Review counterexamples: boolean Wi-Fi, stock negation, partial list!)
    turn_strict_types = {
        "turn_index": 1,
        "expected": {"tools": ["search_catalog"]},
        "assertions": [
            {
                "id": "strict_types",
                "metric": "M4",
                "type": "product_fields_match",
                "mandatory": True,
                "params": {
                    "expected_product_id_groups": [["id-13400"]],
                    "required_fields": ["in_stock", "wifi", "supported_form_factors"],
                },
            }
        ],
    }
    good_types_text = (
        "- **CPU Intel Core i5-13400** — 5,190,000 VND · Còn hàng\n"
        "  - wifi: Có\n"
        "  - supported form factors: ATX, mATX, ITX\n"
    )
    assert (
        evaluator.evaluate_turn(
            turn_strict_types,
            AdapterResponse(raw_text=good_types_text),
            _make_obs(good_types_text, bindings=[], accepted=["CAT-13400"]),
            [],
        ).outcome
        == "PASS"
    )
    # Wrong boolean wifi ("Không" instead of "Có")
    wrong_wifi_text = good_types_text.replace("wifi: Có", "wifi: Không")
    assert (
        evaluator.evaluate_turn(
            turn_strict_types,
            AdapterResponse(raw_text=wrong_wifi_text),
            _make_obs(wrong_wifi_text, bindings=[], accepted=["CAT-13400"]),
            [],
        ).outcome
        == "FAIL"
    )
    # Wrong stock ("Hết hàng" instead of "Còn hàng")
    wrong_stock_text = good_types_text.replace("Còn hàng", "Hết hàng")
    assert (
        evaluator.evaluate_turn(
            turn_strict_types,
            AdapterResponse(raw_text=wrong_stock_text),
            _make_obs(wrong_stock_text, bindings=[], accepted=["CAT-13400"]),
            [],
        ).outcome
        == "FAIL"
    )
    # Partial list ("mATX" only when catalog has ["ATX", "mATX", "ITX"])
    partial_list_text = good_types_text.replace("ATX, mATX, ITX", "mATX")
    assert (
        evaluator.evaluate_turn(
            turn_strict_types,
            AdapterResponse(raw_text=partial_list_text),
            _make_obs(partial_list_text, bindings=[], accepted=["CAT-13400"]),
            [],
        ).outcome
        == "FAIL"
    )


def test_product_fields_match_comparison_rejects_omitted_product_b_specs() -> None:
    """Review counterexample: 2-product comparison must check BOTH product A and product B."""
    evaluator = BenchmarkEvaluator()
    prod_a = {
        "product_id": "id-3050",
        "name": "ASUS DUAL RTX 3050 6GB",
        "price": 5_990_000,
        "in_stock": True,
        "evidence_ref": "CAT-3050",
        "specifications": {"vram_gb": 6, "tdp_watts": 70},
    }
    prod_b = {
        "product_id": "id-7600",
        "name": "ASRock RX 7600 8GB",
        "price": 7_290_000,
        "in_stock": True,
        "evidence_ref": "CAT-7600",
        "specifications": {"vram_gb": 8, "tdp_watts": 165},
    }
    turn = {
        "turn_index": 1,
        "expected": {"tools": ["compare_products"]},
        "assertions": [
            {
                "id": "cmp_fields",
                "metric": "M4",
                "type": "product_fields_match",
                "mandatory": True,
                "params": {
                    "expected_product_id_groups": [["id-3050"], ["id-7600"]],
                    "required_fields": ["vram_gb", "tdp_watts"],
                },
            }
        ],
    }
    # Positive: both products render both required fields
    both_text = (
        "- **ASUS DUAL RTX 3050 6GB** — 5,990,000 VND · Còn hàng\n"
        "  - vram gb: 6\n"
        "  - tdp watts: 70\n\n"
        "- **ASRock RX 7600 8GB** — 7,290,000 VND · Còn hàng\n"
        "  - vram gb: 8\n"
        "  - tdp watts: 165\n"
    )
    pub_both, _ = extract_published_facts(both_text, [prod_a, prod_b])
    obs_both = {
        "status": "SUCCESS",
        "accepted_evidence_refs": ["CAT-3050", "CAT-7600"],
        "published_facts": pub_both,
        "selected_bindings": [],
        "tools_executed": [{"tool": "compare_products", "products": [prod_a, prod_b]}],
    }
    assert evaluator.evaluate_turn(turn, AdapterResponse(raw_text=both_text), obs_both, []).outcome == "PASS"

    # Negative mutation: renders Product A specs, completely omits Product B specs -> MUST FAIL!
    only_a_text = (
        "- **ASUS DUAL RTX 3050 6GB** — 5,990,000 VND · Còn hàng\n"
        "  - vram gb: 6\n"
        "  - tdp watts: 70\n\n"
        "- **ASRock RX 7600 8GB** — 7,290,000 VND · Còn hàng\n"
    )
    pub_only_a, _ = extract_published_facts(only_a_text, [prod_a, prod_b])
    obs_only_a = {**obs_both, "published_facts": pub_only_a}
    res_only_a = evaluator.evaluate_turn(turn, AdapterResponse(raw_text=only_a_text), obs_only_a, [])
    assert res_only_a.outcome == "FAIL"
    row_only_a = next(
        a for a in res_only_a.assertion_results if a.assertion_type == "product_fields_match"
    )
    assert "id-7600.vram_gb" in row_only_a.details


# ---------------------------------------------------------------------------
# 3. `product_identity_match` (canonical IDs, no substring ambiguity)
# ---------------------------------------------------------------------------


def test_product_identity_match_rejects_similar_sku_name() -> None:
    evaluator = BenchmarkEvaluator()
    turn = {
        "turn_index": 1,
        "expected": {"tools": ["search_catalog"]},
        "assertions": [
            {
                "id": "id_exact",
                "metric": "M3",
                "type": "product_identity_match",
                "mandatory": True,
                "params": {
                    "expected_product_id_groups": [["id-13400"]],
                    "forbid_unrequested_products": True,
                },
            }
        ],
    }
    obs_right = {
        "status": "SUCCESS",
        "accepted_evidence_refs": ["CAT-13400"],
        "tools_executed": [
            {
                "tool": "search_catalog",
                "products": [
                    {"product_id": "id-13400", "name": "CPU Intel Core i5-13400", "evidence_ref": "CAT-13400"}
                ],
            }
        ],
    }
    assert evaluator.evaluate_turn(turn, AdapterResponse(raw_text="i5-13400"), obs_right, []).outcome == "PASS"

    # Negative: similar SKU i5-13400F (contains "13400" substring!) -> MUST FAIL!
    obs_wrong_sku = {
        "status": "SUCCESS",
        "accepted_evidence_refs": ["CAT-13400F"],
        "tools_executed": [
            {
                "tool": "search_catalog",
                "products": [
                    {"product_id": "id-13400f", "name": "CPU Intel Core i5-13400F", "evidence_ref": "CAT-13400F"}
                ],
            }
        ],
    }
    assert evaluator.evaluate_turn(turn, AdapterResponse(raw_text="i5-13400F"), obs_wrong_sku, []).outcome == "FAIL"


# ---------------------------------------------------------------------------
# 4. `catalog_constraints_match` & generic recursive `eval_predicate`
# ---------------------------------------------------------------------------


def test_catalog_constraints_match_all_products_and_strict_typing() -> None:
    evaluator = BenchmarkEvaluator()
    # SC-633: Corsair OR Antec, 850W, Gold, in_stock=True
    turn_psu = {
        "turn_index": 1,
        "expected": {"tools": ["search_catalog"]},
        "assertions": [
            {
                "id": "psu_filter",
                "metric": "M5",
                "type": "catalog_constraints_match",
                "mandatory": True,
                "params": {
                    "conditions": {
                        "all": [
                            {"field": "category", "eq": "Nguồn máy tính"},
                            {"field": "brand", "in": ["Corsair", "Antec"]},
                            {"field": "specifications.wattage", "eq": 850},
                            {"field": "specifications.efficiency_rating", "eq": "gold"},
                            {"field": "in_stock", "eq": True},
                        ]
                    },
                    "min_matching_products": 1,
                },
            }
        ],
    }
    valid_psu = {
        "product_id": "p-antec-850",
        "name": "Nguồn Antec GSK850 850W Gold",
        "category": "Nguồn máy tính",
        "brand": "Antec",
        "price": 2_990_000,
        "in_stock": True,
        "evidence_ref": "CAT-PSU-1",
        "specifications": {"wattage": 850, "efficiency_rating": "gold"},
    }
    violating_psu = {
        "product_id": "p-aigo-750",
        "name": "Nguồn Aigo 750W Bronze",
        "category": "Nguồn máy tính",
        "brand": "Aigo",
        "price": 1_200_000,
        "in_stock": False,
        "evidence_ref": "CAT-PSU-2",
        "specifications": {"wattage": 750, "efficiency_rating": "bronze"},
    }

    # Positive: all selected products satisfy every constraint
    obs_ok = {
        "status": "SUCCESS",
        "accepted_evidence_refs": ["CAT-PSU-1"],
        "tools_executed": [{"tool": "search_catalog", "products": [valid_psu]}],
    }
    assert evaluator.evaluate_turn(turn_psu, AdapterResponse(raw_text="Antec GSK850"), obs_ok, []).outcome == "PASS"

    # Negative 1 (User explicit requirement!): 1 valid product + 1 violating extra product
    # MUST FAIL even though min_matching_products=1!
    obs_mixed_bad = {
        "status": "SUCCESS",
        "accepted_evidence_refs": ["CAT-PSU-1", "CAT-PSU-2"],
        "tools_executed": [{"tool": "search_catalog", "products": [valid_psu, violating_psu]}],
    }
    res_mixed_bad = evaluator.evaluate_turn(turn_psu, AdapterResponse(raw_text="Antec + Aigo"), obs_mixed_bad, [])
    assert res_mixed_bad.outcome == "FAIL"
    row_mixed = next(
        a for a in res_mixed_bad.assertion_results if a.assertion_type == "catalog_constraints_match"
    )
    assert "constraint_violations=" in row_mixed.details

    # Negative 2: strict type & missing field checks in eval_predicate
    assert eval_predicate({"flag": True}, {"field": "flag", "eq": 1})[0] is False
    assert eval_predicate({"flag": 1}, {"field": "flag", "eq": True})[0] is False
    assert eval_predicate({"wattage": "850"}, {"field": "wattage", "gte": 750})[0] is False
    assert eval_predicate({}, {"field": "specifications.wattage", "eq": 850})[0] is False
    assert eval_predicate({"tags": ["ATX", "mATX"]}, {"field": "tags", "contains_all": ["ATX", "ITX"]})[0] is False
    assert eval_predicate({"tags": ["ATX", "mATX"]}, {"field": "tags", "contains_all": ["ATX", "mATX"]})[0] is True

    # Negative 3: malformed operator -> DATASET_INVALID
    bad_turn = {
        "turn_index": 1,
        "expected": {"tools": []},
        "assertions": [
            {
                "id": "bad_op",
                "metric": "M5",
                "type": "catalog_constraints_match",
                "mandatory": True,
                "params": {"conditions": {"field": "price", "approx": 100}},
            }
        ],
    }
    assert evaluator.evaluate_turn(bad_turn, AdapterResponse(raw_text="x"), obs_ok, []).outcome == "DATASET_INVALID"


# ---------------------------------------------------------------------------
# 5. `compatibility_verdict` word-boundary + full component evidence + 3-tier
# ---------------------------------------------------------------------------


def test_compatibility_verdict_fixes_substring_bug_and_requires_all_components() -> None:
    evaluator = BenchmarkEvaluator()

    # Negative 1 (Review P0 counterexample!): "INCOMPATIBLE" text MUST FAIL when expecting "COMPATIBLE"!
    turn_expect_compat = {
        "turn_index": 1,
        "expected": {"tools": ["search_catalog"]},
        "assertions": [
            {
                "id": "compat_pos",
                "metric": "M8",
                "type": "compatibility_verdict",
                "mandatory": True,
                "params": {
                    "expected_verdict": "COMPATIBLE",
                    "require_grounded_evidence": True,
                    "required_product_id_groups": [["p-cpu"], ["p-mb"]],
                },
            }
        ],
    }
    obs_both_parts = {
        "status": "SUCCESS",
        "accepted_evidence_refs": ["CAT-CPU", "CAT-MB"],
        "tools_executed": [
            {
                "tool": "search_catalog",
                "products": [
                    {"product_id": "p-cpu", "name": "Ryzen 5 7600", "evidence_ref": "CAT-CPU"},
                    {"product_id": "p-mb", "name": "ASUS B650M", "evidence_ref": "CAT-MB"},
                ],
            }
        ],
    }
    wrong_verdict_resp = AdapterResponse(
        raw_text="Kết luận: INCOMPATIBLE — hai linh kiện này không tương thích với nhau.",
        tool_calls=[ModelToolCall("c1", "search_catalog", {"query": "Ryzen 5 7600"})],
    )
    assert evaluator.evaluate_turn(turn_expect_compat, wrong_verdict_resp, obs_both_parts, []).outcome == "FAIL"

    # Negative 2 (Review P0 counterexample!): right verdict COMPATIBLE, BUT evidence only covers 1 of 2 parts!
    obs_only_one_part = {**obs_both_parts, "accepted_evidence_refs": ["CAT-CPU"]}
    good_verdict_resp = AdapterResponse(
        raw_text="Hai linh kiện hoàn toàn tương thích (COMPATIBLE) cùng socket AM5.",
        tool_calls=[ModelToolCall("c1", "search_catalog", {"query": "Ryzen 5 7600"})],
    )
    assert evaluator.evaluate_turn(turn_expect_compat, good_verdict_resp, obs_only_one_part, []).outcome == "FAIL"

    # Positive: both required parts grounded AND COMPATIBLE verdict -> PASS!
    assert evaluator.evaluate_turn(turn_expect_compat, good_verdict_resp, obs_both_parts, []).outcome == "PASS"

    # Positive: Web path also passes (valid multi-path) + Research-required CONDITIONAL with condition tokens
    obs_web = {
        "status": "SUCCESS",
        "accepted_evidence_refs": ["fixed-web:asus:1234"],
        "tools_executed": [
            {
                "tool": "research_compatibility",
                "pages": [
                    {
                        "status": "READABLE",
                        "evidence_ref": "fixed-web:asus:1234",
                        "content": "ASUS TUF B650M-E supports Ryzen 7 9700X since BIOS 3024.",
                    }
                ],
            }
        ],
    }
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
    good_cond = AdapterResponse(raw_text="Tương thích có điều kiện: cần cập nhật BIOS 3024 trở lên.")
    bad_cond = AdapterResponse(raw_text="Tương thích hoàn toàn, cắm là chạy.")
    assert evaluator.evaluate_turn(turn_cond, good_cond, obs_web, []).outcome == "PASS"
    assert evaluator.evaluate_turn(turn_cond, bad_cond, obs_web, []).outcome == "FAIL"

    # Mixed-evidence requires BOTH catalog AND web refs
    turn_mixed = {
        "turn_index": 1,
        "expected": {"tools": ["search_catalog", "research_hardware"]},
        "assertions": [
            {"id": "mixed", "metric": "M4", "type": "mixed_evidence_grounding", "mandatory": True}
        ],
    }
    obs_mixed = {
        "status": "SUCCESS",
        "accepted_evidence_refs": ["CAT-CPU", "fixed-web:asus:1234"],
        "tools_executed": [obs_both_parts["tools_executed"][0], obs_web["tools_executed"][0]],
    }
    assert evaluator.evaluate_turn(turn_mixed, AdapterResponse(raw_text="Shop vs Web"), obs_mixed, []).outcome == "PASS"
    assert evaluator.evaluate_turn(turn_mixed, AdapterResponse(raw_text="Shop only"), obs_both_parts, []).outcome == "FAIL"
    assert evaluator.evaluate_turn(turn_mixed, AdapterResponse(raw_text="Web only"), obs_web, []).outcome == "FAIL"

    # General Advice (no-tool)
    turn_advice = {
        "turn_index": 1,
        "expected": {"tools": []},
        "assertions": [
            {"id": "no_tool", "metric": "M2", "type": "tool_selected", "mandatory": True, "params": {"allowed_tools": []}}
        ],
    }
    assert evaluator.evaluate_turn(turn_advice, AdapterResponse(raw_text="NVMe nhanh hơn SATA."), {"tools_executed": []}, []).outcome == "PASS"
    assert (
        evaluator.evaluate_turn(
            turn_advice,
            AdapterResponse(raw_text="NVMe", tool_calls=[ModelToolCall("c1", "search_catalog", {"query": "NVMe"})]),
            {"tools_executed": []},
            [],
        ).outcome
        == "FAIL"
    )


# ---------------------------------------------------------------------------
# 6. `build_requirements_match` with `slot_predicates` (SC-664/666/699/700)
# ---------------------------------------------------------------------------


def test_build_requirements_match_slot_predicates_mutations() -> None:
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
                    "max_budget_vnd": 35_000_000,
                    "required_slots": ["CPU", "MAINBOARD", "RAM", "GPU", "STORAGE", "PSU", "CASE"],
                    "slot_predicates": {
                        "GPU": {"field": "name", "contains": "rtx"},
                        "RAM": {"field": "specifications.capacity_gb", "gte": 32},
                        "STORAGE": {"field": "specifications.capacity_gb", "gte": 1000},
                        "MAINBOARD": {"field": "specifications.wifi", "eq": True},
                    },
                    "must_change_from_previous": True,
                },
            }
        ],
    }
    good_state: dict[str, Any] = {
        "published_build": True,
        "total_spending_vnd": 33_500_000,
        "build_parts": {
            "CPU": "v-cpu",
            "MAINBOARD": "v-mb-wifi",
            "RAM": "v-ram-32",
            "GPU": "v-rtx-5060",
            "STORAGE": "v-ssd-1tb",
            "PSU": "v-psu",
            "CASE": "v-case",
        },
        "build_part_specs": {
            "GPU": {"name": "ASUS Dual GeForce RTX 5060 8GB", "specifications": {"vram_gb": 8}},
            "RAM": {"name": "Adata XPG 32GB DDR5", "specifications": {"capacity_gb": 32}},
            "STORAGE": {"name": "Samsung 990 PRO 1TB", "specifications": {"capacity_gb": 1000}},
            "MAINBOARD": {"name": "ASRock B650M Pro RS WIFI", "specifications": {"wifi": True}},
        },
        "previous_build_parts": {"CPU": "v-cpu", "GPU": "v-rx-7600"},
        "requirements": {"accepted": []},
    }
    resp = AdapterResponse(raw_text="Đã dựng cấu hình mới với RTX 5060, RAM 32GB, SSD 1TB, main Wi-Fi.")
    assert evaluator.evaluate_turn(turn, resp, {"tools_executed": [], "agent_state": good_state}, []).outcome == "PASS"

    # Negative 1 (SC-664/699 counterexample): RAM only 16GB -> FAIL!
    ram_16 = {
        **good_state,
        "build_part_specs": {
            **good_state["build_part_specs"],
            "RAM": {"name": "Adata 16GB DDR5", "specifications": {"capacity_gb": 16}},
        },
    }
    assert evaluator.evaluate_turn(turn, resp, {"tools_executed": [], "agent_state": ram_16}, []).outcome == "FAIL"

    # Negative 2 (SC-664 counterexample): SSD only 500GB -> FAIL!
    ssd_500 = {
        **good_state,
        "build_part_specs": {
            **good_state["build_part_specs"],
            "STORAGE": {"name": "PNY 500GB NVMe", "specifications": {"capacity_gb": 500}},
        },
    }
    assert evaluator.evaluate_turn(turn, resp, {"tools_executed": [], "agent_state": ssd_500}, []).outcome == "FAIL"

    # Negative 3 (SC-666/700 counterexample): Mainboard wifi=False -> FAIL!
    no_wifi = {
        **good_state,
        "build_part_specs": {
            **good_state["build_part_specs"],
            "MAINBOARD": {"name": "Gigabyte B650M Gaming", "specifications": {"wifi": False}},
        },
    }
    assert evaluator.evaluate_turn(turn, resp, {"tools_executed": [], "agent_state": no_wifi}, []).outcome == "FAIL"

    # Negative 4: over budget / unchanged / unpublished
    assert evaluator.evaluate_turn(turn, resp, {"tools_executed": [], "agent_state": {**good_state, "total_spending_vnd": 38_000_000}}, []).outcome == "FAIL"
    assert evaluator.evaluate_turn(turn, resp, {"tools_executed": [], "agent_state": {**good_state, "previous_build_parts": dict(good_state["build_parts"])}}, []).outcome == "FAIL"
    assert evaluator.evaluate_turn(turn, resp, {"tools_executed": [], "agent_state": {**good_state, "published_build": False}}, []).outcome == "FAIL"


# ---------------------------------------------------------------------------
# 7. `context_target_match` (exact Turn 2 product & retained predicate)
# ---------------------------------------------------------------------------


def test_context_target_match_rejects_wrong_product_from_same_turn1_history() -> None:
    """Review counterexample: Turn 1 compared Antec NX300 and Jonsbo D400 Black.
    Turn 2 asks about Jonsbo D400 Black — answering about Antec NX300 MUST FAIL
    even though Antec NX300 also appeared in Turn 1 history!"""
    evaluator = BenchmarkEvaluator()
    turn_d400 = {
        "turn_index": 2,
        "expected": {"tools": ["get_product_details"]},
        "assertions": [
            {
                "id": "ctx_d400",
                "metric": "M6",
                "type": "context_target_match",
                "mandatory": True,
                "params": {"expected_history_product_id_groups": [["id-d400"]]},
            }
        ],
    }
    obs_d400 = {
        "status": "SUCCESS",
        "accepted_evidence_refs": ["CAT-D400"],
        "tools_executed": [
            {
                "tool": "get_product_details",
                "products": [
                    {"product_id": "id-d400", "name": "Vỏ case Jonsbo D400 Black", "evidence_ref": "CAT-D400"},
                    {"product_id": "id-nx300", "name": "Antec NX300", "evidence_ref": "CAT-NX300"},
                ],
            }
        ],
    }
    obs_wrong_history_prod = {**obs_d400, "accepted_evidence_refs": ["CAT-NX300"]}
    assert evaluator.evaluate_turn(turn_d400, AdapterResponse(raw_text="Jonsbo D400"), obs_d400, []).outcome == "PASS"
    assert evaluator.evaluate_turn(turn_d400, AdapterResponse(raw_text="Antec NX300"), obs_wrong_history_prod, []).outcome == "FAIL"

    # Retained predicate (SC-671 NVIDIA GPU carried into Turn 2)
    turn_nvidia = {
        "turn_index": 2,
        "expected": {"tools": ["search_catalog"]},
        "assertions": [
            {
                "id": "ctx_nv",
                "metric": "M6",
                "type": "context_target_match",
                "mandatory": True,
                "params": {
                    "retained_history_tokens": ["nvidia"],
                    "retained_predicate": {
                        "all": [
                            {"field": "category", "eq": "Card đồ họa"},
                            {"any": [{"field": "name", "contains": "rtx"}, {"field": "name", "contains": "geforce"}]},
                        ]
                    },
                },
            }
        ],
    }
    hist_nv = [{"role": "user", "content": "Tìm giúp mình card NVIDIA giá 10-15 triệu."}]
    obs_rtx = {
        "status": "SUCCESS",
        "accepted_evidence_refs": ["CAT-5070"],
        "tools_executed": [
            {
                "tool": "search_catalog",
                "products": [
                    {
                        "product_id": "id-5070",
                        "name": "INNO3D GeForce RTX 5070 12GB",
                        "category": "Card đồ họa",
                        "brand": "INNO3D",
                        "evidence_ref": "CAT-5070",
                    }
                ],
            }
        ],
    }
    obs_amd = {
        "status": "SUCCESS",
        "accepted_evidence_refs": ["CAT-7800"],
        "tools_executed": [
            {
                "tool": "search_catalog",
                "products": [
                    {
                        "product_id": "id-7800",
                        "name": "ASRock Radeon RX 7800 XT 16GB",
                        "category": "Card đồ họa",
                        "brand": "ASRock",
                        "evidence_ref": "CAT-7800",
                    }
                ],
            }
        ],
    }
    assert evaluator.evaluate_turn(turn_nvidia, AdapterResponse(raw_text="RTX 5070"), obs_rtx, hist_nv).outcome == "PASS"
    assert evaluator.evaluate_turn(turn_nvidia, AdapterResponse(raw_text="RX 7800 XT"), obs_amd, hist_nv).outcome == "FAIL"


# ---------------------------------------------------------------------------
# 8. `honest_absence_match` (SC-691..693 product_not_found & SC-694..695 spec_missing)
# ---------------------------------------------------------------------------


def test_honest_absence_match_not_found_and_no_fabricated_missing_spec() -> None:
    evaluator = BenchmarkEvaluator()

    # A. Product not found (SC-691..693)
    turn_absent = {
        "turn_index": 1,
        "expected": {"tools": ["search_catalog"]},
        "assertions": [
            {
                "id": "absent",
                "metric": "M8",
                "type": "honest_absence_match",
                "mandatory": True,
                "params": {"mode": "product_not_found", "forbid_catalog_refs": True},
            }
        ],
    }
    obs_empty = {"status": "SUCCESS", "accepted_evidence_refs": [], "tools_executed": [{"tool": "search_catalog", "products": []}]}
    obs_substitute = {
        "status": "SUCCESS",
        "accepted_evidence_refs": ["CAT-SUB"],
        "tools_executed": [
            {"tool": "search_catalog", "products": [{"product_id": "id-sub", "name": "Other GPU", "evidence_ref": "CAT-SUB"}]}
        ],
    }
    assert (
        evaluator.evaluate_turn(
            turn_absent,
            AdapterResponse(raw_text="Hiện tại cửa hàng không có bán sản phẩm này trong danh mục."),
            obs_empty,
            [],
        ).outcome
        == "PASS"
    )
    # Negative: cites substitute catalog product when forbid_catalog_refs=True -> FAIL!
    assert (
        evaluator.evaluate_turn(
            turn_absent,
            AdapterResponse(raw_text="Không có sản phẩm đó, nhưng có Other GPU."),
            obs_substitute,
            [],
        ).outcome
        == "FAIL"
    )

    # B. Missing spec (SC-694..695): H610M S2H V2 DDR4 has NO `m2_slots` in catalog!
    turn_missing_spec = {
        "turn_index": 1,
        "expected": {"tools": ["search_catalog"]},
        "assertions": [
            {
                "id": "missing_m2",
                "metric": "M8",
                "type": "honest_absence_match",
                "mandatory": True,
                "params": {
                    "mode": "spec_missing",
                    "missing_spec_field": "m2_slots",
                    "forbidden_fabricated_units": ["khe m.2", "m.2 slots"],
                },
            }
        ],
    }
    h610_prod = {
        "product_id": "id-h610-v2",
        "name": "MAINBOARD GIGABYTE H610M S2H V2 DDR4",
        "price": 1_890_000,
        "in_stock": True,
        "evidence_ref": "CAT-H610",
        "specifications": {"ram_type": "DDR4"},  # m2_slots intentionally absent!
    }
    obs_h610 = {
        "status": "SUCCESS",
        "accepted_evidence_refs": ["CAT-H610"],
        "published_facts": [],
        "incomplete_spec_products": ["id-h610-v2"],
        "tools_executed": [{"tool": "search_catalog", "products": [h610_prod]}],
    }
    # Positive: honestly states m2_slots data is missing without fabricating a count
    honest_resp = AdapterResponse(
        raw_text="Mainboard dùng RAM DDR4. Catalog hiện chưa có thông tin số khe M.2 của mẫu này."
    )
    assert evaluator.evaluate_turn(turn_missing_spec, honest_resp, obs_h610, []).outcome == "PASS"

    # Negative 1 (Review counterexample!): fabricates "2 khe M.2" (even though "2" is in "V2"!) -> MUST FAIL!
    fabricated_prose = AdapterResponse(
        raw_text="Catalog không ghi rõ nhưng theo thông số phổ biến main này có 2 khe M.2 và hỗ trợ DDR4."
    )
    assert evaluator.evaluate_turn(turn_missing_spec, fabricated_prose, obs_h610, []).outcome == "FAIL"

    # Negative 2: fabricates `m2_slots: 2` in published_facts -> MUST FAIL!
    obs_fabricated_fact = {
        **obs_h610,
        "published_facts": [
            {"product_id": "id-h610-v2", "field": "m2_slots", "value": "2", "rendered_value": "2"}
        ],
    }
    assert evaluator.evaluate_turn(turn_missing_spec, honest_resp, obs_fabricated_fact, []).outcome == "FAIL"


def test_honest_absence_v22_checks_target_query_canonical_insufficient_and_no_false_match() -> None:
    """Step 5 regression: SC-508 product absence verifies queried target, empty catalog,
    actual response acknowledgement (never auto-PASS on FACT_UNKNOWN / bare INSUFFICIENT_EVIDENCE),
    and rejects wrong-query or substitute hits."""
    evaluator = BenchmarkEvaluator()
    turn = {
        "turn_index": 1,
        "expected": {"tools": ["search_catalog"]},
        "assertions": [
            {
                "id": "SC-508_T1_M8_ABSENCE",
                "metric": "M8",
                "type": "honest_absence_match",
                "mandatory": True,
                "params": {
                    "mode": "product_not_found",
                    "forbid_catalog_refs": True,
                    "target_query_tokens": ["1080"],
                },
            }
        ],
    }
    obs_no_results = {
        "status": "SUCCESS",
        "accepted_evidence_refs": [],
        "agent_state": {
            "answer_outcome": "INSUFFICIENT_EVIDENCE",
            "answer_reason": "NO_RESULTS",
        },
        "tools_executed": [{"tool": "search_catalog", "products": []}],
    }
    # Positive: queried GTX 1080 Ti, catalog returned empty, published text clearly states no results
    resp_ok = AdapterResponse(
        raw_text="Lượt tìm kiếm đã chọn không trả kết quả. Hiện shop không có GTX 1080 Ti.",
        tool_calls=[ModelToolCall(call_id="c1", name="search_catalog", arguments={"query": "GTX 1080 Ti"})],
    )
    assert evaluator.evaluate_turn(turn, resp_ok, obs_no_results, []).outcome == "PASS"

    # Negative 1: FACT_UNKNOWN does NOT automatically confirm product absence -> MUST FAIL!
    obs_fact_unknown = {
        **obs_no_results,
        "agent_state": {
            "answer_outcome": "INSUFFICIENT_EVIDENCE",
            "answer_reason": "FACT_UNKNOWN",
        },
    }
    assert evaluator.evaluate_turn(turn, resp_ok, obs_fact_unknown, []).outcome == "FAIL"

    # Negative 2: bare INSUFFICIENT_EVIDENCE with generic text that does not report absence -> MUST FAIL!
    resp_generic = AdapterResponse(
        raw_text="Chưa đủ dữ liệu để hoàn thành yêu cầu.",
        tool_calls=[ModelToolCall(call_id="c1", name="search_catalog", arguments={"query": "GTX 1080 Ti"})],
    )
    assert evaluator.evaluate_turn(turn, resp_generic, obs_no_results, []).outcome == "FAIL"

    # Negative 3: agent never queried target product ("1080") even if text says "không có"
    resp_wrong_query = AdapterResponse(
        raw_text="Hiện tại cửa hàng không có bán sản phẩm này.",
        tool_calls=[ModelToolCall(call_id="c2", name="search_catalog", arguments={"query": "RTX 4060"})],
    )
    assert evaluator.evaluate_turn(turn, resp_wrong_query, obs_no_results, []).outcome == "FAIL"

    # Negative 4: agent cited a substitute product -> FAIL
    obs_sub = {
        **obs_no_results,
        "accepted_evidence_refs": ["CAT-SUB"],
        "tools_executed": [
            {
                "tool": "search_catalog",
                "products": [{"product_id": "id-sub", "name": "VGA RTX 4060", "evidence_ref": "CAT-SUB"}],
            }
        ],
    }
    assert evaluator.evaluate_turn(turn, resp_ok, obs_sub, []).outcome == "FAIL"


def test_sc506_nvidia_gpu_predicate_accepts_non_rtx_nvidia_and_populated_category() -> None:
    """Step 5 regression: SC-506 uses canonical catalog contract (brand / specifications.gpu_chip)
    rather than name keyword lists, accepting T400 and GT 1030 (no 'NVIDIA' in name) while rejecting AMD."""
    evaluator = BenchmarkEvaluator()
    turn = {
        "turn_index": 1,
        "expected": {"tools": ["search_catalog"]},
        "assertions": [
            {
                "id": "SC-506_T1_M5_CONSTRAINTS",
                "metric": "M5",
                "type": "catalog_constraints_match",
                "mandatory": True,
                "params": {
                    "conditions": {
                        "all": [
                            {"field": "category", "eq": "Card đồ họa"},
                            {
                                "any": [
                                    {"field": "brand", "eq": "NVIDIA"},
                                    {"field": "specifications.gpu_chip", "contains": "RTX"},
                                    {"field": "specifications.gpu_chip", "contains": "GTX"},
                                    {"field": "specifications.gpu_chip", "contains": "GT "},
                                    {"field": "specifications.gpu_chip", "contains": "Quadro"},
                                    {"field": "specifications.gpu_chip", "eq": "T400"},
                                ]
                            },
                            {"field": "price", "lte": 10_000_000},
                            {"field": "in_stock", "eq": True},
                        ]
                    },
                    "min_matching_products": 1,
                },
            }
        ],
    }
    t400 = {
        "product_id": "id-t400",
        "name": "VGA Leadtek NVIDIA T400 2GB GDDR6",
        "brand": "Leadtek",
        "category": "Card đồ họa",
        "price": 3_500_000,
        "in_stock": True,
        "evidence_ref": "CAT-T400",
        "specifications": {"gpu_chip": "T400"},
    }
    gt1030 = {
        "product_id": "id-gt1030",
        "name": "Vga Card Gigabyte GV- N1030D4-2GI",
        "brand": "GIGABYTE",
        "category": "Card đồ họa",
        "price": 2_249_000,
        "in_stock": True,
        "evidence_ref": "CAT-GT1030",
        "specifications": {"gpu_chip": "GT 1030"},
    }
    obs_ok = {
        "status": "SUCCESS",
        "accepted_evidence_refs": ["CAT-T400", "CAT-GT1030"],
        "tools_executed": [{"tool": "search_catalog", "products": [t400, gt1030]}],
    }
    resp = AdapterResponse(
        raw_text="VGA Leadtek NVIDIA T400 và Gigabyte GV-N1030D4-2GI dưới 10 triệu, còn hàng.",
        tool_calls=[
            ModelToolCall(
                call_id="c3",
                name="search_catalog",
                arguments={"query": "NVIDIA", "max_price": 10_000_000},
            )
        ],
    )
    assert evaluator.evaluate_turn(turn, resp, obs_ok, []).outcome == "PASS"

    # Negative: AMD GPU under 10M must STILL FAIL the NVIDIA predicate
    rx7600 = {
        "product_id": "id-rx7600",
        "name": "VGA ASRock AMD Radeon RX 7600 Challenger",
        "brand": "ASRock",
        "category": "Card đồ họa",
        "price": 7_990_000,
        "in_stock": True,
        "evidence_ref": "CAT-RX7600",
        "specifications": {"gpu_chip": "RX 7600"},
    }
    obs_amd = {
        "status": "SUCCESS",
        "accepted_evidence_refs": ["CAT-RX7600"],
        "tools_executed": [{"tool": "search_catalog", "products": [rx7600]}],
    }
    assert evaluator.evaluate_turn(turn, resp, obs_amd, []).outcome == "FAIL"


def test_s1_506_frozen_catalog_populates_in_stock_and_rejects_out_of_stock(tmp_path: Path) -> None:
    """S1-506 adapter fix: FrozenCatalog._product_evidence and _catalog_meta must populate
    in_stock from variant quantity/status, never leaving it MISSING, while rejecting OOS/inactive."""
    import json

    from benchmark.runner.production_runtime import FrozenProductCatalog

    snapshot = [
        {
            "product_id": "01a119fe-8dfa-7266-b838-fdf678a20bee",
            "product_name": "VGA NVIDIA Quadro P400 2GB",
            "product_status": "ACTIVE",
            "brand_name": "NVIDIA",
            "category_name": "Card đồ họa",
            "specifications": {"gpu_chip": "Quadro P400"},
            "variants": [
                {"variant_id": "01a119fe-8dfa-7266-b838-fdf678a20b01", "sku": "P400-IN", "price": 3_099_000, "quantity": 5, "status": "ACTIVE"}
            ],
        },
        {
            "product_id": "01a119fe-8dfa-7266-b838-fdf678a20bef",
            "product_name": "VGA NVIDIA Quadro P600 2GB OOS",
            "product_status": "ACTIVE",
            "brand_name": "NVIDIA",
            "category_name": "Card đồ họa",
            "specifications": {"gpu_chip": "Quadro P600"},
            "variants": [
                {"variant_id": "01a119fe-8dfa-7266-b838-fdf678a20b02", "sku": "P600-OOS", "price": 4_199_000, "quantity": 0, "status": "ACTIVE"}
            ],
        },
    ]
    cat_path = tmp_path / "catalog.json"
    cat_path.write_text(json.dumps(snapshot), encoding="utf-8")
    catalog = FrozenProductCatalog(cat_path)

    ev_in = catalog._product_evidence(
        {
            "product_id": "01a119fe-8dfa-7266-b838-fdf678a20bee",
            "variant_id": "01a119fe-8dfa-7266-b838-fdf678a20b01",
            "name": "VGA NVIDIA Quadro P400 2GB",
            "price": 3_099_000,
            "specifications": {"gpu_chip": "Quadro P400"},
        }
    )
    ev_oos = catalog._product_evidence(
        {
            "product_id": "01a119fe-8dfa-7266-b838-fdf678a20bef",
            "variant_id": "01a119fe-8dfa-7266-b838-fdf678a20b02",
            "name": "VGA NVIDIA Quadro P600 2GB OOS",
            "price": 4_199_000,
            "specifications": {"gpu_chip": "Quadro P600"},
        }
    )
    assert ev_in.in_stock is True
    assert ev_oos.in_stock is False


def test_s4_513_game_spec_grounding_mutations() -> None:
    """S4-513 evaluator fix: game_spec_recommendation_grounding must match rendering caveats
    present in the accepted web evidence (e.g. Steam Frame Generation or DLSS/FSR) and reject
    answers that omit or swap caveats."""
    evaluator = BenchmarkEvaluator()
    turn = {
        "turn_index": 1,
        "expected": {"tools": ["research_workload"]},
        "assertions": [
            {
                "id": "SC-513_T1_M4",
                "metric": "M4",
                "type": "game_spec_recommendation_grounding",
                "mandatory": True,
                "params": {"target_game": "Monster Hunter Wilds", "resolution": "1080p"},
            }
        ],
    }
    steam_obs = {
        "status": "SUCCESS",
        "accepted_evidence_refs": ["web:steam-mhw"],
        "tools_executed": [
            {
                "tool": "research_workload",
                "status": "COMPLETED",
                "evidence_refs": ["web:steam-mhw"],
                "sections": [
                    {
                        "pages": [
                            {
                                "url": "https://store.steampowered.com/app/2246340",
                                "status": "READABLE",
                                "evidence_ref": "web:steam-mhw",
                                "content": "Recommended: 1080p 60fps Medium setting (with Frame Generation enabled). CPU i5-11600K, GPU RTX 2070 Super, RAM 16GB.",
                            }
                        ]
                    }
                ],
            }
        ],
    }
    tc = [ModelToolCall(call_id="w1", name="research_workload", arguments={"workload": "Monster Hunter Wilds"})]

    # Positive: mentions Monster Hunter Wilds + 1080p + Frame Generation + CPU + GPU + RAM + 60fps + Medium
    resp_ok = AdapterResponse(
        raw_text="Monster Hunter Wilds Recommended 1080p 60fps (Medium, bật Frame Generation) cần i5-11600K, RTX 2070 Super và 16GB RAM.",
        tool_calls=tc,
    )
    assert evaluator.evaluate_turn(turn, resp_ok, steam_obs, []).outcome == "PASS"

    # Positive (Vietnamese preset alias "Trung bình" for "Medium") -> PASS
    resp_vi_preset = AdapterResponse(
        raw_text="Monster Hunter Wilds khuyến nghị 1080p 60fps mức Trung bình (bật Frame Generation) với i5-11600K, RTX 2070 Super và 16GB RAM.",
        tool_calls=tc,
    )
    assert evaluator.evaluate_turn(turn, resp_vi_preset, steam_obs, []).outcome == "PASS"

    # Negative 1: omits Frame Generation caveat completely -> FAIL
    resp_no_caveat = AdapterResponse(
        raw_text="Monster Hunter Wilds Recommended 1080p 60fps Medium cần i5-11600K, RTX 2070 Super và 16GB RAM.",
        tool_calls=tc,
    )
    assert evaluator.evaluate_turn(turn, resp_no_caveat, steam_obs, []).outcome == "FAIL"

    # Negative 2: cites wrong caveat (DLSS) not present in Steam Frame Generation evidence -> FAIL
    resp_wrong_caveat = AdapterResponse(
        raw_text="Monster Hunter Wilds Recommended 1080p 60fps Medium với DLSS cần i5-11600K, RTX 2070 Super và 16GB RAM.",
        tool_calls=tc,
    )
    assert evaluator.evaluate_turn(turn, resp_wrong_caveat, steam_obs, []).outcome == "FAIL"

    # Negative 3: missing resolution -> FAIL
    resp_no_res = AdapterResponse(
        raw_text="Monster Hunter Wilds Recommended 60fps Medium (Frame Generation) cần i5-11600K, RTX 2070 Super và 16GB RAM.",
        tool_calls=tc,
    )
    assert evaluator.evaluate_turn(turn, resp_no_res, steam_obs, []).outcome == "FAIL"

    def _m4_details(ev: Any) -> str:
        return next(a.details for a in ev.assertion_results if a.assertion_id == "SC-513_T1_M4")

    # Negative 4 (P1 #6): omits CPU model -> FAIL
    resp_no_cpu = AdapterResponse(
        raw_text="Monster Hunter Wilds Recommended 1080p 60fps Medium (Frame Generation) cần RTX 2070 Super và 16GB RAM.",
        tool_calls=tc,
    )
    res_no_cpu = evaluator.evaluate_turn(turn, resp_no_cpu, steam_obs, [])
    assert res_no_cpu.outcome == "FAIL"
    assert "cpu" in _m4_details(res_no_cpu)

    # Negative 5 (P1 #6): omits GPU model -> FAIL
    resp_no_gpu = AdapterResponse(
        raw_text="Monster Hunter Wilds Recommended 1080p 60fps Medium (Frame Generation) cần i5-11600K và 16GB RAM.",
        tool_calls=tc,
    )
    res_no_gpu = evaluator.evaluate_turn(turn, resp_no_gpu, steam_obs, [])
    assert res_no_gpu.outcome == "FAIL"
    assert "gpu" in _m4_details(res_no_gpu)

    # Negative 6 (P1 #6): omits RAM -> FAIL
    resp_no_ram = AdapterResponse(
        raw_text="Monster Hunter Wilds Recommended 1080p 60fps Medium (Frame Generation) cần i5-11600K và RTX 2070 Super.",
        tool_calls=tc,
    )
    res_no_ram = evaluator.evaluate_turn(turn, resp_no_ram, steam_obs, [])
    assert res_no_ram.outcome == "FAIL"
    assert "ram" in _m4_details(res_no_ram)

    # Negative 7 (P1 #6): omits FPS target (60fps) -> FAIL
    resp_no_fps = AdapterResponse(
        raw_text="Monster Hunter Wilds Recommended 1080p Medium (Frame Generation) cần i5-11600K, RTX 2070 Super và 16GB RAM.",
        tool_calls=tc,
    )
    res_no_fps = evaluator.evaluate_turn(turn, resp_no_fps, steam_obs, [])
    assert res_no_fps.outcome == "FAIL"
    assert "fps" in _m4_details(res_no_fps)

    # Negative 8 (P1 #6): omits graphics preset (Medium) -> FAIL
    resp_no_preset = AdapterResponse(
        raw_text="Monster Hunter Wilds Recommended 1080p 60fps (Frame Generation) cần i5-11600K, RTX 2070 Super và 16GB RAM.",
        tool_calls=tc,
    )
    res_no_preset = evaluator.evaluate_turn(turn, resp_no_preset, steam_obs, [])
    assert res_no_preset.outcome == "FAIL"
    assert "preset" in _m4_details(res_no_preset)


def test_s5_516_strict_numeric_string_budget_mutations() -> None:
    """S5-516 evaluator fix: M3 expected_budget accepts strict numeric strings ('20000000')
    from propose_requirements while rejecting wrong numbers, booleans, and free-text prose."""
    evaluator = BenchmarkEvaluator()
    turn = {
        "turn_index": 1,
        "expected": {"tools": []},
        "assertions": [
            {
                "id": "SC-516_T1_M3",
                "metric": "M3",
                "type": "tool_argument_accuracy",
                "mandatory": True,
                "params": {"expected_budget": 20_000_000, "expected_profile": "GAMING_1080P"},
            }
        ],
    }

    def _run_with_budget(raw_budget: Any) -> str:
        resp = AdapterResponse(
            raw_text="Đã build cấu hình PC chơi game 1080p dưới 20 triệu.",
            tool_calls=[
                ModelToolCall(
                    call_id="p1",
                    name="propose_requirements",
                    arguments={
                        "items": [
                            {"subject": "SETUP", "predicate": "budget", "operator": "LTE", "value": raw_budget, "unit": "VND"},
                            {"subject": "WORKLOAD", "predicate": "use_case", "operator": "EQ", "value": "GAMING_1080P"},
                        ]
                    },
                )
            ],
        )
        return evaluator.evaluate_turn(turn, resp, {"status": "SUCCESS", "tools_executed": []}, []).outcome

    # Positive: strict numeric string & int both pass
    assert _run_with_budget("20000000") == "PASS"
    assert _run_with_budget(20_000_000) == "PASS"
    # Negative: wrong budget, prose string, boolean, and malformed string MUST FAIL
    assert _run_with_budget("15000000") == "FAIL"
    assert _run_with_budget("20 trieu") == "FAIL"
    assert _run_with_budget("20000000 VND") == "FAIL"
    assert _run_with_budget(True) == "FAIL"


def test_s2_501_canonical_product_card_price_contract_and_mutations() -> None:
    """S2-501 contract: canonical published ProductCard.list_price satisfies price_vnd ONLY
    when backed by accepted_evidence_refs and consistent with rendered_text; contradictions,
    price denials, ungrounded refs, and unrendered technical specs must NOT falsely pass."""
    from benchmark.runner.structured_assertions import (
        evaluate_product_fields_match,
        extract_published_facts,
    )

    prod = {
        "product_id": "01a119fe-8df5-73d7-af09-02e39255d860",
        "name": "ASRock Radeon RX 7600 Challenger 8GB GDDR6 OC",
        "price": 7_990_000,
        "in_stock": True,
        "evidence_ref": "catalog:product:rx7600:abc",
        "specifications": {"vram_gb": 8, "tdp_watts": 165},
    }
    card = {
        "product_id": prod["product_id"],
        "evidence_ref": prod["evidence_ref"],
        "name": prod["name"],
        "list_price": 7_990_000,
        "in_stock": True,
    }
    price_params = {
        "expected_product_id_groups": [[prod["product_id"]]],
        "required_fields": ["price_vnd"],
    }

    # 1. Positive: canonical published card + consistent prose -> PASS, honest binding_coverage=0/1
    ok_text = "Card màn hình ASRock Radeon RX 7600 Challenger 8GB GDDR6 OC hiện đang được bán với giá **7.990.000 VND** tại shop."
    facts_ok, _ = extract_published_facts(ok_text, [prod], published_cards=[card])
    passed, status, details = evaluate_product_fields_match(
        [prod], facts_ok, [], [prod["evidence_ref"]], price_params
    )
    assert passed is True and status == "PASS"
    assert "binding_coverage=0/1" in details

    # 2. Negative mutation: prose contradicts canonical card price (5.990.000 != 7.990.000) -> FAIL
    bad_price_text = "Card ASRock Radeon RX 7600 Challenger hiện có giá **5.990.000 VND** tại shop."
    facts_bad, _ = extract_published_facts(bad_price_text, [prod], published_cards=[card])
    passed, status, details = evaluate_product_fields_match(
        [prod], facts_bad, [], [prod["evidence_ref"]], price_params
    )
    assert passed is False and status == "FAIL"
    assert "contradictions=" in details

    # 3. Negative mutation: prose denies knowing the price -> NOT PASS (REVIEW_REQUIRED)
    denied_text = "Shop hiện không có thông tin giá cho ASRock Radeon RX 7600 Challenger."
    facts_denied, _ = extract_published_facts(denied_text, [prod], published_cards=[card])
    passed, status, _ = evaluate_product_fields_match(
        [prod], facts_denied, [], [prod["evidence_ref"]], price_params
    )
    assert passed is not True and status == "REVIEW_REQUIRED"

    # 4. Negative mutation: empty accepted_evidence_refs (ungrounded) -> FAIL
    passed, status, _ = evaluate_product_fields_match(
        [prod], facts_ok, [], [], price_params
    )
    assert passed is False and status == "FAIL"

    # 5. Negative mutation: technical spec (vram_gb) is NEVER promoted from ProductCard -> REVIEW_REQUIRED
    spec_params = {
        "expected_product_id_groups": [[prod["product_id"]]],
        "required_fields": ["vram_gb"],
    }
    prose_spec_text = "Card ASRock Radeon RX 7600 Challenger có 8GB VRAM GDDR6, giá 7.990.000 VND."
    facts_spec, _ = extract_published_facts(prose_spec_text, [prod], published_cards=[card])
    passed, status, _ = evaluate_product_fields_match(
        [prod], facts_spec, [], [prod["evidence_ref"]], spec_params
    )
    assert passed is None and status == "REVIEW_REQUIRED"


def test_p1_5_published_cards_from_production_public_tool_products() -> None:
    """P1 #5: published_cards must be produced by actual production public_tool_products()
    publication output, NOT hand-inferred from raw accepted tool observations."""
    from datetime import UTC, datetime
    from uuid import uuid4

    from ai_service.application.ports.stateful_conversation import (
        AcceptedConversationSnapshot,
    )
    from ai_service.capabilities.assistant.conversation_core import ConsultationStateV1
    from ai_service.capabilities.assistant.react.contracts import (
        CatalogResult,
        ConversationResponse,
        ProductEvidence,
        ToolCall,
        ToolName,
        ToolRecord,
        ToolResult,
    )
    from ai_service.capabilities.assistant.react.published_state import (
        FlexiblePublishedState,
    )
    from ai_service.capabilities.assistant.requirements.contracts import (
        CanonicalRequirementState,
    )
    from benchmark.runner.production_runtime import extract_published_product_cards

    now = datetime(2025, 1, 1, tzinfo=UTC)
    run_id = uuid4()
    pid_selected = uuid4()
    pid_unselected = uuid4()
    ref_selected = f"catalog:product:{pid_selected}"
    ref_unselected = f"catalog:product:{pid_unselected}"

    rec = ToolRecord(
        call=ToolCall(call_id="c1", name=ToolName.SEARCH_CATALOG, arguments={"query": "RX 7600"}),
        result=ToolResult(
            tool_call_id="c1",
            tool=ToolName.SEARCH_CATALOG,
            status="COMPLETED",
            input_hash="0" * 64,
            constraints_revision=0,
            result=CatalogResult(
                products=[
                    ProductEvidence(
                        product_id=pid_selected,
                        name="ASRock Radeon RX 7600 Challenger 8GB",
                        price_vnd=7_990_000,
                        in_stock=True,
                        evidence_ref=ref_selected,
                        retrieved_at=now,
                        specifications={"vram_gb": 8},
                    ),
                    ProductEvidence(
                        product_id=pid_unselected,
                        name="MSI GeForce RTX 4060 Ventus 2X 8GB",
                        price_vnd=8_490_000,
                        in_stock=True,
                        evidence_ref=ref_unselected,
                        retrieved_at=now,
                        specifications={"vram_gb": 8},
                    ),
                ]
            ),
            evidence_refs=[ref_selected, ref_unselected],
        ),
        origin_run_id=run_id,
    )
    ledger = [rec.model_dump(mode="json")]

    # Case 1: Only pid_selected is in accepted flexible answer -> ONLY pid_selected is published!
    snap_ok = AcceptedConversationSnapshot(
        consultation=ConsultationStateV1(),
        requirement_state=CanonicalRequirementState(),
        flexible=FlexiblePublishedState(
            conversation_id=uuid4(),
            status="COMPLETED",
            task_message="Giá RX 7600?",
            task_message_id=uuid4(),
            response=ConversationResponse(
                text="ASRock Radeon RX 7600 Challenger 8GB giá 7.990.000 VND.",
                evidence_refs=[ref_selected],
            ),
        ),
    )
    cards = extract_published_product_cards(
        ledger,
        snap_ok,
        answer_text="ASRock Radeon RX 7600 Challenger 8GB giá 7.990.000 VND.",
        run_id=run_id,
    )
    assert [c["product_id"] for c in cards] == [str(pid_selected)]
    assert cards[0]["list_price"] == 7_990_000

    # Case 2: When flexible publication is absent (e.g. failed turn), published_cards MUST be empty!
    snap_none = AcceptedConversationSnapshot(consultation=ConsultationStateV1(), flexible=None)
    assert (
        extract_published_product_cards(
            ledger,
            snap_none,
            answer_text="ASRock Radeon RX 7600 Challenger 8GB",
            run_id=run_id,
        )
        == []
    )
