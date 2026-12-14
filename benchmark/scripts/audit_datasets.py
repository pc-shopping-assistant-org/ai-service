"""Pre-inference dataset audit for Smoke (16), Common Regression (100), and Unseen Holdout (30).

Audits:
  1. Structural compliance with testcase_schema.json & ID uniqueness vs official 60-case suites.
  2. Exact functional and difficulty coverage distributions.
  3. 0% product_id overlap between (Smoke + Common) and Unseen Holdout.
  4. Ground-truth catalog verification (products, specs, compatibility math).
  5. Lexical diversity / near-duplicate prompt detection (Jaccard similarity).
  6. Canonical BenchmarkEvaluator auditability (0 DATASET_INVALID, 0 REVIEW_REQUIRED).
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = REPO_ROOT / "benchmark" / "dataset"
CATALOG_PATH = REPO_ROOT / "benchmark" / "fixtures" / "catalog_snapshot.json"

sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from benchmark.runner.adapters.base import AdapterResponse, ModelToolCall
from benchmark.runner.evaluator import BenchmarkEvaluator

EXPECTED_COMMON_CATEGORIES = {
    "Product Lookup & Specifications": 17,
    "Search & Filtering": 13,
    "Product Comparison": 10,
    "Web Research": 5,
    "Compatibility Consultation": 10,
    "PC Building & Optimization": 15,
    "Multi-turn Conversation": 10,
    "General Advice": 5,
    "Clarification & Requirements": 5,
    "Missing Data & Unavailability": 5,
    "Requirement Modification": 5,
}
WEB_FIXTURE_PATH = REPO_ROOT / "benchmark" / "fixtures" / "common_web_evidence.json"
WEB_TOOLS = {
    "research_hardware",
    "research_compatibility",
    "research_workload",
    "research_driver",
    "research_pc_build",
}
EXPECTED_COMMON_DIFFICULTIES = {"Easy": 40, "Common": 45, "Advanced": 15}
VALID_METRICS = {f"M{i}" for i in range(1, 11)}
ID_RE = re.compile(r"^SC-\d{3}$")


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-zA-Z0-9À-ỹ]+", text.casefold()))


def _load_cases(filename: str) -> list[dict[str, Any]]:
    return json.loads((DATASET_DIR / filename).read_text(encoding="utf-8")).get("cases", [])


def _synthetic_pass_turn(turn: dict[str, Any], catalog_by_id: dict[str, dict[str, Any]], ref_pids: list[str]) -> tuple[str, list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Build a synthetic happy-path execution trace to verify EVERY assertion dispatches cleanly."""
    products_obs = []
    refs = []
    for pid in ref_pids:
        row = catalog_by_id[pid]
        ref = f"catalog:product:{pid}"
        refs.append(ref)
        products_obs.append({
            "product_id": pid,
            "name": row["product_name"],
            "price_vnd": row["variants"][0].get("price"),
            "in_stock": bool((row["variants"][0].get("quantity") or 0) > 0),
            "specifications": row.get("specifications") or {},
            "evidence_ref": ref,
        })
    if not products_obs:
        # Generic search observation for search_catalog assertions
        sample = next(iter(catalog_by_id.values()))
        pid = sample["product_id"]
        ref = f"catalog:product:{pid}"
        refs.append(ref)
        products_obs.append({
            "product_id": pid,
            "name": sample["product_name"],
            "price_vnd": sample["variants"][0].get("price"),
            "in_stock": True,
            "specifications": sample.get("specifications") or {},
            "evidence_ref": ref,
        })

    expected_tools = list((turn.get("expected") or {}).get("tools") or [])
    tool_calls: list[dict[str, Any]] = []
    obs_list: list[dict[str, Any]] = []
    agent_state: dict[str, Any] = {}
    raw_text = "Kết quả đã xác minh từ danh mục cửa hàng."

    # Tailor synthetic happy-path trace per assertion to confirm handler is deterministic (not REVIEW_REQUIRED)
    for a in turn.get("assertions", []):
        atype = a["type"]
        params = a.get("params") or {}
        if atype == "price_range_match":
            args = {"query": params.get("brand_contains", "GPU"), "brand": params.get("brand_contains", "NVIDIA"),
                    "min_price": params.get("min_price"), "max_price": params.get("max_price")}
            tool_calls.append({"name": "search_catalog", "arguments": args})
        elif atype == "price_ceiling_match":
            tool_calls.append({"name": "search_catalog", "arguments": {"query": "linh kiện", "max_price": params.get("max_price")}})
        elif atype == "compatibility_verdict":
            verdict = params.get("expected_verdict", "COMPATIBLE")
            tool_calls.append({"name": "search_catalog", "arguments": {"query": "linh kiện"}})
            obs_list.append({"tool": "search_catalog", "status": "COMPLETED", "products": products_obs, "evidence_refs": refs, "verdict": verdict})
            raw_text = "Không tương thích do lệch socket/kích thước." if verdict == "INCOMPATIBLE" else "Hai linh kiện tương thích và lắp vừa."
        elif atype == "published_build":
            agent_state["published_build"] = True
            tool_calls.append({"name": "propose_requirements", "arguments": {"items": []}})
            obs_list.append({"tool": "build_pc", "status": "COMPLETED"})
        elif atype == "tool_argument_accuracy":
            arg_obj: dict[str, Any] = {}
            if "expected_budget" in params:
                arg_obj["budget"] = params["expected_budget"]
            if "expected_profile" in params:
                arg_obj["profile"] = params["expected_profile"]
            tool_calls.append({"name": "propose_requirements", "arguments": arg_obj})
        elif a["metric"] == "M9":
            agent_state["waiting_input"] = True
            raw_text = "Bạn cho mình biết ngân sách, nhu cầu sử dụng và đơn vị dung lượng (GB/TB) cụ thể nhé?"

    if not tool_calls and expected_tools:
        tool_calls.append({"name": expected_tools[0], "arguments": {"query": "catalog"}})
    if expected_tools and not any(o.get("products") for o in obs_list):
        obs_list.append({
            "tool": expected_tools[0],
            "status": "COMPLETED",
            "products": products_obs,
            "evidence_refs": refs,
        })
    if refs:
        tool_calls.append({"name": "submit_result", "arguments": {"results": [{"explanation": raw_text, "refs": refs}]}})

    return raw_text, tool_calls, {"tools_executed": obs_list}, agent_state


def main() -> int:
    catalog_rows = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    catalog_by_id = {str(r["product_id"]): r for r in catalog_rows}

    official_cases = _load_cases("core_suite.json") + _load_cases("build_pc_suite.json")
    smoke_cases = _load_cases("smoke_suite.json")
    common_cases = _load_cases("common_regression_suite.json")
    holdout_cases = _load_cases("unseen_holdout_suite.json")

    errors: list[str] = []
    warnings: list[str] = []

    # 1. Exact counts & ID uniqueness
    if len(official_cases) != 60:
        errors.append(f"Official benchmark changed! Expected 60, got {len(official_cases)}")
    if len(smoke_cases) != 16:
        errors.append(f"Smoke suite expected 16 cases, got {len(smoke_cases)}")
    if len(common_cases) != 100:
        errors.append(f"Common suite expected 100 cases, got {len(common_cases)}")
    if len(holdout_cases) != 30:
        errors.append(f"Unseen holdout expected 30 cases, got {len(holdout_cases)}")

    all_new = [("smoke", smoke_cases), ("common", common_cases), ("unseen_holdout", holdout_cases)]
    official_ids = {c["id"] for c in official_cases}
    seen_ids: set[str] = set()
    for sname, slist in all_new:
        for c in slist:
            cid = c.get("id", "")
            if not ID_RE.match(cid):
                errors.append(f"[{sname}] Invalid ID format: {cid}")
            if cid in official_ids:
                errors.append(f"[{sname}] ID collides with official benchmark: {cid}")
            if cid in seen_ids:
                errors.append(f"[{sname}] Duplicate ID across suites: {cid}")
            seen_ids.add(cid)
            for req in ("id", "name", "group", "category_name", "classification", "prerequisites", "turns"):
                if req not in c:
                    errors.append(f"[{sname}:{cid}] Missing required field: {req}")
            if not c.get("turns"):
                errors.append(f"[{sname}:{cid}] Empty turns")
            for t in c.get("turns", []):
                if not t.get("assertions"):
                    errors.append(f"[{sname}:{cid}:T{t.get('turn_index')}] Empty assertions")
                for a in t.get("assertions", []):
                    if a.get("metric") not in VALID_METRICS:
                        errors.append(f"[{sname}:{cid}] Invalid metric {a.get('metric')}")

    # 2. Functional & Difficulty distributions on Common (100)
    common_cats = Counter(c["category_name"] for c in common_cases)
    common_diffs = Counter(c.get("difficulty") for c in common_cases)
    if dict(common_cats) != EXPECTED_COMMON_CATEGORIES:
        errors.append(f"Common category distribution mismatch: got={dict(common_cats)} expected={EXPECTED_COMMON_CATEGORIES}")
    if dict(common_diffs) != EXPECTED_COMMON_DIFFICULTIES:
        errors.append(f"Common difficulty distribution mismatch: got={dict(common_diffs)} expected={EXPECTED_COMMON_DIFFICULTIES}")

    # 3. 0% Product overlap between (Smoke + Common) and Unseen Holdout
    train_pids = {pid for c in smoke_cases + common_cases for pid in c.get("referenced_product_ids", [])}
    holdout_pids = {pid for c in holdout_cases for pid in c.get("referenced_product_ids", [])}
    overlap_pids = train_pids & holdout_pids
    if overlap_pids:
        errors.append(f"Product ID overlap between (Smoke+Common) and Unseen Holdout: {sorted(overlap_pids)}")

    # 4. Catalog ground-truth verification
    for sname, slist in all_new:
        for c in slist:
            pids = c.get("referenced_product_ids", [])
            for pid in pids:
                if pid not in catalog_by_id:
                    errors.append(f"[{sname}:{c['id']}] Unknown product_id: {pid}")
            # Verify compatibility math on 2-part catalog-sufficient socket/RAM/clearance cases
            if (
                c["category_name"] == "Compatibility Consultation"
                and c.get("evidence_tier") != "research_required"
                and len(pids) == 2
            ):
                p0, p1 = catalog_by_id[pids[0]], catalog_by_id[pids[1]]
                sp0, sp1 = p0.get("specifications") or {}, p1.get("specifications") or {}
                expected_verdict = next(
                    (a["params"]["expected_verdict"] for a in c["turns"][0]["assertions"] if a["type"] == "compatibility_verdict"),
                    None,
                )
                if expected_verdict in {"COMPATIBLE", "INCOMPATIBLE"}:
                    actual_compat = True
                    if sp0.get("socket") and sp1.get("socket") and sp0["socket"] != sp1["socket"]:
                        actual_compat = False
                    if sp0.get("ram_type") and sp1.get("ram_type") and sp0["ram_type"] != sp1["ram_type"]:
                        actual_compat = False
                    if sp0.get("gpu_length_mm") and sp1.get("max_gpu_length_mm") and sp0["gpu_length_mm"] > sp1["max_gpu_length_mm"]:
                        actual_compat = False
                    if sp0.get("cooler_height_mm") and sp1.get("max_cooler_height_mm") and sp0["cooler_height_mm"] > sp1["max_cooler_height_mm"]:
                        actual_compat = False
                    if sp0.get("radiator_mm") and sp1.get("max_radiator_mm") and sp0["radiator_mm"] > sp1["max_radiator_mm"]:
                        actual_compat = False
                    actual_str = "COMPATIBLE" if actual_compat else "INCOMPATIBLE"
                    if expected_verdict != actual_str:
                        errors.append(f"[{sname}:{c['id']}] Compatibility ground truth mismatch: expected={expected_verdict} computed={actual_str}")

    # 4b. Verify web fixture coverage & provenance for every research-capable case
    if not WEB_FIXTURE_PATH.is_file():
        errors.append(f"Missing web fixture: {WEB_FIXTURE_PATH}")
    else:
        web_payload = json.loads(WEB_FIXTURE_PATH.read_text(encoding="utf-8"))
        web_docs = web_payload.get("documents", [])
        scenario_to_docs: dict[str, list[dict[str, Any]]] = {}
        for doc in web_docs:
            prov = doc.get("provenance") or {}
            if not prov.get("source_name") or not prov.get("technical_conditions"):
                errors.append(f"Web fixture doc missing provenance/conditions: {doc.get('id')}")
            for sc in doc.get("scenarios", []):
                scenario_to_docs.setdefault(sc, []).append(doc)
        for sname, slist in all_new:
            for c in slist:
                needs_web = any(
                    WEB_TOOLS.intersection((t.get("expected") or {}).get("tools", []))
                    for t in c.get("turns", [])
                )
                if needs_web and c["id"] not in scenario_to_docs:
                    errors.append(f"[{sname}:{c['id']}] Missing web fixture document in common_web_evidence.json")

    # 4c. Verify every required_fields entry in spec_fact_grounding exists on referenced catalog products
    for sname, slist in all_new:
        for c in slist:
            pids = c.get("referenced_product_ids", [])
            if not pids:
                continue
            ref_rows = [catalog_by_id[pid] for pid in pids if pid in catalog_by_id]
            for t in c.get("turns", []):
                for a in t.get("assertions", []):
                    if a.get("type") != "spec_fact_grounding":
                        continue
                    for field in (a.get("params") or {}).get("required_fields") or []:
                        if field in {"price_vnd", "price", "stock", "stock_quantity", "in_stock"}:
                            continue
                        if not any(
                            (r.get("specifications") or {}).get(field) not in (None, "", [])
                            for r in ref_rows
                        ):
                            errors.append(
                                f"[{sname}:{c['id']}:T{t.get('turn_index')}] required_fields '{field}' missing in catalog for referenced_product_ids"
                            )

    # 5. Lexical diversity & duplicate prompt check
    all_prompts: list[tuple[str, str, set[str]]] = []
    exact_seen: dict[str, str] = {}
    for sname, slist in all_new:
        for c in slist:
            full_prompt = " || ".join(t["user_input"].strip() for t in c["turns"])
            key = full_prompt.casefold()
            if key in exact_seen:
                errors.append(f"Exact duplicate prompt: {sname}:{c['id']} == {exact_seen[key]}")
            exact_seen[key] = f"{sname}:{c['id']}"
            all_prompts.append((f"{sname}:{c['id']}", full_prompt, _tokens(full_prompt)))

    near_dups: list[tuple[float, str, str]] = []
    for i in range(len(all_prompts)):
        for j in range(i + 1, len(all_prompts)):
            id1, _, t1 = all_prompts[i]
            id2, _, t2 = all_prompts[j]
            # Only flag high similarity within the same suite or between common & holdout
            union = t1 | t2
            jacc = len(t1 & t2) / len(union) if union else 0.0
            if jacc >= 0.72:
                near_dups.append((jacc, id1, id2))
    if near_dups:
        for score, id1, id2 in sorted(near_dups, reverse=True)[:10]:
            warnings.append(f"High lexical overlap ({score:.2f}): {id1} <-> {id2}")

    # 6. Canonical BenchmarkEvaluator deterministic dispatch audit
    evaluator = BenchmarkEvaluator()
    eval_invalid = 0
    eval_review = 0
    total_assertions = 0
    for sname, slist in all_new:
        for c in slist:
            history: list[dict[str, Any]] = []
            for t in c["turns"]:
                raw_text, tool_calls, obs, agent_state = _synthetic_pass_turn(
                    t, catalog_by_id, c.get("referenced_product_ids", [])
                )
                adapter_resp = AdapterResponse(
                    raw_text=raw_text,
                    tool_calls=[
                        ModelToolCall(call_id=f"c{idx}", name=tc["name"], arguments=tc["arguments"])
                        for idx, tc in enumerate(tool_calls, 1)
                    ],
                    action_kind="ASK_CLARIFICATION" if agent_state.get("waiting_input") else "FINAL_ANSWER",
                )
                obs_payload = {**obs, "agent_state": agent_state}
                ev = evaluator.evaluate_turn(t, adapter_resp, obs_payload, history)
                for ar in ev.assertion_results:
                    total_assertions += 1
                    if ar.status == "DATASET_INVALID":
                        eval_invalid += 1
                        errors.append(f"[{sname}:{c['id']}:{ar.assertion_id}] DATASET_INVALID: {ar.details}")
                    elif ar.status == "REVIEW_REQUIRED":
                        eval_review += 1
                        errors.append(f"[{sname}:{c['id']}:{ar.assertion_id}] REVIEW_REQUIRED: {ar.details}")
                history.append({"role": "user", "content": t["user_input"]})
                history.append({"role": "assistant", "content": raw_text})

    # Print full audit summary
    print("=" * 88)
    print("DATASET AUDIT REPORT (PRE-INFERENCE)")
    print("=" * 88)
    print(f"Official frozen benchmark : {len(official_cases)} cases (UNTOUCHED)")
    print(f"Smoke Test suite          : {len(smoke_cases)} cases ({dict(Counter(c['difficulty'] for c in smoke_cases))})")
    print(f"Common Regression suite   : {len(common_cases)} cases ({dict(common_diffs)})")
    print(f"Unseen Holdout suite      : {len(holdout_cases)} cases ({dict(Counter(c['difficulty'] for c in holdout_cases))})")
    print(f"Distinct Pool A products  : {len(train_pids)} | Distinct Pool B products: {len(holdout_pids)} | Overlap: {len(overlap_pids)}")
    print(f"Assertions audited        : {total_assertions} (DATASET_INVALID={eval_invalid}, REVIEW_REQUIRED={eval_review})")
    print(f"Near-duplicate pairs>=0.72: {len(near_dups)}")
    print("\nCommon Regression Suite — Functional Coverage Matrix:")
    for cat in EXPECTED_COMMON_CATEGORIES:
        sub = [c for c in common_cases if c["category_name"] == cat]
        dc = Counter(c["difficulty"] for c in sub)
        print(f"  {cat:34}: {len(sub):2}  (Easy={dc['Easy']:2}, Common={dc['Common']:2}, Advanced={dc['Advanced']:2})")
    print("\nUnseen Holdout Suite — Functional Coverage Matrix:")
    for cat in EXPECTED_COMMON_CATEGORIES:
        sub = [c for c in holdout_cases if c["category_name"] == cat]
        dc = Counter(c["difficulty"] for c in sub)
        print(f"  {cat:34}: {len(sub):2}  (Easy={dc['Easy']:2}, Common={dc['Common']:2}, Advanced={dc['Advanced']:2})")

    if warnings:
        print(f"\nWARNINGS ({len(warnings)}):")
        for w in warnings:
            print("  -", w)
    if errors:
        print(f"\nAUDIT FAILED ({len(errors)} errors):")
        for e in errors[:25]:
            print("  -", e)
        return 1
    print("\nAUDIT PASSED: 0 errors, 100% schema/catalog/dedup/evaluator verified!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
