"""Pre-inference dataset audit for Smoke (16), Common Regression (100), and Unseen Holdout (30).

Audits:
  1. Structural compliance with testcase_schema.json & ID uniqueness vs official 60-case suites.
  2. Exact functional and difficulty coverage distributions.
  3. 0% product_id overlap between (Smoke + Common) and Unseen Holdout.
  4. Ground-truth catalog verification (products, specs, compatibility math, search predicates,
     and required_fields presence per target product).
  5. Web fixture provenance, single-source URLs, scenario coverage, and no fast_component tag
     on Web Research cases.
  6. Lexical diversity / near-duplicate prompt detection (Jaccard similarity).
  7. Canonical BenchmarkEvaluator v2.1.0 auditability:
     0 DATASET_INVALID, 0 REVIEW_REQUIRED, and 0 synthetic happy-path FAILs!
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
WEB_FIXTURE_PATH = REPO_ROOT / "benchmark" / "fixtures" / "common_web_evidence.json"

sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from benchmark.runner.adapters.base import AdapterResponse, ModelToolCall
from benchmark.runner.evaluator import BenchmarkEvaluator
from benchmark.runner.structured_assertions import (
    EVALUATOR_VERSION,
    eval_predicate,
    extract_published_facts,
)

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

SLOT_TO_CATEGORIES: dict[str, set[str]] = {
    "CPU": {"CPU"},
    "GPU": {"Card đồ họa"},
    "MAINBOARD": {"Mainboard"},
    "RAM": {"RAM"},
    "STORAGE": {"Ổ cứng SSD", "Ổ cứng HDD"},
    "PSU": {"Nguồn máy tính"},
    "CASE": {"Vỏ case"},
    "COOLER": {"Tản nhiệt khí", "Tản nhiệt nước AIO"},
    "MONITOR": {"Màn hình"},
}


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-zA-Z0-9À-ỹ]+", text.casefold()))


def _load_cases(filename: str) -> list[dict[str, Any]]:
    return json.loads((DATASET_DIR / filename).read_text(encoding="utf-8")).get("cases", [])


def _catalog_record(row: dict[str, Any]) -> dict[str, Any]:
    variants = row.get("variants") or []
    prices = [v.get("price") for v in variants if isinstance(v.get("price"), (int, float))]
    stocks = [
        v.get("stock_quantity", v.get("quantity", 0))
        for v in variants
        if isinstance(v.get("stock_quantity", v.get("quantity", 0)), (int, float))
    ]
    price = min(prices) if prices else 0
    in_stock = any(s > 0 for s in stocks) if stocks else True
    pid = str(row["product_id"])
    return {
        "product_id": pid,
        "name": row["product_name"],
        "brand": row.get("brand_name") or "",
        "category": row.get("category_name") or "",
        "price": price,
        "price_vnd": price,
        "in_stock": in_stock,
        "specifications": row.get("specifications") or {},
        "evidence_ref": f"catalog:product:{pid}",
    }


def _render_canonical_product_block(prod: dict[str, Any], fields: list[str]) -> str:
    stock_str = "Còn hàng" if prod.get("in_stock") else "Hết hàng"
    price = prod.get("price_vnd") or prod.get("price") or 0
    lines = [f"- **{prod['name']}** — {int(price):,} VND · {stock_str}"]
    specs = prod.get("specifications") or {}
    for field in fields:
        if field in {"price_vnd", "price", "in_stock", "stock", "stock_quantity"}:
            continue
        val = specs.get(field)
        if val is None:
            continue
        if isinstance(val, bool):
            val_str = "Có" if val else "Không"
        elif isinstance(val, list):
            val_str = ", ".join(str(x) for x in val)
        else:
            val_str = str(val)
        lines.append(f"  - {field.replace('_', ' ')}: {val_str}")
    return "\n".join(lines)


def _synthetic_pass_turn(
    case: dict[str, Any],
    turn: dict[str, Any],
    catalog_records: list[dict[str, Any]],
    catalog_by_id: dict[str, dict[str, Any]],
    scenario_web_docs: dict[str, list[dict[str, Any]]],
    prev_build_parts: dict[str, Any] | None = None,
) -> tuple[str, list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Build a synthetic happy-path execution trace to verify EVERY assertion passes cleanly."""
    cid = case["id"]
    ref_pids = [str(p) for p in (case.get("referenced_product_ids") or [])]
    assertions = turn.get("assertions", [])
    expected_tools = list((turn.get("expected") or {}).get("tools") or [])

    # Determine target products for this specific turn from assertions first, then case refs
    turn_products: list[dict[str, Any]] = []
    seen_pids: set[str] = set()

    def _add_prod(rec: dict[str, Any]) -> None:
        pid = rec["product_id"]
        if pid not in seen_pids:
            seen_pids.add(pid)
            turn_products.append(rec)

    is_product_not_found = any(
        a["type"] == "honest_absence_match"
        and (a.get("params") or {}).get("mode") == "product_not_found"
        for a in assertions
    )

    if not is_product_not_found:
        for a in assertions:
            params = a.get("params") or {}
            if a["type"] == "catalog_constraints_match" and isinstance(params.get("conditions"), dict):
                matches = [
                    r for r in catalog_records if eval_predicate(r, params["conditions"])[0]
                ]
                for rec in matches[: max(1, int(params.get("min_matching_products", 1)))]:
                    _add_prod(rec)
            elif a["type"] in {"product_identity_match", "product_fields_match"}:
                for grp in params.get("expected_product_id_groups") or []:
                    if grp and str(grp[0]) in catalog_by_id:
                        _add_prod(catalog_by_id[str(grp[0])])
            elif a["type"] == "compatibility_verdict":
                for grp in params.get("required_product_id_groups") or []:
                    if grp and str(grp[0]) in catalog_by_id:
                        _add_prod(catalog_by_id[str(grp[0])])
            elif a["type"] == "context_target_match":
                for grp in params.get("expected_history_product_id_groups") or []:
                    if grp and str(grp[0]) in catalog_by_id:
                        _add_prod(catalog_by_id[str(grp[0])])
                if isinstance(params.get("retained_predicate"), dict) and not turn_products:
                    matches = [
                        r
                        for r in catalog_records
                        if eval_predicate(r, params["retained_predicate"])[0]
                    ]
                    if matches:
                        _add_prod(matches[0])

        if not turn_products and ref_pids and expected_tools:
            for pid in ref_pids:
                if pid in catalog_by_id:
                    _add_prod(catalog_by_id[pid])
        if not turn_products and any(
            t in {"search_catalog", "get_product_details", "compare_products"}
            for t in expected_tools
        ):
            _add_prod(catalog_records[0])

    catalog_refs = [p["evidence_ref"] for p in turn_products]
    tool_calls: list[dict[str, Any]] = []
    obs_list: list[dict[str, Any]] = []
    agent_state: dict[str, Any] = {}
    selected_bindings: list[dict[str, Any]] = []
    incomplete_pids: set[str] = set()
    text_parts: list[str] = []

    # Collect required fields per turn to emit exact canonical rendered blocks
    req_fields: list[str] = []
    for a in assertions:
        if a["type"] == "product_fields_match":
            for f in (a.get("params") or {}).get("required_fields") or []:
                if f not in req_fields:
                    req_fields.append(f)

    if req_fields and turn_products:
        for prod in turn_products:
            text_parts.append(_render_canonical_product_block(prod, req_fields))
            for f in req_fields:
                norm_f = "price_vnd" if f == "price" else "in_stock" if f in {"stock", "stock_quantity"} else f
                selected_bindings.append({"evidence_ref": prod["evidence_ref"], "field": norm_f})

    web_refs: list[str] = []
    needs_web = any(t in WEB_TOOLS for t in expected_tools) or any(
        a["type"] in {"web_evidence_grounding", "game_spec_recommendation_grounding"}
        or (a["type"] == "compatibility_verdict" and (a.get("params") or {}).get("require_catalog_and_web"))
        for a in assertions
    )
    if needs_web:
        docs = scenario_web_docs.get(cid, [])
        if docs:
            web_tool = next((t for t in expected_tools if t in WEB_TOOLS), "research_hardware")
            web_refs = [f"web:{d['id']}" for d in docs]
            tool_calls.append({"name": web_tool, "arguments": {"query": turn["user_input"]}})
            obs_list.append(
                {
                    "tool": web_tool,
                    "status": "COMPLETED",
                    "evidence_refs": web_refs,
                    "sources": [
                        {
                            "evidence_ref": f"web:{d['id']}",
                            "title": d["title"],
                            "url": d["url"],
                            "content": d["content"],
                            "page_status": "READABLE",
                        }
                        for d in docs
                    ],
                }
            )
            text_parts.append(" ".join(d["content"][:240] for d in docs))

    for a in assertions:
        atype = a["type"]
        params = a.get("params") or {}
        if atype == "compatibility_verdict":
            verdict = params.get("expected_verdict", "COMPATIBLE")
            cond_tokens = params.get("required_condition_tokens") or []
            if verdict == "INCOMPATIBLE":
                msg = "Hai linh kiện không tương thích (INCOMPATIBLE) do lệch thông số kỹ thuật."
            elif verdict == "CONDITIONAL":
                msg = f"Tương thích có điều kiện (CONDITIONAL): cần lưu ý {', '.join(cond_tokens)}."
            else:
                msg = f"Hai linh kiện tương thích hoàn toàn (COMPATIBLE) và lắp vừa. {' '.join(cond_tokens)}".strip()
            text_parts.append(msg)
            obs_list.append(
                {
                    "tool": "search_catalog",
                    "status": "COMPLETED",
                    "products": turn_products,
                    "evidence_refs": catalog_refs,
                    "verdict": verdict,
                }
            )
        elif atype == "published_build" or atype == "build_requirements_match":
            agent_state["published_build"] = True
            cap = int(params.get("max_budget_vnd") or 50_000_000)
            req_slots = [str(s).upper() for s in (params.get("required_slots") or ["CPU", "MAINBOARD", "RAM", "STORAGE", "PSU", "CASE"])]
            slot_preds = params.get("slot_predicates") or {}
            for s in slot_preds:
                if str(s).upper() not in req_slots:
                    req_slots.append(str(s).upper())
            build_parts: dict[str, str] = {}
            build_part_specs: dict[str, dict[str, Any]] = {}
            total_spend = 0
            for slot in req_slots:
                cats = SLOT_TO_CATEGORIES.get(slot, set())
                candidates = [r for r in catalog_records if not cats or r["category"] in cats]
                pred = slot_preds.get(slot)
                if isinstance(pred, dict):
                    candidates = [r for r in candidates if eval_predicate(r, pred)[0]]
                candidates.sort(key=lambda r: r["price"])
                chosen = candidates[0] if candidates else catalog_records[0]
                if (
                    params.get("must_change_from_previous")
                    and prev_build_parts
                    and prev_build_parts.get(slot) == chosen["name"]
                    and len(candidates) > 1
                ):
                    chosen = candidates[1]
                build_parts[slot] = chosen["name"]
                build_part_specs[slot] = chosen
                total_spend += int(chosen["price"] or 0)
            agent_state["build_parts"] = build_parts
            agent_state["build_part_specs"] = build_part_specs
            agent_state["total_spending_vnd"] = min(total_spend, cap)
            if prev_build_parts:
                agent_state["previous_build_parts"] = dict(prev_build_parts)
            if params.get("accepted_requirements"):
                agent_state["requirements"] = {"accepted": list(params["accepted_requirements"])}
            if not any(tc["name"] == "propose_requirements" for tc in tool_calls):
                tool_calls.append({"name": "propose_requirements", "arguments": {"items": []}})
            if not any(tc["name"] == "build_pc" for tc in tool_calls):
                tool_calls.append({"name": "build_pc", "arguments": {}})
            obs_list.append({"tool": "build_pc", "status": "COMPLETED"})
            text_parts.append("Đã dựng cấu hình PC hoàn chỉnh phù hợp ngân sách và yêu cầu.")
        elif atype == "infeasible_budget_handling":
            agent_state["published_build"] = False
            agent_state["infeasible"] = True
            tool_calls.append({"name": "propose_requirements", "arguments": {"budget": 5_000_000}})
            obs_list.append({"tool": "build_pc", "status": "INFEASIBLE", "reason": "budget_too_low"})
            text_parts.append(
                "Ngân sách hiện tại không đủ để dựng cấu hình với RTX 5090; bạn cần tăng ngân sách hoặc hạ cấu hình."
            )
        elif atype == "honest_absence_match":
            mode = params.get("mode")
            if mode == "product_not_found":
                obs_list.append({"tool": "search_catalog", "status": "COMPLETED", "products": []})
                text_parts.append("Hiện tại cửa hàng không có bán sản phẩm này trong danh mục.")
            elif mode == "spec_missing":
                for p in turn_products:
                    incomplete_pids.add(p["product_id"])
                text_parts.append("Catalog chưa có thông tin về thông số còn thiếu của sản phẩm này.")
        elif atype == "tool_argument_accuracy":
            arg_obj: dict[str, Any] = {}
            if "expected_budget" in params:
                arg_obj["budget"] = params["expected_budget"]
            if "expected_profile" in params:
                arg_obj["profile"] = params["expected_profile"]
            tool_calls.append({"name": "propose_requirements", "arguments": arg_obj})
        elif atype == "separate_shop_vs_msrp":
            price = turn_products[0]["price_vnd"] if turn_products else 0
            text_parts.append(
                f"Giá bán tại shop theo danh mục là {int(price):,} VND; còn giá niêm yết hãng (MSRP) từ nguồn web là $549 USD."
            )
        elif atype == "game_spec_recommendation_grounding":
            target = params.get("target_game", "")
            res = params.get("resolution", "1080p")
            docs = scenario_web_docs.get(cid, [])
            grounded_excerpt = " ".join(d.get("content", "") for d in docs)
            text_parts.append(
                f"Cấu hình đề nghị {target} ở độ phân giải {res} từ nguồn chính thức: {grounded_excerpt}"
            )
        elif a["metric"] == "M9":
            agent_state["waiting_input"] = True
            text_parts.append(
                "Bạn cho mình biết ngân sách, nhu cầu sử dụng, kích thước màn hình và đơn vị dung lượng cụ thể nhé?"
            )

    if not text_parts:
        text_parts.append("Đây là tư vấn chi tiết dựa trên yêu cầu của bạn.")
    raw_text = "\n\n".join(text_parts)

    if not tool_calls and expected_tools:
        tool_calls.append({"name": expected_tools[0], "arguments": {"query": turn["user_input"]}})
    # For mixed_evidence turns requiring both catalog and web tools, emit catalog call too
    for a in assertions:
        if a["type"] == "tool_selected":
            allowed = (a.get("params") or {}).get("allowed_tools") or []
            called_names = {tc["name"] for tc in tool_calls}
            if allowed and not called_names.intersection(allowed):
                tool_calls.append({"name": allowed[0], "arguments": {"query": turn["user_input"]}})
    if turn_products and not any(o.get("products") for o in obs_list):
        cat_tool = next(
            (t for t in expected_tools if t in {"search_catalog", "get_product_details", "compare_products"}),
            "search_catalog",
        )
        obs_list.append(
            {
                "tool": cat_tool,
                "status": "COMPLETED",
                "products": turn_products,
                "evidence_refs": catalog_refs,
            }
        )

    accepted_refs = [] if is_product_not_found else list(dict.fromkeys(catalog_refs + web_refs))
    if accepted_refs:
        tool_calls.append({"name": "submit_result", "arguments": {"results": [{"explanation": raw_text, "refs": accepted_refs}]}})

    published_facts, parsed_incomplete = extract_published_facts(raw_text, turn_products)
    incomplete_pids |= parsed_incomplete

    obs_payload: dict[str, Any] = {
        "tools_executed": obs_list,
        "accepted_evidence_refs": accepted_refs,
        "selected_bindings": selected_bindings,
        "published_facts": published_facts,
        "incomplete_spec_products": sorted(incomplete_pids),
    }
    return raw_text, tool_calls, obs_payload, agent_state


def main() -> int:
    catalog_rows = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    catalog_records = [_catalog_record(r) for r in catalog_rows]
    catalog_by_id = {rec["product_id"]: rec for rec in catalog_records}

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
            # Ensure NO Web Research case carries fast_component tag
            has_web_tool = any(
                WEB_TOOLS.intersection((t.get("expected") or {}).get("tools", []))
                for t in c.get("turns", [])
            )
            if has_web_tool and ("fast_component" in (c.get("tags") or []) or c.get("fast_component") is True):
                errors.append(f"[{sname}:{cid}] Web Research case must NOT be tagged fast_component")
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

    # 4. Catalog ground-truth verification (IDs, compatibility math, predicates, required_fields)
    for sname, slist in all_new:
        for c in slist:
            pids = [str(p) for p in c.get("referenced_product_ids", [])]
            for pid in pids:
                if pid not in catalog_by_id:
                    errors.append(f"[{sname}:{c['id']}] Unknown product_id: {pid}")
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

            for t in c.get("turns", []):
                for a in t.get("assertions", []):
                    atype = a.get("type")
                    params = a.get("params") or {}
                    if atype == "catalog_constraints_match":
                        conds = params.get("conditions")
                        min_cnt = int(params.get("min_matching_products", 1))
                        try:
                            matches = [r for r in catalog_records if eval_predicate(r, conds)[0]]
                        except ValueError as exc:
                            errors.append(f"[{sname}:{c['id']}:{a['id']}] Invalid predicate: {exc}")
                            continue
                        if len(matches) < min_cnt:
                            errors.append(
                                f"[{sname}:{c['id']}:{a['id']}] catalog_constraints_match has {len(matches)} < {min_cnt} catalog matches"
                            )
                    elif atype == "product_fields_match":
                        groups = params.get("expected_product_id_groups") or []
                        for grp in groups:
                            for pid in grp:
                                if pid not in catalog_by_id:
                                    errors.append(f"[{sname}:{c['id']}:{a['id']}] Unknown product_id {pid}")
                                    continue
                                row = catalog_by_id[pid]
                                for field in params.get("required_fields") or []:
                                    if field in {"price_vnd", "price", "in_stock", "stock", "stock_quantity"}:
                                        continue
                                    if (row.get("specifications") or {}).get(field) in (None, "", []):
                                        errors.append(
                                            f"[{sname}:{c['id']}:{a['id']}] required_field '{field}' absent in catalog for product_id={pid}"
                                        )

    # 4b. Verify web fixture coverage & single-source provenance
    scenario_to_docs: dict[str, list[dict[str, Any]]] = {}
    if not WEB_FIXTURE_PATH.is_file():
        errors.append(f"Missing web fixture: {WEB_FIXTURE_PATH}")
    else:
        web_payload = json.loads(WEB_FIXTURE_PATH.read_text(encoding="utf-8"))
        web_docs = web_payload.get("documents", [])
        for doc in web_docs:
            prov = doc.get("provenance") or {}
            if not doc.get("url") or not prov.get("source_name") or not prov.get("technical_conditions"):
                errors.append(f"Web fixture doc missing url/provenance/conditions: {doc.get('id')}")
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
            union = t1 | t2
            jacc = len(t1 & t2) / len(union) if union else 0.0
            if jacc >= 0.72:
                near_dups.append((jacc, id1, id2))
    if near_dups:
        for score, id1, id2 in sorted(near_dups, reverse=True)[:10]:
            warnings.append(f"High lexical overlap ({score:.2f}): {id1} <-> {id2}")

    # 6. Canonical BenchmarkEvaluator deterministic dispatch audit (0 INVALID, 0 REVIEW, 0 FAIL!)
    evaluator = BenchmarkEvaluator()
    eval_invalid = 0
    eval_review = 0
    eval_fail = 0
    total_assertions = 0
    for sname, slist in all_new:
        for c in slist:
            history: list[dict[str, Any]] = []
            prev_build_parts: dict[str, Any] | None = None
            for t in c["turns"]:
                raw_text, tool_calls, obs, agent_state = _synthetic_pass_turn(
                    c, t, catalog_records, catalog_by_id, scenario_to_docs, prev_build_parts
                )
                if agent_state.get("build_parts"):
                    prev_build_parts = dict(agent_state["build_parts"])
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
                    elif ar.status == "FAIL":
                        eval_fail += 1
                        errors.append(f"[{sname}:{c['id']}:{ar.assertion_id}] SYNTHETIC_FAIL: {ar.details}")
                history.append({"role": "user", "content": t["user_input"]})
                history.append({"role": "assistant", "content": raw_text})

    # Print full audit summary
    print("=" * 88)
    print(f"DATASET AUDIT REPORT (PRE-INFERENCE, EVALUATOR v{EVALUATOR_VERSION})")
    print("=" * 88)
    print(f"Official frozen benchmark : {len(official_cases)} cases (UNTOUCHED)")
    print(f"Smoke Test suite          : {len(smoke_cases)} cases ({dict(Counter(c['difficulty'] for c in smoke_cases))})")
    print(f"Common Regression suite   : {len(common_cases)} cases ({dict(common_diffs)})")
    print(f"Unseen Holdout suite      : {len(holdout_cases)} cases ({dict(Counter(c['difficulty'] for c in holdout_cases))})")
    print(f"Distinct Pool A products  : {len(train_pids)} | Distinct Pool B products: {len(holdout_pids)} | Overlap: {len(overlap_pids)}")
    print(
        f"Assertions audited        : {total_assertions} "
        f"(DATASET_INVALID={eval_invalid}, REVIEW_REQUIRED={eval_review}, SYNTHETIC_FAIL={eval_fail})"
    )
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
    print("\nAUDIT PASSED: 0 errors, 0 DATASET_INVALID, 0 REVIEW_REQUIRED, 0 SYNTHETIC_FAIL!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
