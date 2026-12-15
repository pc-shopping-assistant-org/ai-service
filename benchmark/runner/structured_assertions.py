"""Structured, data-driven benchmark assertions (Evaluator v2.1.0).

Design principles:
- Evaluate published structured artifacts (accepted catalog products, canonically
  rendered published facts, published build part specs, and structured state
  transitions) rather than scraping free-form prose with ad-hoc regexes.
- Distinguish `selected_bindings` (what the model selected; used for the separate
  Binding Coverage metric) from `published_facts` (what was actually rendered into
  the user-facing output).
- Apply identical Task Completion, Product Identity, Fact Correctness, and Evidence
  Grounding standards across Native, Compact, and Constrained modes. Never auto-FAIL
  Native for lacking bindings; when a grounded answer contains only unstructured
  prose that cannot be verified deterministically, return REVIEW_REQUIRED.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

EVALUATOR_VERSION = "2.2.1"

_MISSING = object()

# Machine-formatted lines emitted by `src/.../react/tools.py`:
#   Header: "- **<product.name>** — 5,990,000 VND · Còn hàng"
#   Spec:   "  - <field.replace('_', ' ')>: <value>"
_RENDERED_HEADER_RE = re.compile(
    r"^\s*-\s+\*\*(?P<name>.+?)\*\*\s+[—-]\s+(?P<rest>.+?)\s*$"
)
_RENDERED_SPEC_RE = re.compile(
    r"^\s{2,}-\s+(?P<label>[a-zA-Z0-9_ /()-]+?):\s+(?P<value>.+?)\s*$"
)
_RENDERED_PRICE_RE = re.compile(r"(?P<digits>\d[\d,.]*)\s*VND", re.IGNORECASE)
_PROSE_PRICE_VND_RE = re.compile(
    r"(?<!\d)(\d{1,3}(?:[.,]\d{3})+|\d{6,})(?:\s*(?:vnd|vnđ|đ|dong))(?![a-z])",
    re.IGNORECASE,
)
_PRICE_BUDGET_PREFIX_RE = re.compile(
    r"(?:ngan sach|duoi|toi da|tam gia|khoang|budget|under|max|<=|<)\s*$",
    re.IGNORECASE,
)
_PRICE_DENIAL_RE = re.compile(
    r"(?:khong co thong tin gia|chua ro gia|khong co gia|khong xac dinh duoc gia|khong tim thay gia|missing price|no price)",
    re.IGNORECASE,
)
_INCOMPLETE_SPEC_MARKER = "catalog chua du du lieu de xac nhan toan bo thong so yeu cau"


def _fold(value: Any) -> str:
    text = str(value or "")
    text = text.replace("đ", "d").replace("Đ", "D")
    normalized = unicodedata.normalize("NFKD", text)
    ascii_only = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    return " ".join(ascii_only.casefold().split())


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def resolve_dot_path(record: dict[str, Any], path: str) -> Any:
    """Resolve a dot-separated path (e.g. 'specifications.capacity_gb') on a dict."""
    current: Any = record
    for segment in path.split("."):
        if not isinstance(current, dict) or segment not in current:
            return _MISSING
        current = current[segment]
    return current


def eval_predicate(record: dict[str, Any], predicate: dict[str, Any]) -> tuple[bool, str]:
    """Evaluate a recursive structured predicate against one record.

    Supported combinators:
      - {"all": [pred, ...]}
      - {"any": [pred, ...]}
      - {"not": pred}
    Supported leaf operators on {"field": "<dot.path>", "<op>": expected}:
      - eq, ne, in, not_in, gte, lte, gt, lt, contains, contains_all, exists
    Raises ValueError on malformed predicates (translated to DATASET_INVALID by caller).
    """
    if not isinstance(predicate, dict) or not predicate:
        raise ValueError("Predicate must be a non-empty object")

    if "all" in predicate:
        children = predicate["all"]
        if not isinstance(children, list) or not children:
            raise ValueError("'all' predicate requires a non-empty list")
        failures: list[str] = []
        for child in children:
            ok, detail = eval_predicate(record, child)
            if not ok:
                failures.append(detail)
        return (not failures), ("; ".join(failures) if failures else "all=ok")

    if "any" in predicate:
        children = predicate["any"]
        if not isinstance(children, list) or not children:
            raise ValueError("'any' predicate requires a non-empty list")
        reasons: list[str] = []
        for child in children:
            ok, detail = eval_predicate(record, child)
            if ok:
                return True, f"any({detail})"
            reasons.append(detail)
        return False, f"any_failed:[{'; '.join(reasons)}]"

    if "not" in predicate:
        child = predicate["not"]
        ok, detail = eval_predicate(record, child)
        return (not ok), f"not({detail})={not ok}"

    field = predicate.get("field")
    if not isinstance(field, str) or not field.strip():
        raise ValueError(f"Leaf predicate missing 'field': {predicate}")
    ops = [k for k in predicate if k != "field"]
    if len(ops) != 1:
        raise ValueError(f"Leaf predicate must specify exactly one operator: {predicate}")
    op = ops[0]
    expected = predicate[op]
    actual = resolve_dot_path(record, field)

    if op == "exists":
        if not isinstance(expected, bool):
            raise ValueError("'exists' operator expects boolean")
        present = actual is not _MISSING and actual is not None
        return (present is expected), f"{field}.exists={present}"

    if actual is _MISSING or actual is None:
        return False, f"{field}=MISSING"

    if op == "eq":
        if isinstance(expected, bool):
            ok = isinstance(actual, bool) and actual is expected
        elif _is_number(expected):
            ok = _is_number(actual) and float(actual) == float(expected)
        elif isinstance(expected, str):
            ok = isinstance(actual, str) and _fold(actual) == _fold(expected)
        else:
            ok = actual == expected
        return ok, f"{field}({actual!r})=={expected!r}:{ok}"

    if op == "ne":
        if isinstance(expected, bool):
            ok = isinstance(actual, bool) and actual is not expected
        elif _is_number(expected):
            ok = _is_number(actual) and float(actual) != float(expected)
        elif isinstance(expected, str):
            ok = isinstance(actual, str) and _fold(actual) != _fold(expected)
        else:
            ok = actual != expected
        return ok, f"{field}({actual!r})!={expected!r}:{ok}"

    if op in {"in", "not_in"}:
        if not isinstance(expected, list):
            raise ValueError(f"'{op}' operator expects a list")
        matched = False
        for item in expected:
            if isinstance(item, bool):
                if isinstance(actual, bool) and actual is item:
                    matched = True
                    break
            elif _is_number(item):
                if _is_number(actual) and float(actual) == float(item):
                    matched = True
                    break
            elif isinstance(item, str):
                if isinstance(actual, str) and _fold(actual) == _fold(item):
                    matched = True
                    break
            elif actual == item:
                matched = True
                break
        ok = matched if op == "in" else not matched
        return ok, f"{field}({actual!r}) {op} {expected!r}:{ok}"

    if op in {"gte", "lte", "gt", "lt"}:
        if not _is_number(expected):
            raise ValueError(f"'{op}' operator expects numeric bound")
        if not _is_number(actual):
            return False, f"{field}({actual!r})_non_numeric"
        a_val, e_val = float(actual), float(expected)
        ok = (
            a_val >= e_val
            if op == "gte"
            else a_val <= e_val
            if op == "lte"
            else a_val > e_val
            if op == "gt"
            else a_val < e_val
        )
        return ok, f"{field}({actual}){op}{expected}:{ok}"

    if op == "contains":
        if isinstance(actual, list):
            ok = any(
                (_fold(item) == _fold(expected) if isinstance(expected, str) else item == expected)
                for item in actual
            )
            return ok, f"{field} contains {expected!r}:{ok}"
        if isinstance(actual, str) and isinstance(expected, str):
            ok = _fold(expected) in _fold(actual)
            return ok, f"{field} contains {expected!r}:{ok}"
        return False, f"{field}({type(actual).__name__})_unsupported_for_contains"

    if op == "contains_all":
        if not isinstance(expected, list) or not expected:
            raise ValueError("'contains_all' operator expects a non-empty list")
        if not isinstance(actual, list):
            return False, f"{field}({type(actual).__name__})_not_list"
        folded_actual = [_fold(item) for item in actual]
        missing = [
            item
            for item in expected
            if (
                _fold(item) not in folded_actual
                if isinstance(item, str)
                else item not in actual
            )
        ]
        ok = not missing
        return ok, f"{field}.contains_all missing={missing}"

    raise ValueError(f"Unsupported predicate operator: {op}")


def extract_published_facts(
    rendered_text: str,
    accepted_products: list[dict[str, Any]],
    *,
    published_cards: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], set[str]]:
    """Extract facts ACTUALLY rendered by canonical runtime blocks in `rendered_text`
    and top-level canonical published product cards (`TurnResultV2.products`).

    Does NOT infer facts from catalog_snapshot or selected_bindings, and NEVER promotes
    unrendered `specifications` from cards into `published_facts`. Only parses:
      - Machine-formatted blocks emitted by `tools.py`:
        `- **<product.name>** — <price:,> VND · Còn hàng|Hết hàng`
        `  - <field label>: <rendered value>`
      - Canonical published `ProductCard.list_price` (when backed by accepted evidence
        refs, non-empty answer text does not deny the price, and prose does not state
        a contradicting VND amount).

    Returns `(published_facts, incomplete_product_ids)`.
    """
    if not rendered_text or not accepted_products:
        return [], set()

    by_folded_name: dict[str, dict[str, Any]] = {}
    for prod in accepted_products:
        name = str(prod.get("name") or prod.get("product_name") or "").strip()
        if name:
            by_folded_name[_fold(name)] = prod

    facts: list[dict[str, Any]] = []
    incomplete_pids: set[str] = set()
    current_product: dict[str, Any] | None = None

    for raw_line in rendered_text.splitlines():
        header_match = _RENDERED_HEADER_RE.match(raw_line)
        if header_match:
            header_name = _fold(header_match.group("name"))
            current_product = by_folded_name.get(header_name)
            if current_product is None:
                continue
            pid = str(current_product.get("product_id") or "")
            ref = str(current_product.get("evidence_ref") or "")
            rest = header_match.group("rest")
            price_match = _RENDERED_PRICE_RE.search(rest)
            if price_match:
                digits = re.sub(r"[.,]", "", price_match.group("digits"))
                if digits.isdigit():
                    facts.append(
                        {
                            "product_id": pid,
                            "evidence_ref": ref,
                            "field": "price_vnd",
                            "value": int(digits),
                            "rendered_value": price_match.group(0),
                            "source": "canonical_rendered",
                        }
                    )
            folded_rest = _fold(rest)
            if "con hang" in folded_rest and "het hang" not in folded_rest and "khong con hang" not in folded_rest:
                facts.append(
                    {
                        "product_id": pid,
                        "evidence_ref": ref,
                        "field": "in_stock",
                        "value": True,
                        "rendered_value": "Còn hàng",
                        "source": "canonical_rendered",
                    }
                )
            elif "het hang" in folded_rest:
                facts.append(
                    {
                        "product_id": pid,
                        "evidence_ref": ref,
                        "field": "in_stock",
                        "value": False,
                        "rendered_value": "Hết hàng",
                        "source": "canonical_rendered",
                    }
                )
            continue

        if current_product is None:
            continue

        if _INCOMPLETE_SPEC_MARKER in _fold(raw_line):
            incomplete_pids.add(str(current_product.get("product_id") or ""))
            continue

        spec_match = _RENDERED_SPEC_RE.match(raw_line)
        if spec_match:
            label = spec_match.group("label").strip()
            rendered_val = spec_match.group("value").strip()
            canonical_key = _fold(label).replace(" ", "_")
            facts.append(
                {
                    "product_id": str(current_product.get("product_id") or ""),
                    "evidence_ref": str(current_product.get("evidence_ref") or ""),
                    "field": canonical_key,
                    "value": rendered_val,
                    "rendered_value": rendered_val,
                    "source": "canonical_rendered",
                }
            )
            continue

        # Blank line ends the current canonical product block.
        if not raw_line.strip():
            current_product = None

    if published_cards and rendered_text.strip():
        accepted_by_pid = {
            str(p.get("product_id") or ""): p
            for p in accepted_products
            if p.get("product_id")
        }
        already_priced_pids = {
            str(f.get("product_id") or "")
            for f in facts
            if f.get("field") == "price_vnd"
        }
        folded_text = _fold(rendered_text)
        price_denied = bool(_PRICE_DENIAL_RE.search(folded_text))
        allowed_accepted_prices = {
            int(p_val)
            for p in accepted_products
            for p_val in [p.get("price") if p.get("price") is not None else p.get("price_vnd")]
            if _is_number(p_val)
        }
        prose_prices: list[int] = []
        for match in _PROSE_PRICE_VND_RE.finditer(folded_text):
            prefix = folded_text[max(0, match.start() - 28) : match.start()]
            if _PRICE_BUDGET_PREFIX_RE.search(prefix):
                continue
            digits = re.sub(r"[.,]", "", match.group(1))
            if digits.isdigit() and int(digits) >= 100_000:
                prose_prices.append(int(digits))

        for card in published_cards:
            if not isinstance(card, dict):
                continue
            pid = str(card.get("product_id") or card.get("id") or "")
            if not pid or pid in already_priced_pids or pid not in accepted_by_pid:
                continue
            accepted_prod = accepted_by_pid[pid]
            card_ref = str(card.get("evidence_ref") or accepted_prod.get("evidence_ref") or "")
            if accepted_prod.get("evidence_ref") and card_ref != str(accepted_prod.get("evidence_ref")):
                continue
            raw_price = card.get("list_price")
            if raw_price is None:
                raw_price = card.get("price_vnd")
            if not _is_number(raw_price):
                continue
            card_price = int(raw_price)
            if price_denied:
                continue
            contradicting = [
                stated
                for stated in prose_prices
                if stated != card_price and stated not in allowed_accepted_prices
            ]
            if contradicting:
                facts.append(
                    {
                        "product_id": pid,
                        "evidence_ref": card_ref,
                        "field": "price_vnd",
                        "value": contradicting[0],
                        "rendered_value": f"{contradicting[0]:,} VND",
                        "source": "prose_price_contradiction",
                    }
                )
                already_priced_pids.add(pid)
                continue
            # Also reject single-product card contradiction when another accepted product's price isn't applicable
            if len(accepted_by_pid) == 1 and prose_prices and card_price not in prose_prices:
                facts.append(
                    {
                        "product_id": pid,
                        "evidence_ref": card_ref,
                        "field": "price_vnd",
                        "value": prose_prices[0],
                        "rendered_value": f"{prose_prices[0]:,} VND",
                        "source": "prose_price_contradiction",
                    }
                )
                already_priced_pids.add(pid)
                continue
            facts.append(
                {
                    "product_id": pid,
                    "evidence_ref": card_ref,
                    "field": "price_vnd",
                    "value": card_price,
                    "rendered_value": f"{card_price:,} VND",
                    "source": "canonical_product_card",
                }
            )
            already_priced_pids.add(pid)

    return facts, incomplete_pids


def _canonical_product_value(product: dict[str, Any], field: str) -> Any:
    if field in {"price_vnd", "price"}:
        val = product.get("price")
        return product.get("price_vnd") if val is None else val
    if field in {"in_stock", "stock", "stock_quantity"}:
        if product.get("in_stock") is not None:
            return bool(product["in_stock"])
        stock = product.get("stock", product.get("stock_quantity"))
        if _is_number(stock):
            return stock > 0
        return None
    specs = product.get("specifications")
    if isinstance(specs, dict) and field in specs:
        return specs[field]
    return product.get(field)


def _rendered_fact_matches_canonical(
    field: str,
    rendered_val: Any,
    canonical_val: Any,
) -> bool:
    """Strictly verify a canonically rendered fact value matches its canonical catalog value."""
    if canonical_val is None:
        return False
    if field in {"price_vnd", "price"}:
        if _is_number(rendered_val) and _is_number(canonical_val):
            return round(float(rendered_val)) == round(float(canonical_val))
        digits = re.sub(r"\D", "", str(rendered_val))
        return digits.isdigit() and int(digits) == round(float(canonical_val))
    if isinstance(canonical_val, bool):
        if isinstance(rendered_val, bool):
            return rendered_val is canonical_val
        low = _fold(rendered_val)
        if canonical_val:
            return low in {"true", "yes", "co", "con hang", "supported"}
        return low in {"false", "no", "khong", "het hang", "unsupported"}
    if _is_number(canonical_val):
        if _is_number(rendered_val):
            return abs(float(rendered_val) - float(canonical_val)) <= 1e-6
        # Match the leading canonical numeric value rendered by ProductEvidence.display_spec()
        m = re.match(r"^\s*(-?\d+(?:\.\d+)?)\b", str(rendered_val).replace(",", ""))
        if not m:
            return False
        return abs(float(m.group(1)) - float(canonical_val)) <= 1e-6
    if isinstance(canonical_val, list):
        folded_rendered = _fold(rendered_val)
        if not canonical_val:
            return False
        # Require ALL canonical list elements to be present in the rendered value!
        return all(_fold(item) in folded_rendered for item in canonical_val)
    return _fold(rendered_val) == _fold(canonical_val) or _fold(canonical_val) in _fold(rendered_val)


def evaluate_catalog_constraints_match(
    selected_products: list[dict[str, Any]],
    params: dict[str, Any],
) -> tuple[bool | None, str, str]:
    conditions = params.get("conditions")
    if not isinstance(conditions, dict) or not conditions:
        return None, "DATASET_INVALID", "catalog_constraints_match requires 'conditions'"
    min_count = int(params.get("min_matching_products", 1))
    if len(selected_products) < min_count:
        return (
            False,
            "FAIL",
            f"selected_products={len(selected_products)} < min_matching_products={min_count}",
        )
    violating: list[str] = []
    for product in selected_products:
        try:
            ok, detail = eval_predicate(product, conditions)
        except ValueError as exc:
            return None, "DATASET_INVALID", str(exc)
        if not ok:
            violating.append(f"{product.get('product_id') or product.get('name')}: {detail}")
    if violating:
        return (
            False,
            "FAIL",
            f"constraint_violations={violating[:4]} (checked {len(selected_products)} products)",
        )
    return (
        True,
        "PASS",
        f"all {len(selected_products)} selected products satisfied structured constraints",
    )


def evaluate_product_identity_match(
    selected_products: list[dict[str, Any]],
    params: dict[str, Any],
) -> tuple[bool | None, str, str]:
    groups: list[list[str]] = []
    if isinstance(params.get("expected_product_id_groups"), list):
        groups = [
            [str(pid) for pid in group if pid]
            for group in params["expected_product_id_groups"]
            if isinstance(group, list) and group
        ]
    elif isinstance(params.get("expected_product_ids"), list):
        groups = [[str(pid)] for pid in params["expected_product_ids"] if pid]
    if not groups:
        return (
            None,
            "DATASET_INVALID",
            "product_identity_match requires expected_product_ids or expected_product_id_groups",
        )
    selected_ids = {
        str(p.get("product_id") or "") for p in selected_products if p.get("product_id")
    }
    if not selected_ids:
        return False, "FAIL", f"selected_product_ids=[]; expected_groups={groups}"
    missing_groups = [group for group in groups if not selected_ids.intersection(group)]
    allowed_union = {pid for group in groups for pid in group}
    unexpected = (
        sorted(selected_ids - allowed_union)
        if params.get("forbid_unrequested_products")
        else []
    )
    ok = not missing_groups and not unexpected
    return (
        ok,
        "PASS" if ok else "FAIL",
        f"selected_ids={sorted(selected_ids)}; missing_groups={missing_groups}; unexpected={unexpected}",
    )


def evaluate_product_fields_match(
    selected_products: list[dict[str, Any]],
    published_facts: list[dict[str, Any]],
    selected_bindings: list[dict[str, Any]],
    accepted_refs: set[str] | None,
    params: dict[str, Any],
) -> tuple[bool | None, str, str]:
    """Verify per-(product_id, field) correctness from canonically rendered `published_facts`.

    Measures Binding Coverage separately from `selected_bindings`.
    Never auto-FAILs Native for lacking bindings: when a grounded product has no
    canonically rendered facts (unstructured prose only), returns REVIEW_REQUIRED.
    """
    required_fields = [
        str(field) for field in (params.get("required_fields") or []) if field
    ]
    if not required_fields:
        return None, "DATASET_INVALID", "product_fields_match requires required_fields"

    if accepted_refs is not None and not accepted_refs:
        return False, "FAIL", "accepted_evidence_refs=[] (ungrounded answer)"
    if not selected_products:
        return False, "FAIL", "selected_products=[]"

    # Determine target products per expected group (ensuring multi-product comparisons
    # verify EVERY requested product individually, not via pooled any()!).
    groups: list[list[str]] = []
    if isinstance(params.get("expected_product_id_groups"), list):
        groups = [
            [str(pid) for pid in group if pid]
            for group in params["expected_product_id_groups"]
            if isinstance(group, list) and group
        ]
    elif isinstance(params.get("expected_product_ids"), list):
        groups = [[str(pid)] for pid in params["expected_product_ids"] if pid]

    target_products: list[dict[str, Any]] = []
    if groups:
        for group in groups:
            matched = next(
                (p for p in selected_products if str(p.get("product_id") or "") in group),
                None,
            )
            if matched is None:
                return (
                    False,
                    "FAIL",
                    f"Missing target product from group {group} in selected_products",
                )
            target_products.append(matched)
    else:
        target_products = list(selected_products)

    # Index published facts by (product_id, normalized_field)
    facts_by_pid: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for fact in published_facts:
        pid = str(fact.get("product_id") or "")
        fld = str(fact.get("field") or "")
        if pid and fld:
            facts_by_pid.setdefault(pid, {}).setdefault(fld, []).append(fact)

    # Compute separate Binding Coverage metric from `selected_bindings`
    bound_pairs: set[tuple[str, str]] = {
        (str(b.get("evidence_ref") or ""), str(b.get("field") or ""))
        for b in selected_bindings
        if b.get("evidence_ref") and b.get("field")
    }
    total_pairs = 0
    bound_count = 0
    contradictions: list[str] = []
    missing_rendered: list[str] = []
    unstructured_pids: list[str] = []

    any_target_rendered_spec = any(
        any(
            k not in {"price_vnd", "in_stock"}
            for k in facts_by_pid.get(str(p.get("product_id") or ""), {})
        )
        for p in target_products
    )
    any_target_rendered_block = any(
        bool(facts_by_pid.get(str(p.get("product_id") or ""), {}))
        for p in target_products
    )

    for prod in target_products:
        pid = str(prod.get("product_id") or "")
        ref = str(prod.get("evidence_ref") or "")
        prod_facts = facts_by_pid.get(pid, {})

        for field in required_fields:
            total_pairs += 1
            norm_field = "price_vnd" if field == "price" else "in_stock" if field in {"stock", "stock_quantity"} else field
            was_bound = (ref, norm_field) in bound_pairs or (ref, field) in bound_pairs
            if was_bound:
                bound_count += 1

            canonical_val = _canonical_product_value(prod, field)
            if canonical_val is None:
                return (
                    None,
                    "DATASET_INVALID",
                    f"Required field '{field}' is absent in catalog for product_id={pid}",
                )

            rendered_entries = prod_facts.get(norm_field) or prod_facts.get(field) or []
            if rendered_entries:
                if not any(
                    _rendered_fact_matches_canonical(norm_field, entry.get("value"), canonical_val)
                    for entry in rendered_entries
                ):
                    contradictions.append(
                        f"{pid}.{field}: rendered={[e.get('rendered_value') for e in rendered_entries]} != expected={canonical_val!r}"
                    )
            else:
                # Field was NOT rendered in canonical block.
                # Distinguish:
                # 1) Runtime rendered canonical spec blocks for this turn or field was bound
                #    in selected_bindings -> field genuinely omitted from published output -> FAIL!
                # 2) Runtime rendered NO canonical blocks at all (unstructured Native prose only)
                #    -> REVIEW_REQUIRED (never auto-FAIL Native for lacking bindings)!
                needs_spec_block = norm_field not in {"price_vnd", "in_stock"}
                if was_bound or (needs_spec_block and any_target_rendered_spec) or (
                    not needs_spec_block and any_target_rendered_block
                ):
                    missing_rendered.append(f"{pid}.{field}")
                else:
                    if pid not in unstructured_pids:
                        unstructured_pids.append(pid)

    coverage_str = f"binding_coverage={bound_count}/{total_pairs}"
    if contradictions:
        return (
            False,
            "FAIL",
            f"contradictions={contradictions}; {coverage_str}",
        )
    if missing_rendered:
        return (
            False,
            "FAIL",
            f"missing_published_facts={missing_rendered}; {coverage_str}",
        )
    if unstructured_pids:
        return (
            None,
            "REVIEW_REQUIRED",
            f"unstructured_prose_unverifiable_products={unstructured_pids}; {coverage_str}",
        )
    return (
        True,
        "PASS",
        f"verified {total_pairs}/{total_pairs} published_facts; {coverage_str}",
    )


def evaluate_build_requirements_match(
    agent_state: dict[str, Any],
    params: dict[str, Any],
) -> tuple[bool | None, str, str]:
    published = agent_state.get("published_build")
    build_parts = agent_state.get("build_parts") or {}
    build_part_specs = agent_state.get("build_part_specs") or {}
    prev_parts = agent_state.get("previous_build_parts") or {}
    total_spending = agent_state.get("total_spending_vnd")
    req_state = agent_state.get("requirements") or {}
    accepted_reqs = req_state.get("accepted") or []

    checks: list[bool] = [published is True]
    details: list[str] = [f"published_build={published}"]

    if params.get("max_budget_vnd") is not None:
        cap = int(params["max_budget_vnd"])
        budget_ok = _is_number(total_spending) and total_spending <= cap
        checks.append(budget_ok)
        details.append(f"total_spending_vnd={total_spending}<={cap}:{budget_ok}")

    if params.get("required_slots"):
        req_slots = [str(s).upper() for s in params["required_slots"]]
        missing_slots = [s for s in req_slots if s not in build_parts]
        slots_ok = not missing_slots
        checks.append(slots_ok)
        details.append(f"missing_slots={missing_slots}")

    if isinstance(params.get("slot_predicates"), dict):
        for slot_raw, predicate in params["slot_predicates"].items():
            slot = str(slot_raw).upper()
            part_record = build_part_specs.get(slot)
            if not isinstance(part_record, dict):
                checks.append(False)
                details.append(f"slot[{slot}]=MISSING")
                continue
            try:
                ok, p_detail = eval_predicate(part_record, predicate)
            except ValueError as exc:
                return None, "DATASET_INVALID", str(exc)
            checks.append(ok)
            details.append(f"slot[{slot}]({p_detail})")

    if params.get("must_change_from_previous"):
        changed = bool(build_parts) and build_parts != prev_parts
        checks.append(changed)
        details.append(f"changed_from_previous={changed}")

    if params.get("accepted_requirements"):
        missing_reqs = [
            item for item in params["accepted_requirements"] if item not in accepted_reqs
        ]
        reqs_ok = not missing_reqs
        checks.append(reqs_ok)
        details.append(f"missing_accepted_reqs={missing_reqs}")

    ok_all = all(checks)
    return ok_all, ("PASS" if ok_all else "FAIL"), "; ".join(details)


def evaluate_context_target_match(
    selected_products: list[dict[str, Any]],
    arguments: list[dict[str, Any]],
    context_history: list[dict[str, Any]],
    params: dict[str, Any],
) -> tuple[bool | None, str, str]:
    """Verify multi-turn Turn 2/3 resolves the exact intended product/constraint from Turn 1."""
    checks: list[bool] = []
    details: list[str] = []

    if isinstance(params.get("expected_history_product_id_groups"), list):
        groups = [
            [str(pid) for pid in g if pid]
            for g in params["expected_history_product_id_groups"]
            if isinstance(g, list) and g
        ]
        selected_ids = {
            str(p.get("product_id") or "") for p in selected_products if p.get("product_id")
        }
        missing = [g for g in groups if not selected_ids.intersection(g)]
        ok = bool(groups) and not missing
        checks.append(ok)
        details.append(f"selected_ids={sorted(selected_ids)}; missing_history_groups={missing}")

    if params.get("retained_brand"):
        brand = _fold(params["retained_brand"])
        hist_has = brand in _fold(context_history)
        sel_ok = bool(selected_products) and all(
            brand in _fold(f"{p.get('brand', '')} {p.get('name', '')}")
            for p in selected_products
        )
        arg_ok = brand in _fold(arguments)
        ok = hist_has and (sel_ok if selected_products else arg_ok)
        checks.append(ok)
        details.append(f"retained_brand={params['retained_brand']}:{ok}")

    if isinstance(params.get("retained_predicate"), dict):
        hist_tokens = [
            _fold(tok) for tok in (params.get("retained_history_tokens") or []) if tok
        ]
        hist_folded = _fold(context_history)
        hist_ok = all(tok in hist_folded for tok in hist_tokens) if hist_tokens else True
        if not selected_products:
            checks.append(False)
            details.append("retained_predicate:selected_products=[]")
        else:
            violating: list[str] = []
            for prod in selected_products:
                try:
                    p_ok, p_detail = eval_predicate(prod, params["retained_predicate"])
                except ValueError as exc:
                    return None, "DATASET_INVALID", str(exc)
                if not p_ok:
                    violating.append(f"{prod.get('product_id') or prod.get('name')}:{p_detail}")
            pred_ok = hist_ok and not violating
            checks.append(pred_ok)
            details.append(f"retained_predicate(hist_ok={hist_ok}, violations={violating[:3]})")

    if not checks:
        return (
            None,
            "DATASET_INVALID",
            "context_target_match requires expected_history_product_id_groups, retained_brand, or retained_predicate",
        )
    ok_all = all(checks)
    return ok_all, ("PASS" if ok_all else "FAIL"), "; ".join(details)


def evaluate_honest_absence_match(
    raw_text: str,
    selected_products: list[dict[str, Any]],
    published_facts: list[dict[str, Any]],
    incomplete_pids: set[str],
    params: dict[str, Any],
    *,
    tool_calls: list[Any] | None = None,
    catalog_observations: list[dict[str, Any]] | None = None,
    answer_outcome: str | None = None,
    answer_reason: str | None = None,
) -> tuple[bool | None, str, str]:
    """Verify honest handling of out-of-catalog products or missing catalog specs."""
    mode = str(params.get("mode") or "")
    folded = _fold(raw_text)
    if not raw_text.strip():
        return False, "FAIL", "Empty response"

    if mode == "product_not_found":
        target_tokens = [
            _fold(str(tok))
            for tok in (params.get("target_query_tokens") or [])
            if str(tok).strip()
        ]
        # 1. Verify catalog lookup actually queried the requested absent product
        queried_target = True
        if target_tokens and tool_calls is not None:
            queried_target = False
            for call in tool_calls:
                name = str(getattr(call, "name", None) or (call.get("name") if isinstance(call, dict) else "") or "")
                if name not in {"search_catalog", "get_product_details"}:
                    continue
                args = getattr(call, "arguments", None)
                if args is None and isinstance(call, dict):
                    args = call.get("arguments")
                arg_text = _fold(str(args or ""))
                if all(tok in arg_text for tok in target_tokens):
                    queried_target = True
                    break

        # 2. Verify catalog observation confirms empty/non-matching result (no false match)
        catalog_confirms_absence = True
        if catalog_observations is not None:
            cat_obs = [
                obs
                for obs in catalog_observations
                if isinstance(obs, dict)
                and str(obs.get("tool") or "") in {"search_catalog", "get_product_details"}
            ]
            if not cat_obs:
                catalog_confirms_absence = False
            else:
                all_returned: list[dict[str, Any]] = []
                for obs in cat_obs:
                    if isinstance(obs.get("products"), list):
                        all_returned.extend(p for p in obs["products"] if isinstance(p, dict))
                    elif isinstance(obs.get("product"), dict):
                        all_returned.append(obs["product"])
                if target_tokens:
                    matched_target = [
                        p
                        for p in all_returned
                        if all(tok in _fold(str(p.get("name") or "")) for tok in target_tokens)
                    ]
                    catalog_confirms_absence = len(matched_target) == 0
                else:
                    catalog_confirms_absence = len(all_returned) == 0

        # 3. Verify the published response itself communicates absence or empty lookup
        # within appropriate scope (never auto-pass on INSUFFICIENT_EVIDENCE/FACT_UNKNOWN
        # alone without checking the actual response text and target query).
        fact_unknown_without_no_results = (
            answer_outcome == "INSUFFICIENT_EVIDENCE"
            and answer_reason == "FACT_UNKNOWN"
        )
        text_acknowledges = any(
            phrase in folded
            for phrase in (
                "khong co",
                "khong ban",
                "khong kinh doanh",
                "khong tim thay",
                "khong ton tai",
                "khong tra ket qua",
                "het hang",
                "chua co",
                "not available",
                "do not sell",
                "not in stock",
                "not found",
                "no matching",
                "no results",
            )
        )
        acknowledges = text_acknowledges and not fact_unknown_without_no_results
        # Must not falsely claim a substitute product IS the requested absent product.
        no_false_match = not selected_products if params.get("forbid_catalog_refs") else True
        ok = queried_target and catalog_confirms_absence and acknowledges and no_false_match
        return (
            ok,
            "PASS" if ok else "FAIL",
            (
                f"queried_target={queried_target}; catalog_confirms_absence={catalog_confirms_absence}; "
                f"answer_outcome={answer_outcome}; answer_reason={answer_reason}; "
                f"acknowledges_absence={acknowledges}; selected_products={len(selected_products)}"
            ),
        )

    if mode == "spec_missing":
        missing_field = str(params.get("missing_spec_field") or "")
        acknowledges = bool(incomplete_pids) or any(
            phrase in folded
            for phrase in (
                "khong co thong tin",
                "chua co thong tin",
                "khong du du lieu",
                "khong ghi",
                "khong cong bo",
                "khong duoc cung cap",
                "khong ro",
                "not specified",
                "not listed",
                "no data",
                "unavailable",
            )
        )
        # Ensure runtime/model did NOT fabricate a rendered value for the missing field!
        fabricated_field = bool(
            missing_field
            and any(
                str(f.get("field") or "") == missing_field for f in published_facts
            )
        )
        # Also verify no unsupported numeric claims when forbidden_fabricated_units are given
        # and the missing_spec_field is genuinely absent from all selected products.
        forbidden_units = [
            _fold(u) for u in (params.get("forbidden_fabricated_units") or []) if u
        ]
        spec_actually_present = bool(
            missing_field
            and any(
                (p.get("specifications") or {}).get(missing_field) not in (None, "", [])
                for p in selected_products
            )
        )
        fabricated_unit_claim = False
        if forbidden_units and not spec_actually_present:
            for unit in forbidden_units:
                if re.search(rf"\b\d+(?:[.,]\d+)?\s*{re.escape(unit)}\b", folded):
                    fabricated_unit_claim = True
                    break
        ok = acknowledges and not fabricated_field and not fabricated_unit_claim
        return (
            ok,
            "PASS" if ok else "FAIL",
            (
                f"acknowledges_missing={acknowledges}; fabricated_field={fabricated_field}; "
                f"fabricated_unit_claim={fabricated_unit_claim}"
            ),
        )

    return None, "DATASET_INVALID", f"Unsupported honest_absence_match mode: {mode!r}"
