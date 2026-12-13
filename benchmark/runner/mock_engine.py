"""Deterministic tool engine backed by the frozen catalog snapshot."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path
from typing import Any

from ai_service.application.ports.catalog import canonical_category


def _fold(value: Any) -> str:
    text = unicodedata.normalize("NFKD", str(value or "").casefold())
    text = "".join(c for c in text if not unicodedata.combining(c)).replace("đ", "d")
    return " ".join(text.split())


CATEGORY_ALIASES = {
    "gpu": "card do hoa",
    "vga": "card do hoa",
    "card man hinh": "card do hoa",
    "cpu": "cpu",
    "mainboard": "mainboard",
    "bo mach chu": "mainboard",
    "ram": "ram",
    "ssd": "o cung ssd",
    "storage": "o cung ssd",
    "psu": "nguon may tinh",
    "nguon": "nguon may tinh",
    "case": "vo case",
    "vo": "vo case",
    "cooler": "tan nhiet",
    "tan": "tan nhiet",
    "monitor": "man hinh",
    "man hinh": "man hinh",
    "mouse": "chuot",
    "keyboard": "ban phim",
    "headset": "tai nghe",
}


class MockToolEngine:
    def __init__(self, catalog_path: Path | str) -> None:
        self.catalog_path = Path(catalog_path)
        if not self.catalog_path.is_file():
            raise FileNotFoundError(
                f"Frozen catalog fixture not found: {self.catalog_path}"
            )
        self.products: list[dict[str, Any]] = []
        self.products_by_id: dict[str, dict[str, Any]] = {}
        self.products_by_slug: dict[str, dict[str, Any]] = {}
        self._load_catalog()
        if not self.products:
            raise ValueError("Frozen catalog fixture contains no active products")

    def _load_catalog(self) -> None:
        data = json.loads(self.catalog_path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise TypeError("catalog_snapshot.json must be a list")
        for source in data:
            if source.get("product_status") != "ACTIVE":
                continue
            variants = [
                variant
                for variant in source.get("variants", [])
                if variant.get("status") == "ACTIVE"
                and (variant.get("quantity") or 0) > 0
                and (variant.get("price") or 0) > 0
            ]
            if not variants:
                continue
            variant = min(variants, key=lambda item: item.get("price") or 10**18)
            product = {
                "id": str(source["product_id"]),
                "name": source.get("product_name", ""),
                "seo_name": source.get("seo_name", ""),
                "brand_name": source.get("brand_name", ""),
                "category_name": source.get("category_name", ""),
                "specifications": source.get("specifications") or {},
                "price": int(variant.get("price") or 0),
                "sku": variant.get("sku", ""),
                "quantity": int(variant.get("quantity") or 0),
                "variant_id": str(variant.get("variant_id") or ""),
                "status": "ACTIVE",
            }
            self.products.append(product)
            self.products_by_id[product["id"]] = product
            if product["variant_id"]:
                self.products_by_id[product["variant_id"]] = product
            if product["seo_name"]:
                self.products_by_slug[product["seo_name"]] = product

    def execute_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        normalized = name.casefold().strip()
        if normalized == "search_catalog":
            return self.search_catalog(arguments)
        if normalized == "get_product_details":
            return self.get_product_details(arguments)
        if normalized == "compare_products":
            return self.compare_products(arguments)
        if normalized in {"check_build_compatibility", "check_compatibility"}:
            return self.check_build_compatibility(arguments)
        if normalized in {"build_pc", "optimize_pc_build"}:
            return self.build_pc(arguments)
        if normalized.startswith("research_") or normalized in {
            "search_web",
            "read_web_page",
        }:
            return self.mock_web_research(normalized, arguments)
        return {"status": "REJECTED", "error": "UNKNOWN_TOOL", "tool": name}

    def _public_product(self, product: dict[str, Any]) -> dict[str, Any]:
        return {
            "product_id": product["id"],
            "variant_id": product["variant_id"],
            "sku": product["sku"],
            "name": product["name"],
            "brand": product["brand_name"],
            "category": product["category_name"],
            "price": product["price"],
            "in_stock": product["quantity"] > 0,
            "status": product["status"],
            "specifications": product["specifications"],
        }

    def search_catalog(self, args: dict[str, Any]) -> dict[str, Any]:
        query = _fold(args.get("query"))
        if query == "*":
            query = ""
        semantic = _fold(args.get("semantic_query"))
        brand = _fold(args.get("brand"))
        category = _fold(canonical_category(args.get("category") or ""))
        category = CATEGORY_ALIASES.get(category, category)
        min_price = args.get("min_price")
        max_price = args.get("max_price")
        limit = max(1, min(int(args.get("limit", 10)), 20))
        query_tokens = [token for token in query.split() if len(token) > 1]
        semantic_tokens = [
            token
            for token in semantic.split()
            if len(token) > 2 and token not in {"cho", "can", "tim", "muon", "dung"}
        ]
        ranked: list[tuple[int, int, dict[str, Any]]] = []
        for product in self.products:
            haystack = _fold(
                f"{product['name']} {product['brand_name']} {product['category_name']} "
                + json.dumps(product["specifications"], ensure_ascii=False)
            )
            if category and category not in _fold(product["category_name"]):
                continue
            if (
                brand
                and brand not in _fold(product["brand_name"])
                and brand not in haystack
            ):
                continue
            if min_price is not None and product["price"] < int(min_price):
                continue
            if max_price is not None and product["price"] > int(max_price):
                continue
            if query_tokens and not all(token in haystack for token in query_tokens):
                continue
            semantic_score = sum(token in haystack for token in semantic_tokens)
            # A semantic-only search must have at least one meaningful match.
            if semantic_tokens and not query_tokens and semantic_score == 0:
                continue
            ranked.append((semantic_score, -product["price"], product))
        ranked.sort(key=lambda row: (row[0], row[1]), reverse=True)
        matches = [self._public_product(row[2]) for row in ranked[:limit]]
        return {"status": "SUCCESS", "total_matches": len(matches), "products": matches}

    def get_product_details(self, args: dict[str, Any]) -> dict[str, Any]:
        identifier = str(args.get("product_id") or "").strip()
        slug = str(args.get("slug") or "").strip()
        product = self.products_by_id.get(identifier) or self.products_by_slug.get(slug)
        if product is None and identifier:
            folded = _fold(identifier)
            product = next(
                (item for item in self.products if folded in _fold(item["name"])), None
            )
        if product is None:
            return {"status": "NOT_FOUND", "error": "PRODUCT_NOT_FOUND"}
        return {"status": "SUCCESS", "product": self._public_product(product)}

    def compare_products(self, args: dict[str, Any]) -> dict[str, Any]:
        products: list[dict[str, Any]] = []
        for identifier in args.get("product_ids") or []:
            result = self.get_product_details({"product_id": identifier})
            if result.get("product"):
                products.append(result["product"])
        for query in args.get("queries") or []:
            result = self.search_catalog({"query": query, "limit": 1})
            if result["products"]:
                products.append(result["products"][0])
        unique = list({item["product_id"]: item for item in products}.values())
        if not 2 <= len(unique) <= 5:
            return {
                "status": "REJECTED",
                "error": "COMPARISON_REQUIRES_2_TO_5_PRODUCTS",
            }
        return {"status": "SUCCESS", "count": len(unique), "comparison": unique}

    def _resolve_parts(self, args: dict[str, Any]) -> dict[str, dict[str, Any]]:
        source = args.get("parts") or args.get("components") or {}
        resolved: dict[str, dict[str, Any]] = {}
        if isinstance(source, dict):
            for slot, value in source.items():
                if isinstance(value, dict):
                    resolved[slot.upper()] = value
                else:
                    result = self.get_product_details({"product_id": value})
                    if result.get("product"):
                        resolved[slot.upper()] = result["product"]
        return resolved

    def check_build_compatibility(self, args: dict[str, Any]) -> dict[str, Any]:
        parts = self._resolve_parts(args)
        issues: list[dict[str, Any]] = []

        def spec(slot: str, key: str) -> Any:
            return (parts.get(slot, {}).get("specifications") or {}).get(key)

        cpu_socket, main_socket = spec("CPU", "socket"), spec("MAINBOARD", "socket")
        if cpu_socket and main_socket and _fold(cpu_socket) != _fold(main_socket):
            issues.append({"rule": "SOCKET_MISMATCH", "status": "INCOMPATIBLE"})
        main_ram = spec("MAINBOARD", "ram_type")
        ram_type = spec("RAM", "ram_type")
        if main_ram and ram_type and _fold(main_ram) != _fold(ram_type):
            issues.append({"rule": "RAM_TYPE_MISMATCH", "status": "INCOMPATIBLE"})
        gpu_length, max_gpu = (
            spec("GPU", "gpu_length_mm"),
            spec("CASE", "max_gpu_length_mm"),
        )
        if gpu_length and max_gpu and float(gpu_length) > float(max_gpu):
            issues.append({"rule": "GPU_CLEARANCE", "status": "INCOMPATIBLE"})
        cooler_height = spec("COOLER", "cooler_height_mm")
        max_cooler = spec("CASE", "max_cooler_height_mm")
        if cooler_height and max_cooler and float(cooler_height) > float(max_cooler):
            issues.append({"rule": "COOLER_CLEARANCE", "status": "INCOMPATIBLE"})
        verdict = (
            "INCOMPATIBLE"
            if issues
            else ("UNKNOWN" if len(parts) < 2 else "COMPATIBLE")
        )
        return {
            "status": "SUCCESS",
            "verdict": verdict,
            "issues": issues,
            "parts": parts,
        }

    def _category(self, name: str) -> list[dict[str, Any]]:
        folded = _fold(canonical_category(name))
        folded = CATEGORY_ALIASES.get(folded, folded)
        return sorted(
            [item for item in self.products if folded in _fold(item["category_name"])],
            key=lambda item: (item["price"], item["name"]),
        )

    def build_pc(self, args: dict[str, Any]) -> dict[str, Any]:
        budget = int(args.get("budget") or args.get("max_budget") or 0)
        if budget <= 0:
            return {"status": "REJECTED", "error": "BUDGET_REQUIRED"}
        pinned = args.get("pinned_components") or args.get("pinned_parts") or {}
        selected: dict[str, dict[str, Any]] = {}
        for slot, identifier in pinned.items() if isinstance(pinned, dict) else []:
            result = self.get_product_details({"product_id": identifier})
            if result.get("product"):
                selected[slot.upper()] = result["product"]

        cpu_pool = self._category("CPU")
        cpu = selected.get("CPU") or next(
            (
                item
                for item in cpu_pool
                if item["specifications"].get("has_integrated_graphics")
            ),
            cpu_pool[0] if cpu_pool else None,
        )
        if cpu:
            selected["CPU"] = (
                self._public_product(cpu) if "product_id" not in cpu else cpu
            )
        cpu_socket = (selected.get("CPU", {}).get("specifications") or {}).get("socket")
        main = selected.get("MAINBOARD") or next(
            (
                self._public_product(item)
                for item in self._category("MAINBOARD")
                if not cpu_socket
                or _fold(item["specifications"].get("socket")) == _fold(cpu_socket)
            ),
            None,
        )
        if main:
            selected["MAINBOARD"] = main
        ram_type = (selected.get("MAINBOARD", {}).get("specifications") or {}).get(
            "ram_type"
        )
        category_slots = {
            "RAM": "RAM",
            "STORAGE": "SSD",
            "PSU": "PSU",
            "CASE": "CASE",
        }
        for slot, category in category_slots.items():
            if slot in selected:
                continue
            candidate = next(
                (
                    item
                    for item in self._category(category)
                    if slot != "RAM"
                    or not ram_type
                    or _fold(item["specifications"].get("ram_type")) == _fold(ram_type)
                ),
                None,
            )
            if candidate:
                selected[slot] = self._public_product(candidate)
        base_total = sum(int(item.get("price") or 0) for item in selected.values())
        if base_total < budget and "GPU" not in selected:
            case_limit = (selected.get("CASE", {}).get("specifications") or {}).get(
                "max_gpu_length_mm"
            )
            affordable = [
                item
                for item in self._category("GPU")
                if item["price"] <= budget - base_total
                and (
                    not case_limit
                    or not item["specifications"].get("gpu_length_mm")
                    or float(item["specifications"]["gpu_length_mm"])
                    <= float(case_limit)
                )
            ]
            if affordable:
                selected["GPU"] = self._public_product(affordable[-1])
        total = sum(int(item.get("price") or 0) for item in selected.values())
        if total > budget or not {
            "CPU",
            "MAINBOARD",
            "RAM",
            "STORAGE",
            "PSU",
            "CASE",
        } <= set(selected):
            return {
                "status": "INFEASIBLE",
                "target_budget": budget,
                "total_price": total,
                "reason": "NO_FEASIBLE_BUILD_IN_FROZEN_FIXTURE",
            }
        compatibility = self.check_build_compatibility({"parts": selected})
        return {
            "status": "SUCCESS",
            "ranking": "UNRANKED",
            "profile": args.get("profile") or args.get("use_case"),
            "objective": args.get("objective"),
            "target_budget": budget,
            "total_price": total,
            "components": selected,
            "verdict": compatibility["verdict"],
            "issues": compatibility["issues"],
        }

    def mock_web_research(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        # No web snapshot was supplied with the approved dataset. Returning a
        # fabricated generic article would incorrectly reward hallucination.
        return {
            "status": "INSUFFICIENT_EVIDENCE",
            "error": "WEB_FIXTURE_MISSING",
            "tool": tool_name,
            "query": args.get("query") or args.get("subject") or args.get("model"),
            "sources": [],
            "excerpts": [],
        }
