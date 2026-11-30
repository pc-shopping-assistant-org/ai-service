"""
Catalog Oracle & Verifier helper.
Loads benchmark/fixtures/catalog_snapshot.json and provides fast lookup methods
for evaluators to verify LLM claims against actual Ground Truth data (Grounding M4).
"""

import json
from pathlib import Path
from typing import Any


class CatalogOracle:
    def __init__(self, fixture_path: str = "benchmark/fixtures/catalog_snapshot.json"):
        self.fixture_path = Path(fixture_path)
        if not self.fixture_path.exists():
            raise FileNotFoundError(f"Fixture file not found at {self.fixture_path}")

        with open(self.fixture_path, "r", encoding="utf-8") as f:
            self._products: list[dict[str, Any]] = json.load(f)

        # Build indexes
        self.by_sku: dict[str, dict[str, Any]] = {}
        self.by_product_id: dict[str, dict[str, Any]] = {}
        self.by_variant_id: dict[str, dict[str, Any]] = {}
        self.active_skus: set[str] = set()

        for p in self._products:
            p_id = p["product_id"]
            self.by_product_id[p_id] = p
            for v in p.get("variants", []):
                sku = v.get("sku")
                variant_id = v.get("variant_id")
                if variant_id:
                    self.by_variant_id[str(variant_id)] = {
                        "product": p,
                        "variant": v,
                    }
                if sku:
                    self.by_sku[sku.upper()] = {"product": p, "variant": v}
                    if (
                        v.get("status") == "ACTIVE"
                        and p.get("product_status") == "ACTIVE"
                        and (v.get("quantity") or 0) > 0
                        and (v.get("price") or 0) > 0
                    ):
                        self.active_skus.add(sku.upper())

    @property
    def total_products(self) -> int:
        return len(self._products)

    def is_valid_active_sku(self, sku: str) -> bool:
        return sku.strip().upper() in self.active_skus

    def get_sku_price(self, sku: str) -> int | None:
        entry = self.by_sku.get(sku.strip().upper())
        if entry:
            return entry["variant"].get("price")
        return None

    def search_local(
        self,
        query: str | None = None,
        brand: str | None = None,
        category: str | None = None,
        min_price: int | None = None,
        max_price: int | None = None,
        only_active: bool = True,
    ) -> list[dict[str, Any]]:
        """Mock search logic closely matching search_catalog tool behavior."""
        results = []
        q = query.lower() if query else None
        b = brand.lower() if brand else None
        cat = category.lower() if category else None

        for p in self._products:
            if only_active and p.get("product_status") != "ACTIVE":
                continue

            p_name = p["product_name"].lower()
            p_brand = (p.get("brand_name") or "").lower()
            p_cat = (p.get("category_name") or "").lower()

            if q and q not in p_name:
                continue
            if b and b not in p_brand:
                continue
            if cat and cat not in p_cat:
                continue

            matching_variants = []
            for v in p.get("variants", []):
                if only_active and v.get("status") != "ACTIVE":
                    continue
                price = v.get("price", 0)
                if only_active and ((v.get("quantity") or 0) <= 0 or (price or 0) <= 0):
                    continue
                if min_price is not None and price < min_price:
                    continue
                if max_price is not None and price > max_price:
                    continue
                matching_variants.append(v)

            if matching_variants:
                item_copy = dict(p)
                item_copy["variants"] = matching_variants
                results.append(item_copy)

        return results


if __name__ == "__main__":
    oracle = CatalogOracle()
    print(f"CatalogOracle initialized with {oracle.total_products} products.")
    print(f"Total active SKUs indexed: {len(oracle.active_skus)}")

    # Test query Ryzen
    ryzens = oracle.search_local(query="Ryzen", only_active=True)
    print(f"Found {len(ryzens)} Ryzen products.")

    # Test price filter NVIDIA 10-15m
    nv_gpus = oracle.search_local(
        brand="NVIDIA", min_price=10000000, max_price=15000000
    )
    print(f"Found {len(nv_gpus)} NVIDIA products in [10tr - 15tr].")
