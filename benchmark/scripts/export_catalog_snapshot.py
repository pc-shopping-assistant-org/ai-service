"""
Export static catalog snapshot from PostgreSQL catalog_db to benchmark/fixtures/catalog_snapshot.json.
This fixture serves as the deterministic Ground Truth for LLM Grounding Accuracy (M4) evaluations.
"""

import json
import os
import subprocess
import sys
from pathlib import Path


def export_catalog_snapshot():
    output_path = Path("benchmark/fixtures/catalog_snapshot.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    query = """
    SELECT json_agg(t) FROM (
        SELECT
            p.id AS product_id,
            p.name AS product_name,
            p.seo_name,
            p.status AS product_status,
            b.name AS brand_name,
            c.name AS category_name,
            c.id AS category_id,
            p.specifications,
            COALESCE(
                json_agg(
                    json_build_object(
                        'variant_id', pv.id,
                        'sku', pv.sku,
                        'price', pv.price,
                        'quantity', pv.quantity,
                        'status', pv.status,
                        'model', pv.model,
                        'warranty_months', pv.warranty_months
                    )
                ) FILTER (WHERE pv.id IS NOT NULL), '[]'::json
            ) AS variants
        FROM products p
        LEFT JOIN brands b ON p.brand_id = b.id
        LEFT JOIN categories c ON p.category_id = c.id
        LEFT JOIN product_variants pv ON pv.product_id = p.id
        GROUP BY p.id, b.name, c.name, c.id
        ORDER BY p.name ASC
    ) t;
    """

    cmd = [
        "docker", "exec", "pcshop-postgres",
        "psql", "-U", "postgres", "-d", "catalog_db",
        "-t", "-A", "-c", query
    ]

    print("Executing query in pcshop-postgres container...")
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    if result.returncode != 0:
        print(f"Error executing psql: {result.stderr}", file=sys.stderr)
        sys.exit(1)

    raw_json = result.stdout.strip()
    if not raw_json:
        print("Empty result returned from database!", file=sys.stderr)
        sys.exit(1)

    try:
        data = json.loads(raw_json)
    except json.JSONDecodeError as e:
        print(f"Failed to parse JSON: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Total products fetched: {len(data)}")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"Snapshot written successfully to {output_path}")

    # Generate quick summary stats
    active_count = sum(1 for p in data if p.get("product_status") == "ACTIVE")
    inactive_count = sum(1 for p in data if p.get("product_status") != "ACTIVE")
    categories = set(p.get("category_name") for p in data if p.get("category_name"))
    brands = set(p.get("brand_name") for p in data if p.get("brand_name"))

    print(f"--- Snapshot Summary ---")
    print(f"Active Products: {active_count}")
    print(f"Inactive/Deleted Products: {inactive_count}")
    print(f"Distinct Categories: {len(categories)}")
    print(f"Distinct Brands: {len(brands)}")


if __name__ == "__main__":
    export_catalog_snapshot()
