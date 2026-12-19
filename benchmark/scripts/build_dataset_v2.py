"""Build benchmark/dataset_v2 from the frozen baseline (no provider calls).

dataset_v2 = baseline + (a) variant alternatives for variants the user did not
specify and (b) seed-data spec corrections applied to a copy of the catalog
snapshot. The baseline under benchmark/dataset and benchmark/fixtures is never
modified. Run the benchmark/rescore against v2 with BENCHMARK_DATASET_DIR.

Equivalence gate (per accepted alternative): same brand and category as the
primary, and every field the case asserts (except per-SKU price) has an
identical, non-null value. A failure aborts the build.

Usage: python benchmark/scripts/build_dataset_v2.py [--check]
  --check  verify that the committed dataset_v2 files are up to date.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

BENCHMARK_ROOT = Path(__file__).resolve().parents[1]
BASELINE_DATASET = BENCHMARK_ROOT / "dataset"
BASELINE_SNAPSHOT = BENCHMARK_ROOT / "fixtures" / "catalog_snapshot.json"
V2 = BENCHMARK_ROOT / "dataset_v2"
SUITES = ("smoke_suite.json", "common_regression_suite.json", "unseen_holdout_suite.json")
V2_VERSION_SUFFIX = "+variant-alternatives"
GROUP_ASSERTIONS = {"product_identity_match", "product_fields_match"}
PER_SKU_FIELDS = {"price_vnd"}


def _dump(data: Any) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def corrected_snapshot() -> list[dict[str, Any]]:
    snapshot = json.loads(BASELINE_SNAPSHOT.read_text(encoding="utf-8"))
    corrections = json.loads((V2 / "spec_corrections.json").read_text(encoding="utf-8"))["corrections"]
    by_id = {row["product_id"]: row for row in snapshot}
    for product_id, fields in corrections.items():
        specs = by_id[product_id]["specifications"]
        for key, (old, new) in fields.items():
            if specs.get(key) != old:
                raise SystemExit(f"snapshot {product_id}.{key}={specs.get(key)!r}, expected {old!r}")
            specs[key] = new
    return snapshot


def _assert_equivalent(
    case_id: str, primary: dict[str, Any], alt: dict[str, Any], fields: set[str]
) -> None:
    for attr in ("brand_name", "category_name"):
        if primary[attr] != alt[attr]:
            raise SystemExit(f"{case_id}: {alt['product_id']} differs in {attr}")
    for field in sorted(fields - PER_SKU_FIELDS):
        left = primary["specifications"].get(field)
        if left is None or left != alt["specifications"].get(field):
            raise SystemExit(
                f"{case_id}: asserted field {field!r} differs or is missing "
                f"({left!r} vs {alt['specifications'].get(field)!r}) for {alt['product_id']}"
            )


def build() -> dict[str, str]:
    table = json.loads((V2 / "variant_alternatives.json").read_text(encoding="utf-8"))
    snapshot = corrected_snapshot()
    by_id = {row["product_id"]: row for row in snapshot}
    outputs: dict[str, str] = {"catalog_snapshot.json": json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n"}
    pending = {(a["benchmark_id"], a["group_index"]): a for a in table["accepted"]}
    for name in SUITES:
        suite = json.loads((BASELINE_DATASET / name).read_text(encoding="utf-8"))
        suite = copy.deepcopy(suite)
        suite["dataset_version"] = f"{suite['dataset_version']}{V2_VERSION_SUFFIX}"
        for case in suite["cases"]:
            for turn in case["turns"]:
                for assertion in turn["assertions"]:
                    if assertion["type"] not in GROUP_ASSERTIONS:
                        continue
                    params = assertion["params"]
                    groups = params.get("expected_product_id_groups") or []
                    fields = set(params.get("required_fields") or [])
                    for index, group in enumerate(groups):
                        entry = pending.get((case["benchmark_id"], index))
                        if not entry:
                            continue
                        if group != [entry["primary"]]:
                            raise SystemExit(f"{case['benchmark_id']}[{index}] primary mismatch: {group}")
                        for alt_id in entry["alternatives"]:
                            _assert_equivalent(case["benchmark_id"], by_id[entry["primary"]], by_id[alt_id], fields)
                            if alt_id not in group:
                                group.append(alt_id)
                        entry["_applied"] = True
        outputs[name] = _dump(suite)
    unapplied = [key for key, entry in pending.items() if not entry.get("_applied")]
    if unapplied:
        raise SystemExit(f"alternatives never applied (no identity assertion): {unapplied}")
    return outputs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    outputs = build()
    stale = []
    for name, text in outputs.items():
        path = V2 / name
        if args.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != text:
                stale.append(name)
        else:
            path.write_text(text, encoding="utf-8")
    if stale:
        print(f"dataset_v2 is stale: {stale}", file=sys.stderr)
        return 1
    print("dataset_v2 up to date" if args.check else f"wrote {len(outputs)} files to {V2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
