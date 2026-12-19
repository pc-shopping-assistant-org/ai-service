"""dataset_v2 = baseline + audited variant alternatives; the baseline stays frozen."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmark.runner.config import BENCHMARK_ROOT, load_config
from benchmark.scripts import build_dataset_v2 as build

V2 = BENCHMARK_ROOT / "dataset_v2"
GROUP_TYPES = {"product_identity_match", "product_fields_match"}


def _groups(suite_file: Path) -> dict[tuple[str, int], list[str]]:
    out: dict[tuple[str, int], list[str]] = {}
    for case in json.loads(suite_file.read_text(encoding="utf-8"))["cases"]:
        for turn in case["turns"]:
            for assertion in turn["assertions"]:
                if assertion["type"] in GROUP_TYPES:
                    for index, group in enumerate(assertion["params"].get("expected_product_id_groups") or []):
                        out[(f"{case['benchmark_id']}:{assertion['type']}", index)] = group
    return out


def test_committed_dataset_v2_is_up_to_date() -> None:
    for name, text in build.build().items():
        assert (V2 / name).read_text(encoding="utf-8") == text, name


def test_v2_only_adds_declared_alternatives_to_baseline_groups() -> None:
    table = json.loads((V2 / "variant_alternatives.json").read_text(encoding="utf-8"))
    declared = {(a["benchmark_id"], a["group_index"]): set(a["alternatives"]) for a in table["accepted"]}
    changed = 0
    for name in build.SUITES:
        baseline = _groups(BENCHMARK_ROOT / "dataset" / name)
        v2 = _groups(V2 / name)
        assert baseline.keys() == v2.keys()
        for key, base_group in baseline.items():
            (case_assertion, index), new_group = key, v2[key]
            assert new_group[: len(base_group)] == base_group
            added = set(new_group) - set(base_group)
            if added:
                changed += 1
                case_id = case_assertion.split(":")[0]
                assert added == declared[(case_id, index)]
    # 9 accepted groups, each asserted by identity + fields
    assert changed == 2 * len(declared)


def test_rejected_cases_keep_their_baseline_groups() -> None:
    table = json.loads((V2 / "variant_alternatives.json").read_text(encoding="utf-8"))
    rejected = {entry["benchmark_id"] for entry in table["rejected"]}
    for name in build.SUITES:
        baseline = _groups(BENCHMARK_ROOT / "dataset" / name)
        v2 = _groups(V2 / name)
        for key, group in baseline.items():
            if key[0].split(":")[0] in rejected:
                assert v2[key] == group


def test_snapshot_corrections_only_touch_declared_spec_values() -> None:
    baseline = {p["product_id"]: p for p in json.loads(build.BASELINE_SNAPSHOT.read_text(encoding="utf-8"))}
    fixed = {p["product_id"]: p for p in json.loads((V2 / "catalog_snapshot.json").read_text(encoding="utf-8"))}
    corrections = json.loads((V2 / "spec_corrections.json").read_text(encoding="utf-8"))["corrections"]
    assert baseline.keys() == fixed.keys()
    for product_id, row in baseline.items():
        expected = json.loads(json.dumps(row))
        for key, (_, new) in corrections.get(product_id, {}).items():
            expected["specifications"][key] = new
        assert fixed[product_id] == expected
    ryzen = fixed["01a119fe-8e02-78ae-be7e-e678bc208374"]["specifications"]
    assert (ryzen["cores"], ryzen["threads"]) == (6, 12)


def test_non_equivalent_alternative_is_refused(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    table = json.loads((V2 / "variant_alternatives.json").read_text(encoding="utf-8"))
    # 7700X is a different model from 7700: its asserted fields differ (or the gate must refuse).
    table["accepted"][3]["alternatives"] = ["01a119fe-8e02-7f7b-a419-67b16cd43f75"]
    fake = tmp_path / "dataset_v2"
    fake.mkdir()
    (fake / "variant_alternatives.json").write_text(json.dumps(table), encoding="utf-8")
    (fake / "spec_corrections.json").write_text((V2 / "spec_corrections.json").read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(build, "V2", fake)
    with pytest.raises(SystemExit, match="differs"):
        build.build()


def test_dataset_dir_overlay_selects_v2_and_falls_back_to_baseline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BENCHMARK_DATASET_DIR", raising=False)
    base = load_config()
    assert base.catalog_path == BENCHMARK_ROOT / "fixtures" / "catalog_snapshot.json"
    monkeypatch.setenv("BENCHMARK_DATASET_DIR", str(V2))
    v2 = load_config()
    assert v2.catalog_path == V2 / "catalog_snapshot.json"
    assert v2.smoke_manifest_path == V2 / "smoke_suite.json"
    assert v2.core_manifest_path == base.core_manifest_path  # not shipped by v2 -> baseline
    assert v2.validate() == base.validate()

