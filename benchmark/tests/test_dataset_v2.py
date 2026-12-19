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


def test_v2_is_the_default_dataset_and_v1_stays_selectable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BENCHMARK_DATASET_DIR", raising=False)
    monkeypatch.delenv("BENCHMARK_DATASET_VERSION", raising=False)
    default = load_config()
    assert default.catalog_path == V2 / "catalog_snapshot.json"
    assert default.smoke_manifest_path == V2 / "smoke_suite.json"
    assert default.core_manifest_path == BENCHMARK_ROOT / "dataset" / "core_suite.json"  # not shipped by v2

    monkeypatch.setenv("BENCHMARK_DATASET_VERSION", "v1")
    v1 = load_config()
    assert v1.catalog_path == BENCHMARK_ROOT / "fixtures" / "catalog_snapshot.json"
    assert v1.smoke_manifest_path == BENCHMARK_ROOT / "dataset" / "smoke_suite.json"

    monkeypatch.setenv("BENCHMARK_DATASET_VERSION", "v3")
    with pytest.raises(ValueError, match="BENCHMARK_DATASET_VERSION"):
        load_config()


def test_explicit_dataset_dir_wins_over_version(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / "smoke_suite.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("BENCHMARK_DATASET_VERSION", "v1")
    monkeypatch.setenv("BENCHMARK_DATASET_DIR", str(tmp_path))
    config = load_config()
    assert config.smoke_manifest_path == tmp_path / "smoke_suite.json"
    assert config.catalog_path == BENCHMARK_ROOT / "fixtures" / "catalog_snapshot.json"


def test_manifest_records_checksums_versions_and_a_reason_per_alternative() -> None:
    import hashlib

    manifest = json.loads((V2 / "MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["dataset_version"] == "v2"
    for name, digest in manifest["sha256"].items():
        assert hashlib.sha256((V2 / name).read_bytes()).hexdigest() == digest, name
    # v1 inputs are unchanged since v2 was derived from them
    for relative, digest in manifest["baseline_sha256"].items():
        assert hashlib.sha256((BENCHMARK_ROOT / relative).read_bytes()).hexdigest() == digest, relative
    assert len(manifest["alternatives"]) == 9
    for entry in manifest["alternatives"]:
        assert entry["reason"] and entry["equivalence_fields_checked"]
    assert {entry["benchmark_id"] for entry in manifest["rejected"]} == {
        "COMMON-S3-642", "COMMON-S3-643", "COMMON-S3-645", "HOLDOUT-S3-812",
    }


def test_run_metadata_names_the_dataset_version(monkeypatch: pytest.MonkeyPatch) -> None:
    from benchmark.runner.runner import _dataset_identity

    monkeypatch.delenv("BENCHMARK_DATASET_DIR", raising=False)
    monkeypatch.delenv("BENCHMARK_DATASET_VERSION", raising=False)
    assert _dataset_identity(load_config())["dataset_version"] == "v2"
    monkeypatch.setenv("BENCHMARK_DATASET_VERSION", "v1")
    assert _dataset_identity(load_config()) == {"dataset_version": "v1", "dataset_manifest_sha256": None}


def _evidence(snapshot: dict[str, dict], product_id: str) -> dict:
    row = snapshot[product_id]
    return {
        "product_id": product_id,
        "price_vnd": row["variants"][0]["price"],
        "specifications": row["specifications"],
        "evidence_ref": f"catalog:product:{product_id}:x",
    }


def test_an_accepted_alternative_is_graded_against_its_own_price_and_specs() -> None:
    """Accepting a sibling SKU never lets the primary SKU's numbers stand in for it."""
    from benchmark.runner.structured_assertions import evaluate_product_fields_match

    snapshot = {p["product_id"]: p for p in json.loads((V2 / "catalog_snapshot.json").read_text(encoding="utf-8"))}
    manifest = json.loads((V2 / "MANIFEST.json").read_text(encoding="utf-8"))
    priced_differently = 0
    for entry in manifest["alternatives"]:
        primary = entry["primary"]["product_id"]
        for alt in (a["product_id"] for a in entry["alternatives"]):
            params = {
                "expected_product_id_groups": [[primary, alt]],
                "required_fields": ["price_vnd", *entry["equivalence_fields_checked"]],
            }
            chosen = _evidence(snapshot, alt)

            fields = entry["equivalence_fields_checked"]

            def facts(source: dict, *, product_id: str = alt, fields: list[str] = fields) -> list[dict]:
                values = {"price_vnd": source["price_vnd"], **{k: source["specifications"][k] for k in fields}}
                return [{"product_id": product_id, "field": f, "value": v, "rendered_value": str(v)} for f, v in values.items()]

            ok, status, _ = evaluate_product_fields_match([chosen], facts(chosen), [], {chosen["evidence_ref"]}, params)
            assert ok is True, (entry["benchmark_id"], status)
            donor = _evidence(snapshot, primary)
            if donor["price_vnd"] != chosen["price_vnd"]:
                priced_differently += 1
                ok, _, details = evaluate_product_fields_match([chosen], facts(donor), [], {chosen["evidence_ref"]}, params)
                assert ok is False and "price_vnd" in details, entry["benchmark_id"]
    assert priced_differently >= 7  # tray vs boxed are priced differently; colour siblings are not
