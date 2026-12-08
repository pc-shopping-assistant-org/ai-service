"""Generate a human-readable registry for the curated 60-case core suite."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = ROOT / "benchmark" / "dataset"
MANIFEST_PATH = DATASET_DIR / "core_suite.json"


def _load_source_cases() -> dict[str, dict[str, Any]]:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return {
        case.get("source_id") or case["id"]: case
        for case in manifest.get("cases") or []
    }


def _tools(case: dict[str, Any]) -> list[str]:
    names: list[str] = []
    for turn in case.get("turns") or []:
        for name in (turn.get("expected") or {}).get("tools") or []:
            if name not in names:
                names.append(name)
    return names


def _focus(case: dict[str, Any]) -> str:
    metrics = {
        assertion.get("metric")
        for turn in case.get("turns") or []
        for assertion in turn.get("assertions") or []
        if assertion.get("mandatory", True)
    }
    labels = ["Q1", "Q4"]
    if metrics & {"M2", "M3"}:
        labels.append("Q2")
    if "M4" in metrics:
        labels.append("Q3")
    if "M8" in metrics:
        labels.append("Q5")
    return ", ".join(labels)


def _render() -> str:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    sources = _load_source_cases()
    entries = manifest.get("cases") or []
    counts = Counter(entry["group"] for entry in entries)
    lines = [
        "# LLM Baseline Benchmark — Core Registry 60 testcase",
        "",
        "> Generated from `benchmark/dataset/core_suite.json` and source group JSON files.",
        "",
        "## Summary",
        "",
        "| Group | Capability | Cases |",
        "|---|---|---:|",
    ]
    for group, name in (manifest.get("groups") or {}).items():
        lines.append(f"| {group} | {name} | {counts[group]} |")
    lines.extend(
        [
            f"| **Total** |  | **{len(entries)}** |",
            "",
            (
                "The core report uses Q1 TSR, Q2 Tool & Argument Accuracy, "
                "Q3 Grounding, Q4 First-Pass Schema Validity, Q5 Critical "
                "Failure Rate and O1 operational metrics."
            ),
            "`REVIEW_REQUIRED` is forbidden in this suite.",
            "",
            "## Cases",
            "",
        ]
    )
    for group, name in (manifest.get("groups") or {}).items():
        lines.extend(
            [
                f"### {group} · {name}",
                "",
                "| Core ID | Source ID | Turns | Scenario | Expected tools | Metric coverage |",
                "|---|---|---:|---|---|---|",
            ]
        )
        for entry in entries:
            if entry["group"] != group:
                continue
            case = sources[entry["source_id"]]
            tools = ", ".join(f"`{name}`" for name in _tools(case)) or "state/control"
            lines.append(
                f"| `{entry['id']}` | `{entry['source_id']}` | "
                f"{len(case.get('turns') or [])} | {case['name']} | {tools} | {_focus(case)} |"
            )
        lines.append("")
    lines.extend(
        [
            "## Run protocol",
            "",
            "```text",
            "60 cases × 2 models × 1 repetition = 120 executions",
            "temperature = 0",
            "```",
            "",
            (
                "Source cases not selected by the manifest remain in the extended "
                "bank and do not enter the primary TSR denominator."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    content = _render()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(content, encoding="utf-8")
    print(f"Wrote {args.output} ({len(content.splitlines())} lines)")


if __name__ == "__main__":
    main()
