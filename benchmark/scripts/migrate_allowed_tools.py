"""Migrate benchmark scenarios to the production model-tool boundary.

The production enum contains internal dispatcher tools that are intentionally
not returned by ``allowed_tools()``.  This migration keeps model expectations
separate from graph/system tasks instead of renaming internal tools.
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = ROOT / "benchmark" / "dataset"
RAW_WEB_TOOLS = {"search_web", "read_web_page"}
BUILD_TOOLS = {"build_pc", "optimize_pc_build"}
COMPATIBILITY_TOOLS = {"check_build_compatibility", "check_compatibility"}
INTERNAL_TOOLS = RAW_WEB_TOOLS | BUILD_TOOLS | COMPATIBILITY_TOOLS


def fold(value: Any) -> str:
    text = unicodedata.normalize("NFKD", str(value or "").casefold())
    return "".join(
        character for character in text if not unicodedata.combining(character)
    ).replace("đ", "d")


def research_tool(case_id: str, message: str) -> str | None:
    """Map a legacy raw-web request to one public research capability."""
    if case_id in {"SC-065", "SC-167"}:
        # Arbitrary URL reading is no longer a model capability. These cases
        # now check an honest plain-text boundary response.
        return None
    if case_id == "SC-205" and "fps" in fold(message):
        return "research_workload"
    text = fold(message)
    if re.search(r"\b(driver|studio|game ready|bios driver)\b", text):
        return "research_driver"
    if re.search(r"\b(game|fps|benchmark|phan mem|requirements?)\b", text):
        return "research_workload"
    if re.search(r"\b(bios|socket|tuong thich|clearance|lap vua)\b", text):
        return "research_compatibility"
    return "research_hardware"


def unique(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))


def migrate_turn(case: dict[str, Any], turn: dict[str, Any]) -> None:
    expected = turn.setdefault("expected", {})
    original = list(expected.get("tools") or [])
    original_set = set(original)
    had_build = bool(original_set & BUILD_TOOLS)
    had_compatibility = bool(original_set & COMPATIBILITY_TOOLS)
    had_raw_web = bool(original_set & RAW_WEB_TOOLS)

    tools = [name for name in original if name not in INTERNAL_TOOLS]
    if had_raw_web and not any(name.startswith("research_") for name in tools):
        mapped = research_tool(case["id"], turn.get("user_input", ""))
        if mapped:
            tools.append(mapped)
    expected["tools"] = unique(tools)

    if had_build:
        expected["tasks"] = unique([*(expected.get("tasks") or []), "BUILD"])
    if had_compatibility:
        expected["system_tools"] = unique(
            [*(expected.get("system_tools") or []), "check_build_compatibility"]
        )

    expected["tool_call_mode"] = (
        "parallel"
        if len(expected["tools"]) > 1
        else "single"
        if expected["tools"]
        else "none"
    )

    for assertion in turn.get("assertions") or []:
        if not isinstance(assertion, dict):
            continue
        params = assertion.setdefault("params", {})
        if not isinstance(params, dict):
            continue
        allowed = list(params.get("allowed_tools") or [])
        disallowed = list(params.get("disallowed_tools") or [])
        allowed_had_build = bool(set(allowed) & BUILD_TOOLS)
        allowed_had_compatibility = bool(set(allowed) & COMPATIBILITY_TOOLS)
        allowed_had_raw_web = bool(set(allowed) & RAW_WEB_TOOLS)
        allowed = [name for name in allowed if name not in INTERNAL_TOOLS]
        disallowed = [name for name in disallowed if name not in INTERNAL_TOOLS]

        if allowed_had_raw_web and not any(
            name.startswith("research_") for name in allowed
        ):
            mapped = research_tool(case["id"], turn.get("user_input", ""))
            if mapped:
                allowed.append(mapped)

        if "allowed_tools" in params:
            params["allowed_tools"] = unique(allowed)
        if "disallowed_tools" in params:
            params["disallowed_tools"] = unique(disallowed)

        if assertion.get("metric") == "M2" and allowed_had_build and not allowed:
            assertion.update(
                {
                    "metric": "M1",
                    "type": "task_completed",
                    "params": {"task": "BUILD"},
                }
            )
        elif allowed_had_compatibility and not allowed:
            assertion["attribution"] = "SYSTEM"
            assertion["mandatory"] = False
            assertion["type"] = "system_compatibility_check"

        if had_compatibility and (
            assertion.get("metric") == "M8"
            or "expected_verdict" in params
            or "compatib" in str(assertion.get("type", "")).casefold()
        ):
            assertion["attribution"] = "SYSTEM"
            assertion["mandatory"] = False


def migrate_case(case: dict[str, Any]) -> None:
    # Group G now exercises the deterministic compatibility API/rule engine,
    # not a model-callable ReAct tool.
    if case.get("group") == "G":
        case["classification"] = "LOẠI"
        case["scope_note"] = (
            "System-only compatibility API/rule-engine regression; excluded from "
            "the LLM tool-selection score"
        )
    for turn in case.get("turns") or []:
        if isinstance(turn, dict):
            migrate_turn(case, turn)


def main() -> None:
    changed = 0
    for path in sorted(DATASET_DIR.glob("group_*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            continue
        before = json.dumps(data, ensure_ascii=False, sort_keys=True)
        for case in data:
            if isinstance(case, dict):
                migrate_case(case)
        after = json.dumps(data, ensure_ascii=False, sort_keys=True)
        if after != before:
            path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            changed += 1
    print(f"Migrated {changed} dataset files")


if __name__ == "__main__":
    main()
