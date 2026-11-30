import copy
import json
import sys
from pathlib import Path

import jsonschema

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

schema = json.loads(
    Path("benchmark/dataset/testcase_schema.json").read_text(encoding="utf-8")
)
validator = jsonschema.Draft7Validator(schema)
core_manifest_path = Path("benchmark/dataset/core_suite.json")
web_fixture_path = Path("benchmark/fixtures/web_evidence.json")

core_group_counts = {
    "S1": 8,
    "S2": 6,
    "S3": 6,
    "S4": 8,
    "S5": 8,
    "S6": 6,
    "S7": 8,
    "S8": 10,
}
open_response_assertions = {
    "friendly_pc_shopping_assistant_intro",
    "polite_out_of_scope_refusal",
    "polite_side_answer_with_clarification_reminder",
}
model_tools = {
    "search_catalog",
    "get_product_details",
    "compare_products",
    "research_hardware",
    "research_workload",
    "research_compatibility",
    "research_driver",
    "research_pc_build",
    "propose_requirements",
    "submit_result",
}
web_tools = {
    "research_hardware",
    "research_workload",
    "research_compatibility",
    "research_driver",
    "research_pc_build",
}

schema_errors = 0
core_errors = 0

if not core_manifest_path.is_file():
    print(f"MISSING CORE SUITE: {core_manifest_path}")
    sys.exit(1)

core_manifest = json.loads(core_manifest_path.read_text(encoding="utf-8"))
core_cases = core_manifest.get("cases") or []

llm_count = 0
tach_count = 0
loai_count = 0
core_ids: list[str] = []
source_ids: list[str] = []

web_fixture = json.loads(web_fixture_path.read_text(encoding="utf-8"))
documented_web_cases = {
    scenario
    for document in web_fixture.get("documents") or []
    for scenario in document.get("scenarios") or []
}
web_behaviors = web_fixture.get("scenario_behaviors") or {}

for case in core_cases:
    core_id = case.get("benchmark_id")
    source_id = case.get("source_id") or case.get("id")
    core_ids.append(str(core_id))
    source_ids.append(str(source_id))

    schema_case = copy.deepcopy(case)
    if case.get("source_group"):
        schema_case["group"] = case["source_group"]
    for err in validator.iter_errors(schema_case):
        print(f"  [SCHEMA ERROR] {core_id} ({source_id}): {err.message} at {list(err.path)}")
        schema_errors += 1

    cls = case.get("classification")
    if cls == "LLM":
        llm_count += 1
    elif cls == "TÁCH":
        tach_count += 1
    else:
        loai_count += 1
        print(f"[{core_id}] Case is not model-eligible: {cls}")
        core_errors += 1

    expected_prefix = f"CORE-{case.get('group')}-"
    if not isinstance(core_id, str) or not core_id.startswith(expected_prefix):
        print(f"[{core_id}] Invalid core ID/group mapping")
        core_errors += 1

    assertion_types = {
        assertion.get("type")
        for turn in case.get("turns") or []
        for assertion in turn.get("assertions") or []
        if assertion.get("mandatory", True)
    }
    subjective = sorted(assertion_types & open_response_assertions)
    if subjective:
        print(f"[{core_id}] Open-response assertions are forbidden: {subjective}")
        core_errors += 1

    expected_tools = {
        tool
        for turn in case.get("turns") or []
        for tool in (turn.get("expected") or {}).get("tools") or []
    }
    unknown_tools = sorted(expected_tools - model_tools)
    if unknown_tools:
        print(f"[{core_id}] Unknown model tools: {unknown_tools}")
        core_errors += 1

    if expected_tools & web_tools and not (
        source_id in documented_web_cases
        or (web_behaviors.get(source_id) or {}).get("search") == "UNAVAILABLE"
    ):
        print(f"[{core_id}] Missing fixed web evidence for {source_id}")
        core_errors += 1

actual_group_counts = {
    group: sum(case.get("group") == group for case in core_cases)
    for group in core_group_counts
}
if len(core_cases) != 60:
    print(f"INVALID CORE COUNT: expected 60, got {len(core_cases)}")
    core_errors += 1
if len(set(core_ids)) != len(core_ids):
    print("DUPLICATE CORE IDS")
    core_errors += 1
if len(set(source_ids)) != len(source_ids):
    print("DUPLICATE CORE SOURCE IDS")
    core_errors += 1
if actual_group_counts != core_group_counts:
    print(
        f"INVALID CORE GROUP COUNTS: expected {core_group_counts}, "
        f"got {actual_group_counts}"
    )
    core_errors += 1

schema_errors += core_errors

print("-" * 75)
print(f"TOTAL CASES EVALUATED : {len(core_cases)}")
print(
    f"CLASSIFICATION BREAKDOWN: LLM={llm_count}, TACH={tach_count}, LOAI={loai_count}"
)
print(f"BENCHMARK ELIGIBLE      : {llm_count + tach_count}")
print(f"CORE SUITE              : {len(core_cases) if core_errors == 0 else 'INVALID'}")
print(f"CORE VALIDATION ERRORS  : {core_errors}")
print(f"TOTAL SCHEMA ERRORS     : {schema_errors}")
if schema_errors == 0:
    print("SUCCESS: 100% of core benchmark cases strictly conform to schema.")
else:
    sys.exit(1)
