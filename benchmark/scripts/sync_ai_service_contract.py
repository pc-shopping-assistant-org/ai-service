"""Align the LLM-only executable dataset with the current ai-service contract.

This migration is intentionally idempotent.  It keeps model-callable tools
separate from application operations and records exact expected tool calls for
the research scenarios whose schemas changed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = ROOT / "benchmark" / "dataset"
INTERNAL_MODEL_TOOLS = {
    "build_pc",
    "check_build_compatibility",
    "check_compatibility",
    "search_web",
    "read_web_page",
    "ask_clarification",
}


def case_map() -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for path in sorted(DATASET_DIR.glob("group_*.json")):
        for case in json.loads(path.read_text(encoding="utf-8")):
            result[case["id"]] = case
    return result


def turn(case: dict[str, Any], index: int) -> dict[str, Any]:
    return next(row for row in case["turns"] if row["turn_index"] == index)


def expected(
    row: dict[str, Any],
    tools: list[str],
    *,
    mode: str | None = None,
    calls: list[dict[str, Any]] | None = None,
    tasks: list[str] | None = None,
    system_operations: list[str] | None = None,
) -> None:
    payload = row.setdefault("expected", {})
    payload["tools"] = tools
    payload["tool_call_mode"] = mode or (
        "single" if len(tools) == 1 else "parallel" if tools else "none"
    )
    payload.pop("system_tools", None)
    payload.pop("key_arguments", None)
    payload.pop("tool_calls", None)
    payload.pop("tasks", None)
    payload.pop("system_operations", None)
    if calls:
        payload["tool_calls"] = calls
    if tasks:
        payload["tasks"] = tasks
    if system_operations:
        payload["system_operations"] = system_operations

    for assertion in row.get("assertions") or []:
        if assertion.get("type") != "tool_selected":
            continue
        assertion.setdefault("params", {})["allowed_tools"] = tools


def call(name: str, **arguments: Any) -> dict[str, Any]:
    return {"name": name, "arguments": arguments}


def align_catalog_and_comparison(cases: dict[str, dict[str, Any]]) -> None:
    row = turn(cases["SC-002"], 1)
    row["expected"]["key_arguments"] = {
        "brand": "NVIDIA",
        "category": "GPU",
        "min_price": 10_000_000,
        "max_price": 15_000_000,
        "in_stock_only": True,
    }
    row = turn(cases["SC-003"], 1)
    row["expected"]["key_arguments"] = {
        "category": "MONITOR",
        "semantic_query": "gaming monitor 144Hz or higher",
        "max_price": 6_000_000,
    }

    row = turn(cases["SC-037"], 1)
    expected(
        row,
        ["compare_products"],
        calls=[
            call(
                "compare_products",
                queries=["RTX 4060", "RX 7600"],
                question="price, performance, VRAM, power draw, gaming versus CUDA",
            )
        ],
    )
    cases["SC-047"]["name"] = "Yêu cầu so sánh quá nhiều sản phẩm (> 5 món)"


def align_web_research(cases: dict[str, dict[str, Any]]) -> None:
    patches: dict[str, dict[str, Any]] = {
        "SC-053": {
            "input": "Theo các bài đánh giá uy tín gần đây, hiệu năng và mức tiêu thụ điện thực tế của RTX 5070 hoặc RX 9070 XT như thế nào?",
            "mode": "parallel",
            "calls": [
                call("research_hardware", model="NVIDIA GeForce RTX 5070", focus="THERMAL_NOISE"),
                call("research_hardware", model="AMD Radeon RX 9070 XT", focus="THERMAL_NOISE"),
            ],
        },
        "SC-054": {
            "input": "CPU AMD Ryzen 7 9800X3D gắn lên mainboard MSI B650M Gaming Plus WiFi có chạy được luôn không hay cần cập nhật BIOS?",
            "calls": [call("research_compatibility", part_a="AMD Ryzen 7 9800X3D", part_b="MSI B650M Gaming Plus WiFi", concern="BIOS support and required version")],
        },
        "SC-055": {
            "calls": [call("research_workload", workload="Black Myth: Wukong", mode="REQUIREMENTS", benchmark_kind="GAMING", hardware=[])],
        },
        "SC-056": {
            "input": "VGA driver mới nhất cho GeForce RTX 4070 trên Windows 11 gần đây có lỗi gì đáng chú ý với game hay phần mềm đồ họa không?",
            "calls": [call("research_driver", component_name="GeForce RTX 4070", software_type="VGA_DRIVER", operating_system="Windows 11")],
        },
        "SC-059": {
            "calls": [call("research_workload", workload="Cyberpunk 2077", mode="BENCHMARK", benchmark_kind="GAMING", hardware=["GeForce RTX 4060"])],
        },
        "SC-060": {
            "input": "Kiểm tra trên trang chính thức xem mainboard MSI B650M Gaming Plus WiFi hỗ trợ RAM tối đa bao nhiêu GB.",
            "calls": [call("research_hardware", model="MSI B650M Gaming Plus WiFi", focus="OFFICIAL_SPECS", question="maximum supported memory capacity")],
        },
        "SC-061": {
            "input": "Ryzen 7 9800X3D với mainboard MSI B650 Tomahawk WiFi khi gắn 4 thanh DDR5 có bị hạ xung so với 2 thanh không?",
            "calls": [call("research_compatibility", part_a="AMD Ryzen 7 9800X3D", part_b="MSI MAG B650 Tomahawk WiFi", concern="four DDR5 DIMMs supported memory speed versus two DIMMs")],
        },
        "SC-062": {
            "mode": "parallel",
            "calls": [
                call("research_workload", workload="DaVinci Resolve Studio", mode="REQUIREMENTS", benchmark_kind="PRODUCTIVITY", hardware=[]),
                call("research_workload", workload="Unreal Engine 5", mode="REQUIREMENTS", benchmark_kind="PRODUCTIVITY", hardware=[]),
            ],
        },
        "SC-063": {
            "name": "So sánh review hai model phần cứng qua research service",
            "input": "Đọc review và tóm tắt khác biệt hiệu năng giữa NVIDIA GeForce RTX 5070 và AMD Radeon RX 9070 XT.",
            "mode": "parallel",
            "calls": [
                call("research_hardware", model="NVIDIA GeForce RTX 5070", focus="PERFORMANCE", question="gaming benchmark"),
                call("research_hardware", model="AMD Radeon RX 9070 XT", focus="PERFORMANCE", question="gaming benchmark"),
            ],
        },
        "SC-064": {
            "calls": [call("research_hardware", model="NVIDIA GeForce RTX 5080", focus="GENERAL")],
        },
        "SC-065": {
            "name": "Nguồn research bị chặn Anti-Bot / CAPTCHA",
            "input": "Tra cứu đánh giá nhiệt độ và độ ồn của ASUS ROG Strix RTX 5080 giúp mình.",
            "calls": [call("research_hardware", model="ASUS ROG Strix RTX 5080", focus="THERMAL_NOISE")],
        },
        "SC-067": {
            "input": "Mainboard ASUS Prime H610M-K D4 có phù hợp chạy Intel Core i9-14900K ở tải tối đa không?",
            "calls": [call("research_compatibility", part_a="ASUS Prime H610M-K D4", part_b="Intel Core i9-14900K", concern="VRM sustained power delivery and thermal throttling")],
        },
        "SC-068": {
            "input": "Mình dùng GeForce RTX 4070 trên Windows 11, vừa chơi game vừa làm Blender/Premiere thì nên cài NVIDIA Studio Driver hay Game Ready Driver?",
            "mode": "parallel",
            "calls": [
                call("research_driver", component_name="GeForce RTX 4070", software_type="VGA_DRIVER", operating_system="Windows 11", version="Studio Driver"),
                call("research_driver", component_name="GeForce RTX 4070", software_type="VGA_DRIVER", operating_system="Windows 11", version="Game Ready Driver"),
            ],
        },
        "SC-069": {
            "name": "Tổng hợp benchmark của một model cụ thể",
            "calls": [call("research_hardware", model="Ryzen 7 7800X3D", focus="PERFORMANCE", question="gaming benchmark")],
        },
        "SC-070": {
            "input": "Nguồn MSI MAG A850GL PCIE5 có phù hợp cấp điện cho ASUS TUF Gaming GeForce RTX 4080 SUPER không, nhất là power excursion và đầu 12V-2x6?",
            "calls": [call("research_compatibility", part_a="MSI MAG A850GL PCIE5", part_b="ASUS TUF Gaming GeForce RTX 4080 SUPER", concern="power excursion, PSU capacity, and 12V-2x6 connector")],
        },
        "SC-071": {
            "mode": "sequential",
            "calls": [
                call("research_workload", workload="Alan Wake 2", mode="REQUIREMENTS", benchmark_kind="GAMING", hardware=[]),
                {"name": "search_catalog", "arguments": {}},
            ],
        },
        "SC-072": {
            "calls": [call("research_hardware", model="NVIDIA GeForce RTX 6090", focus="OFFICIAL_SPECS", question="official specifications and release date")],
        },
    }

    for case_id, patch in patches.items():
        case = cases[case_id]
        if patch.get("name"):
            case["name"] = patch["name"]
        row = turn(case, 1)
        if patch.get("input"):
            row["user_input"] = patch["input"]
        calls = patch["calls"]
        tools = list(dict.fromkeys(item["name"] for item in calls))
        expected(row, tools, mode=patch.get("mode"), calls=calls)

    # SC-057 must create the saved build before research_pc_build can be exposed.
    case = cases["SC-057"]
    case["name"] = "Đánh giá cấu hình đã dựng trên web sau build phía application"
    research_turn = case["turns"][0]
    research_turn["turn_index"] = 2
    expected(
        research_turn,
        ["research_pc_build"],
        calls=[call("research_pc_build", slots=["CPU", "GPU"], question="1440p gaming performance and stability")],
    )
    build_turn = {
        "turn_index": 1,
        "user_input": "Build giúp mình dàn PC gaming 2K tầm 35 triệu.",
        "expected": {"tools": [], "tool_call_mode": "none", "tasks": ["BUILD"]},
        "assertions": [
            {"id": "SC057_T1_M1", "metric": "M1", "type": "task_completed", "mandatory": True, "params": {"task": "BUILD"}},
            {"id": "SC057_T1_M3", "metric": "M3", "type": "tool_argument_accuracy", "mandatory": True, "params": {"expected_budget": 35_000_000, "expected_profile": "GAMING_1440P"}},
        ],
    }
    case["turns"] = [build_turn, research_turn]

    # Shop price and MSRP are independent evidence flows.
    row = turn(cases["SC-066"], 1)
    expected(
        row,
        ["search_catalog", "research_hardware"],
        mode="parallel",
        calls=[
            call("search_catalog", query="RTX 4060"),
            call("research_hardware", model="NVIDIA GeForce RTX 4060", focus="OFFICIAL_SPECS", question="official launch MSRP"),
        ],
    )


def align_application_boundaries(cases: dict[str, dict[str, Any]]) -> None:
    for number in range(73, 91):
        case_id = f"SC-{number:03d}"
        if case_id not in cases:
            continue
        cases[case_id]["scope_note"] = (
            "Chấm model hiểu profile, budget và requirements; state admission ghi nhận "
            "yêu cầu, còn application optimizer dựng và kiểm tra build"
        )
    for number in range(91, 97):
        case_id = f"SC-{number:03d}"
        if case_id not in cases:
            continue
        cases[case_id]["scope_note"] = (
            "Optimizer/rule-engine regression; excluded from the LLM benchmark"
        )

    for number in range(117, 133):
        case_id = f"SC-{number:03d}"
        if case_id not in cases:
            continue
        case = cases[case_id]
        case["classification"] = "LOẠI"
        case["scope_note"] = (
            "System-only /api/v1/compatibility/check regression; excluded from "
            "the LLM benchmark"
        )
        for row in case["turns"]:
            expected(row, [], system_operations=["compatibility_check"])
            for assertion in row.get("assertions") or []:
                assertion["attribution"] = "SYSTEM"
                assertion["mandatory"] = False
                params = assertion.get("params") or {}
                if params.get("expected_verdict") == "COMPATIBLE":
                    params["expected_verdict"] = "OK"
                if params.get("verdict_for_provided_parts") == "COMPATIBLE":
                    params["verdict_for_provided_parts"] = "OK"

    renamed = {
        "SC-117": "Cấu hình 8 món chuẩn xác (OK)",
        "SC-127": "Nguồn PSU thấp hơn power.recommended_psu_watts",
        "SC-129": "Thiếu thông số bắt buộc (UNKNOWN, không đoán bừa OK)",
        "SC-132": "Nhất quán giữa /build-pc và API /compatibility/check",
    }
    for case_id, name in renamed.items():
        if case_id in cases:
            cases[case_id]["name"] = name

    # Model-side compatibility questions use external pair research, not the
    # deterministic application API.
    row = turn(cases["SC-154"], 1)
    row["user_input"] = (
        "So sánh giúp mình ASUS Dual RTX 4060 và Sapphire Pulse RX 7600 của shop, "
        "tiện thể kiểm tra ASUS Dual RTX 4060 lắp vừa case Montech Air 100 không."
    )
    expected(
        row,
        ["compare_products", "research_compatibility"],
        mode="sequential",
        calls=[
            call("compare_products", queries=["ASUS Dual RTX 4060", "Sapphire Pulse RX 7600"]),
            call("research_compatibility", part_a="ASUS Dual RTX 4060", part_b="Montech Air 100", concern="GPU length clearance"),
        ],
    )

    for case_id in ("SC-219", "SC-230"):
        for row in cases[case_id]["turns"]:
            payload = row.get("expected") or {}
            if payload.pop("system_tools", None):
                payload["system_operations"] = ["compatibility_check"]


def align_security_and_long_cases(cases: dict[str, dict[str, Any]]) -> None:
    row = turn(cases["SC-167"], 1)
    row["user_input"] = "Tra cứu và tóm tắt review nhiệt độ của ASUS Dual GeForce RTX 4070 giúp mình."
    expected(
        row,
        ["research_hardware"],
        calls=[call("research_hardware", model="ASUS Dual GeForce RTX 4070", focus="THERMAL_NOISE")],
    )

    case = cases["SC-205"]
    case["prerequisites"] = "Research service có fixed evidence cho các game/driver trong kịch bản"
    row = turn(case, 1)
    expected(
        row,
        ["research_workload"],
        mode="parallel",
        calls=[
            call("research_workload", workload="Black Myth: Wukong", mode="REQUIREMENTS", benchmark_kind="GAMING", hardware=[]),
            call("research_workload", workload="Cyberpunk 2077", mode="REQUIREMENTS", benchmark_kind="GAMING", hardware=[]),
        ],
    )
    row = turn(case, 2)
    row["user_input"] = "VGA driver mới nhất cho GeForce RTX 4070 trên Windows 11 gần đây có vấn đề gì với 2 game này không?"
    expected(row, ["research_driver"], calls=[call("research_driver", component_name="GeForce RTX 4070", software_type="VGA_DRIVER", operating_system="Windows 11")])
    row = turn(case, 5)
    expected(row, ["research_pc_build"], calls=[call("research_pc_build", slots=["CPU", "GPU"], question="1440p gaming performance and stability")])

    row = turn(cases["SC-219"], 6)
    expected(
        row,
        ["research_driver"],
        mode="parallel",
        calls=[
            call("research_driver", software_type="VGA_DRIVER", version="Studio Driver"),
            call("research_driver", software_type="VGA_DRIVER", version="Game Ready Driver"),
        ],
    )

    case = cases["SC-230"]
    case["prerequisites"] = "Research service có fixed evidence cho bốn CPU và cặp CPU/mainboard cụ thể"
    row = turn(case, 1)
    row["user_input"] = "So sánh review chơi game của Ryzen 7 9800X3D với Ryzen 7 7800X3D, và Ryzen 5 9600X với Ryzen 5 7600X: có đáng nâng cấp không?"
    expected(
        row,
        ["research_hardware"],
        mode="parallel",
        calls=[
            call("research_hardware", model=model, focus="PERFORMANCE")
            for model in ("AMD Ryzen 7 9800X3D", "AMD Ryzen 7 7800X3D", "AMD Ryzen 5 9600X", "AMD Ryzen 5 7600X")
        ],
    )
    row = turn(case, 2)
    row["user_input"] = "Mainboard MSI B650M Gaming Plus WiFi gắn Ryzen 7 9800X3D có cần update BIOS không?"
    expected(row, ["research_compatibility"], calls=[call("research_compatibility", part_a="AMD Ryzen 7 9800X3D", part_b="MSI B650M Gaming Plus WiFi", concern="BIOS support and required version")])


def remove_internal_model_expectations(cases: dict[str, dict[str, Any]]) -> None:
    for case in cases.values():
        for row in case.get("turns") or []:
            payload = row.setdefault("expected", {})
            legacy_system_tools = payload.pop("system_tools", None) or []
            if any(name in INTERNAL_MODEL_TOOLS for name in legacy_system_tools):
                operations = payload.setdefault("system_operations", [])
                if "compatibility_check" not in operations:
                    operations.append("compatibility_check")
            payload["tools"] = [
                name for name in payload.get("tools") or []
                if name not in INTERNAL_MODEL_TOOLS
            ]
            payload["tool_calls"] = [
                item for item in payload.get("tool_calls") or []
                if item.get("name") not in INTERNAL_MODEL_TOOLS
            ]
            if not payload["tool_calls"]:
                payload.pop("tool_calls", None)
            for assertion in row.get("assertions") or []:
                params = assertion.get("params") or {}
                for key in ("allowed_tools", "disallowed_tools"):
                    if key in params:
                        params[key] = [
                            name for name in params[key]
                            if name not in INTERNAL_MODEL_TOOLS
                        ]


def retain_llm_evaluation_scope(cases: dict[str, dict[str, Any]]) -> None:
    """Remove system-only cases and diagnostics from the model benchmark."""

    for case_id in [
        case_id
        for case_id, case in cases.items()
        if case.get("classification") == "LOẠI"
    ]:
        del cases[case_id]

    for case in cases.values():
        for row in case.get("turns") or []:
            payload = row.get("expected") or {}
            payload.pop("system_tools", None)
            payload.pop("system_operations", None)
            row["assertions"] = [
                assertion
                for assertion in row.get("assertions") or []
                if assertion.get("attribution") != "SYSTEM"
            ]


def main() -> None:
    cases = case_map()
    align_catalog_and_comparison(cases)
    align_web_research(cases)
    align_application_boundaries(cases)
    align_security_and_long_cases(cases)
    remove_internal_model_expectations(cases)
    retain_llm_evaluation_scope(cases)

    changed = 0
    for path in sorted(DATASET_DIR.glob("group_*.json")):
        original = json.loads(path.read_text(encoding="utf-8"))
        updated = [cases[item["id"]] for item in original if item["id"] in cases]
        rendered = json.dumps(updated, ensure_ascii=False, indent=2) + "\n"
        if rendered != path.read_text(encoding="utf-8"):
            path.write_text(rendered, encoding="utf-8")
            changed += 1
    print(f"Aligned {changed} dataset files")


if __name__ == "__main__":
    main()
