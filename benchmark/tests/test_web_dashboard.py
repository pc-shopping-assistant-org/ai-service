"""Tests for the benchmark web visualization backend and Section 10 aggregator."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from benchmark.web.aggregator import (
    build_comparison_report,
    discover_runs,
    load_core_suite,
)
from benchmark.web.server import create_app


def _make_record(
    case_id: str,
    group: str,
    model: str,
    outcome: str,
    *,
    latency_ms: float = 1000.0,
    critical: bool = False,
    reason: str = "Assertion failed",
) -> dict:
    passed = outcome == "PASS"
    return {
        "run_id": "test-run",
        "case_id": case_id,
        "group": group,
        "model_name": model,
        "repetition": 1,
        "passed": passed,
        "outcome": outcome,
        "error_owner": "NONE" if passed else ("SYSTEM_ERROR" if outcome == "SYSTEM_FAILURE" else "MODEL_ERROR"),
        "has_critical_failure": critical,
        "latency_ms": latency_ms,
        "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
        "metrics_score": {
            "Q1_TSR": 1.0 if passed else 0.0,
            "Q2_TOOL_ARGUMENT": 1.0 if passed else 0.0,
            "Q3_GROUNDING": 1.0 if passed else 0.0,
            "Q4_FIRST_PASS_SCHEMA": 1.0 if passed else 0.0,
            "Q5_CFR": 1.0 if critical else 0.0,
        }
        if outcome in {"PASS", "FAIL"}
        else {},
        "turn_evaluations": [
            {
                "turn_index": 1,
                "outcome": outcome,
                "assertion_results": [
                    {
                        "assertion_id": "A1",
                        "metric": "M2",
                        "assertion_type": "tool_selected",
                        "mandatory": True,
                        "critical": critical,
                        "passed": passed,
                        "status": outcome,
                        "details": "OK" if passed else reason,
                    }
                ],
            }
        ],
        "trace": [
            {
                "turn_index": 1,
                "event": "model_response",
                "step": 1,
                "text": "response text",
                "tool_calls": [],
                "valid": passed,
                "latency_ms": latency_ms,
                "raw_response": {"should_be_stripped": True},
            }
        ],
    }


def test_aggregator_excludes_system_failure_from_wins_and_tsr() -> None:
    suite = load_core_suite()
    left = [
        _make_record("CORE-S1-01", "S1", "gemini-2.5-flash", "PASS", latency_ms=800),
        _make_record("CORE-S1-02", "S1", "gemini-2.5-flash", "FAIL", latency_ms=900, reason="Wrong tool"),
        _make_record("CORE-S1-03", "S1", "gemini-2.5-flash", "SYSTEM_FAILURE", latency_ms=5000),
    ]
    right = [
        _make_record("CORE-S1-01", "S1", "Qwen/Qwen3-8B", "FAIL", latency_ms=1200, reason="Schema invalid"),
        _make_record("CORE-S1-02", "S1", "Qwen/Qwen3-8B", "FAIL", latency_ms=1300, critical=True, reason="Hallucinated price"),
        _make_record("CORE-S1-03", "S1", "Qwen/Qwen3-8B", "PASS", latency_ms=1100),
    ]

    report = build_comparison_report(
        left,
        right,
        {"models": ["gemini-2.5-flash"], "run_id": "r-left"},
        {"models": ["Qwen/Qwen3-8B"], "run_id": "r-right"},
        suite,
    )

    paired = report["section_10_2"]["paired"]
    assert paired["left_win"] == 1
    assert paired["right_win"] == 0  # SYSTEM_FAILURE on left must NOT become right win
    assert paired["both_fail"] == 1
    assert paired["excluded_system_failure"] == 1
    assert paired["usable_pairs"] == 2

    q1 = next(m for m in report["section_10_1"] if m["code"] == "Q1_TSR")
    assert q1["left_score"] == 0.5  # 1 PASS / 2 scored (SYSTEM_FAILURE excluded)
    assert q1["right_score"] == 1 / 3  # 1 PASS / 3 scored

    # Critical failure must be prioritized in Section 10.3
    s103 = report["section_10_3"]
    assert s103["critical_count"] == 1
    assert s103["items"][0]["case_id"] == "CORE-S1-02"


def test_web_api_endpoints_and_checkpoint_live_mode(tmp_path: Path) -> None:
    run_a = tmp_path / "gemini" / "run-001"
    run_a.mkdir(parents=True)
    (run_a / "run-metadata.json").write_text(
        json.dumps({"run_id": "run-001", "models": ["gemini-2.5-flash"], "created_at": "2026-11-29T10:00:00Z"}),
        encoding="utf-8",
    )
    (run_a / "scenario-results.checkpoint.jsonl").write_text(
        json.dumps(_make_record("CORE-S1-01", "S1", "gemini-2.5-flash", "PASS")) + "\n{broken-json-tail",
        encoding="utf-8",
    )

    run_b = tmp_path / "qwen" / "run-002"
    run_b.mkdir(parents=True)
    (run_b / "run-metadata.json").write_text(
        json.dumps({"run_id": "run-002", "models": ["Qwen/Qwen3-8B"], "created_at": "2026-11-29T10:05:00Z"}),
        encoding="utf-8",
    )
    (run_b / "scenario-results.jsonl").write_text(
        json.dumps(_make_record("CORE-S1-01", "S1", "Qwen/Qwen3-8B", "FAIL", reason="M7 validation exhausted")) + "\n",
        encoding="utf-8",
    )

    runs = discover_runs(tmp_path)
    assert len(runs) == 2
    live_run = next(r for r in runs if r["run_id"] == "run-001")
    assert live_run["is_live"] is True
    assert live_run["pass_count"] == 1

    app = create_app(results_root=tmp_path)
    client = TestClient(app)

    assert client.get("/").status_code == 200

    runs_res = client.get("/api/runs")
    assert runs_res.status_code == 200
    assert runs_res.json()["total_core_cases"] == 44

    cmp_res = client.get("/api/compare", params={"left_run": "gemini/run-001", "right_run": "qwen/run-002"})
    assert cmp_res.status_code == 200
    payload = cmp_res.json()
    assert payload["total_core_cases"] == 44
    assert payload["section_10_2"]["paired"]["left_win"] == 1

    case_res = client.get("/api/case/CORE-S1-01", params={"left_run": "gemini/run-001", "right_run": "qwen/run-002"})
    assert case_res.status_code == 200
    detail = case_res.json()
    assert detail["left"]["outcome"] == "PASS"
    assert detail["right"]["outcome"] == "FAIL"
    assert "raw_response" not in detail["left"]["trace"][0]

    # Path traversal protection
    bad_res = client.get("/api/compare", params={"left_run": "../../etc"})
    assert bad_res.status_code == 400
