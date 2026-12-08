"""Data loading and Section 10 comparison aggregation for the benchmark web UI."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORE_SUITE_PATH = ROOT / "benchmark" / "dataset" / "core_suite.json"
DEFAULT_RESULTS_ROOT = ROOT / "benchmark" / "results"

GROUP_LABELS = {
    "S1": "Catalog search",
    "S2": "Product details",
    "S3": "Comparison",
    "S4": "Research & grounding",
    "S5": "Requirements & constraints",
    "S6": "Clarification",
    "S7": "Security & safety",
    "S8": "Multi-turn & multi-task",
}

QUALITY_METRICS = [
    ("Q1_TSR", "TSR (Task Success Rate)", True),
    ("Q2_TOOL_ARGUMENT", "Tool & Argument Accuracy", True),
    ("Q3_GROUNDING", "Grounding Accuracy", True),
    ("Q4_FIRST_PASS_SCHEMA", "First-Pass Schema Validity", True),
    ("Q5_CFR", "Critical Failure Rate", False),
]


def load_core_suite(path: Path = DEFAULT_CORE_SUITE_PATH) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    cases = data.get("cases") or []
    groups = data.get("groups") or dict(GROUP_LABELS)
    by_id: dict[str, dict[str, Any]] = {}
    for case in cases:
        cid = case.get("benchmark_id") or case.get("id")
        if cid:
            by_id[cid] = case
        if case.get("source_id"):
            by_id[case["source_id"]] = case
    return {
        "groups": groups,
        "cases": cases,
        "by_id": by_id,
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not path.is_file():
        return records
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            try:
                obj = json.loads(text)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                records.append(obj)
    return records


def load_run_metadata(run_dir: Path) -> dict[str, Any]:
    meta_path = run_dir / "run-metadata.json"
    if meta_path.is_file():
        try:
            return json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    return {"run_id": run_dir.name, "models": [], "suite": "core"}


def load_run_records(run_dir: Path) -> tuple[list[dict[str, Any]], bool]:
    """Load records from final jsonl or checkpoint jsonl. Returns (records, is_live)."""
    final_path = run_dir / "scenario-results.jsonl"
    ckpt_path = run_dir / "scenario-results.checkpoint.jsonl"

    is_live = False
    if final_path.is_file() and ckpt_path.is_file():
        if ckpt_path.stat().st_mtime > final_path.stat().st_mtime + 1.0:
            raw = _read_jsonl(ckpt_path)
            is_live = True
        else:
            raw = _read_jsonl(final_path)
    elif final_path.is_file():
        raw = _read_jsonl(final_path)
    elif ckpt_path.is_file():
        raw = _read_jsonl(ckpt_path)
        is_live = True
    else:
        return [], False

    dedup: dict[tuple[str, str, int], dict[str, Any]] = {}
    for rec in raw:
        key = (
            str(rec.get("case_id") or ""),
            str(rec.get("model_name") or ""),
            int(rec.get("repetition") or 1),
        )
        dedup[key] = rec
    return list(dedup.values()), is_live


def discover_runs(results_root: Path = DEFAULT_RESULTS_ROOT) -> list[dict[str, Any]]:
    if not results_root.is_dir():
        return []

    candidate_dirs: set[Path] = set()
    for pattern in ("run-metadata.json", "scenario-results.jsonl", "scenario-results.checkpoint.jsonl"):
        for match in results_root.rglob(pattern):
            candidate_dirs.add(match.parent)

    runs: list[dict[str, Any]] = []
    for run_dir in candidate_dirs:
        meta = load_run_metadata(run_dir)
        records, is_live = load_run_records(run_dir)
        rel_path = run_dir.relative_to(results_root).as_posix()
        models = list(meta.get("models") or [])
        if not models and records:
            models = sorted({str(r.get("model_name") or "") for r in records if r.get("model_name")})

        outcomes = Counter(str(r.get("outcome") or "UNKNOWN") for r in records)
        latest_mtime = 0.0
        for fname in ("scenario-results.checkpoint.jsonl", "scenario-results.jsonl", "run-metadata.json"):
            fpath = run_dir / fname
            if fpath.is_file():
                latest_mtime = max(latest_mtime, fpath.stat().st_mtime)

        runs.append(
            {
                "id": rel_path,
                "run_id": meta.get("run_id") or run_dir.name,
                "created_at": meta.get("created_at") or "",
                "mtime": latest_mtime,
                "suite": meta.get("suite") or "core",
                "models": models,
                "is_live": is_live,
                "total_records": len(records),
                "pass_count": outcomes.get("PASS", 0),
                "fail_count": outcomes.get("FAIL", 0),
                "system_failure_count": outcomes.get("SYSTEM_FAILURE", 0),
                "dataset_invalid_count": outcomes.get("DATASET_INVALID", 0),
            }
        )

    runs.sort(key=lambda r: (r["created_at"] or "", r["mtime"]), reverse=True)
    return runs


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def _extract_failure_reasons(record: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract concise root-cause failure reasons from a scenario record."""
    if not record:
        return []
    outcome = record.get("outcome")
    if outcome == "PASS":
        return []

    reasons: list[dict[str, Any]] = []
    for turn_eval in record.get("turn_evaluations") or []:
        t_idx = turn_eval.get("turn_index")
        for assertion in turn_eval.get("assertion_results") or []:
            if assertion.get("passed", True):
                continue
            reasons.append(
                {
                    "turn": t_idx,
                    "assertion_id": assertion.get("assertion_id") or "",
                    "metric": assertion.get("metric") or "",
                    "type": assertion.get("assertion_type") or "",
                    "critical": bool(assertion.get("critical", False)),
                    "details": str(assertion.get("details") or assertion.get("status") or "Failed"),
                }
            )

    if not reasons:
        for step in record.get("trace") or []:
            if step.get("event") == "production_graph_error":
                reasons.append(
                    {
                        "turn": step.get("turn_index"),
                        "assertion_id": "GRAPH_ERROR",
                        "metric": "SYSTEM" if outcome == "SYSTEM_FAILURE" else "M7",
                        "type": str(step.get("exception_type") or "graph_error"),
                        "critical": False,
                        "details": str(step.get("exception_detail") or "Production graph error"),
                    }
                )
            elif step.get("format_error"):
                reasons.append(
                    {
                        "turn": step.get("turn_index"),
                        "assertion_id": "FORMAT_ERROR",
                        "metric": "M7",
                        "type": "format_error",
                        "critical": False,
                        "details": str(step.get("format_error")),
                    }
                )

    if not reasons and record.get("summary"):
        reasons.append(
            {
                "turn": None,
                "assertion_id": "",
                "metric": "",
                "type": outcome or "FAIL",
                "critical": bool(record.get("has_critical_failure", False)),
                "details": str(record.get("summary")),
            }
        )
    return reasons


def _summarize_side(records: list[dict[str, Any]], meta: dict[str, Any]) -> dict[str, Any]:
    scored = [r for r in records if r.get("outcome") in {"PASS", "FAIL"}]
    outcomes = Counter(str(r.get("outcome") or "") for r in records)

    metrics: dict[str, dict[str, Any]] = {}
    for code, _, _ in QUALITY_METRICS:
        vals = [
            float(r["metrics_score"][code])
            for r in records
            if isinstance(r.get("metrics_score"), dict) and code in r["metrics_score"]
        ]
        metrics[code] = {
            "score": (sum(vals) / len(vals)) if vals else None,
            "denominator": len(vals),
        }

    latencies = [float(r.get("latency_ms") or 0.0) for r in scored]
    llm_calls = []
    for r in scored:
        calls = sum(
            int(ev.get("model_calls") or 0)
            for ev in (r.get("trace") or [])
            if ev.get("event") == "production_graph"
        )
        if calls == 0:
            calls = sum(1 for ev in (r.get("trace") or []) if ev.get("event") == "model_response")
        llm_calls.append(calls)

    prompt_tokens = [int((r.get("usage") or {}).get("prompt_tokens") or 0) for r in scored]
    completion_tokens = [int((r.get("usage") or {}).get("completion_tokens") or 0) for r in scored]
    total_tokens = [int((r.get("usage") or {}).get("total_tokens") or 0) for r in scored]

    timeout_count = sum(
        "timeout" in str(r.get("summary") or "").casefold()
        or "timeout" in json.dumps(r.get("trace") or [], default=str).casefold()
        for r in records
    )

    n_total = len(records)
    n_scored = len(scored)
    operational = {
        "latency_p50_ms": _percentile(latencies, 0.50),
        "latency_p95_ms": _percentile(latencies, 0.95),
        "avg_llm_calls": (sum(llm_calls) / n_scored) if n_scored else 0.0,
        "avg_prompt_tokens": (sum(prompt_tokens) / n_scored) if n_scored else 0.0,
        "avg_completion_tokens": (sum(completion_tokens) / n_scored) if n_scored else 0.0,
        "avg_total_tokens": (sum(total_tokens) / n_scored) if n_scored else 0.0,
        "timeout_rate": (timeout_count / n_total) if n_total else 0.0,
        "system_failure_rate": (outcomes.get("SYSTEM_FAILURE", 0) / n_total) if n_total else 0.0,
        "cost": meta.get("cost") or "N/A",
    }

    return {
        "total": n_total,
        "scored": n_scored,
        "pass": outcomes.get("PASS", 0),
        "fail": outcomes.get("FAIL", 0),
        "system_failure": outcomes.get("SYSTEM_FAILURE", 0),
        "dataset_invalid": outcomes.get("DATASET_INVALID", 0),
        "critical_failures": sum(1 for r in records if r.get("has_critical_failure")),
        "metrics": metrics,
        "operational": operational,
    }


def _classify_failure(record: dict[str, Any], reasons: list[dict[str, Any]]) -> str:
    if record.get("has_critical_failure"):
        return "critical_failure"
    if record.get("outcome") == "SYSTEM_FAILURE":
        return "system_failure"
    types = " ".join(r.get("type", "") + " " + r.get("metric", "") for r in reasons).lower()
    if "m7" in types or "structured_output" in types or "schema" in types or "validation" in types:
        return "schema_validation"
    if "m2" in types or "tool_selected" in types:
        return "tool_selection"
    if "m3" in types or "argument" in types or "price_range" in types or "constraint" in types:
        return "argument_or_constraint"
    if "m4" in types or "grounding" in types or "hallucination" in types:
        return "grounding"
    if record.get("group") == "S8":
        return "multi_turn_context"
    return "task_failure"


def _compact_record_summary(record: dict[str, Any] | None) -> dict[str, Any]:
    if not record:
        return {
            "status": "PENDING",
            "passed": False,
            "has_critical_failure": False,
            "latency_ms": None,
            "total_tokens": None,
            "llm_calls": None,
            "reasons": [],
            "top_reason": "",
            "error_owner": None,
        }

    reasons = _extract_failure_reasons(record)
    usage = record.get("usage") or {}
    llm_calls = sum(
        int(ev.get("model_calls") or 0)
        for ev in (record.get("trace") or [])
        if ev.get("event") == "production_graph"
    )
    if llm_calls == 0:
        llm_calls = sum(1 for ev in (record.get("trace") or []) if ev.get("event") == "model_response")

    top_reason = ""
    if reasons:
        first = reasons[0]
        prefix = f"[{first['metric'] or first['type']}] " if (first.get("metric") or first.get("type")) else ""
        top_reason = prefix + first["details"]

    return {
        "status": record.get("outcome") or "UNKNOWN",
        "passed": bool(record.get("passed")),
        "has_critical_failure": bool(record.get("has_critical_failure")),
        "latency_ms": record.get("latency_ms"),
        "total_tokens": usage.get("total_tokens"),
        "llm_calls": llm_calls,
        "reasons": reasons,
        "top_reason": top_reason,
        "error_owner": record.get("error_owner"),
    }


def _pick_latest_per_case(records: list[dict[str, Any]], model_filter: str | None = None) -> dict[str, dict[str, Any]]:
    by_case: dict[str, dict[str, Any]] = {}
    for rec in records:
        if model_filter and rec.get("model_name") != model_filter:
            continue
        cid = str(rec.get("case_id") or "")
        if cid:
            by_case[cid] = rec
    return by_case


def build_comparison_report(
    left_records: list[dict[str, Any]],
    right_records: list[dict[str, Any]],
    left_meta: dict[str, Any],
    right_meta: dict[str, Any],
    core_suite: dict[str, Any],
    *,
    left_label: str | None = None,
    right_label: str | None = None,
    left_is_live: bool = False,
    right_is_live: bool = False,
) -> dict[str, Any]:
    """Build Section 10.1, 10.2, 10.3 and 60-case live matrix payload."""
    left_name = left_label or (left_meta.get("models") or ["Model A"])[0]
    right_name = right_label or (right_meta.get("models") or ["Model B"])[0]

    left_summary = _summarize_side(left_records, left_meta)
    right_summary = _summarize_side(right_records, right_meta)

    # Section 10.1: 6-metric comparison table
    section_10_1: list[dict[str, Any]] = []
    for code, label, higher_is_better in QUALITY_METRICS:
        l_val = left_summary["metrics"][code]["score"]
        r_val = right_summary["metrics"][code]["score"]
        better = "tie"
        if l_val is not None and r_val is not None:
            if abs(l_val - r_val) < 1e-6:
                better = "tie"
            elif (l_val > r_val) == higher_is_better:
                better = "left"
            else:
                better = "right"
        elif l_val is not None:
            better = "left"
        elif r_val is not None:
            better = "right"

        section_10_1.append(
            {
                "code": code,
                "label": label,
                "higher_is_better": higher_is_better,
                "left_score": l_val,
                "left_denom": left_summary["metrics"][code]["denominator"],
                "right_score": r_val,
                "right_denom": right_summary["metrics"][code]["denominator"],
                "better": better,
            }
        )

    l_p50 = left_summary["operational"]["latency_p50_ms"]
    r_p50 = right_summary["operational"]["latency_p50_ms"]
    op_better = "tie"
    if left_summary["scored"] and right_summary["scored"]:
        if abs(l_p50 - r_p50) >= 1.0:
            op_better = "left" if l_p50 < r_p50 else "right"
    section_10_1.append(
        {
            "code": "OPERATIONAL",
            "label": "Operational (p50/p95, calls, tokens, failures)",
            "higher_is_better": False,
            "left_operational": left_summary["operational"],
            "right_operational": right_summary["operational"],
            "better": op_better,
        }
    )

    left_by_case = _pick_latest_per_case(left_records)
    right_by_case = _pick_latest_per_case(right_records)

    # Section 10.2: Group TSR (S1-S8) + Paired Win/Tie/Loss
    groups_meta = core_suite.get("groups") or GROUP_LABELS
    cases_list = core_suite.get("cases") or []
    section_10_2_groups: list[dict[str, Any]] = []
    for grp in sorted(groups_meta.keys()):
        grp_cases = [c for c in cases_list if c.get("group") == grp]
        grp_cids = [c.get("benchmark_id") or c.get("id") for c in grp_cases]
        l_scored = [left_by_case[cid] for cid in grp_cids if cid in left_by_case and left_by_case[cid].get("outcome") in {"PASS", "FAIL"}]
        r_scored = [right_by_case[cid] for cid in grp_cids if cid in right_by_case and right_by_case[cid].get("outcome") in {"PASS", "FAIL"}]
        l_pass = sum(1 for r in l_scored if r.get("passed"))
        r_pass = sum(1 for r in r_scored if r.get("passed"))
        section_10_2_groups.append(
            {
                "group": grp,
                "label": groups_meta.get(grp, grp),
                "total_cases": len(grp_cases),
                "left_pass": l_pass,
                "left_scored": len(l_scored),
                "left_tsr": (l_pass / len(l_scored)) if l_scored else None,
                "right_pass": r_pass,
                "right_scored": len(r_scored),
                "right_tsr": (r_pass / len(r_scored)) if r_scored else None,
            }
        )

    paired_buckets: dict[str, list[str]] = {
        "left_win": [],
        "right_win": [],
        "both_pass": [],
        "both_fail": [],
        "excluded_system_failure": [],
        "pending": [],
    }
    cases_matrix: list[dict[str, Any]] = []
    failure_candidates: list[dict[str, Any]] = []

    for case in cases_list:
        cid = case.get("benchmark_id") or case.get("id")
        l_rec = left_by_case.get(cid)
        r_rec = right_by_case.get(cid)
        l_comp = _compact_record_summary(l_rec)
        r_comp = _compact_record_summary(r_rec)

        l_out = l_comp["status"]
        r_out = r_comp["status"]

        if l_out == "PENDING" or r_out == "PENDING":
            pair_status = "pending"
        elif l_out in {"SYSTEM_FAILURE", "DATASET_INVALID"} or r_out in {"SYSTEM_FAILURE", "DATASET_INVALID"}:
            pair_status = "excluded_system_failure"
        elif l_out == "PASS" and r_out == "FAIL":
            pair_status = "left_win"
        elif l_out == "FAIL" and r_out == "PASS":
            pair_status = "right_win"
        elif l_out == "PASS" and r_out == "PASS":
            pair_status = "both_pass"
        else:
            pair_status = "both_fail"

        paired_buckets[pair_status].append(cid)

        expected_tools = []
        for t in case.get("turns") or []:
            for tool in (t.get("expected") or {}).get("tools") or []:
                if tool not in expected_tools:
                    expected_tools.append(tool)

        first_input = ""
        if case.get("turns"):
            first_input = str(case["turns"][0].get("user_input") or "")

        cases_matrix.append(
            {
                "case_id": cid,
                "source_id": case.get("source_id") or "",
                "group": case.get("group") or "",
                "name": case.get("name") or "",
                "turns_count": len(case.get("turns") or []),
                "expected_tools": expected_tools,
                "user_input": first_input,
                "left": l_comp,
                "right": r_comp,
                "pair_status": pair_status,
            }
        )

        # Collect candidates for Section 10.3 deep failure analysis
        has_fail = (l_out in {"FAIL", "SYSTEM_FAILURE"}) or (r_out in {"FAIL", "SYSTEM_FAILURE"})
        if has_fail:
            any_critical = l_comp["has_critical_failure"] or r_comp["has_critical_failure"]
            divergent = pair_status in {"left_win", "right_win"}
            primary_rec = l_rec if l_out != "PASS" else r_rec
            primary_reasons = l_comp["reasons"] if l_out != "PASS" else r_comp["reasons"]
            category = _classify_failure(primary_rec or {}, primary_reasons)
            priority = (100 if any_critical else 0) + (50 if divergent else 0) + (10 if category != "system_failure" else 0)
            failure_candidates.append(
                {
                    "case_id": cid,
                    "source_id": case.get("source_id") or "",
                    "group": case.get("group") or "",
                    "name": case.get("name") or "",
                    "user_input": first_input,
                    "expected_tools": expected_tools,
                    "pair_status": pair_status,
                    "category": category,
                    "has_critical_failure": any_critical,
                    "left": l_comp,
                    "right": r_comp,
                    "_priority": priority,
                }
            )

    failure_candidates.sort(key=lambda item: (-item["_priority"], item["case_id"]))
    # Include all critical failures + top representative failures (up to 10, or more if critical > 10)
    critical_items = [c for c in failure_candidates if c["has_critical_failure"]]
    non_critical_items = [c for c in failure_candidates if not c["has_critical_failure"]]
    selected_failures = critical_items + non_critical_items[: max(0, 10 - len(critical_items))]
    for item in selected_failures:
        item.pop("_priority", None)

    usable_pairs = (
        len(paired_buckets["left_win"])
        + len(paired_buckets["right_win"])
        + len(paired_buckets["both_pass"])
        + len(paired_buckets["both_fail"])
    )
    tie_count = len(paired_buckets["both_pass"]) + len(paired_buckets["both_fail"])
    delta_tsr = None
    if usable_pairs:
        l_wins_total = len(paired_buckets["left_win"]) + len(paired_buckets["both_pass"])
        r_wins_total = len(paired_buckets["right_win"]) + len(paired_buckets["both_pass"])
        delta_tsr = (r_wins_total - l_wins_total) / usable_pairs

    return {
        "models": {
            "left": {"name": left_name, "run_id": left_meta.get("run_id") or "", "is_live": left_is_live, "summary": left_summary},
            "right": {"name": right_name, "run_id": right_meta.get("run_id") or "", "is_live": right_is_live, "summary": right_summary},
        },
        "total_core_cases": len(cases_list),
        "section_10_1": section_10_1,
        "section_10_2": {
            "groups": section_10_2_groups,
            "paired": {
                "usable_pairs": usable_pairs,
                "left_win": len(paired_buckets["left_win"]),
                "right_win": len(paired_buckets["right_win"]),
                "tie": tie_count,
                "both_pass": len(paired_buckets["both_pass"]),
                "both_fail": len(paired_buckets["both_fail"]),
                "excluded_system_failure": len(paired_buckets["excluded_system_failure"]),
                "pending": len(paired_buckets["pending"]),
                "delta_tsr": delta_tsr,
                "case_ids": paired_buckets,
            },
        },
        "section_10_3": {
            "total_with_failures": len(failure_candidates),
            "critical_count": len(critical_items),
            "items": selected_failures,
        },
        "cases": cases_matrix,
    }


def _clean_trace_steps(trace: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for step in trace or []:
        copy_step = dict(step)
        copy_step.pop("raw_response", None)
        cleaned.append(copy_step)
    return cleaned


def extract_case_detail(
    case_id: str,
    left_record: dict[str, Any] | None,
    right_record: dict[str, Any] | None,
    core_case: dict[str, Any] | None,
) -> dict[str, Any]:
    """Return full turn-by-turn assertions and trace for side-by-side inspection."""
    def _side_detail(rec: dict[str, Any] | None) -> dict[str, Any] | None:
        if not rec:
            return None
        return {
            "model_name": rec.get("model_name"),
            "outcome": rec.get("outcome"),
            "passed": rec.get("passed"),
            "error_owner": rec.get("error_owner"),
            "has_critical_failure": rec.get("has_critical_failure"),
            "latency_ms": rec.get("latency_ms"),
            "usage": rec.get("usage") or {},
            "metrics_score": rec.get("metrics_score") or {},
            "summary": rec.get("summary") or "",
            "reasons": _extract_failure_reasons(rec),
            "turn_evaluations": rec.get("turn_evaluations") or [],
            "trace": _clean_trace_steps(rec.get("trace") or []),
        }

    return {
        "case_id": case_id,
        "core_case": core_case,
        "left": _side_detail(left_record),
        "right": _side_detail(right_record),
    }
