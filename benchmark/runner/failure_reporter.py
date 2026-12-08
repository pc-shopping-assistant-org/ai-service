"""Failure and non-scoreable outcome report generator."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from .evaluator import TestCaseEvaluation


def generate_failure_analysis(
    results: list[TestCaseEvaluation], output_path: Path
) -> None:
    counts = Counter(result.outcome for result in results)
    with output_path.open("w", encoding="utf-8") as handle:
        handle.write("# Benchmark outcome analysis\n\n")
        handle.write(f"Total executions: {len(results)}\n\n")
        for outcome, count in sorted(counts.items()):
            handle.write(f"- {outcome}: {count}\n")
        handle.write("\n## Critical model failures\n\n")
        critical = [result for result in results if result.has_critical_failure]
        if not critical:
            handle.write("No observed critical model failures.\n")
        else:
            for result in critical:
                handle.write(
                    f"- `{result.case_id}` / {result.model_name}: {result.summary}\n"
                )
        handle.write("\n## Assertion details\n\n")
        handle.write("| Case | Model | Turn | Metric | Status | Owner | Details |\n")
        handle.write("|---|---|---:|---|---|---|---|\n")
        for result in results:
            for turn in result.turn_evaluations:
                for assertion in turn.assertion_results:
                    if assertion.status == "PASS":
                        continue
                    detail = assertion.details.replace("|", "\\|").replace("\n", " ")
                    handle.write(
                        f"| `{result.case_id}` | {result.model_name} | {turn.turn_index} | "
                        f"{assertion.metric} | {assertion.status} | {result.error_owner or ''} | {detail} |\n"
                    )
