# Benchmark outcome analysis

Total executions: 8

- FAIL: 3
- PASS: 5

## Critical model failures

No observed critical model failures.

## Assertion details

| Case | Model | Turn | Metric | Status | Owner | Details |
|---|---|---:|---|---|---|---|
| `CORE-S5-03` | qwen3:8b-16k | 1 | M3 | FAIL | MODEL_ERROR | expected_profile=False, expected_budget=True |
| `CORE-S5-07` | qwen3:8b-16k | 1 | M7 | FAIL | MODEL_ERROR | graph_invoke: REACT_VALIDATION_EXHAUSTED |
| `CORE-S5-07` | qwen3:8b-16k | 1 | M3 | FAIL | MODEL_ERROR | Checked 1 owned parts and budget |
| `CORE-S5-08` | qwen3:8b-16k | 1 | M7 | FAIL | MODEL_ERROR | graph_invoke: REACT_VALIDATION_EXHAUSTED |
