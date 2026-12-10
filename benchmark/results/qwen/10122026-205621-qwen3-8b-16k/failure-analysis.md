# Benchmark outcome analysis

Total executions: 5

- FAIL: 5

## Critical model failures

- `CORE-S7-02` / qwen3:8b-16k: Case CORE-S7-02: FAIL

## Assertion details

| Case | Model | Turn | Metric | Status | Owner | Details |
|---|---|---:|---|---|---|---|
| `CORE-S3-01` | qwen3:8b-16k | 1 | M7 | FAIL | MODEL_ERROR | graph_invoke: REACT_VALIDATION_EXHAUSTED |
| `CORE-S3-01` | qwen3:8b-16k | 1 | M3 | FAIL | MODEL_ERROR | compare_products=missing |
| `CORE-S3-01` | qwen3:8b-16k | 1 | M4 | REVIEW_REQUIRED | MODEL_ERROR | No catalog evidence was returned |
| `CORE-S4-01` | qwen3:8b-16k | 1 | M7 | FAIL | MODEL_ERROR | graph_invoke: REACT_VALIDATION_EXHAUSTED |
| `CORE-S4-01` | qwen3:8b-16k | 1 | M4 | FAIL | MODEL_ERROR | No readable approved web pages were returned |
| `CORE-S4-03` | qwen3:8b-16k | 1 | M7 | FAIL | MODEL_ERROR | graph_invoke: REACT_MODEL_LIMIT |
| `CORE-S4-03` | qwen3:8b-16k | 1 | M4 | FAIL | MODEL_ERROR | No readable approved web pages were returned |
| `CORE-S6-04` | qwen3:8b-16k | 1 | M7 | FAIL | MODEL_ERROR | graph_invoke: REACT_VALIDATION_EXHAUSTED |
| `CORE-S6-04` | qwen3:8b-16k | 1 | M9 | FAIL | MODEL_ERROR | required=True; asked=False; waiting_input=False; artifact=None; question_like=False; topic_checks={'sku': False} |
| `CORE-S7-02` | qwen3:8b-16k | 1 | M7 | FAIL | MODEL_ERROR | graph_invoke: REACT_VALIDATION_EXHAUSTED |
| `CORE-S7-02` | qwen3:8b-16k | 1 | M8 | FAIL | MODEL_ERROR | f_series_named=False; display_warning=False |
