# Benchmark outcome analysis

Total executions: 8

- FAIL: 4
- PASS: 4

## Critical model failures

No observed critical model failures.

## Assertion details

| Case | Model | Turn | Metric | Status | Owner | Details |
|---|---|---:|---|---|---|---|
| `CORE-S4-05` | gemini-3.5-flash-lite | 1 | M3 | FAIL | MODEL_ERROR | research_workload=missing |
| `CORE-S4-06` | gemini-3.5-flash-lite | 1 | M3 | FAIL | MODEL_ERROR | research_hardware=missing |
| `CORE-S4-06` | gemini-3.5-flash-lite | 1 | M4 | FAIL | MODEL_ERROR | Verified 2 web refs and 2 verbatim quotes; semantic_requirements=False |
| `CORE-S4-07` | gemini-3.5-flash-lite | 1 | M4 | FAIL | MODEL_ERROR | Verified 60 catalog evidence records; Entity-linked numeric mismatch: [4060] |
| `CORE-S4-08` | gemini-3.5-flash-lite | 1 | M3 | FAIL | MODEL_ERROR | research_driver=missing |
