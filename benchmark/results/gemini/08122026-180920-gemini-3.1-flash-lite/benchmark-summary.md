# LLM benchmark summary

Run ID: `08122026-180920-gemini-3.1-flash-lite`

## Quality metrics

| Model | Q1 TSR | Q2 Tool & args | Q3 Grounding | Q4 First-pass schema | Q5 CFR |
|---|---:|---:|---:|---:|---:|
| gemini-3.1-flash-lite | 50.00% | 78.00% | 47.62% | 64.79% | 50.00% |

## TSR by functional group

| Group | Model | PASS | FAIL | TSR |
|---|---|---:|---:|---:|
| S1 | gemini-3.1-flash-lite | 7 | 1 | 87.50% |
| S2 | gemini-3.1-flash-lite | 4 | 2 | 66.67% |
| S3 | gemini-3.1-flash-lite | 2 | 4 | 33.33% |
| S4 | gemini-3.1-flash-lite | 1 | 7 | 12.50% |
| S5 | gemini-3.1-flash-lite | 6 | 2 | 75.00% |
| S6 | gemini-3.1-flash-lite | 5 | 2 | 71.43% |
| S7 | gemini-3.1-flash-lite | 3 | 5 | 37.50% |
| S8 | gemini-3.1-flash-lite | 2 | 7 | 22.22% |

## Paired Win/Tie/Loss

Usable pairs: 0

## Operational metrics

| Model | Latency p50 | Latency p95 | Avg LLM calls | Avg tokens | Timeout | System failure |
|---|---:|---:|---:|---:|---:|---:|
| gemini-3.1-flash-lite | 13232 ms | 218043 ms | 2.13 | 19688 | 5.00% | 0.00% |

## Outcome counts

- **gemini-3.1-flash-lite**: FAIL=30, PASS=30

> DATASET_INVALID and SYSTEM_FAILURE are excluded from TSR denominators. REVIEW_REQUIRED is forbidden in the core suite.
