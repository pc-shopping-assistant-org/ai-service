# LLM benchmark summary

Run ID: `03122026-011321-gemini-3.1-flash-lite`

## Quality metrics

| Model | Q1 TSR | Q2 Tool & args | Q3 Grounding | Q4 First-pass schema | Q5 CFR |
|---|---:|---:|---:|---:|---:|
| gemini-3.1-flash-lite | 40.00% | 77.08% | 25.00% | 58.75% | 50.00% |

## TSR by functional group

| Group | Model | PASS | FAIL | TSR |
|---|---|---:|---:|---:|
| S1 | gemini-3.1-flash-lite | 7 | 1 | 87.50% |
| S2 | gemini-3.1-flash-lite | 3 | 3 | 50.00% |
| S3 | gemini-3.1-flash-lite | 2 | 4 | 33.33% |
| S4 | gemini-3.1-flash-lite | 1 | 7 | 12.50% |
| S5 | gemini-3.1-flash-lite | 6 | 2 | 75.00% |
| S6 | gemini-3.1-flash-lite | 3 | 3 | 50.00% |
| S7 | gemini-3.1-flash-lite | 2 | 6 | 25.00% |
| S8 | gemini-3.1-flash-lite | 0 | 10 | 0.00% |

## Paired Win/Tie/Loss

Usable pairs: 0

## Operational metrics

| Model | Latency p50 | Latency p95 | Avg LLM calls | Avg tokens | Timeout | System failure |
|---|---:|---:|---:|---:|---:|---:|
| gemini-3.1-flash-lite | 40786 ms | 193740 ms | 1.93 | 23519 | 13.33% | 0.00% |

## Outcome counts

- **gemini-3.1-flash-lite**: FAIL=36, PASS=24

> DATASET_INVALID and SYSTEM_FAILURE are excluded from TSR denominators. REVIEW_REQUIRED is forbidden in the core suite.
