# LLM benchmark summary

Run ID: `rescore-gemini-3.5-flash-lite-goi1`

## Quality metrics

| Model | Q1 TSR | Q2 Tool & args | Q3 Grounding | Q4 First-pass schema | Q5 CFR |
|---|---:|---:|---:|---:|---:|
| gemini-3.5-flash-lite | 52.38% | 83.33% | 54.17% | 83.72% | 25.00% |

## TSR by functional group

| Group | Model | PASS | FAIL | TSR |
|---|---|---:|---:|---:|
| S1 | gemini-3.5-flash-lite | 7 | 1 | 87.50% |
| S2 | gemini-3.5-flash-lite | 3 | 3 | 50.00% |
| S3 | gemini-3.5-flash-lite | 2 | 3 | 40.00% |
| S4 | gemini-3.5-flash-lite | 2 | 6 | 25.00% |
| S6 | gemini-3.5-flash-lite | 2 | 2 | 50.00% |
| S7 | gemini-3.5-flash-lite | 5 | 2 | 71.43% |
| S8 | gemini-3.5-flash-lite | 1 | 3 | 25.00% |

## Paired Win/Tie/Loss

Usable pairs: 0

## Operational metrics

| Model | Latency p50 | Latency p95 | Avg LLM calls | Avg tokens | Timeout | System failure |
|---|---:|---:|---:|---:|---:|---:|
| gemini-3.5-flash-lite | 18550 ms | 86091 ms | 3.76 | 37247 | 0.00% | 2.27% |

## Outcome counts

- **gemini-3.5-flash-lite**: FAIL=20, PASS=22, REVIEW_REQUIRED=1, SYSTEM_FAILURE=1

> DATASET_INVALID and SYSTEM_FAILURE are excluded from TSR denominators. REVIEW_REQUIRED is forbidden in the core suite.
