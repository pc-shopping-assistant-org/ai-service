# LLM benchmark summary

Run ID: `10122026-202028-qwen3-8b-16k`

## Quality metrics

| Model | Q1 TSR | Q2 Tool & args | Q3 Grounding | Q4 First-pass schema | Q5 CFR |
|---|---:|---:|---:|---:|---:|
| qwen3:8b-16k | 62.50% | 75.00% | N/A | 75.00% | N/A |

## TSR by functional group

| Group | Model | PASS | FAIL | TSR |
|---|---|---:|---:|---:|
| S5 | qwen3:8b-16k | 5 | 3 | 62.50% |

## Paired Win/Tie/Loss

Usable pairs: 0

## Operational metrics

| Model | Latency p50 | Latency p95 | Avg LLM calls | Avg tokens | Timeout | System failure |
|---|---:|---:|---:|---:|---:|---:|
| qwen3:8b-16k | 198905 ms | 309853 ms | 2.25 | 12563 | 0.00% | 0.00% |

## Outcome counts

- **qwen3:8b-16k**: FAIL=3, PASS=5

> DATASET_INVALID and SYSTEM_FAILURE are excluded from TSR denominators. REVIEW_REQUIRED is forbidden in the core suite.
