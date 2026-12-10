# LLM benchmark summary

Run ID: `10122026-205621-qwen3-8b-16k`

## Quality metrics

| Model | Q1 TSR | Q2 Tool & args | Q3 Grounding | Q4 First-pass schema | Q5 CFR |
|---|---:|---:|---:|---:|---:|
| qwen3:8b-16k | 0.00% | 83.33% | 0.00% | 0.00% | 100.00% |

## TSR by functional group

| Group | Model | PASS | FAIL | TSR |
|---|---|---:|---:|---:|
| S3 | qwen3:8b-16k | 0 | 1 | 0.00% |
| S4 | qwen3:8b-16k | 0 | 2 | 0.00% |
| S6 | qwen3:8b-16k | 0 | 1 | 0.00% |
| S7 | qwen3:8b-16k | 0 | 1 | 0.00% |

## Paired Win/Tie/Loss

Usable pairs: 0

## Operational metrics

| Model | Latency p50 | Latency p95 | Avg LLM calls | Avg tokens | Timeout | System failure |
|---|---:|---:|---:|---:|---:|---:|
| qwen3:8b-16k | 376136 ms | 469712 ms | 0.00 | 37173 | 0.00% | 0.00% |

## Outcome counts

- **qwen3:8b-16k**: FAIL=5

> DATASET_INVALID and SYSTEM_FAILURE are excluded from TSR denominators. REVIEW_REQUIRED is forbidden in the core suite.
