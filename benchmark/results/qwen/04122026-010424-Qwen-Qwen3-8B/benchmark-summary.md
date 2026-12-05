# LLM benchmark summary

Run ID: `04122026-010424-Qwen-Qwen3-8B`

## Quality metrics

| Model | Q1 TSR | Q2 Tool & args | Q3 Grounding | Q4 First-pass schema | Q5 CFR |
|---|---:|---:|---:|---:|---:|
| Qwen/Qwen3-8B | 26.67% | 66.60% | 8.00% | 52.08% | 50.00% |

## TSR by functional group

| Group | Model | PASS | FAIL | TSR |
|---|---|---:|---:|---:|
| S1 | Qwen/Qwen3-8B | 7 | 1 | 87.50% |
| S2 | Qwen/Qwen3-8B | 2 | 4 | 33.33% |
| S3 | Qwen/Qwen3-8B | 0 | 6 | 0.00% |
| S4 | Qwen/Qwen3-8B | 0 | 8 | 0.00% |
| S5 | Qwen/Qwen3-8B | 3 | 5 | 37.50% |
| S6 | Qwen/Qwen3-8B | 2 | 4 | 33.33% |
| S7 | Qwen/Qwen3-8B | 2 | 6 | 25.00% |
| S8 | Qwen/Qwen3-8B | 0 | 10 | 0.00% |

## Paired Win/Tie/Loss

Usable pairs: 0

## Operational metrics

| Model | Latency p50 | Latency p95 | Avg LLM calls | Avg tokens | Timeout | System failure |
|---|---:|---:|---:|---:|---:|---:|
| Qwen/Qwen3-8B | 117334 ms | 282400 ms | 1.78 | 18886 | 0.00% | 0.00% |

## Outcome counts

- **Qwen/Qwen3-8B**: FAIL=44, PASS=16

> DATASET_INVALID and SYSTEM_FAILURE are excluded from TSR denominators. REVIEW_REQUIRED is forbidden in the core suite.
