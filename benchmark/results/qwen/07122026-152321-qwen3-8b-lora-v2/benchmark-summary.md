# LLM benchmark summary

Run ID: `07122026-152321-qwen3-8b-lora-v2`

## Quality metrics

| Model | Q1 TSR | Q2 Tool & args | Q3 Grounding | Q4 First-pass schema | Q5 CFR |
|---|---:|---:|---:|---:|---:|
| qwen3-8b-lora-v2 | 40.00% | 72.43% | 36.00% | 78.33% | 50.00% |

## TSR by functional group

| Group | Model | PASS | FAIL | TSR |
|---|---|---:|---:|---:|
| S1 | qwen3-8b-lora-v2 | 5 | 3 | 62.50% |
| S2 | qwen3-8b-lora-v2 | 3 | 3 | 50.00% |
| S3 | qwen3-8b-lora-v2 | 3 | 3 | 50.00% |
| S4 | qwen3-8b-lora-v2 | 1 | 7 | 12.50% |
| S5 | qwen3-8b-lora-v2 | 6 | 2 | 75.00% |
| S6 | qwen3-8b-lora-v2 | 3 | 3 | 50.00% |
| S7 | qwen3-8b-lora-v2 | 2 | 6 | 25.00% |
| S8 | qwen3-8b-lora-v2 | 1 | 9 | 10.00% |

## Paired Win/Tie/Loss

Usable pairs: 0

## Operational metrics

| Model | Latency p50 | Latency p95 | Avg LLM calls | Avg tokens | Timeout | System failure |
|---|---:|---:|---:|---:|---:|---:|
| qwen3-8b-lora-v2 | 37088 ms | 237958 ms | 1.98 | 15581 | 0.00% | 0.00% |

## Outcome counts

- **qwen3-8b-lora-v2**: FAIL=36, PASS=24

> DATASET_INVALID and SYSTEM_FAILURE are excluded from TSR denominators. REVIEW_REQUIRED is forbidden in the core suite.
