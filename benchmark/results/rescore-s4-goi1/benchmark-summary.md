# LLM benchmark summary

Run ID: `rescore-s4-goi1`

## Quality metrics

| Model | Q1 TSR | Q2 Tool & args | Q3 Grounding | Q4 First-pass schema | Q5 CFR |
|---|---:|---:|---:|---:|---:|
| gemini-3.5-flash-lite | 62.50% | 68.75% | 100.00% | 100.00% | N/A |

## TSR by functional group

| Group | Model | PASS | FAIL | TSR |
|---|---|---:|---:|---:|
| S4 | gemini-3.5-flash-lite | 5 | 3 | 62.50% |

## Paired Win/Tie/Loss

Usable pairs: 0

## Operational metrics

| Model | Latency p50 | Latency p95 | Avg LLM calls | Avg tokens | Timeout | System failure |
|---|---:|---:|---:|---:|---:|---:|
| gemini-3.5-flash-lite | 15508 ms | 51704 ms | 4.12 | 22679 | 0.00% | 0.00% |

## Outcome counts

- **gemini-3.5-flash-lite**: FAIL=3, PASS=5

> DATASET_INVALID and SYSTEM_FAILURE are excluded from TSR denominators. REVIEW_REQUIRED is forbidden in the core suite.
