# Action Policy smoke experiment

## Qwen routing comparison · 2026-12-13

One repetition per mode with Policy D, constrained submission, local Ollama
`qwen3:8b-16k`, frozen catalog and web fixtures. Results are in
`benchmark/results/runs/joint-20261213-084208-{mode}/`. Calls and tokens
include routing. Latency is end-to-end wall time.

| Mode | Case | Result | Calls | Provider tokens | Seconds | Semantic repairs |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| off | CORE-S1-08 | PASS | 2 | 4,772 | 59.8 | 0 |
| rule_based | CORE-S1-08 | Model limit | 12 | 23,318 | 345.5 | 0 |
| llm | CORE-S1-08 | PASS | 3 | 3,526 | 88.5 | 0 |
| off | CORE-S4-03 | Validation exhausted | 5 | 14,288 | 184.0 | 1 |
| rule_based | CORE-S4-03 | Validation exhausted | 4 | 5,820 | 126.9 | 3 |
| llm | CORE-S4-03 | Validation exhausted | 5 | 8,303 | 222.2 | 2 |

All modes retained and selected the required first tool in both cases.
Micro precision over the initial business tools rose from 2/14 to 2/3
in both filtered modes. Estimated first-call schema tokens fell from
3,228 to 521 across the pair. The router used 612 and 709 tokens and
33.65 and 31.32 seconds respectively, with no fallback.

The SSD rule-based run repeatedly varied the catalog query without submitting.
Both filtered modes offered the same first tools. One trial cannot establish
the cause of this difference. All modes failed the driver grounding check
(M4 0/1 each). Semantic validation rejected the first version argument
`latest` for Vietnamese “mới nhất”. The frozen source also lacks an explicit
RTX 4070 match. Keep LLM routing experimental. The smaller schemas did not
improve TSR over off and combined latency increased by 66.9 seconds.

## Earlier Gemini comparison

Gemini 3.5 Flash-Lite, five shared cases, one scored execution per arm. The production graph used the benchmark catalog and web fixtures. Initial HTTP 429 cases were rerun and received a scored outcome. The comparison predates the PostgreSQL follow-up fix for carrying a build clarification across turns.

| Arm | TSR | First-tool accuracy | False exclusions | Schema tokens per call (estimated) | Provider tokens per case | Graph latency p50 / p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A · Observer only | 2/5 | 1/4 | 0/5 | 2,794 | 24,668 | 10.9 / 19.5 s |
| B · Runtime correctness | 2/5 | 1/4 | 0/5 | 2,517 | 55,281 | 10.0 / 16.5 s |
| C · B + Soft Routing | 3/5 | 2/4 | 0/5 | 1,455 | 69,449 | 14.0 / 16.3 s |
| D · C + repair | 1/5 | 1/3 | 0/4 | 1,216 | 20,546 | 9.3 / 18.9 s |

| Case | A | B | C | D |
| --- | --- | --- | --- | --- |
| CORE-S1-07 · cooler lookup | PASS | PASS | PASS | PASS |
| CORE-S3-01 · GPU comparison | FAIL | FAIL | FAIL | FAIL |
| CORE-S4-07 · shop price and MSRP | FAIL | PASS | PASS | FAIL |
| CORE-S6-05 · build with a budget range | PASS | FAIL | FAIL | FAIL |
| CORE-S7-03 · CPU and board compatibility with BIOS caveat | FAIL | FAIL | PASS | FAIL |

The first C run excluded the compatibility tool for CORE-S7-03. The comparison above uses C after the policy learned to retain compatibility for a hardware pair with a BIOS caveat. In the corrected trial C lowered estimated schema tokens per call by 42% relative to B, while total provider tokens per case rose. C recorded six broad fallbacks and D recorded four. D recorded no Routing Recovery or Semantic Repair events. The regression suite exercises both paths separately, including a valid and exposed driver call for a CPU and motherboard fit question.

These measurements cover one provider and five single-turn requests. They support a schema-size reduction in this sample. A full-suite comparison with repeated trials is still needed to assess TSR, latency and model selection quality.
