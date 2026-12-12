# Action Policy smoke experiment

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
