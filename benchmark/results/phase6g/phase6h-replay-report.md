# Phase 6H replay report (offline, 0 LLM calls)

Branch `phase6h-contract-simplification` (88a321b + 5 commits: d6aa027, da46cab, b2646ae, acb4c31, 9ff2ef5).
Replay = positional replay of recorded Gemini CORE-60 raw responses through the production graph
(`rescore --replay-production`). It proves the validator/contract accepts or refuses the recorded
decisions, **not** that a live benchmark would PASS. Replay-noise cases: S3-01, S8-02, S8-04, S6-01, S8-12.

| | baseline 88a321b | 6H |
|---|---|---|
| REACT_VALIDATION_EXHAUSTED | 18 | 8 |
| PASS | 24 | 30 |
| previously PASS now not PASS | - | 0 |

Resolved from exhausted: S1-05, S3-02, S3-05, S4-03, S8-11 now PASS; S3-06, S4-01, S4-06, S4-08, S7-07 publish
but fail the evaluator (T1_M3_EXPECTED_CALLS / SC048 / SC167). S1-04 FAIL -> PASS.
Still exhausted: S1-06, S1-07 (recorded specs empty/truncated), S2-01 (hash-less refs), S2-02, S4-07 (catalog-absent
negatives), S6-07, S6-08 (retrieval), S8-10 (router-created obligation).

Headset sentence (trace c01aa3db): router labelled the budget and brand ATTRIBUTE, which demanded a `specs` binding
(acknowledgement, not correctness). Real checkpoints A, A retry, B1, B2 (tests/fixtures/phase6h_headset) now all COMPLETED;
wrong price, no refs and foreign refs are still refused. A retry also exposed a false price rejection (colour variants of one
model shared a token, so a price line fell under the wrong product heading) - fixed.

Trade-off: completeness for router-labelled attributes is no longer verified (it never could be: a binding only proves the
model named a key). Grounding for prices, product identity, stock/specs it renders and provenance is unchanged. Known
pre-existing limit: prose spec claims on a line that does not name its product are not caught (also at 88a321b).
Not measured: schema token delta; live Gemini router/E2E for the headset sentence; group 4 remainder not implemented.
