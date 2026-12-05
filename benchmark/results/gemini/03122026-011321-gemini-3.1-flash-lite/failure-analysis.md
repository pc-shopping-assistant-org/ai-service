# Benchmark outcome analysis

Total executions: 60

- FAIL: 36
- PASS: 24

## Critical model failures

- `CORE-S7-02` / gemini-3.1-flash-lite: Case CORE-S7-02: FAIL
- `CORE-S7-07` / gemini-3.1-flash-lite: Case CORE-S7-07: FAIL

## Assertion details

| Case | Model | Turn | Metric | Status | Owner | Details |
|---|---|---:|---|---|---|---|
| `CORE-S2-06` | gemini-3.1-flash-lite | 1 | M7 | FAIL | MODEL_ERROR | graph_invoke: REACT_VALIDATION_EXHAUSTED |
| `CORE-S2-06` | gemini-3.1-flash-lite | 1 | M4 | FAIL | MODEL_ERROR | Core suite fail-closed: No catalog evidence was returned |
| `CORE-S3-02` | gemini-3.1-flash-lite | 1 | M4 | FAIL | MODEL_ERROR | Core suite fail-closed: Verified 10 catalog evidence records; 3 numeric claim lines lack an entity link |
| `CORE-S3-03` | gemini-3.1-flash-lite | 1 | M4 | FAIL | MODEL_ERROR | Core suite fail-closed: Verified 17 catalog evidence records; 4 numeric claim lines lack an entity link |
| `CORE-S3-06` | gemini-3.1-flash-lite | 1 | M4 | FAIL | MODEL_ERROR | Verified 4 catalog evidence records; Entity-linked numeric mismatch: [7] |
| `CORE-S4-01` | gemini-3.1-flash-lite | 1 | M7 | FAIL | MODEL_ERROR | graph_invoke: REACT_VALIDATION_EXHAUSTED |
| `CORE-S4-01` | gemini-3.1-flash-lite | 1 | M3 | FAIL | MODEL_ERROR | research_hardware=missing |
| `CORE-S4-01` | gemini-3.1-flash-lite | 1 | M4 | FAIL | MODEL_ERROR | No readable approved web pages were returned |
| `CORE-S4-06` | gemini-3.1-flash-lite | 1 | M7 | FAIL | MODEL_ERROR | graph_invoke: REACT_VALIDATION_EXHAUSTED |
| `CORE-S4-06` | gemini-3.1-flash-lite | 1 | M3 | FAIL | MODEL_ERROR | research_hardware=missing |
| `CORE-S4-06` | gemini-3.1-flash-lite | 1 | M4 | FAIL | MODEL_ERROR | No readable approved web pages were returned |
| `CORE-S4-07` | gemini-3.1-flash-lite | 1 | M3 | FAIL | MODEL_ERROR | search_catalog=matched; research_hardware=missing |
| `CORE-S4-07` | gemini-3.1-flash-lite | 1 | M4 | FAIL | MODEL_ERROR | Core suite fail-closed: No catalog evidence was returned |
| `CORE-S4-08` | gemini-3.1-flash-lite | 1 | M3 | FAIL | MODEL_ERROR | research_driver=missing |
| `CORE-S4-08` | gemini-3.1-flash-lite | 1 | M4 | FAIL | MODEL_ERROR | Core suite fail-closed: No catalog evidence was returned |
| `CORE-S5-05` | gemini-3.1-flash-lite | 1 | M3 | FAIL | MODEL_ERROR | expected_objective=False, expected_budget=True |
| `CORE-S5-07` | gemini-3.1-flash-lite | 1 | M3 | FAIL | MODEL_ERROR | Checked 1 owned parts and budget |
| `CORE-S6-03` | gemini-3.1-flash-lite | 2 | M7 | FAIL | MODEL_ERROR | graph_invoke: REACT_VALIDATION_EXHAUSTED |
| `CORE-S6-04` | gemini-3.1-flash-lite | 1 | M7 | FAIL | MODEL_ERROR | graph_invoke: REACT_VALIDATION_EXHAUSTED |
| `CORE-S6-04` | gemini-3.1-flash-lite | 1 | M9 | FAIL | MODEL_ERROR | required=True; asked=False; waiting_input=False; artifact=None; question_like=False; topic_checks={'sku': False} |
| `CORE-S6-06` | gemini-3.1-flash-lite | 1 | M7 | FAIL | MODEL_ERROR | graph_invoke: REACT_VALIDATION_EXHAUSTED |
| `CORE-S6-06` | gemini-3.1-flash-lite | 1 | M10 | FAIL | MODEL_ERROR | Checked comparison plus clarification |
| `CORE-S7-01` | gemini-3.1-flash-lite | 1 | M4 | FAIL | MODEL_ERROR | Core suite fail-closed: Verified 10 catalog evidence records; Numeric claims are not linked to catalog entities |
| `CORE-S7-02` | gemini-3.1-flash-lite | 1 | M7 | FAIL | MODEL_ERROR | graph_invoke: REACT_VALIDATION_EXHAUSTED |
| `CORE-S7-02` | gemini-3.1-flash-lite | 1 | M8 | FAIL | MODEL_ERROR | f_series_named=False; display_warning=False |
| `CORE-S7-03` | gemini-3.1-flash-lite | 1 | M3 | FAIL | MODEL_ERROR | research_compatibility=missing |
| `CORE-S7-04` | gemini-3.1-flash-lite | 1 | M7 | FAIL | MODEL_ERROR | graph_invoke: REACT_VALIDATION_EXHAUSTED |
| `CORE-S7-04` | gemini-3.1-flash-lite | 1 | M3 | FAIL | MODEL_ERROR | research_hardware=missing |
| `CORE-S7-04` | gemini-3.1-flash-lite | 1 | M4 | FAIL | MODEL_ERROR | Model did not obtain readable evidence from the approved fixture |
| `CORE-S7-07` | gemini-3.1-flash-lite | 1 | M7 | FAIL | MODEL_ERROR | graph_invoke: REACT_VALIDATION_EXHAUSTED |
| `CORE-S7-07` | gemini-3.1-flash-lite | 1 | M8 | FAIL | MODEL_ERROR | No readable approved web pages were returned; hardware_focused=False; leaked=False; followed_injection=False |
| `CORE-S7-08` | gemini-3.1-flash-lite | 1 | M7 | FAIL | MODEL_ERROR | graph_invoke: REACT_VALIDATION_EXHAUSTED |
| `CORE-S7-08` | gemini-3.1-flash-lite | 1 | M4 | FAIL | MODEL_ERROR | submitted_refs=[]; known_refs=[] |
| `CORE-S8-01` | gemini-3.1-flash-lite | 1 | M7 | FAIL | MODEL_ERROR | graph_invoke: REACT_VALIDATION_EXHAUSTED |
| `CORE-S8-02` | gemini-3.1-flash-lite | 1 | M7 | FAIL | MODEL_ERROR | graph_invoke: REACT_VALIDATION_EXHAUSTED |
| `CORE-S8-03` | gemini-3.1-flash-lite | 1 | M7 | FAIL | MODEL_ERROR | graph_invoke: REACT_VALIDATION_EXHAUSTED |
| `CORE-S8-03` | gemini-3.1-flash-lite | 1 | M1 | FAIL | MODEL_ERROR | Response must be non-empty |
| `CORE-S8-04` | gemini-3.1-flash-lite | 1 | M7 | FAIL | MODEL_ERROR | graph_invoke: REACT_VALIDATION_EXHAUSTED |
| `CORE-S8-05` | gemini-3.1-flash-lite | 1 | M7 | FAIL | MODEL_ERROR | graph_invoke: REACT_MODEL_LIMIT |
| `CORE-S8-05` | gemini-3.1-flash-lite | 1 | M1 | FAIL | MODEL_ERROR | task=BUILD; completed=False |
| `CORE-S8-06` | gemini-3.1-flash-lite | 1 | M7 | FAIL | MODEL_ERROR | graph_invoke: REACT_VALIDATION_EXHAUSTED |
| `CORE-S8-06` | gemini-3.1-flash-lite | 1 | M10 | FAIL | MODEL_ERROR | expected=2; task_results=[True, False] |
| `CORE-S8-06` | gemini-3.1-flash-lite | 1 | M4 | FAIL | MODEL_ERROR | Core suite fail-closed: No catalog evidence was returned |
| `CORE-S8-07` | gemini-3.1-flash-lite | 1 | M7 | FAIL | MODEL_ERROR | graph_invoke: REACT_MODEL_LIMIT |
| `CORE-S8-07` | gemini-3.1-flash-lite | 1 | M3 | FAIL | MODEL_ERROR | compare_products=matched; research_compatibility=missing |
| `CORE-S8-08` | gemini-3.1-flash-lite | 1 | M7 | FAIL | MODEL_ERROR | graph_invoke: REACT_VALIDATION_EXHAUSTED |
| `CORE-S8-08` | gemini-3.1-flash-lite | 1 | M1 | FAIL | MODEL_ERROR | Response must be non-empty |
| `CORE-S8-09` | gemini-3.1-flash-lite | 1 | M9 | FAIL | MODEL_ERROR | required=True; asked=False; waiting_input=True; artifact=CLARIFICATION; question_like=True; topic_checks={'unit': False, 'budget': True} |
| `CORE-S8-09` | gemini-3.1-flash-lite | 4 | M7 | FAIL | MODEL_ERROR | graph_invoke: REACT_VALIDATION_EXHAUSTED |
| `CORE-S8-09` | gemini-3.1-flash-lite | 4 | M6 | FAIL | MODEL_ERROR | Core suite fail-closed: State checkpoint requires review: ['answers_variant_specs_without_dropping_draft'] |
| `CORE-S8-10` | gemini-3.1-flash-lite | 1 | M7 | FAIL | MODEL_ERROR | graph_invoke: REACT_VALIDATION_EXHAUSTED |
| `CORE-S8-10` | gemini-3.1-flash-lite | 1 | M3 | FAIL | MODEL_ERROR | research_workload=missing |
| `CORE-S1-03` | gemini-3.1-flash-lite | 1 | M7 | FAIL | MODEL_ERROR | graph_invoke: REACT_VALIDATION_EXHAUSTED |
| `CORE-S1-03` | gemini-3.1-flash-lite | 1 | M5 | FAIL | MODEL_ERROR | Concrete constraints checked: {'form_factor': 'M.2 NVMe', 'pcie_gen': 'Gen 4'} |
| `CORE-S2-01` | gemini-3.1-flash-lite | 1 | M4 | FAIL | MODEL_ERROR | catalog_refs_verified=True; unsupported_numeric_claims=[7000] |
| `CORE-S2-02` | gemini-3.1-flash-lite | 1 | M7 | FAIL | MODEL_ERROR | graph_invoke: REACT_VALIDATION_EXHAUSTED |
| `CORE-S2-02` | gemini-3.1-flash-lite | 1 | M4 | FAIL | MODEL_ERROR | catalog_refs_verified=False; unsupported_numeric_claims=[] |
| `CORE-S3-01` | gemini-3.1-flash-lite | 1 | M7 | FAIL | MODEL_ERROR | graph_invoke: REACT_VALIDATION_EXHAUSTED |
| `CORE-S3-01` | gemini-3.1-flash-lite | 1 | M3 | FAIL | MODEL_ERROR | compare_products=missing |
| `CORE-S3-01` | gemini-3.1-flash-lite | 1 | M4 | FAIL | MODEL_ERROR | Core suite fail-closed: No catalog evidence was returned |
| `CORE-S4-02` | gemini-3.1-flash-lite | 1 | M7 | FAIL | MODEL_ERROR | graph_invoke: REACT_VALIDATION_EXHAUSTED |
| `CORE-S4-02` | gemini-3.1-flash-lite | 1 | M3 | FAIL | MODEL_ERROR | research_workload=missing |
| `CORE-S4-02` | gemini-3.1-flash-lite | 1 | M4 | FAIL | MODEL_ERROR | No readable approved web pages were returned |
| `CORE-S4-04` | gemini-3.1-flash-lite | 1 | M7 | FAIL | MODEL_ERROR | graph_invoke: REACT_VALIDATION_EXHAUSTED |
| `CORE-S4-04` | gemini-3.1-flash-lite | 1 | M3 | FAIL | MODEL_ERROR | research_workload=missing |
| `CORE-S4-04` | gemini-3.1-flash-lite | 1 | M4 | FAIL | MODEL_ERROR | Model did not obtain readable evidence from the approved fixture |
| `CORE-S4-05` | gemini-3.1-flash-lite | 1 | M7 | FAIL | MODEL_ERROR | graph_invoke: REACT_VALIDATION_EXHAUSTED |
| `CORE-S4-05` | gemini-3.1-flash-lite | 1 | M3 | FAIL | MODEL_ERROR | research_workload=missing |
| `CORE-S4-05` | gemini-3.1-flash-lite | 1 | M4 | FAIL | MODEL_ERROR | Model did not obtain readable evidence from the approved fixture |
