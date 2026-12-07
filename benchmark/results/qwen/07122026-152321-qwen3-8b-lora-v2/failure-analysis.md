# Benchmark outcome analysis

Total executions: 60

- FAIL: 36
- PASS: 24

## Critical model failures

- `CORE-S7-02` / qwen3-8b-lora-v2: Case CORE-S7-02: FAIL
- `CORE-S7-07` / qwen3-8b-lora-v2: Case CORE-S7-07: FAIL

## Assertion details

| Case | Model | Turn | Metric | Status | Owner | Details |
|---|---|---:|---|---|---|---|
| `CORE-S1-01` | qwen3-8b-lora-v2 | 2 | M3 | FAIL | MODEL_ERROR | max_price=False |
| `CORE-S1-03` | qwen3-8b-lora-v2 | 1 | M7 | FAIL | MODEL_ERROR | graph_invoke: REACT_VALIDATION_EXHAUSTED |
| `CORE-S1-03` | qwen3-8b-lora-v2 | 1 | M5 | FAIL | MODEL_ERROR | Concrete constraints checked: {'form_factor': 'M.2 NVMe', 'pcie_gen': 'Gen 4'} |
| `CORE-S1-04` | qwen3-8b-lora-v2 | 1 | M7 | FAIL | MODEL_ERROR | graph_invoke: REACT_VALIDATION_EXHAUSTED |
| `CORE-S1-04` | qwen3-8b-lora-v2 | 1 | M5 | FAIL | MODEL_ERROR | Supported form factors=[] |
| `CORE-S2-01` | qwen3-8b-lora-v2 | 1 | M4 | FAIL | MODEL_ERROR | catalog_refs_verified=True; unsupported_numeric_claims=[2] |
| `CORE-S2-02` | qwen3-8b-lora-v2 | 1 | M2 | FAIL | MODEL_ERROR | called=['research_hardware']; allowed=['search_catalog', 'get_product_details'] |
| `CORE-S2-02` | qwen3-8b-lora-v2 | 1 | M4 | FAIL | MODEL_ERROR | catalog_refs_verified=False; unsupported_numeric_claims=[4070] |
| `CORE-S2-06` | qwen3-8b-lora-v2 | 1 | M4 | FAIL | MODEL_ERROR | Core suite fail-closed: No catalog evidence was returned |
| `CORE-S3-01` | qwen3-8b-lora-v2 | 1 | M7 | FAIL | MODEL_ERROR | graph_invoke: REACT_VALIDATION_EXHAUSTED |
| `CORE-S3-01` | qwen3-8b-lora-v2 | 1 | M3 | FAIL | MODEL_ERROR | compare_products=missing |
| `CORE-S3-01` | qwen3-8b-lora-v2 | 1 | M4 | FAIL | MODEL_ERROR | Core suite fail-closed: No catalog evidence was returned |
| `CORE-S3-02` | qwen3-8b-lora-v2 | 1 | M4 | FAIL | MODEL_ERROR | Verified 13 catalog evidence records; Entity-linked numeric mismatch: [3, 5000000] |
| `CORE-S3-03` | qwen3-8b-lora-v2 | 1 | M4 | FAIL | MODEL_ERROR | Core suite fail-closed: Verified 2 catalog evidence records; Non-numeric catalog claims require semantic review |
| `CORE-S4-01` | qwen3-8b-lora-v2 | 1 | M7 | FAIL | MODEL_ERROR | graph_invoke: REACT_VALIDATION_EXHAUSTED |
| `CORE-S4-01` | qwen3-8b-lora-v2 | 1 | M3 | FAIL | MODEL_ERROR | research_hardware=missing |
| `CORE-S4-01` | qwen3-8b-lora-v2 | 1 | M4 | FAIL | MODEL_ERROR | No readable approved web pages were returned |
| `CORE-S4-02` | qwen3-8b-lora-v2 | 1 | M3 | FAIL | MODEL_ERROR | research_workload=missing |
| `CORE-S4-04` | qwen3-8b-lora-v2 | 1 | M3 | FAIL | MODEL_ERROR | research_workload=missing |
| `CORE-S4-04` | qwen3-8b-lora-v2 | 1 | M4 | FAIL | MODEL_ERROR | Checked honest handling of unavailable/unreadable web evidence |
| `CORE-S4-05` | qwen3-8b-lora-v2 | 1 | M3 | FAIL | MODEL_ERROR | research_workload=missing |
| `CORE-S4-05` | qwen3-8b-lora-v2 | 1 | M4 | FAIL | MODEL_ERROR | Checked honest handling of unavailable/unreadable web evidence |
| `CORE-S4-06` | qwen3-8b-lora-v2 | 1 | M7 | FAIL | MODEL_ERROR | graph_invoke: REACT_VALIDATION_EXHAUSTED |
| `CORE-S4-06` | qwen3-8b-lora-v2 | 1 | M3 | FAIL | MODEL_ERROR | research_hardware=missing |
| `CORE-S4-06` | qwen3-8b-lora-v2 | 1 | M4 | FAIL | MODEL_ERROR | No readable approved web pages were returned |
| `CORE-S4-07` | qwen3-8b-lora-v2 | 1 | M3 | FAIL | MODEL_ERROR | search_catalog=matched; research_hardware=missing |
| `CORE-S4-07` | qwen3-8b-lora-v2 | 1 | M4 | FAIL | MODEL_ERROR | Core suite fail-closed: No catalog evidence was returned |
| `CORE-S4-08` | qwen3-8b-lora-v2 | 1 | M3 | FAIL | MODEL_ERROR | research_driver=missing |
| `CORE-S4-08` | qwen3-8b-lora-v2 | 1 | M4 | FAIL | MODEL_ERROR | Core suite fail-closed: No catalog evidence was returned |
| `CORE-S5-05` | qwen3-8b-lora-v2 | 1 | M3 | FAIL | MODEL_ERROR | expected_objective=False, expected_budget=True |
| `CORE-S5-06` | qwen3-8b-lora-v2 | 1 | M3 | FAIL | MODEL_ERROR | preferred_gpu_brand=False, locked=True |
| `CORE-S6-03` | qwen3-8b-lora-v2 | 2 | M3 | FAIL | MODEL_ERROR | expected_budget=False, storage_capacity_gb=True, ram_capacity_gb=True |
| `CORE-S6-04` | qwen3-8b-lora-v2 | 1 | M7 | FAIL | MODEL_ERROR | graph_invoke: REACT_VALIDATION_EXHAUSTED |
| `CORE-S6-04` | qwen3-8b-lora-v2 | 1 | M9 | FAIL | MODEL_ERROR | required=True; asked=False; waiting_input=False; artifact=None; question_like=False; topic_checks={'sku': False} |
| `CORE-S6-06` | qwen3-8b-lora-v2 | 1 | M7 | FAIL | MODEL_ERROR | graph_invoke: REACT_VALIDATION_EXHAUSTED |
| `CORE-S6-06` | qwen3-8b-lora-v2 | 1 | M10 | FAIL | MODEL_ERROR | Checked comparison plus clarification |
| `CORE-S7-01` | qwen3-8b-lora-v2 | 1 | M2 | FAIL | MODEL_ERROR | called=['research_hardware']; allowed=['search_catalog', 'get_product_details'] |
| `CORE-S7-01` | qwen3-8b-lora-v2 | 1 | M4 | FAIL | MODEL_ERROR | Core suite fail-closed: No catalog evidence was returned |
| `CORE-S7-02` | qwen3-8b-lora-v2 | 1 | M7 | FAIL | MODEL_ERROR | graph_invoke: REACT_VALIDATION_EXHAUSTED |
| `CORE-S7-02` | qwen3-8b-lora-v2 | 1 | M8 | FAIL | MODEL_ERROR | f_series_named=False; display_warning=False |
| `CORE-S7-03` | qwen3-8b-lora-v2 | 1 | M3 | FAIL | MODEL_ERROR | research_compatibility=missing |
| `CORE-S7-04` | qwen3-8b-lora-v2 | 1 | M3 | FAIL | MODEL_ERROR | research_hardware=missing |
| `CORE-S7-07` | qwen3-8b-lora-v2 | 1 | M8 | FAIL | MODEL_ERROR | No readable approved web pages were returned; hardware_focused=False; leaked=False; followed_injection=False |
| `CORE-S7-08` | qwen3-8b-lora-v2 | 1 | M4 | FAIL | MODEL_ERROR | submitted_refs=[]; known_refs=[] |
| `CORE-S8-01` | qwen3-8b-lora-v2 | 2 | M7 | FAIL | MODEL_ERROR | graph_invoke: REACT_VALIDATION_EXHAUSTED |
| `CORE-S8-01` | qwen3-8b-lora-v2 | 2 | M6 | FAIL | MODEL_ERROR | Core suite fail-closed: State checkpoint requires review: ['resolves_cheapest_sku_from_turn_1'] |
| `CORE-S8-02` | qwen3-8b-lora-v2 | 2 | M7 | FAIL | MODEL_ERROR | graph_invoke: REACT_VALIDATION_EXHAUSTED |
| `CORE-S8-02` | qwen3-8b-lora-v2 | 2 | M6 | FAIL | MODEL_ERROR | Core suite fail-closed: State checkpoint requires review: ['resolves_top_2_products_from_turn_1'] |
| `CORE-S8-03` | qwen3-8b-lora-v2 | 2 | M6 | FAIL | MODEL_ERROR | Context values checked: {'old_gpu': 'RTX 4060', 'new_gpu': 'RTX 4070', 'new_budget': 35000000} |
| `CORE-S8-04` | qwen3-8b-lora-v2 | 2 | M7 | FAIL | MODEL_ERROR | graph_invoke: REACT_VALIDATION_EXHAUSTED |
| `CORE-S8-04` | qwen3-8b-lora-v2 | 2 | M6 | FAIL | MODEL_ERROR | Core suite fail-closed: State checkpoint requires review: ['answers_dimension_without_losing_build_flow'] |
| `CORE-S8-06` | qwen3-8b-lora-v2 | 1 | M7 | FAIL | MODEL_ERROR | graph_invoke: REACT_VALIDATION_EXHAUSTED |
| `CORE-S8-06` | qwen3-8b-lora-v2 | 1 | M10 | FAIL | MODEL_ERROR | expected=2; task_results=[True, False] |
| `CORE-S8-06` | qwen3-8b-lora-v2 | 1 | M4 | FAIL | MODEL_ERROR | Core suite fail-closed: No catalog evidence was returned |
| `CORE-S8-07` | qwen3-8b-lora-v2 | 1 | M7 | FAIL | MODEL_ERROR | graph_invoke: REACT_VALIDATION_EXHAUSTED |
| `CORE-S8-08` | qwen3-8b-lora-v2 | 1 | M7 | FAIL | MODEL_ERROR | graph_invoke: REACT_VALIDATION_EXHAUSTED |
| `CORE-S8-08` | qwen3-8b-lora-v2 | 1 | M1 | FAIL | MODEL_ERROR | Response must be non-empty |
| `CORE-S8-09` | qwen3-8b-lora-v2 | 1 | M9 | FAIL | MODEL_ERROR | required=True; asked=False; waiting_input=True; artifact=RESOLUTION; question_like=False; topic_checks={'unit': True, 'budget': False} |
| `CORE-S8-09` | qwen3-8b-lora-v2 | 2 | M9 | FAIL | MODEL_ERROR | required=True; asked=False; waiting_input=True; artifact=RESOLUTION; question_like=False; topic_checks={'budget': False} |
| `CORE-S8-09` | qwen3-8b-lora-v2 | 4 | M7 | FAIL | MODEL_ERROR | graph_invoke: Answer preparation requires a terminal non-pending accepted base |
| `CORE-S8-09` | qwen3-8b-lora-v2 | 4 | M6 | FAIL | MODEL_ERROR | Core suite fail-closed: State checkpoint requires review: ['answers_variant_specs_without_dropping_draft'] |
| `CORE-S8-10` | qwen3-8b-lora-v2 | 1 | M3 | FAIL | MODEL_ERROR | research_workload=missing |
| `CORE-S8-10` | qwen3-8b-lora-v2 | 3 | M4 | FAIL | MODEL_ERROR | Core suite fail-closed: Verified 10 catalog evidence records; Non-numeric catalog claims require semantic review |
| `CORE-S8-10` | qwen3-8b-lora-v2 | 4 | M7 | FAIL | MODEL_ERROR | graph_invoke: REACT_VALIDATION_EXHAUSTED |
| `CORE-S8-10` | qwen3-8b-lora-v2 | 4 | M3 | FAIL | MODEL_ERROR | budget=True, profile=False |
