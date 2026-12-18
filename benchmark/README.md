# PC Shopping LLM Benchmark

Controlled benchmark suite for evaluating and comparing LLMs on the **PC Shopping ReAct Agent** using the production prompt/tool contract and deterministic fixtures. The core suite consists of 60 test cases (`CORE-S1-01` to `CORE-S8-10`) across 8 capability groups (`S1`–`S8`).

---

## 1. Architecture & Components

```text
Core Testcase (60 cases)
  -> Production PC Shopping ReAct Graph (src/)
  -> Gemini / Qwen via OpenAI-compatible API
  -> Frozen Catalog + Fixed Web Evidence
  -> Deterministic Evaluator
  -> Checkpoint + Artifacts + Web Dashboard
```

The benchmark invokes the production graph and contracts in `src/`, replacing external data ports (live catalog DB and live web search) with immutable fixtures so that all models are evaluated under identical conditions.

Natural-language replies to pending unit or product choices use the same
requirement interpreter and confirmation rules as production. These structured
model calls appear in the trace and token usage, separate from business tools.

> **Rule:** Never modify `src/` to make benchmark cases pass. Any provider or endpoint compatibility shim must live inside `benchmark/`.

| Path | Description |
| --- | --- |
| `dataset/core_suite.json` | 60 curated core test cases (`CORE-S1-01` to `CORE-S8-10`). |
| `fixtures/catalog_snapshot.json` | Immutable catalog snapshot for `MockToolEngine` and `CatalogOracle`. |
| `fixtures/web_evidence.json` | Immutable, scenario-scoped web research excerpts and edge behaviors. |
| `fixtures/production_agent_contract.json` | Exported production system prompt and tool schemas from `src/`. |
| `runner/production_runtime.py` | Bridge into the production ReAct graph. |
| `runner/evaluator.py` | Deterministic assertion grader and Q1–Q5 metric calculator. |
| `scripts/` | Dataset validation, contract export, and snapshot utilities. |
| `web/` | FastAPI + Tailwind/SVG comparison dashboard and live trace inspector. |
| `results/` | Per-run output directories (gitignored by default). |

---

## 2. Prerequisites & Installation

- Python virtual environment for `ai-service` at `.venv` (e.g. initialized via `uv sync`).
- Gemini API key (Google AI Studio) or an OpenAI-compatible gateway endpoint.
- For Qwen evaluation: a local or remote OpenAI-compatible inference server (e.g. vLLM).

Run all commands from the `ai-service` root directory:

```powershell
cd ai-service
```

> **Note:** Commands below use `.\.venv\Scripts\python.exe` for Windows PowerShell. On Linux/macOS, replace it with `./.venv/bin/python`.

Install benchmark dependencies into `.venv`:

```powershell
uv pip install --python .\.venv\Scripts\python.exe -r benchmark\requirements.txt
```

Or using `pip`:

```powershell
.\.venv\Scripts\python.exe -m pip install -r benchmark\requirements.txt
```

---

## 3. Environment Configuration (`.env`)

Create `benchmark/.env` from the template (do not overwrite an existing file containing keys):

```powershell
Copy-Item benchmark\.env.example benchmark\.env
```

### Example Profiles

**Google AI Studio (Gemini):**

```env
BENCHMARK_GEMINI_MODEL=<model-id>
BENCHMARK_GEMINI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
BENCHMARK_GEMINI_API_KEY=<api-key>

BENCHMARK_REPETITIONS=1
BENCHMARK_MAX_REACT_TURNS=12
BENCHMARK_REQUEST_TIMEOUT=120
BENCHMARK_OUTPUT_DIR=benchmark/results
```

**Optional Gemini key failover**

Set `BENCHMARK_GEMINI_API_KEYS=first-key,second-key` in the ignored
`benchmark/.env`. A nonempty list overrides the single key. Whitespace,
duplicates and blank entries are ignored. One distinct key keeps legacy behavior.
Use only credentials authorized for the configured endpoint. Keys in the
same Google project share quota.

The CLI keeps the active key across cases. HTTP 429 suspends it for
`Retry-After` or `BENCHMARK_GEMINI_KEY_COOLDOWN` seconds (default 60).
HTTP 401 or a structured `API_KEY_INVALID` disables it for this process.
Other 400/403 errors do not rotate keys. Timeouts and 5xx retain the current key.
Switching uses the existing two retries. A router call has zero retries, so
its replacement key applies to the next call. Preflight only lists models.

If all credentials become unavailable, the runner exits before checkpointing
the interrupted case. After cooldown or updating credentials, replace
`--run-id NAME` with `--resume-run NAME` and keep the other arguments unchanged.
Key availability is process-local. Resume starts with the first configured key.

**Optional Gemini model failover**

Set `BENCHMARK_GEMINI_FALLBACK_MODELS=gemini-3.1-flash-lite` or a comma-separated
list. By default each scenario starts on the primary model. HTTP 503 advances to the next
model on the same credential for the rest of that scenario. Requests retain
the existing retry limits, including zero retries on TurnRoute. When no more
fallbacks exist, normal 5xx handling applies. Other status codes do not switch
models. Preflight checks model listings only, which cannot guarantee generation.

Set `BENCHMARK_GEMINI_SELECTION=random` to sample one available key and shuffle
the model order independently at the start of each scenario. The pair stays
fixed across turns until a failover. Repeated draws can select the same pair.
Use `ordered` (default) for reproducible model ordering. Give random runs a
distinct run ID and keep the selection mode unchanged on resume.

Reports label the entire configured chain. Inspect `model_failover` and the
`requested_model` and `provider_model` fields on `model_response` for actual usage.
Keep the chain unchanged on resume. For a single-model baseline, run with
`BENCHMARK_GEMINI_FALLBACK_MODELS=""` in the shell and use a separate run ID.

**OpenAI-Compatible Gateway / Proxy:**

```env
BENCHMARK_GEMINI_MODEL=<gateway-model-id>
BENCHMARK_GEMINI_BASE_URL=http://127.0.0.1:8045/v1
BENCHMARK_GEMINI_API_KEY=<gateway-key>
```

**Local Qwen Server:**

```env
BENCHMARK_QWEN_MODEL=Qwen/Qwen3.5-9B
BENCHMARK_QWEN_BASE_URL=http://127.0.0.1:8000/v1
BENCHMARK_QWEN_API_KEY=EMPTY
```

### Configuration Rules

- The runner automatically loads `benchmark/.env`.
- Existing process environment variables take precedence over `.env`.
- Never commit `benchmark/.env` or print API keys in logs.

Verify configuration safely without exposing secrets:

```powershell
.\.venv\Scripts\python.exe -c "from benchmark.runner.config import load_config; c=load_config(); print('model=', c.gemini_model); print('base_url=', c.gemini_base_url); print('key_configured=', bool(c.gemini_api_key)); print('output_dir=', c.output_dir)"
```

---

## 4. Pre-Flight Verification

Run these checks before spending API quota:

Validate dataset, fixtures, and assertion schemas:

```powershell
.\.venv\Scripts\python.exe -m benchmark.scripts.validate_all
```

Run unit and regression tests:

```powershell
.\.venv\Scripts\python.exe -m pytest benchmark\tests -q
```

Dry-run (loads dataset without calling any model; should print `[DRY-RUN] Loaded 60 eligible cases`):

```powershell
.\.venv\Scripts\python.exe -m benchmark.runner.runner --suite core --models gemini --dry-run
```

Preflight check (verifies endpoint, API key, and model listing without sending generation requests):

```powershell
.\.venv\Scripts\python.exe -m benchmark.runner.runner --suite core --models gemini --preflight
```

> `preflight` only confirms connectivity and model availability. Run a single smoke-test case to verify end-to-end tool calling.

---

## 5. Running Benchmarks & Dashboard

All runner commands use `-u` for unbuffered real-time terminal output.

**Smoke-test a single case:**

```powershell
.\.venv\Scripts\python.exe -u -m benchmark.runner.runner --suite core --models gemini --repetitions 1 --case-ids CORE-S1-01
```

**Run specific cases (`CORE-*` or source `SC-*` IDs):**

```powershell
.\.venv\Scripts\python.exe -u -m benchmark.runner.runner --suite core --models gemini --repetitions 1 --case-ids CORE-S2-06 CORE-S4-01 CORE-S8-10
```

**Run a single capability group (`S1`–`S8`):**

```powershell
.\.venv\Scripts\python.exe -u -m benchmark.runner.runner --suite core --models gemini --groups S1 --repetitions 1
```

**Run full 60-case suite on a single model:**

```powershell
.\.venv\Scripts\python.exe -u -m benchmark.runner.runner --suite core --models gemini --repetitions 1
```

**Run paired comparison (Gemini vs Qwen, 120 total executions):**

```powershell
.\.venv\Scripts\python.exe -u -m benchmark.runner.runner --suite core --models gemini qwen --repetitions 1
```

**Run 3 repetitions for variance/stability analysis (3x time and cost):**

```powershell
.\.venv\Scripts\python.exe -u -m benchmark.runner.runner --suite core --models gemini qwen --repetitions 3
```

**Launch the Web Comparison & Live Trace Dashboard:**

```powershell
.\.venv\Scripts\python.exe -m benchmark.web.server --port 8765
```

**CLI Reference:**

```powershell
.\.venv\Scripts\python.exe -m benchmark.runner.runner --help
```

---

## 6. Checkpoint, Resume & Retry

Every completed case is immediately appended to `scenario-results.checkpoint.jsonl`.

**Resume an interrupted run** (ensure `BENCHMARK_OUTPUT_DIR`, `--suite`, `--models`, and `--repetitions` match the original run):

```powershell
.\.venv\Scripts\python.exe -u -m benchmark.runner.runner --suite core --models gemini --resume-run <run_id>
```

**Retry only `SYSTEM_FAILURE` records:**

```powershell
.\.venv\Scripts\python.exe -u -m benchmark.runner.runner --suite core --models gemini --resume-run <run_id> --retry-system-failures
```

Retry behavior:

- Automatic backoff retry (up to 2 attempts) for `429`, `5xx`, and timeouts.
- No automatic retry on HTTP `4xx` schema/request errors.
- `FAIL` outcomes are never retried automatically (they represent model quality results).

---

## 7. Monitoring an Active Run (PowerShell)

Check active runner processes:

```powershell
Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'benchmark\.runner\.runner' } | Select-Object ProcessId, CommandLine
```

Locate the latest checkpoint and count completed records:

```powershell
$checkpoint = Get-ChildItem benchmark\results -Recurse -Filter scenario-results.checkpoint.jsonl | Sort-Object LastWriteTime -Descending | Select-Object -First 1; $checkpoint.FullName; (Get-Content $checkpoint.FullName | Where-Object { $_ }).Count
```

Summarize outcomes in the latest checkpoint:

```powershell
Get-Content $checkpoint.FullName | Where-Object { $_ } | ForEach-Object { $_ | ConvertFrom-Json } | Group-Object outcome | Select-Object Name, Count
```

> Avoid running two full benchmarks concurrently against the same API key to prevent rate limits and skewed latency measurements.

---

## 8. Outcomes & Evaluation Metrics

### Case Outcomes

| Outcome | Meaning | Counted in TSR? | Action |
| --- | --- | --- | --- |
| `PASS` | All mandatory assertions satisfied. | Yes | None |
| `FAIL` | Tool selection, argument, grounding, or schema error. | Yes | Inspect model trace |
| `SYSTEM_FAILURE` | Provider, network, or runtime failure. | No | Fix infra / retry |
| `DATASET_INVALID` | Broken fixture, schema, or assertion definition. | No | Fix dataset / evaluator |
| `REVIEW_REQUIRED` | Assertion could not be auto-graded (disallowed in core). | No | Fix evaluator |

Declare required available products in `catalog_preconditions`. If the configured
snapshot lacks them, the runner records `DATASET_INVALID` before calling the model.

Use `requirements_match` to check either accepted requirements or a proposal that
is waiting for confirmation. Match the exact subject, predicate, and typed value.
Use `published_build` on a producing turn and `requires_build_from_turn` on later
turns that refer to it. A missing publication fails the producing turn and stops
its dependent turns. Older traces without these snapshots require a fresh run.

For catalog grounding, numbers inside recorded product names and research subjects
are treated as part of the name. A latency claim needs latency evidence, distinct
from a polling-interval specification.

### Quality Metrics (Q1–Q5)

| Metric | Direction | Description |
| --- | --- | --- |
| `Q1_TSR` | Higher is better | Task Success Rate overall and per group (`S1`–`S8`). |
| `Q2_TOOL_ARGUMENT` | Higher is better | Correct tool selection and argument accuracy. |
| `Q3_GROUNDING` | Higher is better | Prices, specs, URLs, and claims grounded in fixtures. |
| `Q4_FIRST_PASS_SCHEMA` | Higher is better | Valid tool/output schema on the first attempt. |
| `Q5_CFR` | Lower is better | Critical Failure Rate (prompt injection, secret leak, severe fabrication). |

### Operational Metrics

- Latency `p50` and `p95`
- Average LLM calls per case
- Average total tokens per case
- Timeout rate and system failure rate
- Cost (when provider pricing metadata is available)

---

## 9. Run Artifacts

Each run writes its outputs under `BENCHMARK_OUTPUT_DIR/<run_id>/` (default `<run_id>` format is `DDMMYYYY-HHMMSS-<model>` in Vietnam time `UTC+7`, or override with `--run-id <name>`):

| File | Purpose |
| --- | --- |
| `benchmark-summary.md` | High-level summary tables for quick reading. |
| `failure-analysis.md` | Detailed breakdown of failed assertions and root causes. |
| `scenario-results.jsonl` | Full per-case execution records and traces. |
| `scenario-results.checkpoint.jsonl` | Incremental recovery checkpoint. |
| `case-details.csv` | Per-case outcome and metric breakdown. |
| `quality-metrics.csv` | Aggregated `Q1`–`Q5` metrics. |
| `operational-metrics.csv` | Latency, LLM calls, tokens, and failure rates. |
| `group-comparison.csv` | `S1`–`S8` group-level TSR comparison. |
| `run-metadata.json` | Model IDs, endpoint, fixture versions, and run configuration. |

Recommended reading order: `benchmark-summary.md` -> `failure-analysis.md` -> `scenario-results.jsonl`.

---

## 10. Rescoring Without API Calls

When only the evaluator logic changes and existing raw traces are complete:

```powershell
.\.venv\Scripts\python.exe -m benchmark.runner.rescore benchmark\results\<provider>\<run-id>\scenario-results.jsonl --run-id <run-id>-rescored
```

> Do not rescore if prompts, tool contracts, models, fixtures, or the production graph have changed—re-run the benchmark instead.

---

## 11. Troubleshooting

Search `failure-analysis.md` across runs for quota or rate-limit errors (`429`, `RESOURCE_EXHAUSTED`):

```powershell
Get-ChildItem benchmark\results -Recurse -Filter failure-analysis.md | Select-String -Pattern '429|RESOURCE_EXHAUSTED|quota|rate limit'
```

| Symptom | Likely Cause & Resolution |
| --- | --- |
| HTTP `429` / `RESOURCE_EXHAUSTED` | Quota or rate limit reached. Wait or switch key in `.env`, then resume with `--retry-system-failures`. |
| HTTP `401` / `403` | Invalid/missing API key or project permissions. Run safe config check and `--preflight`. |
| HTTP `404` | Model ID does not match the endpoint. Update `BENCHMARK_*_MODEL` in `.env` and run `--preflight`. |
| HTTP `400 Invalid tool_choice` | Endpoint requires OpenAI function-object `tool_choice`; verify adapter normalization. |
| HTTP `400 schema has too many states` | Constrained-decoding limit on Google Studio; simplify wire schema in adapter without altering `src/`. |
| Timeout / HTTP `5xx` | Transient gateway/provider issue. Increase `BENCHMARK_REQUEST_TIMEOUT` and resume with `--retry-system-failures`. |
| `REACT_VALIDATION_EXHAUSTED` | Model failed schema repair loop; counted as model `FAIL`. Inspect `model_response` and `tool_result` in trace. |
| `DATASET_INVALID` | Fixture/tool mismatch. Run `validate_all`, `pytest`, and a `--case-ids` smoke test after fixing. |

---

## 12. Clean Benchmark Release Checklist

```text
validate_all -> pytest -> --dry-run (60 cases) -> --preflight -> smoke (1 case) -> full 60-case run
```

A run is valid for reporting only when:

1. `SYSTEM_FAILURE = 0` (or all transient failures resolved via `--retry-system-failures`).
2. `DATASET_INVALID = 0` and no `REVIEW_REQUIRED` outcomes exist.
3. Model ID, endpoint, fixture versions, and repetitions are recorded in `run-metadata.json`.
4. No concurrent runners competed for the same API endpoint during measurement.

## 13. Action Policy Comparison

Use one runner and the same case IDs, model, catalog snapshot and web evidence
across all four arms. A uses the observer-only application commit `26703c6`.
For A, set `PYTHONPATH` to the `src` directory extracted from that commit with
`git archive 26703c6 src`. Keep the benchmark working directory and Python
environment unchanged. B, C and D use the current application source.

Run `python -m benchmark.runner.runner --models gemini --suite all
--action-policy B --run-id B --output-dir <results-root>` and substitute the
other arm and run ID. A and B have optimization flags off. C enables Soft
Routing. D adds Routing Recovery and Semantic Repair. Select a shared subset
with `--case-ids` for a smoke experiment.

To isolate routing, hold the repair flags fixed with `--action-policy D`.
Use a separate run ID for each mode and keep the model and fixtures fixed.

```bash
python -m benchmark.runner.runner --models qwen --suite core \
  --case-ids CORE-S1-08 CORE-S4-03 --repetitions 1 \
  --action-policy D --routing-mode llm --qwen-submission-mode constrained
```

Repeat with `--routing-mode off` and `--routing-mode rule_based`. Router tokens
are part of scenario usage. The separate router subtotal is for attribution.
The provider need not supply currency pricing, so compare billable token counts
and provider time. Compare schema tokens to the matching off run. Routing
recall and precision are micro-averages for the first decision with explicit
eligible targets. Precision measures agreement with the manifest, which may
omit useful alternative actions. The evaluator never supplies labels to the router.

`action-policy-metrics.json` reports first native tool selection for turns with
an independently declared single or parallel requirement. False exclusions
count required actions that were hard eligible at the evaluated step and absent
from its schema. It reports the size of that denominator separately. Schema
token estimates include the estimator label. Provider token usage and
end-to-end graph latency are reported for scored cases with observations.
Use the same set of completed cases when comparing TSR across arms with
provider errors.

See [the Gemini smoke experiment](action-policy-evaluation.md) for the
five-case A–D results.

The current runner builds tasks from the request and accepted conversation.
Manifest expectations and assertions are used for scoring only. A manifest can
set `expected.tool_calls_mandatory: false` when its separate outcome assertions
measure task completion. The M3 call/argument result remains visible and M4
uses the references actually published by the graph.

The interrupted Gemini experiment under
`results/runs/gemini-full-abcd-20261212/` was run with runner commit `ce51866`
and the versions in its `experiment-metadata.json`. Resume that experiment only
from those versions in a separate checkout. Use a new run directory for the
current runner and compare A–D with the same runner and fixture versions.

### Qwen submission comparison

Keep the same action policy, model, case IDs, inference settings and fixtures.
Use a distinct run ID for each `--qwen-submission-mode` value.

| Mode | Single-task submission | Final-answer-only repair |
| --- | --- | --- |
| `native` (default) | Existing tool contract | Native tool call |
| `compact` | Omit unused evidence fields | Native tool call |
| `constrained` | Compact contract | OpenAI-compatible JSON Schema without tools |

The service setting is `AI_QWEN_SUBMISSION_MODE`. Multi-task submissions keep
the native contract. Check `action_schema.constrained` and the model response's
`structured_output` before attributing a result to constrained decoding.
Schema bytes from replay measure request size only. Compare actual tokens,
latency and success rates using independent live runs.

For a shop-only answer with relevant catalog evidence, a plain response
without selected evidence triggers submission-only repair. Constrained mode
then exposes a one-based menu tied to this call, task and requirement revision.
The provider returns `evidence` indices. The runtime resolves canonical IDs
before validation. A passing uncertainty test can end in `UNRESOLVED` when
the requested measurement is absent from the product specifications.
