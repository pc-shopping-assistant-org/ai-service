# Chat E2E Tests

`run_live.py` drives the chat UI at `/vi/assistant` with Playwright. It signs in, selects a model through the chat picker, and opens a separate conversation for each case. For every turn, it waits for the saved result for that run and checks that the response appears in the chat.

## Prerequisites

Run the commands below from the `ai-service` directory.

- Install Playwright into the Python environment you use to run the suite. The runner uses the installed Google Chrome browser by default.
- For local runs, start the frontend, backend services, AI service, and Grafana. Configure the selected model's provider in the local AI service. Gemini models use `AI_GEMINI_API_KEY`. If your key is stored as `BENCHMARK_GEMINI_API_KEY` in `benchmark/.env`, pass that value to the AI service as `AI_GEMINI_API_KEY`.
- Use a valid shop account for the target environment. Set `GEARPC_E2E_EMAIL` and `GEARPC_E2E_PASSWORD` in the Git-ignored `benchmark/.env` file. Shell environment variables take precedence, and the runner prompts for any missing value.

```powershell
python -m pip install playwright python-dotenv
```

## Choose an environment

| Mode | Chat website | Grafana and Loki |
| --- | --- | --- |
| `--mode local` (default) | [Local frontend](http://localhost:3000) | [Local Grafana](http://localhost:3300/d/pcshop-ai) |
| `--mode server` | [Deployed GearPC](https://gearpc.lamdx4.duckdns.org) | [Deployed Grafana](https://gearpc-grafana.lamdx4.duckdns.org/d/pcshop-ai) |

Both modes run Playwright from your machine. Server mode signs in to the deployed website, uses its catalog and AI service, and fetches Loki logs from deployed Grafana. Reports are written to your local `benchmark/e2e/results/` directory. Use `--site` or `--grafana` to override an individual URL.

## Select a model

The default is **Gemini 3.1 Flash Lite** (`gemini-3.1-flash-lite`). Use `--list-models` with the chosen mode to see the IDs and labels offered by that site's chat picker. The list depends on the AI service configuration.

```powershell
python -X utf8 benchmark/e2e/run_live.py --mode local --list-models
python -X utf8 benchmark/e2e/run_live.py --mode server --list-models
python -X utf8 benchmark/e2e/run_live.py --case REV-E2E-19 --model gemini-2.5-flash --timeout 150
```

The runner checks the chosen model ID against the live catalog and against the ID sent in each chat request.

## Run the 36 E2E cases

```powershell
python -X utf8 benchmark/e2e/run_live.py --mode local --workers 1 --turn-gap 7 --timeout 150
python -X utf8 benchmark/e2e/run_live.py --mode server --workers 1 --turn-gap 7 --timeout 150
```

[e2e-cases.json](e2e-cases.json) contains 36 multi-turn scenarios with **144 planned user turns**.

| Turns per case | Cases |
| --- | --- |
| 3 | 12 |
| 4 | 12 |
| 5 | 12 |

The suite covers product lookup, comparisons, hardware compatibility, PC builds, changes to a build, and conversation continuity after a page reload. Build requests and unrelated tasks are sent on separate turns. When a case requests proposal confirmation and the button is visible, the runner records the confirmation as an additional action.

Review mode checks product availability directly against the target site's catalog API using the slugs listed in each case. A referenced product must be available and have at least one in-stock variant. The live catalog supplies all product preconditions for this mode.

Use this suite to spot critical execution issues and read the bot's responses in context. Every turn in [e2e-cases.json](e2e-cases.json) has an `expected` note describing what a suitable answer or state change should cover. The runner sends the prompt to the bot and keeps the expectation in the report for manual review. `RECORDED` means the runner captured the conversation.

To run one scenario, add `--case REV-E2E-19` to the command. Repeat `--case` to run several selected scenarios.

### Read the results

Each new review run prints its results path and creates a timestamped folder using the machine's local time.

```text
benchmark/e2e/results/
└── review-2026-12-16_15-30-00-123456/
    ├── report-transcript.md
    └── report.json
```

- `report-transcript.md` shows the user prompt, expected answer or behavior, and actual bot reply for each turn. Use the `traceId` beside each turn to open Grafana in the relevant time window and the attempt's `conversationId` to reopen that chat. The transcript marks IDs that were unavailable. Proposal confirmations have a separate entry and trace.
- `report.json` is the checkpoint and detailed record. It includes planned prompts and expectations, actual turns, attempt history, execution status, errors, IDs, UI text, product cards, build data, and any correlated Loki logs.

See the [Markdown transcript template](report-transcript-template.md) and [JSON report template](report-template.json) for a one-turn example with placeholder IDs.

Both files are updated during the run. If you pass `--output benchmark/e2e/results/review-local.json`, the runner creates a timestamped `review-local-…` folder with `review-local.json` and `review-local-transcript.md` inside it.

| Status | Meaning |
| --- | --- |
| `RECORDED` | The runner captured the planned turns. |
| `ERROR` | A turn failed an execution check, such as a missing reply or a conversation change. |
| `BLOCKED` | A precondition or setup step failed, such as a missing catalog product. |
| `BLOCKED_PROVIDER` | A provider error or timeout interrupted the case. Check the recorded reason. |
| `PENDING` / `PAUSED` | The case was waiting to start or was interrupted when the run paused. |

### Resume after a provider error or interruption

- **Rate limit:** when the API or Grafana exposes a rate limit, the runner pauses the suite and stops sending new turns. Turns already in flight can still be saved.
- **Model unavailable or result timeout:** the runner retries the interrupted case up to twice, after delays of 5 and 15 seconds. Each retry starts from turn 1 in a fresh conversation. If the error persists, the runner pauses and saves the reason.

Run `--resume` with the existing JSON file once the provider is available again.

```powershell
python -X utf8 benchmark/e2e/run_live.py --resume "benchmark/e2e/results/review-2026-12-16_15-30-00-123456/report.json"
```

Resume uses the same results folder, model, website, Grafana host, case selection, and run settings. Pass the report path by itself to reuse the original environment. The runner skips completed cases, restarts unfinished cases from turn 1, and continues with the remaining cases. Earlier attempts stay in the report, including their replies and any recorded conversation and trace IDs. Keep the original case definitions available while resuming. Start a fresh run when changing the environment, model, or case definitions.

## Investigate a case in Grafana

Open the turn's trace link from the transcript. It points to the Grafana host used for the run and includes the trace ID and time window. You can also open the AI Runs dashboard and enter `trace_id` from the JSON report. If the trace ID is missing, use the recorded `run_id` to search Loki and the `conversation_id` to reopen the chat. Use `grafana_error`, when present, to diagnose a failed log lookup. [Local AI Runs](http://localhost:3300/d/pcshop-ai) · [Deployed AI Runs](https://gearpc-grafana.lamdx4.duckdns.org/d/pcshop-ai)
