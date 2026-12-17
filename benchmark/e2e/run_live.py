"""Run long conversations in the deployed assistant and correlate runs with Grafana."""

import argparse
import asyncio
import getpass
import json
import os
import time
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote, urlencode, urlsplit

from dotenv import dotenv_values
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import TimeoutError as PlaywrightTimeout
from playwright.async_api import async_playwright

HERE = Path(__file__).resolve().parent
DEFAULT_CASES_FILE = HERE / "e2e-cases.json"
TARGETS = {
    "local": ("http://localhost:3000", "http://localhost:3300"),
    "server": ("https://gearpc.lamdx4.duckdns.org", "https://gearpc-grafana.lamdx4.duckdns.org"),
}
DEFAULT_MODEL = "gemini-3.1-flash-lite"
RATE_LIMIT = "UPSTREAM_RATE_LIMIT"
RETRY_DELAYS = (5, 15)
ATTEMPT_FIELDS = ("status", "started_at", "turns", "conversation_id", "skipped_turns", "error", "failure", "products")
CONFIRM_EXPECTATION = "Áp dụng đề xuất vừa được người dùng xác nhận và cho biết cấu hình đã cập nhật hay còn lỗi."


class ResultTimeout(ValueError):
    pass


class RateLimited(ValueError):
    pass


def payload(body):
    return body.get("data", body)


def read_credentials():
    settings = dotenv_values(HERE.parent / ".env", interpolate=False)
    email = os.environ.get("GEARPC_E2E_EMAIL") or settings.get("GEARPC_E2E_EMAIL") or input("Email: ")
    password = (
        os.environ.get("GEARPC_E2E_PASSWORD")
        or settings.get("GEARPC_E2E_PASSWORD")
        or getpass.getpass("Password: ")
    )
    return email, password


def atomic_write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temp:
            temp_path = Path(temp.name)
            temp.write(content)
        temp_path.replace(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def save(path, data):
    atomic_write(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def save_transcript(path, report):
    lines = [
        "# E2E hội thoại để đọc lại",
        "",
        f"Model `{report['model']}` · Bắt đầu `{report['started_at']}`",
        "",
        f"[Dữ liệu JSON]({path.name}) · [Grafana]({report['dashboard']})",
        "",
    ]
    if stop := report.get("stop"):
        lines.extend([f"Dừng tại `{stop['case']}` · `{stop['reason']}`", ""])
    for entry in report["cases"]:
        lines.extend([f"## {entry['id']} · {entry['title']}", "", entry.get("scenario", ""), ""])
        attempts = [*entry.get("attempts", []), entry]
        for index, attempt in enumerate(attempts, 1):
            if len(attempts) > 1:
                lines.extend([f"### Lần chạy {index}", ""])
            append_attempt(lines, attempt, entry, report)
    atomic_write(path.with_name(f"{path.stem}-transcript.md"), "\n".join(lines))


def append_attempt(lines, case, plan, report):
    planned_expected = plan.get("planned_expectations", [])
    lines.append(f"Thực thi `{case.get('status', 'PENDING')}`")
    if cid := case.get("conversation_id"):
        chat_url = f"{report['site']}/vi/assistant?" + urlencode({"conversationId": cid})
        lines.append(f" · conversationId [`{cid}`]({chat_url})")
    else:
        lines.append(" · conversationId chưa ghi nhận")
    if reason := case.get("failure") or case.get("error"):
        lines.append(f" · {reason}")
    if case.get("skipped_turns"):
        lines.append(f" · Chưa gửi {case['skipped_turns']} lượt")
    lines.append("")
    for turn in case["turns"]:
        for reply in (turn.get("confirmation"), turn):
            if reply is None:
                continue
            label = " · Xác nhận đề xuất" if reply.get("step") == "confirm" else ""
            lines.extend(["", f"### Lượt {reply['turn']}{label}", ""])
            for key in ("conversation_id", "run_id"):
                if reply.get(key):
                    lines.append(f"- {key} `{reply[key]}`")
            trace_ids = dict.fromkeys([reply.get("trace_id"), *reply.get("trace_ids", [])])
            trace_ids.pop(None, None)
            if not trace_ids:
                lines.append("- traceId chưa ghi nhận")
            for trace_id in trace_ids:
                window = {
                    "var-trace_id": trace_id,
                    "from": int((reply["started_at"] - 10) * 1000),
                    "to": int((reply.get("finished_at", time.time()) + 10) * 1000),
                }
                lines.append(f"- traceId [`{trace_id}`]({report['dashboard']}?{urlencode(window)})")
            for key in ("error", "error_codes", "failure", "grafana_error"):
                if reply.get(key):
                    lines.append(f"- {key} `{reply[key]}`")
            lines.extend(["", "**Câu gửi**", ""])
            lines.extend(f"> {line}" for line in reply["prompt"].splitlines())
            expected = reply.get("expected")
            if not expected:
                if reply.get("step") == "confirm":
                    expected = CONFIRM_EXPECTATION
                elif reply["turn"] <= len(planned_expected):
                    expected = planned_expected[reply["turn"] - 1]
            lines.extend(["", "**Kỳ vọng**", ""])
            lines.extend(f"> {line}" for line in (expected or "Chưa có kỳ vọng cho lượt này.").splitlines())
            lines.extend(["", "**Bot trả lời thực tế**", ""])
            answer = reply.get("answer") or reply.get("error_message") or "Chưa ghi nhận phản hồi."
            lines.extend(f"> {line}" for line in answer.splitlines())
            if build := reply.get("build"):
                lines.extend(["", f"Build ghi nhận · {build.get('total_spending_vnd')}đ · stale=`{build.get('stale')}`"])
            if flexible := reply.get("flexible"):
                lines.extend(["", f"Trạng thái bot `{flexible.get('status')}`"])
    if case.get("skipped_turns"):
        lines.extend(["", "Các lượt dự kiến sau điểm dừng"])
        start = len(case["turns"])
        for index, prompt in enumerate(plan.get("planned_prompts", [])[start:], start):
            lines.append(f"- Lượt {index + 1}. {prompt}")
            if index < len(planned_expected) and planned_expected[index]:
                lines.append(f"  - Kỳ vọng · {planned_expected[index]}")
    lines.append("")


async def get_json(client, url, **kwargs):
    response = await client.get(url, **kwargs)
    if not response.ok:
        raise ValueError(f"HTTP {response.status} on {urlsplit(url).path}")
    return payload(await response.json())


async def login(browser, site, email, password):
    async with await browser.new_context(locale="vi-VN") as session:
        response = await session.request.post(f"{site}/api/backend/auth/login", data={
            "identifier": email, "password": password,
        }, timeout=25_000)
        if not response.ok:
            raise ValueError(f"Login returned HTTP {response.status}")
        state = await session.storage_state()
        if not state["cookies"]:
            raise ValueError("Login did not set a browser session cookie")
        return state


async def get_models(client, site):
    try:
        catalog = await get_json(client, f"{site.rstrip('/')}/api/ai/models")
        return {entry["id"]: entry["label"] for entry in catalog["models"]}
    except (PlaywrightError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(f"Cannot load the chat model catalog from {site}: {exc}") from exc


async def list_models(site):
    async with async_playwright() as playwright:
        client = await playwright.request.new_context(timeout=20_000)
        try:
            models = await get_models(client, site)
        finally:
            await client.dispose()
    for model_id, label in models.items():
        print(f"{model_id}\t{label}")


async def select_model(page, label):
    picker = page.get_by_role("button", name="Chọn mô hình AI")
    if (await picker.inner_text()).strip() != label:
        await picker.click()
        await page.get_by_role("button", name=label, exact=True).click()
        await picker.get_by_text(label, exact=True).wait_for()


async def check_live_catalog(client, site, cases):
    slugs = sorted({slug for case in cases for slug in case["products"]})

    async def check(slug):
        try:
            url = f"{site}/api/backend/catalog-service/products/slug/{quote(slug, safe='')}"
            product = await get_json(client, url)
            if not product or product.get("seoName") != slug:
                return slug, {"error": "Product slug not returned by live catalog"}
            evidence = {"name": product["name"], "id": product["id"]}
            if not any(v.get("quantity", 0) > 0 for v in product.get("variants", [])):
                evidence["error"] = "Product has no stock in live catalog"
            return slug, evidence
        except (PlaywrightError, ValueError, KeyError) as exc:
            return slug, {"error": str(exc).split("\n", 1)[0]}

    return dict(await asyncio.gather(*(check(slug) for slug in slugs)))


async def wait_result(session, url, timeout_seconds, observe=None):
    deadline = time.monotonic() + timeout_seconds
    next_observation = time.monotonic() + 5
    while time.monotonic() < deadline:
        response = await session.request.get(url, timeout=15_000)
        if response.status == 200:
            event = payload(await response.json())
            if event and str(event.get("event", "")).upper() in {"COMPLETED", "ERROR"}:
                return event
        elif response.status == 429 and observe:
            raise RateLimited("Durable result returned HTTP 429")
        elif response.status not in {202, 409, 429, 502, 503, 504}:
            raise ValueError(f"Durable result returned HTTP {response.status}")
        if observe and time.monotonic() >= next_observation:
            if await observe() == RATE_LIMIT:
                raise RateLimited("Grafana recorded an upstream rate limit")
            next_observation = time.monotonic() + 5
        await asyncio.sleep(1)
    raise ResultTimeout("Timed out waiting for the durable result")


async def run_turn(page, session, spec, record, timeout_seconds, *, model_id, model_label,
                   observe, checkpoint):
    if spec.get("reload"):
        await page.reload(wait_until="domcontentloaded")
        await select_model(page, model_label)
    confirm = spec.get("confirm", False)
    if not confirm:
        await page.get_by_role("textbox", name="Nhu cầu của bạn").fill(spec["prompt"])
    async with page.expect_response(
        lambda r: r.request.method == "POST" and "/api/ai/" in r.url and r.url.endswith("/runs"),
        timeout=25_000,
    ) as admission:
        await page.get_by_role("button", name=spec["prompt"] if confirm else "Gửi", exact=True).click()
    response = await admission.value
    sent = response.request.post_data_json
    record.update(admission_http=response.status, model=sent.get("model_id"),
                  thinking_mode=sent.get("thinking_mode"), request_id=sent.get("request_id"))
    if not response.ok:
        if "json" in response.headers.get("content-type", ""):
            error = await response.json()
            record["error_codes"] = [e.get("code") for e in error.get("errors", [])]
        raise ValueError(f"Admission returned HTTP {response.status}")
    run = payload(await response.json())
    run_id, conversation_id = run["run_id"], run["conversation_id"]
    record.update(run_id=run_id, conversation_id=conversation_id, base_revision=run["base_revision"])
    if trace_id := run.get("trace_id"):
        record["trace_id"] = trace_id
    checkpoint(record)
    event = await wait_result(
        session, f"{response.url}/{run_id}/result", timeout_seconds,
        lambda: observe(record),
    )
    if str(event.get("event", "")).upper() == "ERROR":
        record["error_codes"] = [event.get("code"), event.get("reason")]
        if event.get("message"):
            record["error_message"] = event["message"]
        raise ValueError("AI run returned a terminal error")
    result = event["result"]
    record.update(answer=result.get("answer", ""), revision=result.get("revision"),
                  products=result.get("products", []), build=result.get("build"),
                  flexible=result.get("flexible"), state=result.get("state"))
    if not record.get("trace_id") and (trace_id := result["run"].get("trace_id")):
        record["trace_id"] = trace_id
    await page.get_by_role("button", name="Gửi", exact=True).wait_for(timeout=20_000)
    chat = page.get_by_role("log")
    turn = chat.get_by_text(spec["prompt"], exact=True).last.locator("xpath=../../..")
    bubble = turn.locator('[data-variant="outline"] [data-slot="bubble-content"]').first
    ui_text = await bubble.inner_text(timeout=10_000)
    record["ui_rendered"] = bool(record["answer"].strip() and ui_text.replace("gearPC AI", "").strip())
    record["ui_text"] = ui_text
    problems = []
    if record["model"] != model_id:
        problems.append(f"Expected model {model_id} on submitted request, got {record['model']}")
    if result["run"]["run_id"] != run_id or result["run"]["conversation_id"] != conversation_id:
        problems.append("Result belongs to a different run or conversation")
    if result["revision"] != run["base_revision"] + 1:
        problems.append("Unexpected conversation revision")
    if not record["ui_rendered"]:
        problems.append("No answer or submitted prompt missing from chat UI")
    if problems:
        record["error"] = "; ".join(problems)


async def loki_runs(client, grafana, record, **kwargs):
    run_id = record["run_id"]
    end = int(time.time()) + 1
    start = int(record["started_at"]) - 10
    query = '{service_name="ai-service"} | run_id="' + run_id + '"'
    base = f"{grafana}/api/datasources/proxy/uid/loki/loki/api/v1/query_range"
    raw = await get_json(client, base + "?" + urlencode(
        {"query": query, "start": f"{start}000000000", "end": f"{end}000000000", "limit": 120}
    ), **kwargs)
    logs = []
    for stream in raw["result"]:
        labels = stream["stream"]
        for stamp, line in stream["values"]:
            logs.append({"ts": stamp, "line": line, **{
                key: labels[key] for key in ("event", "step", "outcome", "trace_id", "error_type",
                                              "error_location", "model_id", "detected_level")
                if key in labels
            }})
    record["grafana"] = sorted(logs, key=lambda line: line["ts"])
    trace_ids = dict.fromkeys(log["trace_id"] for log in logs if log.get("trace_id"))
    if trace_ids:
        record["trace_ids"] = list(trace_ids)
        if not record.get("trace_id"):
            record["trace_id"] = next(iter(trace_ids))


def provider_failure(record):
    codes = set(record.get("error_codes", []))
    codes.update(log.get("error_type") for log in record.get("grafana", [])
                 if log.get("step") == "run.execute" and log.get("event") == "step.finished")
    status = record.get("admission_http")
    if record.get("failure") == RATE_LIMIT or status == 429 or codes & {RATE_LIMIT, "RESOURCE_EXHAUSTED"}:
        return RATE_LIMIT
    if status == 504 or codes & {"UPSTREAM_TIMEOUT", "MODEL_TIMEOUT", "DEADLINE_EXCEEDED"}:
        return "UPSTREAM_TIMEOUT"
    if status in {502, 503} or codes & {"UPSTREAM_SERVER_ERROR", "MODEL_UNAVAILABLE", "UNAVAILABLE"}:
        return "UPSTREAM_SERVER_ERROR"
    return record.get("failure")


def begin_attempt(case_report):
    if "started_at" in case_report or case_report["turns"] or case_report.get("status"):
        previous = {key: case_report.pop(key) for key in ATTEMPT_FIELDS if key in case_report}
        case_report.setdefault("attempts", []).append(previous)
    case_report.update(status="RUNNING", started_at=datetime.now(UTC).isoformat(), turns=[])


async def main(args, email, password):
    resume = getattr(args, "resume", None)
    requested_model = getattr(args, "model", None)
    model_id = requested_model or DEFAULT_MODEL
    if resume:
        try:
            report = json.loads(resume.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise SystemExit(f"Cannot read checkpoint: {exc}") from exc
        if not isinstance(report, dict) or not report.get("review") or not report.get("model"):
            raise SystemExit("Resume needs a review report with a recorded model")
        model_id = report["model"]
        if requested_model and requested_model != model_id:
            raise SystemExit(f"Checkpoint uses {model_id}; start a new run to use {requested_model}")
        args.site = report["site"]
        args.grafana = report["dashboard"].removesuffix("/d/pcshop-ai")
        args.cases_file = HERE / report["cases_file"]
        for key, value in report.get("run_options", {}).items():
            setattr(args, key, Path(value) if key == "cases_file" else value)
        if args.cases_file.name == "review-cases.json" and not args.cases_file.exists():
            args.cases_file = DEFAULT_CASES_FILE
        args.case = [case["id"] for case in report["cases"]]

    cases = json.loads(args.cases_file.read_text(encoding="utf-8"))
    if not cases or len(cases) != len({case["id"] for case in cases}) or any(
        not case["turns"] for case in cases
    ):
        raise SystemExit("Case file needs unique case IDs and at least one turn per case")
    cases = [c for c in cases if not args.case or c["id"] in args.case]
    if not cases:
        raise SystemExit("No test cases matched")
    # Expectations annotate the report and do not change the conversation sent to the site.
    execution_cases = [
        case | {"turns": [{k: v for k, v in turn.items() if k != "expected"} for turn in case["turns"]]}
        for case in cases
    ]
    case_digest = sha256(json.dumps(execution_cases, sort_keys=True).encode()).hexdigest()
    output = resume or args.output
    if resume:
        if [c["id"] for c in cases] != args.case or report.get("case_digest", case_digest) != case_digest:
            raise SystemExit("Checkpoint cases differ from the original case file")
        if any(saved.get("planned_prompts") != [turn["prompt"] for turn in case["turns"]]
               for case, saved in zip(cases, report["cases"], strict=True)):
            raise SystemExit("Checkpoint prompts differ from the original case file")
        print(f"Resuming: {output}", flush=True)
    else:
        results_dir = output.parent if output else HERE / "results"
        prefix = output.stem if output else "review"
        timestamp = datetime.now(UTC).astimezone().strftime("%Y-%m-%d_%H-%M-%S-%f")
        run_dir = results_dir / f"{prefix}-{timestamp}"
        output = run_dir / (output.name if output else "report.json")
        report = {"site": args.site, "dashboard": f"{args.grafana}/d/pcshop-ai",
                  "cases_file": args.cases_file.name,
                  "model": model_id, "started_at": datetime.now(UTC).isoformat(),
                  "review": True,
                  "cases": [{k: c[k] for k in ("id", "title", "scenario") if k in c}
                            | {"turns": [], "planned_prompts": [turn["prompt"] for turn in c["turns"]]}
                            for c in cases]}
    for case, saved in zip(cases, report["cases"], strict=True):
        saved["planned_expectations"] = [turn.get("expected") for turn in case["turns"]]

    def save_report():
        save(output, report)
        save_transcript(output, report)

    pending = [(case, saved) for case, saved in zip(cases, report["cases"], strict=True)
               if not resume or not (saved.get("completed") or saved.get("status") == "RECORDED")]
    if not pending:
        save_report()
        return 0 if all(case.get("status") == "RECORDED" for case in report["cases"]) else 1
    report.update(case_digest=case_digest, run_options={
        "cases_file": str(args.cases_file.resolve()), "workers": args.workers,
        "timeout": args.timeout, "turn_gap": args.turn_gap, "channel": args.channel,
    })
    report.pop("stop", None)
    report.pop("paused_at", None)
    report.pop("finished_at", None)

    async with async_playwright() as playwright:
        client = await playwright.request.new_context(timeout=20_000)
        try:
            models = await get_models(client, args.site)
            if model_id not in models:
                available = ", ".join(models) or "(none)"
                raise SystemExit(f"Model {model_id} is unavailable on {args.site}. Available model IDs: {available}")
        except SystemExit:
            await client.dispose()
            raise
        model_label = models[model_id]
        if not resume:
            run_dir.mkdir(parents=True)
            print(f"Results: {run_dir}", flush=True)
        save_report()
        print(f"Site: {args.site} | Grafana: {report['dashboard']}", flush=True)
        print(f"Model: {model_label} ({model_id})", flush=True)
        browser = await playwright.chromium.launch(channel=args.channel)
        products = await check_live_catalog(client, args.site, [case for case, _ in pending])
        report.setdefault("products", {}).update(products)
        save_report()
        storage = await login(browser, args.site, email, password)
        semaphore = asyncio.Semaphore(args.workers)
        stop = asyncio.Event()

        async def observe(record):
            try:
                await loki_runs(client, args.grafana, record, timeout=3_000)
                record.pop("grafana_error", None)
            except (PlaywrightError, ValueError, KeyError) as exc:
                record["grafana_error"] = str(exc).split("\n", 1)[0]
            return provider_failure(record)

        async def run_case(case, case_report, *, final_attempt):
            failed_products = [slug for slug in case["products"] if "error" in report["products"][slug]]
            if failed_products:
                case_report.update(status="BLOCKED", error="Product precondition", products=failed_products)
                save_report()
                return None
            print(f"{case['id']} running", flush=True)

            def checkpoint_turn(record):
                if cid := record.get("conversation_id"):
                    case_report.setdefault("conversation_id", cid)
                save_report()

            async with await browser.new_context(storage_state=storage, locale="vi-VN") as session:
                page = await session.new_page()
                await page.goto(f"{args.site}/vi/assistant", wait_until="domcontentloaded")
                if await page.get_by_role("button", name="Cuộc trò chuyện mới").count():
                    await page.get_by_role("button", name="Cuộc trò chuyện mới").click()
                await select_model(page, model_label)
                conversation = None
                for index, spec in enumerate(case["turns"], 1):
                    if index > 1 and args.turn_gap:
                        await asyncio.sleep(args.turn_gap)
                    if stop.is_set():
                        case_report.update(status="PAUSED", skipped_turns=len(case["turns"]) - index + 1)
                        save_report()
                        return None
                    record = {"turn": index, "started_at": time.time(), "prompt": spec["prompt"],
                              "expected": spec.get("expected"), "trace_id": None}
                    case_report["turns"].append(record)
                    active = record

                    try:
                        confirm = page.get_by_role("button", name="Xác nhận & tiếp tục", exact=True)
                        if spec.get("confirm_before") and await confirm.is_visible():
                            action = {"turn": index, "step": "confirm", "started_at": time.time(),
                                      "prompt": "Xác nhận & tiếp tục",
                                      "expected": CONFIRM_EXPECTATION, "trace_id": None}
                            record["confirmation"] = action
                            active = action
                            await run_turn(page, session, {"prompt": action["prompt"], "confirm": True},
                                           action, args.timeout, model_id=model_id, model_label=model_label,
                                           observe=observe, checkpoint=checkpoint_turn)
                            action["finished_at"] = time.time()
                            if action.get("error"):
                                raise ValueError(f"Proposal confirmation failed: {action['error']}")
                            if stop.is_set():
                                case_report.update(status="PAUSED", skipped_turns=len(case["turns"]) - index)
                                save_report()
                                return None
                            active = record
                        await run_turn(page, session, spec, record, args.timeout, model_id=model_id,
                                       model_label=model_label, observe=observe, checkpoint=checkpoint_turn)
                        if conversation and record["conversation_id"] != conversation:
                            record["error"] = "Conversation changed between turns"
                        conversation = record["conversation_id"]
                    except (PlaywrightError, ValueError, KeyError) as exc:
                        active["error"] = record["error"] = str(exc).split("\n", 1)[0]
                        active["finished_at"] = time.time()
                        if isinstance(exc, RateLimited):
                            active["failure"] = RATE_LIMIT
                        elif isinstance(exc, (PlaywrightTimeout, ResultTimeout)) and "answer" not in active:
                            active["failure"] = "RESULT_TIMEOUT"
                        if "answer" not in record and provider_failure(active) == RATE_LIMIT:
                            pause(case, RATE_LIMIT)
                    record["finished_at"] = time.time()
                    if cid := record.get("conversation_id") or record.get("confirmation", {}).get("conversation_id"):
                        case_report.setdefault("conversation_id", cid)
                    save_report()
                    for reply in (record.get("confirmation", {}), record):
                        if reply.get("run_id"):
                            await observe(reply)
                    if (
                        "answer" not in record and active.get("run_id") and provider_failure(active) != RATE_LIMIT
                        and not any(log.get("step") == "run.execute" and log.get("event") == "step.finished"
                                    for log in active.get("grafana", []))
                    ):
                        await asyncio.sleep(2)
                        await observe(active)
                    if "answer" not in record and (failure := provider_failure(active)):
                        active["failure"] = failure
                        case_report.update(status="BLOCKED_PROVIDER", failure=failure,
                                           skipped_turns=len(case["turns"]) - index)
                        if failure == RATE_LIMIT or final_attempt:
                            pause(case, failure)
                        save_report()
                        return failure
                    status = "ERROR" if record.get("error") else "RECORDED"
                    print(f"{case['id']} T{index} {status}", flush=True)
                    if "answer" not in record:
                        case_report["skipped_turns"] = len(case["turns"]) - index
                        break
                    save_report()
            turns = case_report["turns"]
            case_report["status"] = "ERROR" if any(t.get("error") for t in turns) else "RECORDED"
            case_report["completed"] = len(turns) == len(case["turns"]) and all("answer" in t for t in turns)
            save_report()
            return None

        def pause(case, failure):
            if not stop.is_set():
                report["stop"] = {"case": case["id"], "reason": failure}
                stop.set()
                print(f"Paused at {case['id']}: {failure}", flush=True)

        async def execute_case(case, case_report):
            async with semaphore:
                for delay in (*RETRY_DELAYS, None):
                    if stop.is_set():
                        return
                    begin_attempt(case_report)
                    save_report()
                    failure = await run_case(case, case_report, final_attempt=delay is None)
                    if not failure or stop.is_set():
                        return
                    print(f"{case['id']}: {failure}, retrying from turn 1 in {delay}s", flush=True)
                    try:
                        await asyncio.wait_for(stop.wait(), timeout=delay)
                    except TimeoutError:
                        continue

        outcomes = await asyncio.gather(*(execute_case(c, r) for c, r in pending), return_exceptions=True)
        for outcome, (_, case_report) in zip(outcomes, pending, strict=True):
            if isinstance(outcome, OSError):
                raise outcome
            if isinstance(outcome, Exception):
                case_report.update(status="BLOCKED", error=str(outcome).split("\n", 1)[0])
                save_report()
        gate = asyncio.Semaphore(6)

        async def correlate(turn):
            async with gate:
                try:
                    await loki_runs(client, args.grafana, turn)
                    for delay in (2, 4):
                        if any(log.get("step") == "run.execute" and log.get("event") == "step.finished"
                               for log in turn["grafana"]):
                            break
                        await asyncio.sleep(delay)
                        await loki_runs(client, args.grafana, turn)
                except (PlaywrightError, ValueError, KeyError) as exc:
                    turn["grafana_error"] = str(exc).split("\n", 1)[0]
        await asyncio.gather(*(correlate(run) for _, c in pending for t in c["turns"]
                               for run in (t, t.get("confirmation", {}))
                               if run.get("run_id") and not run.get("trace_id")))
        await browser.close()
        await client.dispose()
    report["paused_at" if report.get("stop") else "finished_at"] = datetime.now(UTC).isoformat()
    save_report()
    print(" ".join(f"{c['id']}={c.get('status', 'PENDING')}" for c in report["cases"]), flush=True)
    return 0 if all(c.get("status") == "RECORDED" for c in report["cases"]) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append")
    parser.add_argument("--cases-file", type=Path, default=DEFAULT_CASES_FILE)
    parser.add_argument("--review", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--turn-gap", type=float, default=7, help="Seconds between turns in each conversation")
    parser.add_argument("--channel", default="chrome")
    parser.add_argument("--mode", choices=TARGETS, help="Target the local stack or the deployed GearPC stack (default: local)")
    parser.add_argument("--site", help="Override the frontend URL for the selected mode")
    parser.add_argument("--grafana", help="Override the Grafana base URL for the selected mode")
    parser.add_argument("--model", metavar="MODEL_ID", help=f"Chat model ID (default: {DEFAULT_MODEL})")
    output_group = parser.add_mutually_exclusive_group()
    output_group.add_argument("--output", type=Path, help="JSON output path with a timestamped subdirectory")
    output_group.add_argument("--resume", type=Path, metavar="REPORT_JSON",
                              help="Continue a review run in the existing report folder")
    output_group.add_argument("--list-models", action="store_true",
                              help="List the model IDs offered by the target site and exit")
    options = parser.parse_args()
    if options.resume and any((options.mode, options.site, options.grafana)):
        parser.error("--resume uses the site and Grafana URLs stored in the report")
    site, grafana = TARGETS[options.mode or "local"]
    options.site = (options.site or site).rstrip("/")
    options.grafana = (options.grafana or grafana).rstrip("/")
    if options.list_models:
        asyncio.run(list_models(options.site))
        raise SystemExit(0)
    username, secret = read_credentials()
    raise SystemExit(asyncio.run(main(options, username, secret)))
