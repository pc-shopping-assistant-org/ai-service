"""Run long conversations in the deployed assistant and correlate runs with Grafana."""

import argparse
import asyncio
import getpass
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode, urlsplit

from playwright.async_api import Error as PlaywrightError, async_playwright

HERE = Path(__file__).resolve().parent
SITE = "http://localhost:3000"
GRAFANA = "http://localhost:3300"
MODEL = "gemini-3.1-flash-lite"
MODEL_LABEL = "Gemini 3.1 Flash Lite"
FIXTURE = HERE.parent / "fixtures" / "catalog_snapshot.json"


def payload(body):
    return body.get("data", body)


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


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


async def select_model(page):
    picker = page.get_by_role("button", name="Chọn mô hình AI")
    if MODEL_LABEL not in await picker.inner_text():
        await picker.click()
        await page.get_by_text(MODEL_LABEL, exact=True).click()
    if MODEL_LABEL not in await picker.inner_text():
        raise ValueError("Gemini 3.1 Flash Lite was not selected in the UI")


async def check_fixture(client, site, cases):
    entries = json.loads(FIXTURE.read_text(encoding="utf-8"))
    products = {p["seo_name"]: p for p in entries if p["product_status"] == "ACTIVE"}
    slugs = sorted({slug for case in cases for slug in case["products"]})
    async def check(slug):
        product = products.get(slug)
        if not product or not any(v.get("quantity", 0) > 0 for v in product["variants"]):
            return slug, {"error": "Missing active in-stock product in fixture"}
        evidence = {"name": product["product_name"], "id": product["product_id"]}
        try:
            live = await get_json(client, f"{site}/api/backend/catalog-service/products/{product['product_id']}")
            if not live or live.get("id") != product["product_id"]:
                evidence["error"] = "Fixture product ID not returned by live catalog"
            elif not any(v.get("quantity", 0) > 0 for v in live.get("variants", [])):
                evidence["error"] = "Fixture product has no stock in live catalog"
        except (PlaywrightError, ValueError) as exc:
            evidence["error"] = str(exc).split("\n", 1)[0]
        return slug, evidence
    return dict(await asyncio.gather(*(check(slug) for slug in slugs)))


async def wait_result(session, url, timeout_seconds):
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        response = await session.request.get(url, timeout=15_000)
        if response.status == 200:
            event = payload(await response.json())
            if event and str(event.get("event", "")).upper() in {"COMPLETED", "ERROR"}:
                return event
        elif response.status not in {202, 409, 429, 502, 503, 504}:
            raise ValueError(f"Durable result returned HTTP {response.status}")
        await asyncio.sleep(1)
    raise ValueError("Timed out waiting for the durable result")


async def run_turn(page, session, spec, record, timeout_seconds):
    if spec.get("reload"):
        await page.reload(wait_until="domcontentloaded")
        await select_model(page)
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
        error = await response.json()
        record["error_codes"] = [e.get("code") for e in error.get("errors", [])]
        raise ValueError(f"Admission returned HTTP {response.status}")
    run = payload(await response.json())
    run_id, conversation_id = run["run_id"], run["conversation_id"]
    record.update(run_id=run_id, conversation_id=conversation_id, base_revision=run["base_revision"])
    event = await wait_result(session, f"{response.url}/{run_id}/result", timeout_seconds)
    if str(event.get("event", "")).upper() == "ERROR":
        record["error_codes"] = [event.get("code"), event.get("reason")]
        raise ValueError("AI run returned a terminal error")
    result = event["result"]
    record.update(answer=result.get("answer", ""), revision=result.get("revision"),
                  products=result.get("products", []), build=result.get("build"),
                  flexible=result.get("flexible"))
    await page.get_by_role("button", name="Gửi", exact=True).wait_for(timeout=20_000)
    chat = page.get_by_role("log")
    turn = chat.get_by_text(spec["prompt"], exact=True).last.locator("xpath=../../..")
    bubble = turn.locator('[data-variant="outline"] [data-slot="bubble-content"]').first
    ui_text = await bubble.inner_text(timeout=10_000)
    record["ui_rendered"] = bool(record["answer"].strip() and ui_text.replace("gearPC AI", "").strip())
    patterns = spec.get("contains", [])
    record["missing"] = [p for p in patterns if not re.search(p, record["answer"], re.IGNORECASE)]
    requirements = spec.get("proposal_values")
    proposal = (result.get("flexible") or {}).get("proposal")
    if record["missing"] and requirements and proposal:
        changes = proposal.get("changes", [])
        if all(any(change.get("subject") == key and expected in (change.get("value") or {}).values()
                   for change in changes) for key, expected in requirements.items()):
            record["missing"] = []
            record["proposal_verified"] = True
    problems = []
    if record["model"] != MODEL:
        problems.append("Incorrect model on submitted request")
    if result["run"]["run_id"] != run_id or result["run"]["conversation_id"] != conversation_id:
        problems.append("Result belongs to a different run or conversation")
    if result["revision"] != run["base_revision"] + 1:
        problems.append("Unexpected conversation revision")
    if not record["ui_rendered"]:
        problems.append("No answer or submitted prompt missing from chat UI")
    if spec.get("require_saved_build_or_proposal") and not (record["build"] or proposal):
        problems.append("Expected a saved build or actionable proposal")
    if record["missing"]:
        problems.append("Expected answer evidence missing")
    if problems:
        record["error"] = "; ".join(problems)


async def loki_runs(client, grafana, record):
    run_id = record["run_id"]
    end = int(time.time()) + 1
    start = int(record["started_at"]) - 10
    query = '{service_name="ai-service"} | run_id="' + run_id + '"'
    base = f"{grafana}/api/datasources/proxy/uid/loki/loki/api/v1/query_range"
    raw = await get_json(client, base + "?" + urlencode(
        dict(query=query, start=f"{start}000000000", end=f"{end}000000000", limit=120)
    ))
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


async def main(args, email, password):
    cases = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))
    assert len(cases) == len({c["id"] for c in cases}) == 10
    assert all(8 <= len(c["turns"]) <= 12 for c in cases)
    cases = [c for c in cases if not args.case or c["id"] in args.case]
    if not cases:
        raise SystemExit("No test cases matched")
    report = {"site": args.site, "dashboard": f"{args.grafana}/d/pcshop-ai",
              "model": MODEL, "started_at": datetime.now(timezone.utc).isoformat(),
              "cases": [{k: c[k] for k in ("id", "title", "source")} | {"turns": []} for c in cases]}
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(channel=args.channel)
        client = await playwright.request.new_context(timeout=20_000)
        report["products"] = await check_fixture(client, args.site, cases)
        save(args.output, report)
        storage = await login(browser, args.site, email, password)
        semaphore = asyncio.Semaphore(args.workers)

        async def run_case(case, case_report):
            async with semaphore:
                failed_products = [slug for slug in case["products"] if "error" in report["products"][slug]]
                if failed_products:
                    case_report.update(status="BLOCKED", error="Product precondition", products=failed_products)
                    save(args.output, report)
                    return
                print(f"{case['id']} running", flush=True)
                async with await browser.new_context(storage_state=storage, locale="vi-VN") as session:
                    page = await session.new_page()
                    await page.goto(f"{args.site}/vi/assistant", wait_until="domcontentloaded")
                    if await page.get_by_role("button", name="Cuộc trò chuyện mới").count():
                        await page.get_by_role("button", name="Cuộc trò chuyện mới").click()
                    await select_model(page)
                    conversation = None
                    for index, spec in enumerate(case["turns"], 1):
                        if index > 1 and args.turn_gap:
                            await asyncio.sleep(args.turn_gap)
                        record = {"turn": index, "started_at": time.time(), "prompt": spec["prompt"]}
                        case_report["turns"].append(record)
                        try:
                            confirm = page.get_by_role("button", name="Xác nhận & tiếp tục", exact=True)
                            if spec.get("confirm_before") and await confirm.is_visible():
                                action = {"turn": index, "step": "confirm", "started_at": time.time(),
                                          "prompt": "Xác nhận & tiếp tục"}
                                record["confirmation"] = action
                                await run_turn(page, session, {"prompt": action["prompt"], "confirm": True},
                                               action, args.timeout)
                                if action.get("error"):
                                    raise ValueError(f"Proposal confirmation failed: {action['error']}")
                            await run_turn(page, session, spec, record, args.timeout)
                            if conversation and record["conversation_id"] != conversation:
                                record["error"] = "Conversation changed between turns"
                            conversation = record["conversation_id"]
                        except (PlaywrightError, ValueError, KeyError) as exc:
                            record["error"] = str(exc).split("\n", 1)[0]
                        print(f"{case['id']} T{index} {'FAIL' if record.get('error') else 'PASS'}", flush=True)
                        save(args.output, report)
                        if "answer" not in record:
                            case_report["skipped_turns"] = len(case["turns"]) - index
                            break
                case_report["status"] = "FAIL" if any(t.get("error") for t in case_report["turns"]) else "PASS"
                save(args.output, report)

        outcomes = await asyncio.gather(*(run_case(c, r) for c, r in zip(cases, report["cases"], strict=True)),
                                        return_exceptions=True)
        for outcome, case_report in zip(outcomes, report["cases"], strict=True):
            if isinstance(outcome, Exception):
                case_report.update(status="BLOCKED", error=str(outcome).split("\n", 1)[0])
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
        await asyncio.gather(*(correlate(run) for c in report["cases"] for t in c["turns"]
                               for run in (t, t.get("confirmation", {})) if run.get("run_id")))
        for c in report["cases"]:
            if any(log.get("error_type") == "UPSTREAM_RATE_LIMIT"
                   for t in c["turns"] if "answer" not in t
                   for run in (t, t.get("confirmation", {})) for log in run.get("grafana", [])):
                c["status"] = "BLOCKED_PROVIDER"
        await browser.close()
        await client.dispose()
    report["finished_at"] = datetime.now(timezone.utc).isoformat()
    save(args.output, report)
    print(" ".join(f"{c['id']}={c['status']}" for c in report["cases"]), flush=True)
    return 0 if all(c["status"] == "PASS" for c in report["cases"]) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--turn-gap", type=float, default=7, help="Seconds between turns in each conversation")
    parser.add_argument("--channel", default="chrome")
    parser.add_argument("--site", default=SITE)
    parser.add_argument("--grafana", default=GRAFANA)
    parser.add_argument("--output", type=Path, default=HERE / "results" / "latest.json")
    options = parser.parse_args()
    username = os.environ.get("GEARPC_E2E_EMAIL") or input("Email: ")
    secret = os.environ.get("GEARPC_E2E_PASSWORD") or getpass.getpass("Password: ")
    raise SystemExit(asyncio.run(main(options, username, secret)))
