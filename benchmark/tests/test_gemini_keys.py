import httpx
import pytest
from langchain_core.messages import HumanMessage

from benchmark.runner.adapters.gemini_adapter import GeminiKeyPool
from benchmark.runner.config import BenchmarkConfig, load_config
from benchmark.runner.evaluator import TestCaseEvaluation as Evaluation
from benchmark.runner.production_runtime import (
    BenchmarkProductionProvider,
    _post_with_transient_retries,
)
from benchmark.runner.runner import BenchmarkRunner


def test_key_config(monkeypatch):
    monkeypatch.setenv("BENCHMARK_GEMINI_API_KEY", "old-secret")
    monkeypatch.setenv("BENCHMARK_GEMINI_API_KEYS", " key-one, ,key-two,key-one")
    config = load_config()
    assert config.gemini_api_keys == ("key-one", "key-two")
    assert "key-one" not in repr(config) and "old-secret" not in repr(config)
    monkeypatch.setenv("BENCHMARK_GEMINI_API_KEYS", "")
    assert load_config().gemini_api_key == "old-secret"


def test_cooldown_and_auth(monkeypatch):
    now = 100
    monkeypatch.setattr("benchmark.runner.adapters.gemini_adapter.time.monotonic", lambda: now)
    pool = GeminiKeyPool(("one", "two"), 60)
    pool.reject(httpx.Response(429, headers={"Retry-After": "90"}))
    assert pool.current() == "two"
    pool.reject(httpx.Response(401))
    now += 61
    assert pool.current() is None
    now += 30
    assert pool.current() == "one"
    pool.reject(httpx.Response(429))
    now += 59
    assert pool.current() is None
    now += 1
    assert pool.current() == "one"


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [401, 429, 503])
async def test_native_sticky_failover(status, tmp_path):
    config = BenchmarkConfig(output_dir=tmp_path, gemini_api_keys=("secret-a", "secret-b"))
    adapter = BenchmarkRunner(config).get_adapter("gemini")
    sent = []

    def handler(request):
        sent.append(request.headers["Authorization"])
        if len(sent) == 1:
            return httpx.Response(status, headers={"retry-after": "0"}, text="secret-a")
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    for _ in range(2):
        model = BenchmarkProductionProvider(adapter).model
        model.transport = httpx.MockTransport(handler)
        await model.ainvoke([HumanMessage(content="Hello")])
        assert "secret-a" not in str(model.events)
    expected = "Bearer secret-a" if status == 503 else "Bearer secret-b"
    assert sent == ["Bearer secret-a", expected, expected]


@pytest.mark.asyncio
@pytest.mark.parametrize(("status", "budget", "count"), [(429, 0, 1), (401, 2, 3), (400, 2, 1), (403, 2, 1)])
async def test_failover_budget(status, budget, count):
    pool = GeminiKeyPool(("a", "b", "c", "d"), 60)
    seen = []

    def fail(request):
        seen.append(request.headers["Authorization"])
        return httpx.Response(status)

    async with httpx.AsyncClient(transport=httpx.MockTransport(fail)) as client:
        with pytest.raises(httpx.HTTPStatusError):
            await _post_with_transient_retries(
                client, "https://example.invalid", payload={}, headers={}, events=[],
                max_retries=budget, key_pool=pool,
            )
    assert len(seen) == len(set(seen)) == count
    assert pool.current() == {429: "b", 401: "d"}.get(status, "a")


@pytest.mark.asyncio
async def test_pause_resume_and_preflight(tmp_path, monkeypatch):
    config = BenchmarkConfig(output_dir=tmp_path, gemini_api_keys=("secret-a", "secret-b"))
    runner = BenchmarkRunner(config, run_id="pause")
    calls = []

    async def get(self, url, headers):
        calls.append(headers["Authorization"])
        req = httpx.Request("GET", url)
        if len(calls) == 1:
            return httpx.Response(400, request=req, json={
                "error": {"details": [{"reason": "API_KEY_INVALID"}]}
            })
        return httpx.Response(200, request=req, json={"data": [{"id": config.gemini_model}]})

    monkeypatch.setattr(httpx.AsyncClient, "get", get)
    assert await runner.preflight_models(["gemini"]) == []
    assert calls == ["Bearer secret-a", "Bearer secret-b"]
    cases = [{"id": "one"}, {"id": "two"}, {"id": "three"}]
    monkeypatch.setattr(runner, "load_test_cases", lambda *a, **kw: cases)
    done = []

    async def run(adapter, case, repetition):
        done.append(case["id"])
        if len(done) == 2:
            for _ in range(2):
                assert adapter.key_pool.current()
                adapter.key_pool.reject(httpx.Response(429))
        return Evaluation("pause", "trace", case["id"], "group", "test", adapter.model_name)

    monkeypatch.setattr(runner, "run_test_case", run)
    with pytest.raises(SystemExit, match="--resume-run pause"):
        await runner.run_benchmark(["gemini"], [])
    results = await runner.run_benchmark(["gemini"], [], resume=True)
    assert [r.case_id for r in results] == ["one", "two", "three"]
    assert done == ["one", "two", "two", "three"]


@pytest.mark.asyncio
async def test_model_and_key_switches_share_retry_budget(tmp_path, monkeypatch):
    import json

    monkeypatch.setenv("BENCHMARK_GEMINI_MODEL", "gemini-main")
    monkeypatch.setenv("BENCHMARK_GEMINI_API_KEYS", "secret-a,secret-b")
    monkeypatch.setenv("BENCHMARK_GEMINI_FALLBACK_MODELS", " alt, alt,gemini-main, ")
    monkeypatch.setenv("BENCHMARK_GEMINI_SELECTION", "ordered")
    config = load_config()
    config.output_dir = tmp_path
    adapter = BenchmarkRunner(config).get_adapter("gemini")
    assert adapter.report_name == "gemini-main -> alt"
    attempts = []

    def handler(request):
        body = json.loads(request.content)
        attempts.append((request.headers["Authorization"], body.pop("model"), body))
        if len(attempts) <= 2:
            return httpx.Response(503 if len(attempts) == 1 else 429)
        return httpx.Response(200, json={
            "model": "served-version",
            "choices": [{"message": {"content": "ok"}}],
        })

    model = BenchmarkProductionProvider(adapter).model
    model.transport = httpx.MockTransport(handler)
    message = [HumanMessage(content="hello")]
    await model.bind_tools([]).ainvoke(message)
    await model.ainvoke(message)
    assert [(key, name) for key, name, _ in attempts] == [
        ("Bearer secret-a", "gemini-main"), ("Bearer secret-a", "alt"),
        ("Bearer secret-b", "alt"), ("Bearer secret-b", "alt"),
    ]
    assert all(body == attempts[0][2] for _, _, body in attempts)
    assert model.events[0]["event"] == "model_failover"
    assert model.events[-1]["requested_model"] == "alt"
    assert model.events[-1]["provider_model"] == "served-version"
    assert "secret-" not in str(model.events)
    assert BenchmarkProductionProvider(adapter).model.model_chain[0] == "gemini-main"


@pytest.mark.asyncio
@pytest.mark.parametrize(("budget", "count"), [(0, 1), (2, 3)])
async def test_503_cannot_expand_retry_budget(budget, count):
    chain = ["primary", "secondary", "third", "fourth"]
    attempts = []
    events = []

    def fail(request):
        attempts.append(request)
        return httpx.Response(503)

    async with httpx.AsyncClient(transport=httpx.MockTransport(fail)) as client:
        with pytest.raises(httpx.HTTPStatusError):
            await _post_with_transient_retries(
                client, "https://example.invalid", payload={}, headers={}, events=events,
                max_retries=budget, model_chain=chain,
            )
    assert len(attempts) == count
    assert chain[0] == ("secondary" if not budget else "fourth")
    assert events[-1]["retry_current_call"] is False


def test_random_pair_drawn_once_per_scenario_only_from_ready_keys(tmp_path, monkeypatch):
    from benchmark.runner.adapters import gemini_adapter

    monkeypatch.setenv("BENCHMARK_GEMINI_SELECTION", "random")
    monkeypatch.setenv("BENCHMARK_GEMINI_MODEL", "main")
    monkeypatch.setenv("BENCHMARK_GEMINI_FALLBACK_MODELS", "alt")
    monkeypatch.setenv("BENCHMARK_GEMINI_API_KEYS", "one,two,three")
    config = load_config()
    config.output_dir = tmp_path
    adapter = BenchmarkRunner(config).get_adapter("gemini")
    assert adapter.report_name == "random(main, alt)"
    draws = []

    def choose(ready):
        draws.append(ready)
        return ready[-1]

    monkeypatch.setattr(gemini_adapter._rng, "choice", choose)
    monkeypatch.setattr(gemini_adapter._rng, "sample", lambda models, n: models[::-1])
    first = BenchmarkProductionProvider(adapter)
    assert first.create_model().model_chain == ["alt", "main"]
    assert first.create_model().key_pool.current() == "three"
    assert first.create_model().bind_tools([]).key_pool.current() == "three"
    adapter.key_pool.reject(httpx.Response(429))
    second = BenchmarkProductionProvider(adapter)
    assert second.model.key_pool.current() == "two"
    adapter.key_pool.reject(httpx.Response(401))
    third = BenchmarkProductionProvider(adapter)
    assert third.model.key_pool.current() == "one"
    assert draws == [[0, 1, 2], [0, 1], [0]]
