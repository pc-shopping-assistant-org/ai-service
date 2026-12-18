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
