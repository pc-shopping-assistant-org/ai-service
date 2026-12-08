import json

import httpx
import pytest
from google.genai.errors import APIError
from openai import APIStatusError

from ai_service.capabilities.assistant.recovery_policy import RetryFailure
from ai_service.infrastructure.execution.supervisor import ExecutionFailed
from ai_service.infrastructure.observability import JsonLogFormatter
from ai_service.infrastructure.providers import failures
from ai_service.infrastructure.providers.failures import (
    invoke_provider,
    provider_error_details,
    provider_failure,
)


@pytest.mark.parametrize(
    "code,expected",
    [
        (429, RetryFailure.UPSTREAM_RATE_LIMIT),
        (503, RetryFailure.UPSTREAM_SERVER_ERROR),
        (401, None),
        (400, None),
    ],
)
@pytest.mark.parametrize("provider", ["openai", "gemini"])
def test_only_allowlisted_provider_statuses_are_retryable(provider, code, expected):
    error = (
        APIStatusError(
            "fixture",
            response=httpx.Response(
                code, request=httpx.Request("POST", "https://model.test/chat")
            ),
            body=None,
        )
        if provider == "openai"
        else APIError(code, {"error": {"message": "fixture"}})
    )
    assert provider_failure(error) == expected


def test_timeout_inside_a_model_call_is_a_provider_timeout():
    # invoke_provider only wraps the model call, so a bare timeout there is upstream.
    assert provider_failure(TimeoutError("read timed out")) == RetryFailure.UPSTREAM_TIMEOUT


@pytest.mark.parametrize(
    "code,expected",
    [
        (429, RetryFailure.UPSTREAM_RATE_LIMIT),
        (503, RetryFailure.UPSTREAM_SERVER_ERROR),
        (401, None),
        (400, None),
    ],
)
def test_qwen_http_statuses_use_existing_recovery_policy(code, expected):
    response = httpx.Response(
        code, request=httpx.Request("POST", "http://qwen.test/v1/chat/completions")
    )
    assert (
        provider_failure(
            httpx.HTTPStatusError(
                "fixture", request=response.request, response=response
            )
        )
        == expected
    )


def test_qwen_timeout_uses_existing_recovery_policy():
    assert (
        provider_failure(httpx.ReadTimeout("fixture")) == RetryFailure.UPSTREAM_TIMEOUT
    )


@pytest.mark.parametrize(
    "code,expected",
    [
        (429, RetryFailure.UPSTREAM_RATE_LIMIT),
        (503, RetryFailure.UPSTREAM_SERVER_ERROR),
        (504, RetryFailure.UPSTREAM_TIMEOUT),
        (400, None),
        (401, None),
    ],
)
def test_langchain_gemini_wrappers_preserve_status_classification(code, expected):
    from langchain_google_genai.chat_models import (
        GoogleAPIError,
        GoogleAuthenticationError,
        GoogleInvalidRequestError,
        GoogleRateLimitError,
    )

    payload = {"error": {"message": "fixture"}}
    if code >= 500:
        wrapped = GoogleAPIError(code, payload)
    else:
        wrapped = {
            400: GoogleInvalidRequestError,
            401: GoogleAuthenticationError,
            429: GoogleRateLimitError,
        }[code]("fixture")
        wrapped.__cause__ = APIError(code, payload)
    assert provider_failure(wrapped) == expected


def test_provider_error_details_extracts_gemini_http_status_and_message():
    from langchain_google_genai.chat_models import GoogleAPIError

    payload = {
        "error": {
            "code": 503,
            "status": "UNAVAILABLE",
            "message": "This model is currently experiencing high demand.",
        }
    }
    wrapped = GoogleAPIError(503, payload)
    details = provider_error_details(wrapped)
    assert details["error_type"] == "GoogleAPIError"
    assert details["status_code"] == 503
    assert details["upstream_status"] == "UNAVAILABLE"
    assert "high demand" in details["message"]


@pytest.mark.asyncio
async def test_invoke_provider_retries_transient_503_and_logs_status(caplog):
    from langchain_google_genai.chat_models import GoogleAPIError

    attempts = 0
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    async def flaky_call() -> str:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise GoogleAPIError(
                503,
                {
                    "error": {
                        "code": 503,
                        "status": "UNAVAILABLE",
                        "message": "high demand",
                    }
                },
            )
        return "ok"

    with caplog.at_level("WARNING"):
        result = await invoke_provider(
            flaky_call, max_retries=2, base_delay_seconds=0.5, sleep=fake_sleep
        )
    assert result == "ok"
    assert attempts == 3
    assert len(sleeps) == 2
    assert any(
        "provider.call_retrying" in rec.message and "status_code=503" in rec.message
        for rec in caplog.records
    )


@pytest.mark.asyncio
async def test_invoke_provider_does_not_retry_after_partial_stream_or_on_timeout(caplog):
    from langchain_google_genai.chat_models import GoogleAPIError

    attempts = 0

    async def fail_503() -> str:
        nonlocal attempts
        attempts += 1
        raise GoogleAPIError(
            503,
            {"error": {"code": 503, "status": "UNAVAILABLE", "message": "mid-stream"}},
        )

    with caplog.at_level("WARNING"), pytest.raises(ExecutionFailed) as exc_info:
        await invoke_provider(
            fail_503, max_retries=2, base_delay_seconds=0.0, can_retry=lambda: False
        )
    assert exc_info.value.failure == RetryFailure.UPSTREAM_SERVER_ERROR
    assert attempts == 1
    assert any(
        "provider.call_failed" in rec.message and "status_code=503" in rec.message
        for rec in caplog.records
    )

    timeout_attempts = 0

    async def fail_timeout() -> str:
        nonlocal timeout_attempts
        timeout_attempts += 1
        raise httpx.ReadTimeout("60s timeout")

    with pytest.raises(ExecutionFailed) as timeout_exc:
        await invoke_provider(fail_timeout, max_retries=2, base_delay_seconds=0.0)
    assert timeout_exc.value.failure == RetryFailure.UPSTREAM_TIMEOUT
    assert timeout_attempts == 1


def _http_status(code: int) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://model.test/chat")
    return httpx.HTTPStatusError(
        "fixture", request=request, response=httpx.Response(code, request=request)
    )


def _failure_table():
    import socket
    import ssl

    import aiohttp
    from google.genai import errors as genai_errors
    from openai import APIConnectionError, InternalServerError

    request = httpx.Request("POST", "https://model.test/chat")
    server = RetryFailure.UPSTREAM_SERVER_ERROR
    timeout = RetryFailure.UPSTREAM_TIMEOUT
    return [
        # Transport / connection loss -> retryable server-side class
        ("httpx.ConnectError", httpx.ConnectError("refused"), server),
        ("httpx.RemoteProtocolError", httpx.RemoteProtocolError("peer closed"), server),
        ("httpx.ReadError", httpx.ReadError("reset"), server),
        ("openai.APIConnectionError", APIConnectionError(request=request), server),
        ("aiohttp.ServerDisconnectedError", aiohttp.ServerDisconnectedError(), server),
        ("aiohttp.ClientPayloadError", aiohttp.ClientPayloadError("payload"), server),
        ("aiohttp.ClientConnectionError", aiohttp.ClientConnectionError("conn"), server),
        ("ConnectionResetError", ConnectionResetError("reset"), server),
        ("BrokenPipeError", BrokenPipeError("pipe"), server),
        ("ssl.SSLError", ssl.SSLError("eof"), server),
        ("socket.gaierror", socket.gaierror("dns"), server),
        # Timeouts
        ("httpx.ReadTimeout", httpx.ReadTimeout("t"), timeout),
        ("builtin TimeoutError", TimeoutError("t"), timeout),
        ("aiohttp.ServerTimeoutError", aiohttp.ServerTimeoutError("t"), timeout),
        ("genai ClientError 408", genai_errors.ClientError(408, {"error": {"message": "x"}}), timeout),
        ("genai ServerError 504", genai_errors.ServerError(504, {"error": {"message": "x"}}), timeout),
        # HTTP statuses
        ("genai ServerError 503", genai_errors.ServerError(503, {"error": {"message": "x"}}), server),
        ("openai 500", InternalServerError("x", response=httpx.Response(500, request=request), body=None), server),
        ("httpx 502", _http_status(502), server),
        ("genai ClientError 429", genai_errors.ClientError(429, {"error": {"message": "x"}}), RetryFailure.UPSTREAM_RATE_LIMIT),
        # Wrapped causes
        (
            "ExceptionGroup[503]",
            ExceptionGroup("g", [genai_errors.ServerError(503, {"error": {"message": "x"}})]),
            server,
        ),
        ("RuntimeError from ConnectError", _raise_from(RuntimeError("wrap"), httpx.ConnectError("refused")), server),
        # Terminal: caller bugs, auth, programming errors
        ("genai ClientError 400", genai_errors.ClientError(400, {"error": {"message": "x"}}), None),
        ("genai ClientError 401", genai_errors.ClientError(401, {"error": {"message": "x"}}), None),
        ("httpx 404", _http_status(404), None),
        ("ValueError", ValueError("bad"), None),
        ("KeyError", KeyError("k"), None),
        ("FileNotFoundError", FileNotFoundError("f"), None),
    ]


def _raise_from(outer: Exception, cause: Exception) -> Exception:
    outer.__cause__ = cause
    return outer


@pytest.mark.parametrize(
    "name,error,expected", _failure_table(), ids=[row[0] for row in _failure_table()]
)
def test_every_known_infra_failure_has_one_deterministic_class(name, error, expected):
    # Add a row here whenever production shows a new infrastructure failure.
    assert provider_failure(error) == expected, name


@pytest.mark.asyncio
async def test_invoke_provider_retries_connection_loss_once_then_succeeds():
    attempts = 0

    async def flaky() -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.RemoteProtocolError("peer closed")
        return "ok"

    result = await invoke_provider(flaky, base_delay_seconds=0.0)
    assert result == "ok" and attempts == 2


@pytest.mark.asyncio
async def test_invoke_provider_does_not_retry_rate_limit_inside_one_call():
    attempts = 0

    async def limited() -> str:
        nonlocal attempts
        attempts += 1
        raise _http_status(429)

    with pytest.raises(ExecutionFailed) as caught:
        await invoke_provider(limited, base_delay_seconds=0.0)
    assert caught.value.failure == RetryFailure.UPSTREAM_RATE_LIMIT
    assert attempts == 1


@pytest.mark.asyncio
async def test_invoke_provider_logs_unclassified_errors_with_cause_chain(caplog):
    async def bug() -> str:
        raise ValueError("programming bug")

    with caplog.at_level("WARNING"), pytest.raises(ValueError):
        await invoke_provider(bug)
    assert any(
        "provider.call_unclassified" in rec.message and "ValueError" in rec.message
        for rec in caplog.records
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status,allow_retry,events_and_reasons",
    [
        (
            503,
            True,
            [("retrying", "TRANSIENT_FAILURE"), ("failed", "ATTEMPTS_EXHAUSTED")],
        ),
        (503, False, [("failed", "RETRY_GUARD_REJECTED")]),
        (429, True, [("failed", "DEFERRED_TO_SUPERVISOR")]),
        (401, True, [("unclassified", "TERMINAL_HTTP_STATUS")]),
    ],
)
async def test_provider_warning_fields_are_consistent(
    status, allow_retry, events_and_reasons, caplog, monkeypatch
):
    times = iter((1.0, 1.125, 10.0, 10.25))
    monkeypatch.setattr(failures, "perf_counter", lambda: next(times))

    async def fail() -> None:
        raise RuntimeError("wrapper") from _http_status(status)

    expected_error = RuntimeError if status == 401 else ExecutionFailed
    with caplog.at_level("WARNING"), pytest.raises(expected_error):
        await invoke_provider(fail, base_delay_seconds=0, can_retry=lambda: allow_retry)

    formatter = JsonLogFormatter()
    records = [
        json.loads(formatter.format(rec))
        for rec in caplog.records
        if rec.name == failures.__name__
    ]
    assert len(records) == len(events_and_reasons)
    for index, (record, (event, reason)) in enumerate(
        zip(records, events_and_reasons, strict=True)
    ):
        assert record["event"] == f"provider.call_{event}"
        assert record["retry_reason"] == reason
        assert record["error_chain"] == "RuntimeError<-HTTPStatusError"
        assert record["status_code"] == status
        assert record["attempt"] == index + 1
        assert record["max_attempts"] == 2
        assert record["duration_ms"] == (125.0, 250.0)[index]
        assert "message=fixture" in record["message"]
