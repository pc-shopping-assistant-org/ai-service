import httpx
import pytest
from google.genai.errors import APIError
from openai import APIStatusError

from ai_service.capabilities.assistant.recovery_policy import RetryFailure
from ai_service.infrastructure.execution.supervisor import ExecutionFailed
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


def test_application_timeout_is_not_assumed_to_be_a_provider_timeout():
    assert provider_failure(TimeoutError("application timeout")) is None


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


@pytest.mark.asyncio
async def test_aiohttp_client_timeout_error_is_classified_as_upstream_timeout(caplog):
    import aiohttp

    with pytest.raises(TimeoutError) as caught:
        async with (
            aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=0.001)
            ) as session,
            session.get("http://10.255.255.1"),
        ):
            pass

    assert provider_failure(caught.value) == RetryFailure.UPSTREAM_TIMEOUT

    async def fail_transport_timeout() -> str:
        async with (
            aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=0.001)
            ) as session,
            session.get("http://10.255.255.1"),
        ):
            pass
        return "unreachable"

    with caplog.at_level("WARNING"), pytest.raises(ExecutionFailed) as exc_info:
        await invoke_provider(
            fail_transport_timeout, max_retries=2, base_delay_seconds=0.0
        )
    assert exc_info.value.failure == RetryFailure.UPSTREAM_TIMEOUT
    assert any(
        "provider.call_failed" in rec.message
        and "failure=UPSTREAM_TIMEOUT" in rec.message
        and "error_type=TimeoutError" in rec.message
        for rec in caplog.records
    )


def test_bare_application_timeout_still_is_not_classified_as_upstream_timeout():
    async def raise_app_timeout():
        raise TimeoutError("application timeout")

    import asyncio

    with pytest.raises(TimeoutError) as caught:
        asyncio.run(raise_app_timeout())
    assert provider_failure(caught.value) is None
