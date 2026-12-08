"""Allowlisted SDK failures only; malformed output/programming bugs stay terminal."""

import asyncio
import logging
import random
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from ai_service.capabilities.assistant.recovery_policy import RetryFailure
from ai_service.infrastructure.execution.supervisor import ExecutionFailed
from ai_service.infrastructure.observability import step

logger = logging.getLogger(__name__)

TRANSIENT_RETRY_FAILURES = frozenset(
    {
        RetryFailure.UPSTREAM_SERVER_ERROR,
        RetryFailure.UPSTREAM_RATE_LIMIT,
    }
)
DEFAULT_PROVIDER_MAX_RETRIES = 2
DEFAULT_PROVIDER_BACKOFF_SECONDS = 1.0
MAX_PROVIDER_ERROR_MESSAGE_CHARS = 240
_PROVIDER_TRANSPORT_MODULE_PREFIXES = (
    "aiohttp.",
    "google.genai.",
    "langchain_google_genai.",
    "httpx.",
    "httpcore.",
    "openai.",
)


def _is_provider_transport_timeout(error: BaseException) -> bool:
    """Distinguish aiohttp/SDK HTTP timeouts from application-level TimeoutError."""
    if not isinstance(error, TimeoutError):
        return False
    tb = error.__traceback__
    while tb is not None:
        module_name = tb.tb_frame.f_globals.get("__name__", "")
        if isinstance(module_name, str) and module_name.startswith(
            _PROVIDER_TRANSPORT_MODULE_PREFIXES
        ):
            return True
        tb = tb.tb_next
    return False


def provider_failure(error: Exception) -> RetryFailure | None:
    if isinstance(error, httpx.TimeoutException) or _is_provider_transport_timeout(
        error
    ):
        return RetryFailure.UPSTREAM_TIMEOUT
    if isinstance(error, httpx.HTTPStatusError):
        if error.response.status_code == 429:
            return RetryFailure.UPSTREAM_RATE_LIMIT
        if 500 <= error.response.status_code < 600:
            return RetryFailure.UPSTREAM_SERVER_ERROR
        return None
    module = type(error).__module__
    if module.startswith("openai"):
        from openai import APIStatusError, APITimeoutError

        if isinstance(error, APITimeoutError):
            return RetryFailure.UPSTREAM_TIMEOUT
        if isinstance(error, APIStatusError):
            if error.status_code == 429:
                return RetryFailure.UPSTREAM_RATE_LIMIT
            if 500 <= error.status_code < 600:
                return RetryFailure.UPSTREAM_SERVER_ERROR
    elif module.startswith(("google.genai.errors", "langchain_google_genai")):
        from google.genai.errors import APIError

        upstream = error if isinstance(error, APIError) else error.__cause__
        if isinstance(upstream, APIError):
            if upstream.code == 429:
                return RetryFailure.UPSTREAM_RATE_LIMIT
            if upstream.code == 504:
                return RetryFailure.UPSTREAM_TIMEOUT
            if 500 <= upstream.code < 600:
                return RetryFailure.UPSTREAM_SERVER_ERROR
    return None


def provider_error_details(error: Exception) -> dict[str, Any]:
    """Extract safe structured diagnostics for observability without leaking secrets."""
    status_code: int | None = None
    upstream_status: str | None = None
    raw_message: str | None = None

    if isinstance(error, httpx.HTTPStatusError):
        status_code = error.response.status_code
        raw_message = error.response.text or str(error)
    elif isinstance(error, httpx.TimeoutException):
        raw_message = str(error)
    else:
        module = type(error).__module__
        if module.startswith("openai"):
            from openai import APIStatusError

            if isinstance(error, APIStatusError):
                status_code = error.status_code
            raw_message = getattr(error, "message", None) or str(error)
        elif module.startswith(("google.genai.errors", "langchain_google_genai")):
            from google.genai.errors import APIError

            upstream = error if isinstance(error, APIError) else error.__cause__
            if isinstance(upstream, APIError):
                status_code = upstream.code
                status_val = getattr(upstream, "status", None)
                upstream_status = str(status_val) if status_val is not None else None
                raw_message = getattr(upstream, "message", None) or str(upstream)
            else:
                raw_message = str(error)
        else:
            raw_message = str(error)

    message = " ".join(str(raw_message or "").split())[:MAX_PROVIDER_ERROR_MESSAGE_CHARS]
    return {
        "error_type": type(error).__name__,
        "status_code": status_code,
        "upstream_status": upstream_status,
        "message": message,
    }


async def invoke_provider[T](
    dispatch: Callable[[], Awaitable[T]],
    *,
    max_retries: int = DEFAULT_PROVIDER_MAX_RETRIES,
    base_delay_seconds: float = DEFAULT_PROVIDER_BACKOFF_SECONDS,
    can_retry: Callable[[], bool] | None = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> T:
    total_attempts = max(1, max_retries + 1)
    for attempt in range(1, total_attempts + 1):
        try:
            with step("model.call"):
                return await dispatch()
        except Exception as error:
            failure = provider_failure(error)
            if failure is None:
                raise
            details = provider_error_details(error)
            retryable_now = (
                attempt < total_attempts
                and failure in TRANSIENT_RETRY_FAILURES
                and (can_retry is None or can_retry())
            )
            if retryable_now:
                delay = (
                    base_delay_seconds
                    * (2 ** (attempt - 1))
                    * random.uniform(0.85, 1.15)
                    if base_delay_seconds > 0
                    else 0.0
                )
                logger.warning(
                    "provider.call_retrying failure=%s error_type=%s status_code=%s "
                    "upstream_status=%s attempt=%s/%s delay_s=%.2f message=%s",
                    failure.value,
                    details["error_type"],
                    details["status_code"],
                    details["upstream_status"],
                    attempt,
                    total_attempts,
                    delay,
                    details["message"],
                )
                if delay > 0:
                    await sleep(delay)
                continue
            logger.warning(
                "provider.call_failed failure=%s error_type=%s status_code=%s "
                "upstream_status=%s attempt=%s/%s message=%s",
                failure.value,
                details["error_type"],
                details["status_code"],
                details["upstream_status"],
                attempt,
                total_attempts,
                details["message"],
            )
            raise ExecutionFailed(failure) from error
    raise AssertionError("unreachable")
