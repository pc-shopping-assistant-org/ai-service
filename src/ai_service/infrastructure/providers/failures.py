"""Single provider-failure policy for every model SDK (httpx, openai, google-genai, aiohttp).

Classification is semantic, not per-SDK: unwrap the exception chain, then map the
first HTTP status or transport-level failure found to a ``RetryFailure``. Client
errors (4xx other than 408/429) and programming errors stay terminal.
"""

import asyncio
import logging
import random
import socket
import ssl
from collections.abc import Awaitable, Callable, Iterator
from typing import Any

import httpx

from ai_service.capabilities.assistant.recovery_policy import RetryFailure
from ai_service.infrastructure.execution.supervisor import ExecutionFailed
from ai_service.infrastructure.observability import step

try:  # aiohttp is a transitive dependency of google-genai
    import aiohttp
except ImportError:  # pragma: no cover
    aiohttp = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

# Only server-side faults are retried inside one model call. 429 is left to the
# supervisor: an immediate retry would amplify an exhausted quota.
TRANSIENT_RETRY_FAILURES = frozenset({RetryFailure.UPSTREAM_SERVER_ERROR})
DEFAULT_PROVIDER_MAX_RETRIES = 1
DEFAULT_PROVIDER_BACKOFF_SECONDS = 1.0
MAX_PROVIDER_ERROR_MESSAGE_CHARS = 240
MAX_CAUSE_CHAIN = 16

_TIMEOUT_STATUSES = frozenset({408, 504})
_CONNECTION_ERRORS: tuple[type[BaseException], ...] = (
    ConnectionError,
    ssl.SSLError,
    socket.gaierror,
    httpx.TransportError,
)


def _chain(error: BaseException) -> Iterator[BaseException]:
    """Yield the error, its ExceptionGroup members and causes (outermost first)."""
    seen: set[int] = set()
    queue: list[BaseException] = [error]
    while queue and len(seen) < MAX_CAUSE_CHAIN:
        current = queue.pop(0)
        if id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        if isinstance(current, BaseExceptionGroup):
            queue.extend(current.exceptions)
        for link in (current.__cause__, current.__context__):
            if link is not None:
                queue.append(link)


def _status_code(error: BaseException) -> int | None:
    """HTTP status carried by a known SDK error, else None."""
    if isinstance(error, httpx.HTTPStatusError):
        return error.response.status_code
    if aiohttp is not None and isinstance(error, aiohttp.ClientResponseError):
        return error.status
    module = type(error).__module__
    if module.startswith("openai"):
        from openai import APIStatusError

        if isinstance(error, APIStatusError):
            return error.status_code
    if module.startswith(("google.genai", "langchain_google_genai")):
        from google.genai.errors import APIError

        if isinstance(error, APIError) and isinstance(error.code, int):
            return error.code
    return None


def _is_timeout(error: BaseException) -> bool:
    if isinstance(error, (TimeoutError, httpx.TimeoutException)):
        return True
    if type(error).__module__.startswith("openai"):
        from openai import APITimeoutError

        return isinstance(error, APITimeoutError)
    return False


def _is_connection_failure(error: BaseException) -> bool:
    if isinstance(error, _CONNECTION_ERRORS):
        return True
    if aiohttp is not None and isinstance(error, aiohttp.ClientError):
        return True
    if type(error).__module__.startswith("openai"):
        from openai import APIConnectionError

        return isinstance(error, APIConnectionError)
    return False


def _classify_status(status: int) -> RetryFailure | None:
    if status == 429:
        return RetryFailure.UPSTREAM_RATE_LIMIT
    if status in _TIMEOUT_STATUSES:
        return RetryFailure.UPSTREAM_TIMEOUT
    if 500 <= status < 600:
        return RetryFailure.UPSTREAM_SERVER_ERROR
    return None  # other 4xx: caller bug, auth or quota policy; never retried


def provider_failure(error: BaseException) -> RetryFailure | None:
    """Map any provider/transport failure to a recovery class, None if terminal."""
    for item in _chain(error):
        status = _status_code(item)
        if status is not None:
            return _classify_status(status)
        if _is_timeout(item):
            return RetryFailure.UPSTREAM_TIMEOUT
        if _is_connection_failure(item):
            return RetryFailure.UPSTREAM_SERVER_ERROR
    return None


def provider_error_details(error: BaseException) -> dict[str, Any]:
    """Safe structured diagnostics for observability without leaking secrets."""
    status_code: int | None = None
    upstream_status: str | None = None
    raw_message: str | None = None
    source: BaseException = error
    for item in _chain(error):
        status_code = _status_code(item)
        if status_code is not None:
            source = item
            break
    if isinstance(source, httpx.HTTPStatusError):
        raw_message = source.response.text
    elif status_code is not None:
        raw_message = getattr(source, "message", None)
        status_val = getattr(source, "status", None)
        upstream_status = str(status_val) if status_val is not None else None
    raw_message = raw_message or str(source)
    message = " ".join(str(raw_message).split())[:MAX_PROVIDER_ERROR_MESSAGE_CHARS]
    return {
        "error_type": type(error).__name__,
        "root_error_type": type(source).__name__,
        "status_code": status_code,
        "upstream_status": upstream_status,
        "message": message,
    }


def _cause_chain_names(error: BaseException) -> str:
    return "<-".join(type(item).__name__ for item in _chain(error))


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
                logger.warning(
                    "provider.call_unclassified error_chain=%s message=%s",
                    _cause_chain_names(error),
                    provider_error_details(error)["message"],
                )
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
