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
from collections.abc import Awaitable, Callable, Iterator, Mapping
from enum import StrEnum
from time import perf_counter
from typing import Any, cast

import httpx
from pydantic import BaseModel

from ai_service.capabilities.assistant.recovery_policy import RetryFailure
from ai_service.infrastructure.execution.supervisor import ExecutionFailed
from ai_service.infrastructure.llm_observability import (
    LLMCallContext,
    TokenUsage,
    extract_token_usage,
    is_context_overflow_error,
    record_context_overflow,
    record_llm_call,
    with_executed_model,
)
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


class _RetryReason(StrEnum):
    TRANSIENT_FAILURE = "TRANSIENT_FAILURE"
    ATTEMPTS_EXHAUSTED = "ATTEMPTS_EXHAUSTED"
    RETRY_GUARD_REJECTED = "RETRY_GUARD_REJECTED"
    DEFERRED_TO_SUPERVISOR = "DEFERRED_TO_SUPERVISOR"
    TERMINAL_HTTP_STATUS = "TERMINAL_HTTP_STATUS"
    UNCLASSIFIED_ERROR = "UNCLASSIFIED_ERROR"


async def invoke_provider[T](
    dispatch: Callable[[], Awaitable[T]],
    *,
    max_retries: int = DEFAULT_PROVIDER_MAX_RETRIES,
    base_delay_seconds: float = DEFAULT_PROVIDER_BACKOFF_SECONDS,
    can_retry: Callable[[], bool] | None = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    call_context: LLMCallContext | None = None,
    usage_extractor: Callable[[T], TokenUsage] | None = None,
) -> T:
    total_attempts = max(1, max_retries + 1)
    for attempt in range(1, total_attempts + 1):
        started = perf_counter()
        try:
            with step("model.call") as observation:
                try:
                    result = await dispatch()
                except Exception as error:
                    if call_context is not None:
                        duration_ms = round((perf_counter() - started) * 1000, 3)
                        err_details = provider_error_details(error)
                        overflow = is_context_overflow_error(
                            error, err_details["message"]
                        )
                        if overflow:
                            record_context_overflow(
                                call_context,
                                stage="provider",
                                span=observation.span,
                            )
                        record_llm_call(
                            call_context,
                            outcome="FAILED",
                            duration_ms=duration_ms,
                            span=observation.span,
                            context_overflow=overflow,
                        )
                    raise
                if call_context is not None:
                    duration_ms = round((perf_counter() - started) * 1000, 3)
                    usage = (
                        usage_extractor(result)
                        if usage_extractor is not None
                        else extract_token_usage(result)
                    )
                    resolved_ctx = with_executed_model(call_context, result)
                    record_llm_call(
                        resolved_ctx,
                        outcome="SUCCEEDED",
                        duration_ms=duration_ms,
                        usage=usage,
                        span=observation.span,
                    )
                return result
        except Exception as error:
            duration_ms = round((perf_counter() - started) * 1000, 3)
            failure = provider_failure(error)
            details = provider_error_details(error)
            if failure is None:
                event = "provider.call_unclassified"
                reason = (
                    _RetryReason.TERMINAL_HTTP_STATUS
                    if details["status_code"] is not None
                    else _RetryReason.UNCLASSIFIED_ERROR
                )
            else:
                event = "provider.call_failed"
                if failure not in TRANSIENT_RETRY_FAILURES:
                    reason = _RetryReason.DEFERRED_TO_SUPERVISOR
                elif attempt == total_attempts:
                    reason = _RetryReason.ATTEMPTS_EXHAUSTED
                elif can_retry is not None and not can_retry():
                    reason = _RetryReason.RETRY_GUARD_REJECTED
                else:
                    event = "provider.call_retrying"
                    reason = _RetryReason.TRANSIENT_FAILURE

            retrying = reason is _RetryReason.TRANSIENT_FAILURE
            delay = (
                base_delay_seconds * (2 ** (attempt - 1)) * random.uniform(0.85, 1.15)
                if retrying and base_delay_seconds > 0
                else 0.0
            )
            fields = {
                "event": event,
                "failure": failure.value if failure is not None else None,
                "error_type": details["error_type"],
                "status_code": details["status_code"],
                "upstream_status": details["upstream_status"],
                "attempt": attempt,
                "max_attempts": total_attempts,
                "duration_ms": duration_ms,
                "error_chain": _cause_chain_names(error),
                "retry_reason": reason.value,
                "delay_s": delay,
            }
            logger.warning(
                "%(event)s failure=%(failure)s error_type=%(error_type)s "
                "status_code=%(status_code)s upstream_status=%(upstream_status)s "
                "attempt=%(attempt)s/%(max_attempts)s duration_ms=%(duration_ms).3f "
                "error_chain=%(error_chain)s retry_reason=%(retry_reason)s "
                "delay_s=%(delay_s).2f message=%(provider_message)s",
                {**fields, "provider_message": details["message"]},
                extra=fields,
            )
            if retrying:
                if delay > 0:
                    await sleep(delay)
                continue
            if failure is None:
                raise
            raise ExecutionFailed(failure) from error
    raise AssertionError("unreachable")


def _bind_structured_output(
    model: Any,
    schema: type[BaseModel],
    *,
    method: str,
) -> Any:
    """Bind structured output with include_raw=True when supported by the model."""
    try:
        return model.with_structured_output(schema, method=method, include_raw=True)
    except TypeError:
        return model.with_structured_output(schema, method=method)


async def invoke_structured_output(
    model: Any,
    schema: type[BaseModel],
    messages: list[tuple[str, str]],
    *,
    method: str,
    call_context: LLMCallContext,
    max_retries: int = DEFAULT_PROVIDER_MAX_RETRIES,
) -> object:
    """Invoke a structured-output model while capturing raw provider token usage."""
    raw_or_parsed = await invoke_provider(
        lambda: _bind_structured_output(model, schema, method=method).ainvoke(messages),
        max_retries=max_retries,
        call_context=call_context,
    )
    if isinstance(raw_or_parsed, Mapping) and "parsed" in raw_or_parsed and "raw" in raw_or_parsed:
        parsing_error = raw_or_parsed.get("parsing_error")
        parsed = raw_or_parsed.get("parsed")
        if parsing_error is not None and parsed is None:
            if isinstance(parsing_error, BaseException):
                raise parsing_error
            raise ValueError(str(parsing_error))
        return cast(object, parsed)
    return raw_or_parsed
