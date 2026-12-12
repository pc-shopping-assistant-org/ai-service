"""Action selection events shared by the serving and benchmark runtimes."""

import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

logger = logging.getLogger(__name__)
_sink: ContextVar[Callable[[dict[str, Any]], None] | None] = ContextVar(
    "action_observer", default=None
)


@contextmanager
def capture_actions(sink: Callable[[dict[str, Any]], None]) -> Iterator[None]:
    token = _sink.set(sink)
    try:
        yield
    finally:
        _sink.reset(token)


def observe_action(event: str, **fields: Any) -> None:
    logger.info(event, extra={"event": event, "action_policy": fields})
    if (sink := _sink.get()) is not None:
        sink({"event": event, **fields})
