"""Rescore replay keeps recorded model responses aligned with the agent."""

from __future__ import annotations

import httpx


def _request(schema_name: str | None) -> httpx.Request:
    body: dict[str, object] = {"messages": []}
    if schema_name:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": schema_name}}
    return httpx.Request("POST", "http://replay.local/v1/chat/completions", json=body)


def test_replay_reproduces_recorded_router_failure_without_consuming_agent_responses() -> None:
    import asyncio

    from benchmark.runner.rescore import (
        _recorded_router_failure_status,
        _ReplayTransport,
    )

    trace = [{"event": "turn_route", "fallback": True, "failure": "UPSTREAM_RATE_LIMIT", "status_code": 429}]
    status = _recorded_router_failure_status(trace)
    assert status == 429
    transport = _ReplayTransport([{"id": "agent-1"}], router_failure_status=status)

    async def run() -> list[int]:
        return [
            (await transport.handle_async_request(_request("TurnRoute"))).status_code,
            (await transport.handle_async_request(_request(None))).status_code,
        ]

    assert asyncio.run(run()) == [429, 200]


def test_recorded_router_success_keeps_positional_replay() -> None:
    from benchmark.runner.rescore import _recorded_router_failure_status

    trace = [
        {"event": "model_response", "structured_output": "TurnRoute"},
        {"event": "turn_route", "fallback": False},
    ]
    assert _recorded_router_failure_status(trace) is None
