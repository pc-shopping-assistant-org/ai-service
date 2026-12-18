"""Managed V2 clarification/consent with an unavailable hardware backend."""

import asyncio
import json
from uuid import UUID, uuid4

import httpx
import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import create_async_engine

from ai_service.config.settings import Settings
from ai_service.infrastructure.persistence.schema import conversations
from ai_service.main import create_app


def route_response(payload: dict, *, build: bool, relation: str | None = None) -> dict:
    """The router answer a real turn stores: a BUILD request is the only direct requirement
    authority; a reply to the open question says so through pending_relation."""
    kind = "BUILD" if build else "GENERAL"
    route: dict = {
        "clauses": [{"kind": kind, "quote": payload["user_message"]}],
        "slots": [],
        "sources": [],
        "mutation_intent": build,
        "requires_clarification": False,
    }
    if relation is not None and payload.get("pending_question"):
        route["pending_relation"] = relation
    return route


@pytest.mark.asyncio
@pytest.mark.parametrize("greeting", [False, True])
async def test_build_clarification_and_unit_consent_publish_without_hardware_io(
    postgres_dsn,
    test_models_config_path,
    monkeypatch,
    greeting,
):
    owner, calls, outbound = uuid4(), [], []

    class Model:
        async def astream(self, messages):
            from langchain_core.messages import AIMessageChunk

            response = await self.ainvoke(messages)
            yield AIMessageChunk(
                content=response.content,
                tool_calls=response.tool_calls,
                additional_kwargs=response.additional_kwargs,
            )

        def bind_tools(self, tools, **kwargs):
            self.tools = {tool["name"] for tool in tools}
            return self

        def with_structured_output(self, schema, **kwargs):
            return self

        async def ainvoke(self, messages):
            if isinstance(messages[0], tuple):  # the one advisory route call per turn
                payload = json.loads(messages[1][1])
                message = payload["user_message"]
                return route_response(
                    payload,
                    build=message != "Chào bạn" and message != "32GB có cần thiết không?",
                    relation="INDEPENDENT"
                    if message == "32GB có cần thiết không?"
                    else "CONTINUE",
                )
            message = messages[1].content
            calls.append(message)
            if message == "Chào bạn":
                return AIMessage(content="Chào bạn! Tôi có thể giúp chọn linh kiện PC.")
            if message == "Build PC":
                # The typed missing-input request (65e57b6) is offered beside the proposal, but
                # a missing budget is no lookup field: the question stays the model's own text.
                assert self.tools == {
                    "search_catalog",
                    "get_product_details",
                    "ask_clarification",
                    "propose_requirements",
                }
                return AIMessage(
                    content="Ngân sách tối đa của bạn cho bộ PC là bao nhiêu?"
                )
            if message == "32GB có cần thiết không?":
                context = json.loads(
                    messages[0].content.split(" Application context (data): ", 1)[1]
                )
                assert (
                    context["pending"]["proposal"]["set_requirements"][0]["value"][
                        "amount"
                    ]
                    == 32
                )
                return AIMessage(
                    content="RAM 32GB vẫn là đề xuất chưa áp dụng; hãy cân nhắc theo nhu cầu đa nhiệm."
                )
            context = json.loads(
                messages[0].content.split(" Application context (data): ", 1)[1]
            )
            continuation_task_id = context["pending"]["task_message_id"]
            if message == "30 triệu":
                item = {
                    "target": "GOAL",
                    "subject": "SETUP",
                    "predicate": "budget",
                    "operator": "LTE",
                    "quote": message,
                    "value": 30_000_000,
                    "unit": "VND",
                }
            else:
                assert message == "RAM 32"
                item = {
                    "subject": "RAM",
                    "predicate": "capacity",
                    "quote": message,
                    "value": 32,
                }
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "proposal",
                        "name": "propose_requirements",
                        "args": {
                            "items": [item],
                            "continuation_task_id": continuation_task_id,
                        },
                    }
                ],
            )

    class Provider:
        name = "openai"

        def create_model(self):
            return Model()

        async def aclose(self):
            pass

    class Auth:
        async def authenticate(self, token):
            return owner

    def respond(request):
        outbound.append(request.url.path)
        return httpx.Response(503)

    original_client = httpx.AsyncClient

    def client_factory(**kwargs):
        if "transport" not in kwargs:
            kwargs["transport"] = httpx.MockTransport(respond)
        return original_client(**kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", client_factory)
    monkeypatch.setattr(
        "ai_service.infrastructure.providers.registry._instantiate_provider",
        lambda entry, mode: Provider(),
    )
    monkeypatch.setattr(
        "ai_service.infrastructure.stateful.JwtAuthenticator", lambda *args: Auth()
    )
    settings = Settings(
        _env_file=None,
        models_config_path=test_models_config_path,
        backend_api_url="https://catalog.test",
        database_url=postgres_dsn.replace("postgresql://", "postgresql+psycopg://", 1),
        jwt_jwks_url="http://identity.test/jwks",
    )
    app, conversation_id = create_app(settings), None
    try:
        async with (
            app.router.lifespan_context(app),
            original_client(
                transport=httpx.ASGITransport(app=app),
                base_url="http://test",
                headers={"Authorization": "Bearer fixture"},
            ) as client,
        ):
            created = await client.post("/api/v1/conversations", json={})
            assert created.status_code == 201
            conversation_id = UUID(created.json()["data"]["conversation_id"])
            path = f"/api/v1/conversations/{conversation_id}"

            async def turn(message, revision, expected_status="WAITING_INPUT", **extra):
                submitted = await client.post(
                    path + "/runs",
                    json={
                        "schema_version": 2,
                        "conversation_id": str(conversation_id),
                        "request_id": str(uuid4()),
                        "expected_revision": revision,
                        "message": message,
                        **extra,
                    },
                )
                assert submitted.status_code == 202
                run_id = submitted.json()["data"]["run_id"]
                async with asyncio.timeout(5):
                    while True:
                        view = (await client.get(path + f"/runs/{run_id}")).json()[
                            "data"
                        ]
                        if view["status"] not in {
                            "PENDING",
                            "RUNNING",
                            "FAILED_RETRYABLE",
                            "RECOVERING",
                        }:
                            assert view["status"] == expected_status, view
                            break
                        await asyncio.sleep(0.01)
                public = (await client.get(path)).json()["data"]
                assert public["revision"] == revision + 1
                assert public["flexible"]["status"] == expected_status
                return public

            revision = int(greeting)
            if greeting:
                hello = await turn("Chào bạn", 0, expected_status="COMPLETED")
                assert hello["flexible"]["task_outcomes"] == []
                assert "Chào bạn!" in hello["flexible"]["answer"]
            first = await turn("Build PC", revision)
            assert "BUDGET_REQUIRED" in first["flexible"]["missing_fields"]
            assert "ngân sách" in first["flexible"]["answer"].lower()
            budget = await turn("30 triệu", revision + 1)
            assert budget["flexible"]["task_outcomes"][0]["kind"] == "BUILD"
            assert "dùng PC chủ yếu" in budget["flexible"]["answer"]
            assert "ngân sách" not in budget["flexible"]["answer"].lower()
            second = await turn("RAM 32", revision + 2)
            pending = second["flexible"]["clarification"]
            assert pending is not None
            third = await turn(
                "GB",
                revision + 3,
                unit_reply={
                    "pending_message_id": pending["pending_message_id"],
                    "constraints_revision": 1,
                    "selections": [
                        {
                            "item_index": 0,
                            "unit": "GB",
                            "start": 0,
                            "end": 2,
                            "quote": "GB",
                        }
                    ],
                },
            )
            assert third["flexible"]["proposal"] is not None
            assert third["flexible"]["clarification"] is None
            side = await turn("32GB có cần thiết không?", revision + 4)
            assert side["flexible"]["proposal"] == third["flexible"]["proposal"]
            assert (
                side["flexible"]["task_outcomes"] == third["flexible"]["task_outcomes"]
            )
            assert "đề xuất chưa áp dụng" in side["flexible"]["answer"]
            assert calls == (["Chào bạn"] if greeting else []) + [
                "Build PC",
                "30 triệu",
                "RAM 32",
                "32GB có cần thiết không?",
            ]
            assert outbound == []
            history = (await client.get(path + "/messages")).json()["data"]["items"]
            assert [item["role"] for item in history] == ["user", "assistant"] * (
                5 + revision
            )
    finally:
        if conversation_id is not None:
            engine = create_async_engine(
                settings.database_url.get_secret_value(), hide_parameters=True
            )
            try:
                async with engine.begin() as connection:
                    await connection.execute(
                        delete(conversations).where(
                            conversations.c.id == conversation_id
                        )
                    )
            finally:
                await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_mode", ["missing", "invalid", "stale"])
async def test_pending_build_continuation_rejects_missing_invalid_or_stale_continuation_id(
    postgres_dsn,
    test_models_config_path,
    monkeypatch,
    bad_mode,
):
    """Negative test: missing, invalid, or stale continuation_task_id on a pending BUILD
    follow-up MUST fail closed without mutating canonical requirements or revision."""
    owner, stale_id = uuid4(), str(uuid4())

    class BadModel:
        async def astream(self, messages):
            from langchain_core.messages import AIMessageChunk

            response = await self.ainvoke(messages)
            yield AIMessageChunk(
                content=response.content,
                tool_calls=response.tool_calls,
                additional_kwargs=response.additional_kwargs,
            )

        def bind_tools(self, tools, **kwargs):
            return self

        def with_structured_output(self, schema, **kwargs):
            return self

        async def ainvoke(self, messages):
            if isinstance(messages[0], tuple):  # the one advisory route call per turn
                payload = json.loads(messages[1][1])
                return route_response(payload, build=True, relation="CONTINUE")
            message = messages[1].content
            if message == "Build PC":
                return AIMessage(
                    content="Ngân sách tối đa của bạn cho bộ PC là bao nhiêu?"
                )
            args: dict[str, object] = {
                "items": [
                    {
                        "target": "GOAL",
                        "subject": "SETUP",
                        "predicate": "budget",
                        "operator": "LTE",
                        "quote": message,
                        "value": 30_000_000,
                        "unit": "VND",
                    }
                ]
            }
            if bad_mode == "invalid":
                args["continuation_task_id"] = str(uuid4())
            elif bad_mode == "stale":
                args["continuation_task_id"] = stale_id
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "bad_proposal",
                        "name": "propose_requirements",
                        "args": args,
                    }
                ],
            )

    class Provider:
        name = "openai"

        def create_model(self):
            return BadModel()

        async def aclose(self):
            pass

    class Auth:
        async def authenticate(self, token):
            return owner

    original_client = httpx.AsyncClient
    monkeypatch.setattr(
        "ai_service.infrastructure.providers.registry._instantiate_provider",
        lambda entry, mode: Provider(),
    )
    monkeypatch.setattr(
        "ai_service.infrastructure.stateful.JwtAuthenticator", lambda *args: Auth()
    )
    settings = Settings(
        _env_file=None,
        models_config_path=test_models_config_path,
        backend_api_url="https://catalog.test",
        database_url=postgres_dsn.replace("postgresql://", "postgresql+psycopg://", 1),
        jwt_jwks_url="http://identity.test/jwks",
    )
    app, conversation_id = create_app(settings), None
    try:
        async with (
            app.router.lifespan_context(app),
            original_client(
                transport=httpx.ASGITransport(app=app),
                base_url="http://test",
                headers={"Authorization": "Bearer fixture"},
            ) as client,
        ):
            created = await client.post("/api/v1/conversations", json={})
            assert created.status_code == 201
            conversation_id = UUID(created.json()["data"]["conversation_id"])
            path = f"/api/v1/conversations/{conversation_id}"

            async def run_turn(message, revision):
                submitted = await client.post(
                    path + "/runs",
                    json={
                        "schema_version": 2,
                        "conversation_id": str(conversation_id),
                        "request_id": str(uuid4()),
                        "expected_revision": revision,
                        "message": message,
                    },
                )
                assert submitted.status_code == 202
                run_id = submitted.json()["data"]["run_id"]
                async with asyncio.timeout(5):
                    while True:
                        view = (await client.get(path + f"/runs/{run_id}")).json()[
                            "data"
                        ]
                        if view["status"] not in {
                            "PENDING",
                            "RUNNING",
                            "FAILED_RETRYABLE",
                            "RECOVERING",
                        }:
                            return view
                        await asyncio.sleep(0.01)

            first = await run_turn("Build PC", 0)
            assert first["status"] == "WAITING_INPUT"
            before = (await client.get(path)).json()["data"]
            assert before["revision"] == 1

            second = await run_turn("30 triệu", 1)
            assert second["status"] == "FAILED_TERMINAL"
            after = (await client.get(path)).json()["data"]
            assert after["revision"] == 1
            assert after["flexible"]["constraints_revision"] == 0
    finally:
        if conversation_id is not None:
            engine = create_async_engine(
                settings.database_url.get_secret_value(), hide_parameters=True
            )
            try:
                async with engine.begin() as connection:
                    await connection.execute(
                        delete(conversations).where(
                            conversations.c.id == conversation_id
                        )
                    )
            finally:
                await engine.dispose()
            async with AsyncPostgresSaver.from_conn_string(postgres_dsn) as saver:
                await saver.adelete_thread(str(conversation_id))
