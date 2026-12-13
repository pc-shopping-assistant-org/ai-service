import json

import httpx
import pytest
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from ai_service.capabilities.assistant.source_quotes import (
    QuotedRequirementDraft,
    QuotedTaskBatch,
)
from ai_service.config.settings import Settings
from ai_service.infrastructure.providers.factory import build_model_provider
from ai_service.infrastructure.providers.qwen import QwenChatClient, QwenModelProvider
from ai_service.infrastructure.providers.qwen_protocol import prepare_qwen_request


def test_qwen_requires_own_endpoint_and_never_uses_cloud_keys():
    with pytest.raises(ValueError, match="QWEN_BASE_URL"):
        build_model_provider(Settings(_env_file=None, provider="qwen"))
    provider = build_model_provider(
        Settings(
            _env_file=None,
            provider="qwen",
            qwen_base_url="http://localhost:8001/v1",
        )
    )
    assert isinstance(provider, QwenModelProvider) and provider.name == "qwen"


def test_structured_schema_is_added_once_without_mutating_canonical_input():
    request = {
        "messages": [
            {"role": "system", "content": "Extract"},
            {"role": "user", "content": "RAM 32GB"},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "QuotedRequirementDraft",
                "schema": QuotedRequirementDraft.model_json_schema(),
            },
        },
    }
    before = json.dumps(request)
    prepared = prepare_qwen_request(request)
    assert "response_format" not in prepared
    assert "QuotedRequirementDraft" in prepared["messages"][0]["content"]
    assert json.dumps(request) == before


@pytest.mark.asyncio
async def test_turn_router_uses_configured_model_and_native_schema():
    from ai_service.capabilities.assistant.react.action_policy import TurnRoute

    async def respond(request):
        body = json.loads(request.content)
        assert body["model"] == "qwen3:8b-16k"
        assert body["response_format"]["json_schema"]["schema"] == TurnRoute.model_json_schema()
        assert "tools" not in body
        return httpx.Response(200, json={"choices": [{
            "message": {"role": "assistant", "content": json.dumps({
                "intents": ["GENERAL"], "slots": [], "sources": [],
                "mutation_intent": False, "requires_clarification": False,
            })},
            "finish_reason": "stop"
        }]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        provider = QwenModelProvider(
            base_url="http://qwen.test/v1", model_name="qwen3:8b-16k",
            client=QwenChatClient("http://qwen.test/v1", client=http),
        )
        model = provider.create_model().with_structured_output(TurnRoute)
        assert (await model.ainvoke([HumanMessage("TDP là gì?")])).intents == ["GENERAL"]


@pytest.mark.asyncio
async def test_constrained_submission_sends_schema_to_same_qwen_model():
    async def respond(request):
        body = json.loads(request.content)
        assert body["model"] == "gearpc-adapter"
        assert "tools" not in body and "tool_choice" not in body
        assert body["response_format"] == response_format
        assert body["messages"] == [{"role": "user", "content": "GPU"}]
        return httpx.Response(200, json={"choices": [{
            "message": {"role": "assistant", "content": '{"results":[]}'},
            "finish_reason": "stop"
        }]})

    response_format = {"type": "json_schema", "json_schema": {
        "name": "submit_result", "schema": {"type": "object"}
    }}
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        provider = QwenModelProvider(
            Settings(_env_file=None, qwen_base_url="http://qwen.test/v1",
                     qwen_model_name="gearpc-adapter", qwen_submission_mode="constrained"),
            client=QwenChatClient("http://qwen.test/v1", client=http),
        )
        assert provider.submission_mode == "constrained"
        model = provider.create_model().bind_tools([], response_format=response_format)
        response = await model.ainvoke([HumanMessage("GPU")])
        assert response.content == '{"results":[]}'


@pytest.mark.asyncio
async def test_native_tools_and_structured_heads_route_without_network():
    class Auxiliary(BaseModel):
        selected: bool

    requests = []

    async def respond(request):
        body = json.loads(request.content)
        requests.append(body)
        if body.get("tools"):
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "s1",
                        "type": "function",
                        "function": {
                            "name": "search_web",
                            "arguments": '{"query":"GPU"}',
                        },
                    }
                ],
            }
        else:
            prompt = body["messages"][0]["content"]
            message = {
                "role": "assistant",
                "content": (
                    '{"schema_version":2,"items":[]}'
                    if "QuotedRequirementDraft" in prompt
                    else '{"tasks":[{"kind":"ANSWER","quote":"x"}]}'
                    if "QuotedTaskBatch" in prompt
                    else '{"selected":true}'
                ),
            }
        return httpx.Response(
            200,
            json={
                "choices": [{"message": message, "finish_reason": "stop"}],
                "usage": {"total_tokens": 20},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        client = QwenChatClient("http://qwen.test/v1", client=http)
        provider = QwenModelProvider(
            Settings(
                _env_file=None,
                qwen_base_url="http://qwen.test/v1",
                qwen_model_name="gearpc-adapter",
            ),
            client=client,
        )
        model = provider.create_model()
        tool = await model.bind_tools(
            [{"name": "search_web", "parameters": {"type": "object"}}]
        ).ainvoke([HumanMessage("GPU")])
        assert tool.tool_calls[0]["name"] == "search_web"
        assert requests[-1]["parallel_tool_calls"] is False
        assert requests[-1]["chat_template_kwargs"] == {"enable_thinking": False}
        for choice in ("required", "search_web"):
            await model.bind_tools(
                [{"name": "search_web", "parameters": {"type": "object"}}],
                tool_choice=choice,
            ).ainvoke([HumanMessage("GPU")])
            assert requests[-1]["tool_choice"] == (
                "required"
                if choice == "required"
                else {"type": "function", "function": {"name": choice}}
            )
        requirement = await model.with_structured_output(
            QuotedRequirementDraft, method="json_schema"
        ).ainvoke([("human", "RAM")])
        assert requirement == QuotedRequirementDraft(items=[])
        requirement_request = requests[-1]
        task_batch = await model.with_structured_output(
            QuotedTaskBatch, method="json_schema"
        ).ainvoke([("human", "task")])
        assert task_batch.tasks[0].kind == "ANSWER"
        expected_runtime_request = prepare_qwen_request(
            {
                "messages": [{"role": "user", "content": "RAM"}],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "QuotedRequirementDraft",
                        "schema": QuotedRequirementDraft.model_json_schema(),
                    },
                },
            }
        )
        assert requirement_request["messages"] == expected_runtime_request["messages"]
        assert "response_format" not in requirement_request
        await model.with_structured_output(Auxiliary, method="json_schema").ainvoke(
            [("human", "choose")]
        )
        assert requests[-1]["model"] == "Qwen/Qwen3-8B"
        assert [request["model"] for request in requests] == [
            "gearpc-adapter",
            "gearpc-adapter",
            "gearpc-adapter",
            "gearpc-adapter",
            "gearpc-adapter",
            "Qwen/Qwen3-8B",
        ]
        await provider.aclose()
        with pytest.raises(RuntimeError, match="closed"):
            provider.create_model()


@pytest.mark.asyncio
async def test_truncation_is_failure_and_no_automatic_retry():
    attempts = []

    async def respond(request):
        attempts.append(request)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "{}"},
                        "finish_reason": "length",
                    }
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        client = QwenChatClient("http://qwen.test/v1", client=http)
        with pytest.raises(ValueError, match="TRUNCATED"):
            await client.complete(
                {"messages": [{"role": "user", "content": "hello"}]},
                model="Qwen/Qwen3-8B",
            )
    assert len(attempts) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("with_draft_sink", [False, True])
async def test_qwen_plugs_into_existing_native_react_adapter(with_draft_sink):
    from ai_service.capabilities.assistant.react.contracts import ToolName
    from ai_service.infrastructure.providers.react_model import NativeFlexibleModel

    async def respond(request):
        payload = json.loads(request.content)
        assert [tool["function"]["name"] for tool in payload["tools"]] == [
            "search_web",
            "propose_requirements",
        ]
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "s1",
                                    "type": "function",
                                    "function": {
                                        "name": "search_web",
                                        "arguments": '{"query":"GPU"}',
                                    },
                                }
                            ],
                        },
                    }
                ]
            },
        )

    async def draft_sink(text, replace):
        raise AssertionError(
            "Non-streaming Qwen calls should leave publication to the graph"
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        provider = QwenModelProvider(
            Settings(_env_file=None, qwen_base_url="http://qwen.test/v1"),
            client=QwenChatClient("http://qwen.test/v1", client=http),
        )
        decision = await NativeFlexibleModel(
            provider, text_sink=draft_sink if with_draft_sink else None
        ).decide("GPU", [], (ToolName.SEARCH_WEB,), None)
        assert decision.action.kind == "CALL_TOOLS"
        assert decision.action.calls[0].arguments == {"query": "GPU"}
