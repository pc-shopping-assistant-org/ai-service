from collections.abc import AsyncIterator
from uuid import UUID

import httpx
import pytest
import pytest_asyncio
from pydantic import ValidationError

from ai_service.api.dependencies import get_assistant_service
from ai_service.application.deterministic_answer_generator import (
    DeterministicAnswerGenerator,
)
from ai_service.application.ports.assistant import AssistantUseCase
from ai_service.application.use_cases.assistant import AssistantService
from ai_service.capabilities.assistant.graphs.comparison import normalize_comparison
from ai_service.capabilities.assistant.graphs.shopping import normalize_shopping
from ai_service.config.settings import get_settings
from ai_service.context.manager import ConversationManager
from ai_service.infrastructure.graph.langgraph_runner import LangGraphRunner
from ai_service.main import app
from ai_service.schemas.response import ApiResponse
from ai_service.services.retriever import BackendCatalogRetriever


@pytest_asyncio.fixture
async def api_client() -> AsyncIterator[httpx.AsyncClient]:
    # ASGI transport avoids TestClient's cross-thread blocking portal, and the
    # backend stub keeps HTTP/SSE tests independent of local services and secrets.
    class CatalogFixture:
        async def search_products(self, query: str, limit: int = 10) -> list[dict]:
            return []

        async def get_product(self, product_id: UUID) -> dict | None:
            return None

    backend = CatalogFixture()
    runtime_settings = get_settings()
    service = AssistantService(
        backend_client=backend,
        context_manager=ConversationManager(runtime_settings),
        answer_generator=DeterministicAnswerGenerator(),
        retriever=BackendCatalogRetriever(backend),
        settings=runtime_settings,
        shopping_graph_runner=LangGraphRunner(normalize_shopping),
        comparison_graph_runner=LangGraphRunner(normalize_comparison),
    )

    async def assistant_override() -> AssistantUseCase:
        return service

    previous = app.dependency_overrides.get(get_assistant_service)
    app.dependency_overrides[get_assistant_service] = assistant_override
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            yield client
    finally:
        if previous is None:
            app.dependency_overrides.pop(get_assistant_service, None)
        else:
            app.dependency_overrides[get_assistant_service] = previous


@pytest.mark.asyncio
async def test_health_uses_canonical_envelope(api_client: httpx.AsyncClient) -> None:
    response = await api_client.get("/api/v1/health")

    assert response.status_code == 200
    body = response.json()
    assert list(body) == ["data", "message", "errors"]
    assert body["message"] == "HEALTH_OK"
    assert body["errors"] == []


@pytest.mark.asyncio
async def test_validation_errors_use_static_message_and_array(api_client: httpx.AsyncClient) -> None:
    response = await api_client.post("/api/v1/search", json={"query": ""})

    assert response.status_code == 422
    body = response.json()
    assert body["message"] == "VALIDATION_ERROR"
    assert isinstance(body["errors"], list)
    assert body["errors"][0]["code"] == "VALIDATION_ERROR"


@pytest.mark.asyncio
async def test_http_errors_use_canonical_envelope(api_client: httpx.AsyncClient) -> None:
    response = await api_client.get("/api/v1/does-not-exist")

    assert response.status_code == 404
    body = response.json()
    assert body["data"] is None
    assert body["message"] == "ENDPOINT_NOT_FOUND"
    assert body["errors"][0]["code"] == "ENDPOINT_NOT_FOUND"


def test_response_rejects_dynamic_top_level_message() -> None:
    with pytest.raises(ValidationError):
        ApiResponse[None](data=None, message="A translated error message")


def test_response_defaults_to_static_success_message() -> None:
    response = ApiResponse[None](data=None)

    assert response.message == "SUCCESS"


@pytest.mark.asyncio
async def test_stateless_chat_stream_is_removed_in_favor_of_v2_run_events(api_client: httpx.AsyncClient) -> None:
    response = await api_client.post("/api/v1/chat/stream", json={"message": "tìm laptop"})

    assert response.status_code == 404
    assert response.json()["message"] == "ENDPOINT_NOT_FOUND"
