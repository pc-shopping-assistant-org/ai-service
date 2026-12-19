from functools import lru_cache
from typing import Literal

from pydantic import AliasChoices, Field, HttpUrl, JsonValue, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from ai_service.config.enums import (
    AIProvider,
    EmbeddingProviderKind,
    LogLevel,
    RetrievalBackend,
    RoutingMode,
)
from ai_service.config.qwen import (
    QWEN_MODEL_ID,
    QWEN_REQUEST_TIMEOUT_SECONDS,
    SubmissionMode,
)


class Settings(BaseSettings):
    """Runtime configuration for the AI boundary.

    Settings construction and tooling do not open resources. Server startup
    requires the V2 database/auth/catalog/model configuration, without fallback.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="AI_",
        env_ignore_empty=True,
        extra="ignore",
    )

    backend_api_url: str = "http://localhost:8080/api/v1"
    search_api_url: str | None = Field(
        default=None,
        validation_alias=AliasChoices("AI_SEARCH_API_URL", "SEARCH_API_URL"),
    )
    request_timeout_seconds: float = 5.0
    conversation_max_messages: int = 20
    database_url: SecretStr | None = None
    hardware_catalog_mapping: dict[str, JsonValue] | None = None
    web_research_sources: dict[str, JsonValue] | None = None
    web_search_provider: Literal["duckduckgo", "tavily"] = "duckduckgo"
    tavily_api_key: SecretStr | None = None
    otlp_endpoint: HttpUrl | None = None
    action_routing_mode: RoutingMode | None = RoutingMode.LLM
    action_routing_recovery: bool = True
    action_semantic_repair: bool = False

    @field_validator("action_routing_mode", mode="before")
    @classmethod
    def _coerce_legacy_routing_mode(cls, value: object) -> object:
        # Legacy RULE_BASED routing was removed; coerce old env configs safely to OFF.
        if isinstance(value, str) and value.strip().lower() == "rule_based":
            return RoutingMode.OFF
        return value
    log_level: LogLevel = LogLevel.INFO
    jwt_jwks_url: HttpUrl | None = None
    jwt_issuer: str = Field(default="http://identity-service", min_length=1)
    jwt_audience: str = Field(default="pc-shopping-api", min_length=1)

    def require_stateful_configuration(self) -> "Settings":
        """Fail startup before opening resources; construction/OpenAPI stay I/O-free."""
        if self.database_url is None or self.jwt_jwks_url is None:
            raise ValueError("Stateful mode requires AI_DATABASE_URL and AI_JWT_JWKS_URL")
        if not self.database_url.get_secret_value().startswith("postgresql+psycopg://"):
            raise ValueError("AI_DATABASE_URL must use postgresql+psycopg")
        if not self.models_config_path or not self.models_config_path.strip():
            raise ValueError(
                "Stateful execution requires AI_MODELS_CONFIG_PATH pointing to a YAML model config"
            )
        from ai_service.config.models import load_model_catalog

        load_model_catalog(self.models_config_path.strip())
        return self

    models_config_path: str | None = None

    retrieval_backend: RetrievalBackend = RetrievalBackend.BACKEND
    qdrant_url: str | None = Field(
        default=None,
        validation_alias=AliasChoices("AI_QDRANT_URL", "QDRANT_URL"),
    )
    qdrant_collection: str = "products"
    embedding_api_url: str | None = Field(
        default=None,
        validation_alias=AliasChoices("AI_EMBEDDING_API_URL", "EMBEDDING_API_URL"),
    )
    embedding_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("AI_EMBEDDING_API_KEY", "EMBEDDING_API_KEY"),
    )
    embedding_provider: EmbeddingProviderKind = EmbeddingProviderKind.HTTP
    embedding_dimension: int = Field(default=384, ge=2, le=4096)
    embedding_model_name: str = Field(
        default="BAAI/bge-m3",
        min_length=1,
        validation_alias=AliasChoices("AI_EMBEDDING_MODEL", "EMBEDDING_MODEL"),
    )
    embedding_cache_dir: str = Field(
        default="/var/cache/ai-service/huggingface",
        min_length=1,
        validation_alias=AliasChoices("AI_EMBEDDING_CACHE_DIR", "HF_HOME"),
    )
    embedding_preload_on_startup: bool = Field(
        default=False,
        validation_alias=AliasChoices(
            "AI_EMBEDDING_PRELOAD_ON_STARTUP",
            "EMBEDDING_PRELOAD_ON_STARTUP",
        ),
    )
    embedding_max_length: int = Field(default=512, ge=32, le=8192)
    embedding_batch_size: int = Field(default=32, ge=1, le=256)
    provider: AIProvider = AIProvider.FALLBACK
    model_name: str | None = None
    openai_model_name: str = "gpt-4o-mini"
    gemini_model_name: str = "gemini-2.5-flash"
    gemini_max_output_tokens: int = Field(default=2048, ge=1)
    gemini_reasoning_effort: Literal["minimal", "low", "medium", "high"] = "low"
    qwen_base_url: HttpUrl | None = None
    qwen_submission_mode: SubmissionMode = SubmissionMode.NATIVE
    qwen_model_name: str = Field(default=QWEN_MODEL_ID, min_length=1)
    qwen_api_key: SecretStr | None = None
    qwen_max_tokens: int = Field(default=2048, ge=1)
    qwen_request_timeout_seconds: float = Field(default=QWEN_REQUEST_TIMEOUT_SECONDS, gt=0)
    openai_base_url: HttpUrl | None = Field(
        default=None,
        validation_alias=AliasChoices("AI_OPENAI_BASE_URL", "OPENAI_BASE_URL"),
    )
    openai_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("AI_OPENAI_API_KEY", "OPENAI_API_KEY"),
    )
    gemini_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "AI_GEMINI_API_KEY",
            "GOOGLE_API_KEY",
            "GEMINI_API_KEY",
        ),
    )
    model_system_prompt: str = (
        "You are a PC shopping assistant. Answer in Vietnamese when the user "
        "uses Vietnamese. Use only the catalog context supplied in the prompt; "
        "do not invent prices, stock, specifications or product availability. "
        "If the context is insufficient, say so clearly."
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
