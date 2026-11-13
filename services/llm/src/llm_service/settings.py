"""Settings for the llm service. Nothing else reads the environment (or holds API keys).

Service options carry the LLM_ prefix (LLM_PROVIDER, LLM_MAX_TOKENS, LLM_METRICS_ENABLED,
...). The provider keys and model names keep their familiar unprefixed names
(GEMINI_API_KEY, GEMINI_MODEL, GROQ_API_KEY, GROQ_MODEL)."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

Provider = Literal["gemini", "groq"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        env_prefix="LLM_",
        populate_by_name=True,
    )

    # The primary provider is tried first; the other one (if its key and model are set)
    # is the fallback when the primary is busy.
    provider: Provider = "gemini"
    gemini_api_key: SecretStr = Field(SecretStr(""), validation_alias="GEMINI_API_KEY")
    gemini_model: str = Field("", validation_alias="GEMINI_MODEL")
    groq_api_key: SecretStr = Field(SecretStr(""), validation_alias="GROQ_API_KEY")
    groq_model: str = Field("", validation_alias="GROQ_MODEL")
    max_tokens: int = 2000  # reasoning models spend part of this on thinking
    temperature: float = 0.2

    # Host names this service answers to (DNS-rebinding guard); the last is its Compose name.
    allowed_hosts: list[str] = ["127.0.0.1", "localhost", "llm"]

    # Internal service on a private network: its /metrics is never published.
    metrics_enabled: bool = True
    otel_exporter_otlp_endpoint: str | None = None
    log_json: bool = False


@lru_cache
def get_settings() -> Settings:
    return Settings()
