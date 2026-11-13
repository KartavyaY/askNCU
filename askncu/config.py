"""Application settings, loaded from environment variables and `.env`."""

from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM service (internal URL; it alone holds the API keys). The chat read timeout must
    # outlast the service's worst-case wait before the first text: Gemini (60 s timeout,
    # 2 attempts, ~5 s backoff = ~125 s) then Groq (60 s timeout, 3 tries = ~180 s) = ~305 s,
    # so 320 s. A shorter value would cut off a fallback that is still running.
    llm_url: str = "http://127.0.0.1:8002"
    llm_connect_timeout_s: float = Field(5.0, gt=0)
    llm_read_timeout_s: float = Field(320.0, gt=0)

    # Search service (internal URL; it alone opens the index and loads the embedding model).
    # Retrieval settings (TOP_K, MIN_SCORE, ...) are its SEARCH_* variables.
    search_url: str = "http://127.0.0.1:8003"
    search_timeout_s: float = Field(30.0, gt=0)

    # Documents service (internal URL; it owns the sources folder, ingestion and the
    # indexer). The short timeout is for list, re-index and re-index status. Upload and delete
    # use the long one: a delete waits for the documents -> search calls (5 + 30 s to list ids,
    # then 5 + 600 s to delete), so it must exceed 640 s.
    documents_url: str = "http://127.0.0.1:8004"
    documents_timeout_s: float = Field(30.0, gt=0)
    documents_write_timeout_s: float = Field(660.0, gt=0)

    # Chat
    max_question_chars: int = 1000
    max_history_turns: int = 6
    max_history_chars: int = 4000  # keeps requests inside free-tier token limits

    # Admin panel
    admin_username: str = "admin"
    admin_password_hash: SecretStr = SecretStr("")
    session_secret: SecretStr = SecretStr("")
    admin_session_hours: float = Field(8, gt=0)

    # Feedback service (internal URL; never exposed to browsers)
    feedback_url: str = "http://127.0.0.1:8005"
    feedback_timeout_s: float = Field(5.0, gt=0)

    # Observability (all off by default)
    otel_exporter_otlp_endpoint: str | None = None
    metrics_enabled: bool = False
    log_json: bool = False


@lru_cache
def get_settings() -> Settings:
    return Settings()
