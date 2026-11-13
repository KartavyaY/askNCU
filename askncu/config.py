"""Settings for the CLIs and evals (service URLs and timeouts), from environment variables
and `.env`. The web app is the gateway service, with its own settings."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM service (internal URL, for the evals' settings stamp; it alone holds the API keys).
    # The read timeout must outlast the service's worst-case wait before the first text:
    # Gemini (60 s timeout, 2 attempts, ~5 s backoff = ~125 s) then Groq (60 s timeout,
    # 3 tries = ~180 s) = ~305 s, so 320 s.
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

    # Chat service (internal URL; it owns the prompt, citations and the question limits, its
    # own CHAT_MAX_* settings). The read timeout is the longest silent gap in a stream: it
    # must exceed the chat service's own waits (search 30 s + llm 320 s).
    chat_url: str = "http://127.0.0.1:8001"
    chat_connect_timeout_s: float = Field(5.0, gt=0)
    chat_timeout_s: float = Field(380.0, gt=0)


@lru_cache
def get_settings() -> Settings:
    return Settings()
