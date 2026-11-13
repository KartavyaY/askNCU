"""Settings for the chat service (env prefix CHAT_). Nothing else reads these.

Never name a field `url` or `timeout_s`: they would read CHAT_URL / CHAT_TIMEOUT_S, which
are the monolith's (and later the gateway's) client settings for this service in the same
.env.
"""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", env_prefix="CHAT_"
    )

    # Question and conversation limits
    max_question_chars: int = Field(1000, gt=0)
    max_history_turns: int = Field(6, ge=0)
    max_history_chars: int = Field(4000, ge=0)  # keeps requests inside free-tier token limits

    # LLM service (internal URL; it alone holds the API keys). The read timeout must outlast
    # the service's worst-case wait before the first text: Gemini (60 s timeout, 2 attempts,
    # ~5 s backoff = ~125 s) then Groq (60 s timeout, 3 tries = ~180 s) = ~305 s, so 320 s.
    # A shorter value would cut off a fallback that is still running.
    llm_url: str = "http://127.0.0.1:8002"
    llm_connect_timeout_s: float = Field(5.0, gt=0)
    llm_read_timeout_s: float = Field(320.0, gt=0)

    # Search service (internal URL; read only: only documents writes to it)
    search_url: str = "http://127.0.0.1:8003"
    search_timeout_s: float = Field(30.0, gt=0)

    # Host headers accepted (DNS-rebinding guard); add the service name used inside Compose.
    allowed_hosts: list[str] = ["127.0.0.1", "localhost", "chat"]

    # Internal service on a private network: its /metrics is never published.
    metrics_enabled: bool = True
    otel_exporter_otlp_endpoint: str | None = None
    log_json: bool = False


@lru_cache
def get_settings() -> Settings:
    return Settings()
