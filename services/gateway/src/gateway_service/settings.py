"""Settings for the gateway (env prefix GATEWAY_), except the admin sign-in fields.

The four admin fields keep their old unprefixed names (ADMIN_USERNAME, ADMIN_PASSWORD_HASH,
SESSION_SECRET, ADMIN_SESSION_HOURS) through `validation_alias`, so an existing `.env` keeps
working. `AliasChoices` also accepts the lower-case field name, which is how tests pass them as
arguments; the GATEWAY_ADMIN_* environment names are NOT read (an alias is never prefixed).

Never name a field `url` or `timeout_s`: they would read GATEWAY_URL / GATEWAY_TIMEOUT_S.
The gateway has no metrics setting on purpose: it is the only network-facing process and
never serves `/metrics`.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        env_prefix="GATEWAY_",
    )

    # Static pages (chat page and admin page). Relative to the working directory; the
    # Dockerfile sets GATEWAY_WEB_DIR=/app/web.
    web_dir: Path = Path("web")

    # Admin panel sign-in (unprefixed names, kept from the monolith)
    admin_username: str = Field(
        "admin", validation_alias=AliasChoices("ADMIN_USERNAME", "admin_username")
    )
    admin_password_hash: SecretStr = Field(
        SecretStr(""), validation_alias=AliasChoices("ADMIN_PASSWORD_HASH", "admin_password_hash")
    )
    session_secret: SecretStr = Field(
        SecretStr(""), validation_alias=AliasChoices("SESSION_SECRET", "session_secret")
    )
    admin_session_hours: float = Field(
        8, gt=0, validation_alias=AliasChoices("ADMIN_SESSION_HOURS", "admin_session_hours")
    )

    # Chat service (internal URL; it owns the prompt, citations and question limits). The read
    # timeout is the longest silent gap allowed in a stream: it must exceed the chat service's
    # worst wait before the first text (search connect 5 + read 30, llm connect 5 + read 320
    # = 360 s), hence 380.
    chat_url: str = "http://127.0.0.1:8001"
    chat_connect_timeout_s: float = Field(5.0, gt=0)
    chat_timeout_s: float = Field(380.0, gt=0)
    # The page sends up to 6 turns of 4000 chars plus a 1000-char question: about 75 KB in
    # Devanagari (3 bytes a char). The cap only stops abuse; chat validates the content.
    max_chat_body_bytes: int = Field(1024 * 1024, gt=0)

    # Feedback service (internal URL; reading feedback is admin-only)
    feedback_url: str = "http://127.0.0.1:8005"
    feedback_timeout_s: float = Field(5.0, gt=0)

    # Documents service (internal URL). The short timeout is for list, re-index and status.
    # Upload and delete use the long one: a delete waits for the documents -> search calls
    # (5 + 30 s to list ids, then 5 + 600 s to delete), so it must exceed 640 s.
    documents_url: str = "http://127.0.0.1:8004"
    documents_timeout_s: float = Field(30.0, gt=0)
    documents_write_timeout_s: float = Field(660.0, gt=0)

    # Only for the combined /health
    search_url: str = "http://127.0.0.1:8003"
    llm_url: str = "http://127.0.0.1:8002"
    health_timeout_s: float = Field(2.0, gt=0)

    # Observability (traces and JSON logs; never /metrics)
    otel_exporter_otlp_endpoint: str | None = None
    log_json: bool = False


@lru_cache
def get_settings() -> Settings:
    return Settings()
