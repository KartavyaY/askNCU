"""Settings for the feedback service. Nothing else reads the environment.

All variables carry the FEEDBACK_ prefix (FEEDBACK_DATA_DIR, FEEDBACK_METRICS_ENABLED, ...),
so they never clash with the monolith's settings in a shared .env."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", env_prefix="FEEDBACK_"
    )

    data_dir: Path = Path("data")
    # Host names this service answers to (DNS-rebinding guard); the last is its Compose name.
    allowed_hosts: list[str] = ["127.0.0.1", "localhost", "feedback"]

    # Internal service on a private network: its /metrics is never published.
    metrics_enabled: bool = True
    otel_exporter_otlp_endpoint: str | None = None
    log_json: bool = False

    @property
    def db_path(self) -> Path:
        return self.data_dir / "askncu.db"


@lru_cache
def get_settings() -> Settings:
    return Settings()
