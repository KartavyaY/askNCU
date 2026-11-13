"""Settings for the documents service (env prefix DOCUMENTS_). Nothing else reads these.

Never name a field `url`, `timeout_s` or `write_timeout_s`: they would read DOCUMENTS_URL /
DOCUMENTS_TIMEOUT_S / DOCUMENTS_WRITE_TIMEOUT_S, which are the monolith's client settings for
this service in the same .env.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", env_prefix="DOCUMENTS_"
    )

    # Storage
    data_dir: Path = Path("data")
    sources_dir: Path = Path("sources")
    max_upload_mb: float = Field(20, gt=0)

    # Host headers accepted (DNS-rebinding guard); add the service name used inside Compose.
    allowed_hosts: list[str] = ["127.0.0.1", "localhost", "documents"]

    # Chunking (characters; ~4 chars per token, so ~800 tokens)
    chunk_chars: int = 3200
    chunk_overlap_chars: int = 480

    # PDF pages with no text layer are read with Gemini vision (cached on disk)
    pdf_ocr: bool = True
    ocr_dpi: int = Field(150, ge=72, le=300)
    ocr_min_interval_s: float = 4.0  # pacing: OCR shares the Gemini free-tier quota

    # LLM service (OCR only). A page can wait for provider retries and fallback.
    llm_url: str = "http://127.0.0.1:8002"
    llm_connect_timeout_s: float = Field(5.0, gt=0)
    ocr_read_timeout_s: float = Field(180.0, gt=0)

    # Search service (the only place chunks are written)
    search_url: str = "http://127.0.0.1:8003"
    search_timeout_s: float = Field(30.0, gt=0)
    index_timeout_s: float = Field(600.0, gt=0)  # upserts embed on a CPU: can be slow

    # Internal service on a private network: its /metrics is never published.
    metrics_enabled: bool = True
    otel_exporter_otlp_endpoint: str | None = None
    log_json: bool = False

    @property
    def ocr_cache_dir(self) -> Path:
        return self.data_dir / "ocr_cache"

    @model_validator(mode="after")
    def _check_chunking(self) -> "Settings":
        if not 0 <= self.chunk_overlap_chars < self.chunk_chars // 2:
            raise ValueError(
                "DOCUMENTS_CHUNK_OVERLAP_CHARS must be at least 0 and below half of "
                "DOCUMENTS_CHUNK_CHARS"
            )
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
