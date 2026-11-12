"""Application settings, loaded from environment variables and `.env`."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, model_validator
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
    ocr_read_timeout_s: float = Field(180.0, gt=0)

    # Embeddings + retrieval
    embedding_model: str = "BAAI/bge-m3"
    top_k: int = Field(8, ge=1)
    min_score: float = 0.45  # cosine similarity; tune with the eval set
    # Hybrid search: BM25 keyword top-N joins the vector results (0 = vector only)
    keyword_top_n: int = Field(3, ge=0)
    rrf_k: int = Field(60, gt=0)  # reciprocal rank fusion constant

    # Chunking (characters; ~4 chars per token, so ~800 tokens)
    chunk_chars: int = 3200
    chunk_overlap_chars: int = 480

    # PDF pages with no text layer are read with Gemini vision (cached on disk)
    pdf_ocr: bool = True
    ocr_dpi: int = Field(150, ge=72, le=300)
    ocr_min_interval_s: float = 4.0  # pacing: OCR shares the Gemini free-tier quota

    # Chat
    max_question_chars: int = 1000
    max_history_turns: int = 6
    max_history_chars: int = 4000  # keeps requests inside free-tier token limits

    # Admin panel
    admin_username: str = "admin"
    admin_password_hash: SecretStr = SecretStr("")
    session_secret: SecretStr = SecretStr("")
    admin_session_hours: float = Field(8, gt=0)
    max_upload_mb: float = Field(20, gt=0)

    # Feedback service (internal URL; never exposed to browsers)
    feedback_url: str = "http://127.0.0.1:8005"
    feedback_timeout_s: float = Field(5.0, gt=0)

    # Observability (all off by default)
    otel_exporter_otlp_endpoint: str | None = None
    metrics_enabled: bool = False
    log_json: bool = False

    # Storage
    data_dir: Path = Path("data")
    sources_dir: Path = Path("sources")

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def ocr_cache_dir(self) -> Path:
        return self.data_dir / "ocr_cache"

    @model_validator(mode="after")
    def _check_chunking(self) -> "Settings":
        if not 0 <= self.chunk_overlap_chars < self.chunk_chars // 2:
            raise ValueError("CHUNK_OVERLAP_CHARS must be at least 0 and below half of CHUNK_CHARS")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
