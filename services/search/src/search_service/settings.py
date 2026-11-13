"""Settings for the search service (env prefix SEARCH_). Nothing else reads these."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", env_prefix="SEARCH_"
    )

    data_dir: Path = Path("data")
    embedding_model: str = "BAAI/bge-m3"
    top_k: int = Field(8, ge=1)
    min_score: float = 0.45  # cosine similarity; tune with the eval set
    # Hybrid search: BM25 keyword top-N joins the vector results (0 = vector only)
    keyword_top_n: int = Field(3, ge=0)
    rrf_k: int = Field(60, gt=0)  # reciprocal rank fusion constant
    # Load the embedding model in the background at startup so the first question isn't slow.
    warmup: bool = True

    # Host names this service answers to (DNS-rebinding guard); the last is its Compose name.
    allowed_hosts: list[str] = ["127.0.0.1", "localhost", "search"]

    # Internal service on a private network: its /metrics is never published.
    metrics_enabled: bool = True
    otel_exporter_otlp_endpoint: str | None = None
    log_json: bool = False

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"


@lru_cache
def get_settings() -> Settings:
    return Settings()
