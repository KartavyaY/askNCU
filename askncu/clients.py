"""Clients for other services, built from settings.

Plain functions rather than FastAPI dependencies because `answer()` and the ingest and
eval CLIs call them too. Tests replace these functions (see tests/conftest.py)."""

from functools import lru_cache

from askncu.config import Settings, get_settings
from askncu_core.clients.llm import LLMClient


@lru_cache
def _llm_client(url: str, connect_s: float, read_s: float) -> LLMClient:
    return LLMClient(url, connect_timeout=connect_s, read_timeout=read_s)


def get_llm_client(settings: Settings | None = None) -> LLMClient:
    """For chat: the read timeout covers provider retries and fallback."""
    s = settings or get_settings()
    return _llm_client(s.llm_url, s.llm_connect_timeout_s, s.llm_read_timeout_s)


def get_ocr_llm_client(settings: Settings | None = None) -> LLMClient:
    """For page transcription: slower, so a longer read timeout."""
    s = settings or get_settings()
    return _llm_client(s.llm_url, s.llm_connect_timeout_s, s.ocr_read_timeout_s)
