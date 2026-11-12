"""Clients for other services, built from settings.

Plain functions rather than FastAPI dependencies because `answer()` and the ingest and
eval CLIs call them too. Tests replace these functions (see tests/conftest.py)."""

from functools import lru_cache

from askncu.config import Settings, get_settings
from askncu_core.clients.llm import LLMClient
from askncu_core.clients.search import SearchClient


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


@lru_cache
def _search_client(url: str, read_s: float, write_s: float) -> SearchClient:
    return SearchClient(url, read_timeout=read_s, write_timeout=write_s)


def get_search_client(settings: Settings | None = None) -> SearchClient:
    s = settings or get_settings()
    return _search_client(s.search_url, s.search_timeout_s, s.index_timeout_s)
