"""Clients for the services documents calls, built from its settings.

Plain functions (tests replace them, see services/documents/tests/conftest.py)."""

from functools import lru_cache

from askncu_core.clients.llm import LLMClient
from askncu_core.clients.search import SearchClient
from documents_service.settings import Settings, get_settings


@lru_cache
def _llm_client(url: str, connect_s: float, read_s: float) -> LLMClient:
    return LLMClient(url, connect_timeout=connect_s, read_timeout=read_s)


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
