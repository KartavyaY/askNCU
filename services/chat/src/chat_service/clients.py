"""Clients for the services chat calls, built from its settings.

Plain functions (tests replace them, see services/chat/tests/conftest.py)."""

from functools import lru_cache

from askncu_core.clients.llm import LLMClient
from askncu_core.clients.search import SearchClient
from chat_service.settings import Settings, get_settings


@lru_cache
def _llm_client(url: str, connect_s: float, read_s: float) -> LLMClient:
    return LLMClient(url, connect_timeout=connect_s, read_timeout=read_s)


def get_llm_client(settings: Settings | None = None) -> LLMClient:
    """The read timeout covers provider retries and fallback."""
    s = settings or get_settings()
    return _llm_client(s.llm_url, s.llm_connect_timeout_s, s.llm_read_timeout_s)


@lru_cache
def _search_client(url: str, read_s: float) -> SearchClient:
    return SearchClient(url, read_timeout=read_s)


def get_search_client(settings: Settings | None = None) -> SearchClient:
    """Read only: only the documents service writes to the index."""
    s = settings or get_settings()
    return _search_client(s.search_url, s.search_timeout_s)
