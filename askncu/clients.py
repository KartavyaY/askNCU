"""Clients for other services, built from settings.

Plain functions rather than FastAPI dependencies because `answer()` and the ingest and
eval CLIs call them too. Tests replace these functions (see tests/conftest.py)."""

from functools import lru_cache

from askncu.config import Settings, get_settings
from askncu_core.clients.documents import DocumentsClient
from askncu_core.clients.llm import LLMClient
from askncu_core.clients.search import SearchClient


@lru_cache
def _llm_client(url: str, connect_s: float, read_s: float) -> LLMClient:
    return LLMClient(url, connect_timeout=connect_s, read_timeout=read_s)


def get_llm_client(settings: Settings | None = None) -> LLMClient:
    """For chat: the read timeout covers provider retries and fallback."""
    s = settings or get_settings()
    return _llm_client(s.llm_url, s.llm_connect_timeout_s, s.llm_read_timeout_s)


@lru_cache
def _search_client(url: str, read_s: float) -> SearchClient:
    return SearchClient(url, read_timeout=read_s)


def get_search_client(settings: Settings | None = None) -> SearchClient:
    """Read-only use in the monolith (chat, evals): only the documents service writes."""
    s = settings or get_settings()
    return _search_client(s.search_url, s.search_timeout_s)


@lru_cache
def _documents_client(url: str, read_s: float, write_s: float) -> DocumentsClient:
    return DocumentsClient(url, read_timeout=read_s, write_timeout=write_s)


def get_documents_client(settings: Settings | None = None) -> DocumentsClient:
    """For the admin proxy routes and `python -m askncu.ingest`."""
    s = settings or get_settings()
    return _documents_client(s.documents_url, s.documents_timeout_s, s.documents_write_timeout_s)
