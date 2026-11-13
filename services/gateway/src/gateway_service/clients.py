"""Clients for the services the gateway calls, built from settings.

Plain functions, so tests replace them in one place (see tests/conftest.py). The sync
clients are cached (a sync httpx client is safe to share between threads); the async chat
client is built per call inside `ChatClient.open`, because an `httpx.AsyncClient` is tied to
the event loop it first ran on."""

from functools import lru_cache

from askncu_core.clients.chat import ChatClient
from askncu_core.clients.documents import DocumentsClient
from askncu_core.clients.feedback import FeedbackClient
from gateway_service.settings import Settings


@lru_cache
def _chat_client(url: str, connect_s: float, read_s: float) -> ChatClient:
    return ChatClient(url, connect_timeout=connect_s, read_timeout=read_s)


def get_chat_client(settings: Settings) -> ChatClient:
    return _chat_client(settings.chat_url, settings.chat_connect_timeout_s, settings.chat_timeout_s)


@lru_cache
def _feedback_client(url: str, timeout_s: float) -> FeedbackClient:
    return FeedbackClient(url, connect_timeout=timeout_s, read_timeout=timeout_s)


def get_feedback_client(settings: Settings) -> FeedbackClient:
    return _feedback_client(settings.feedback_url, settings.feedback_timeout_s)


@lru_cache
def _documents_client(url: str, read_s: float, write_s: float) -> DocumentsClient:
    return DocumentsClient(url, read_timeout=read_s, write_timeout=write_s)


def get_documents_client(settings: Settings) -> DocumentsClient:
    return _documents_client(
        settings.documents_url, settings.documents_timeout_s, settings.documents_write_timeout_s
    )
