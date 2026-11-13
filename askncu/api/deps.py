"""FastAPI dependencies that build clients for other services (tests override these)."""

from functools import lru_cache
from typing import Annotated

from fastapi import Depends

from askncu import clients
from askncu.config import Settings, get_settings
from askncu_core.clients.documents import DocumentsClient
from askncu_core.clients.feedback import FeedbackClient


@lru_cache
def _feedback_client(url: str, timeout_s: float) -> FeedbackClient:
    return FeedbackClient(url, connect_timeout=timeout_s, read_timeout=timeout_s)


def get_feedback_client(settings: Annotated[Settings, Depends(get_settings)]) -> FeedbackClient:
    return _feedback_client(settings.feedback_url, settings.feedback_timeout_s)


def get_documents_client(settings: Annotated[Settings, Depends(get_settings)]) -> DocumentsClient:
    # Through `clients`, so the ingest CLI shares the factory (and tests replace it once).
    return clients.get_documents_client(settings)
