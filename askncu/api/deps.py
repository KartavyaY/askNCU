"""FastAPI dependencies that build clients for other services (tests override these)."""

from functools import lru_cache
from typing import Annotated

from fastapi import Depends

from askncu.config import Settings, get_settings
from askncu_core.clients.feedback import FeedbackClient


@lru_cache
def _feedback_client(url: str, timeout_s: float) -> FeedbackClient:
    return FeedbackClient(url, connect_timeout=timeout_s, read_timeout=timeout_s)


def get_feedback_client(settings: Annotated[Settings, Depends(get_settings)]) -> FeedbackClient:
    return _feedback_client(settings.feedback_url, settings.feedback_timeout_s)
