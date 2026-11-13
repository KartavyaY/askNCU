"""FastAPI dependencies shared by the gateway's routes (tests override these)."""

from typing import Annotated

from fastapi import Depends, Request

from askncu_core.clients.documents import DocumentsClient
from askncu_core.clients.feedback import FeedbackClient
from gateway_service import clients
from gateway_service.settings import Settings


def get_settings(request: Request) -> Settings:
    """The settings the app was built with (`create_app(settings)`)."""
    return request.app.state.settings


SettingsDep = Annotated[Settings, Depends(get_settings)]


def get_feedback_client(settings: SettingsDep) -> FeedbackClient:
    return clients.get_feedback_client(settings)


def get_documents_client(settings: SettingsDep) -> DocumentsClient:
    return clients.get_documents_client(settings)


def forwarded_for(request: Request) -> dict[str, str]:
    """`X-Forwarded-For` for a call to an internal service: the address that actually
    connected to the gateway. The browser's own header is never passed on."""
    return {"x-forwarded-for": request.client.host} if request.client else {}
