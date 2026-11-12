"""FastAPI entry point.

Run locally:      uv run uvicorn askncu.api.main:app --reload
Run on campus:    uv run uvicorn askncu.api.main:app --host 0.0.0.0 --port 8000
"""

import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from askncu.api.admin import router as admin_router
from askncu.api.routes import router
from askncu.config import Settings, get_settings
from askncu_core.observability import setup_observability

log = logging.getLogger(__name__)

WEB_DIR = Path(__file__).resolve().parents[2] / "web"


class NoFramingMiddleware:
    """No askNCU page is meant to be shown inside another site's frame.

    Plain ASGI (not BaseHTTPMiddleware) so streamed /chat answers pass straight through."""

    HEADERS = [
        (b"x-frame-options", b"DENY"),
        (b"content-security-policy", b"frame-ancestors 'none'"),
    ]

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                message["headers"] = list(message.get("headers", [])) + self.HEADERS
            await send(message)

        await self.app(scope, receive, send_with_headers)


def create_app(settings: Settings) -> FastAPI:
    """Build the app. `settings` only configures observability; the routes still read
    `get_settings()` through their dependencies."""
    app = FastAPI(title="askNCU")
    app.add_middleware(NoFramingMiddleware)
    app.include_router(router)
    app.include_router(admin_router)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    if settings.metrics_enabled:
        log.warning(
            "METRICS_ENABLED is on: /metrics is served without authentication on this app's "
            "port. Don't enable it on a network-facing port."
        )
    setup_observability(
        app,
        service_name="askncu",
        otlp_endpoint=settings.otel_exporter_otlp_endpoint or None,
        metrics=settings.metrics_enabled,
        json_logs=settings.log_json,
    )

    # Mounted last so the API, admin and /metrics routes above win over static files.
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
    return app


app = create_app(get_settings())
