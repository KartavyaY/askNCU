"""The gateway: the only network-facing askNCU process.

Run locally:      uv run uvicorn gateway_service.app:app --port 8000 --no-proxy-headers
Run on campus:    uv run uvicorn gateway_service.app:app --host 0.0.0.0 --port 8000 \
                  --no-proxy-headers

It serves the static pages (`web/`), proxies POST /chat to the chat service as an unbuffered
SSE stream, records feedback, and hosts the admin sign-in and the admin API, which proxy to
the documents and feedback services. It holds the admin secrets and checks the session and
CSRF header itself; the internal services have no auth of their own. There is no catch-all
proxy and no /metrics: no internal route is reachable through this app.
"""

import logging

import httpx
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from askncu_core.observability import setup_observability
from gateway_service.admin import router as admin_router
from gateway_service.public import router as public_router
from gateway_service.settings import Settings, get_settings

log = logging.getLogger(__name__)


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


class WebFiles(StaticFiles):
    """`web/` with `Cache-Control: no-cache`: browsers keep their copy but check its ETag on
    every load, so a rebuilt app.js or lib.js is picked up at once instead of a stale copy
    being served from the browser's heuristic cache."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers.setdefault("cache-control", "no-cache")
        return response


def create_app(settings: Settings, *, health_transport: httpx.AsyncBaseTransport | None = None):
    """Build the app. Routes read `settings` from `app.state`. `health_transport` is for
    tests: it replaces the network under the combined /health probe."""
    # No /docs, /redoc or /openapi.json: this is the only network-facing process.
    app = FastAPI(title="askNCU gateway", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.settings = settings
    app.state.health_transport = health_transport
    app.add_middleware(NoFramingMiddleware)
    app.include_router(public_router)
    app.include_router(admin_router)
    # metrics=False is deliberate and not configurable: this app faces the network.
    setup_observability(
        app,
        service_name="gateway",
        otlp_endpoint=settings.otel_exporter_otlp_endpoint or None,
        metrics=False,
        json_logs=settings.log_json,
    )

    # Mounted last so the API and admin routes above win over static files.
    app.mount("/", WebFiles(directory=settings.web_dir, html=True), name="web")
    return app


app = create_app(get_settings())
