"""Base HTTP client helper for calls between services."""

import logging
from collections.abc import Mapping

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.datastructures import Headers
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.types import Receive, Scope, Send

from askncu_core.errors import ERROR_KINDS, ErrorKind

# Sent by our own clients on every state-changing call to an internal service that checks it.
# A browser page can't add a custom header to a simple cross-site request, so a service that
# requires it rejects forged form/text POSTs.
INTERNAL_HEADER = "X-AskNCU-Internal"

log = logging.getLogger("askncu.http")


def with_internal_header(caller: Mapping[str, str] | None = None) -> httpx.Headers:
    """The caller's headers plus `X-AskNCU-Internal: 1`. Headers are case-insensitive, so a
    caller's `x-askncu-internal: 0` is replaced, never sent next to ours."""
    headers = httpx.Headers(caller or {})
    headers[INTERNAL_HEADER] = "1"
    return headers


def make_client(
    base_url: str,
    *,
    connect_timeout: float = 5.0,
    read_timeout: float = 30.0,
    transport: httpx.BaseTransport | None = None,
    headers: Mapping[str, str] | None = None,
) -> httpx.Client:
    """A sync client with explicit timeouts. Timeouts are passed in, never read from env."""
    timeout = httpx.Timeout(read_timeout, connect=connect_timeout)
    return httpx.Client(
        base_url=base_url, timeout=timeout, transport=transport, headers=dict(headers or {})
    )


def _kind_from_body(resp: httpx.Response) -> ErrorKind:
    """The body's known `kind`, else "busy". The body must already be read."""
    try:
        body = resp.json()
    except ValueError:
        return "busy"
    kind = body.get("kind") if isinstance(body, dict) else None
    if isinstance(kind, str) and kind in ERROR_KINDS:
        return kind  # type: ignore[return-value]
    return "busy"


def kind_from_response(resp: httpx.Response) -> ErrorKind | None:
    """None for a 2xx reply. Otherwise the body's known `kind`, else "busy"
    (an unknown failure, e.g. a restarting service or a proxy error, is retryable).

    Per PLAN section 8 this includes 3xx/4xx replies without a `kind`: they count as busy
    too, never as blocked or unreadable. A streamed response is read first; if that
    fails, it is busy. For a streamed `httpx.AsyncClient` response use
    `akind_from_response`."""
    if resp.is_success:
        return None
    try:
        resp.read()
    except (httpx.HTTPError, httpx.StreamError, RuntimeError):
        return "busy"
    return _kind_from_body(resp)


async def akind_from_response(resp: httpx.Response) -> ErrorKind | None:
    """`kind_from_response` for responses from an `httpx.AsyncClient` (reads with `aread`)."""
    if resp.is_success:
        return None
    try:
        await resp.aread()
    except (httpx.HTTPError, httpx.StreamError, RuntimeError):
        return "busy"
    return _kind_from_body(resp)


def kind_from_exception(exc: BaseException) -> ErrorKind:
    """Transport errors and timeouts count as busy."""
    if isinstance(exc, httpx.HTTPError):
        return "busy"
    return "error"


class _JsonTrustedHostMiddleware(TrustedHostMiddleware):
    """TrustedHostMiddleware whose refusal is `400 {"kind":"error",...}` JSON, not plain text:
    callers branch on `kind`, and a body without one must not be read as "busy". It logs only
    the rejected Host value."""

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if self.allow_any or scope["type"] != "http":
            await super().__call__(scope, receive, send)
            return
        host = Headers(scope=scope).get("host", "").split(":")[0]
        if any(
            p == "*" or host == p or (p.startswith("*") and host.endswith(p[1:]))
            for p in self.allowed_hosts
        ):
            await self.app(scope, receive, send)
            return
        log.warning("rejected request with Host header %r", host[:100])
        resp = JSONResponse({"kind": "error", "detail": "Invalid host header."}, status_code=400)
        await resp(scope, receive, send)


def add_internal_guard(app: FastAPI, allowed_hosts: list[str]) -> None:
    """Guard for an internal service that has no auth of its own.

    Cross-site guard: a browser can't add the internal header to a forged form or text/plain
    POST, so only our own clients can send a state-changing request (403 otherwise). Call
    it after any other middleware: the host check is added last so it runs first, and a bad
    Host (DNS rebinding) is refused with 400 before anything else."""

    @app.middleware("http")
    async def require_internal_header(request: Request, call_next):
        if request.method not in ("GET", "HEAD") and request.headers.get(INTERNAL_HEADER) != "1":
            return JSONResponse(
                {"kind": "error", "detail": "Missing internal request header."}, status_code=403
            )
        return await call_next(request)

    app.add_middleware(_JsonTrustedHostMiddleware, allowed_hosts=allowed_hosts)
