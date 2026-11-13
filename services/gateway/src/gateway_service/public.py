"""Public routes: POST /chat (proxy to the chat service), POST /feedback, GET /health.

There is no catch-all proxy: any other path is the static mount's (404) and no internal
service route (`/metrics`, `/v1/...`, `/ready`) is reachable through the gateway."""

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from typing import Annotated

import anyio
import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.types import Receive, Scope, Send

from askncu_core.chat import ERROR_MESSAGE
from askncu_core.clients.chat import ChatReply
from askncu_core.clients.feedback import FeedbackClient
from askncu_core.errors import ServiceError
from askncu_core.feedback import FeedbackIn
from gateway_service import clients
from gateway_service.deps import SettingsDep, forwarded_for, get_feedback_client

log = logging.getLogger(__name__)

router = APIRouter()

UNAVAILABLE = "askNCU couldn't answer right now."


async def _relay(reply: ChatReply) -> AsyncIterator[bytes]:
    """The upstream bytes as they come. If the connection to chat drops after the stream
    began, end it with the same friendly error event the page already handles."""
    try:
        async for chunk in reply.chunks():
            yield chunk
    except ServiceError as exc:
        log.warning("chat stream broke: %s", exc)
        event = {"type": "error", "message": ERROR_MESSAGE}
        # Close a half-sent frame first, so the browser parses the error event on its own.
        yield b"\n\n"
        yield f"data: {json.dumps(event)}\n\n".encode()


class _ProxyResponse(StreamingResponse):
    """A streamed reply from the chat service that always closes the upstream response:
    when the stream ends, when the browser disconnects, and even if it never started."""

    def __init__(self, reply: ChatReply, **kwargs):
        super().__init__(_relay(reply), **kwargs)
        self._reply = reply

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                await self._reply.aclose()


async def _read_body(request: Request, limit: int) -> bytes | None:
    """The request body, or None if it is over `limit` (read no further than the cap)."""
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > limit:
        return None
    body = bytearray()
    async for part in request.stream():
        body += part
        if len(body) > limit:
            return None
    return bytes(body)


def _unavailable() -> JSONResponse:
    return JSONResponse({"detail": UNAVAILABLE}, status_code=503)


@router.post("/chat")
async def chat(request: Request, settings: SettingsDep) -> Response:
    """Proxy to the chat service.

    The body goes through untouched: the chat service validates it. Its 422 comes back as
    422 with its JSON body (the question is never echoed); an unreachable service, a
    timeout or any other failure is 503, and the page shows its own notice for any non-OK.
    The browser's own X-Forwarded-For is never forwarded: chat is told the address that
    actually connected."""
    body = await _read_body(request, settings.max_chat_body_bytes)
    if body is None:
        return JSONResponse({"detail": "Request too large."}, status_code=413)
    headers = {"content-type": request.headers.get("content-type", "application/json")}
    headers.update(forwarded_for(request))
    try:
        reply = await clients.get_chat_client(settings).open(body, headers)
    except ServiceError as exc:
        log.warning("chat service unreachable: %s", exc)
        return _unavailable()
    if not reply.ok:
        if reply.status == 422:
            return Response(reply.error_body, status_code=422, media_type="application/json")
        log.warning("chat service replied %s", reply.status)
        return _unavailable()
    return _ProxyResponse(
        reply,
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/feedback")
def feedback(
    req: FeedbackIn,
    request: Request,
    client: Annotated[FeedbackClient, Depends(get_feedback_client)],
) -> dict[str, bool]:
    """POST only: reading feedback is admin-only (/admin/api/feedback)."""
    try:
        client.save(req, headers=forwarded_for(request))
    except ServiceError as exc:
        log.warning("feedback service failed (%s): %s", exc.kind, exc)
        raise HTTPException(503, "Couldn't save feedback, try again.") from exc
    return {"ok": True}


# ---------- health ----------


async def _probe(name: str, client: httpx.AsyncClient, url: str) -> tuple[str, str]:
    # search is probed on /ready (store open AND model loaded), so it shows "down" while the
    # model loads; the other services have no warm-up, so their /health is enough.
    path = "/ready" if name == "search" else "/health"
    try:
        resp = await client.get(f"{url.rstrip('/')}{path}")
    except (httpx.HTTPError, OSError):
        return name, "down"
    return name, "ok" if resp.status_code == 200 else "down"


@router.get("/health")
async def health(request: Request, settings: SettingsDep) -> dict:
    """Combined health: 200 always, `status` is "ok" only if every service answered its
    own /health (search: /ready, so "down" while its model loads; 2 s each, checked
    concurrently). Needs no auth and reveals only names."""
    targets = {
        "chat": settings.chat_url,
        "search": settings.search_url,
        "llm": settings.llm_url,
        "documents": settings.documents_url,
        "feedback": settings.feedback_url,
    }
    transport = getattr(request.app.state, "health_transport", None)
    async with httpx.AsyncClient(timeout=settings.health_timeout_s, transport=transport) as http:
        # wait_for on top of the client timeout: the limit is per service, whatever stalls.
        results = await asyncio.gather(
            *(
                asyncio.wait_for(_probe(n, http, u), settings.health_timeout_s + 0.5)
                for n, u in targets.items()
            ),
            return_exceptions=True,
        )
    services = {
        name: (r[1] if isinstance(r, tuple) else "down")
        for name, r in zip(targets, results, strict=True)
    }
    status = "ok" if all(v == "ok" for v in services.values()) else "degraded"
    return {"status": status, "services": services}
