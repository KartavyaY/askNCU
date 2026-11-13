"""Public routes: POST /chat (proxy to the chat service), POST /feedback, GET /health and
GET /sources/{doc_id} (a source document, streamed from the documents service).

There is no catch-all proxy: any other path is the static mount's (404) and no internal
service route (`/metrics`, `/v1/...`, `/ready`) is reachable through the gateway."""

import asyncio
import json
import logging
import re
from collections.abc import AsyncIterator, Mapping
from typing import Annotated

import anyio
import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.types import Receive, Scope, Send

from askncu_core.chat import ERROR_MESSAGE
from askncu_core.clients.chat import ChatReply
from askncu_core.clients.documents import DocumentsClient, DocumentsError, FileReply
from askncu_core.clients.feedback import FeedbackClient
from askncu_core.errors import ServiceError
from askncu_core.feedback import FeedbackIn
from gateway_service import clients
from gateway_service.deps import (
    SettingsDep,
    forwarded_for,
    get_documents_client,
    get_feedback_client,
)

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


# ---------- source documents ----------

DOC_ID = re.compile(r"[0-9a-f]{12}")  # what documents' doc_id_for() makes: sha1 hex, cut to 12
NOT_AVAILABLE = "This document is no longer available."
SOURCE_UNAVAILABLE = "Couldn't open the document right now. Try again in a moment."
# The only documents-service headers a browser gets. Content-Length stays so a download shows
# progress; Content-Type is documents' fixed one; the rest are its safety headers (see
# documents_service.download.file_headers). Set-Cookie and the like never pass.
FILE_HEADERS = (
    "content-type",
    "content-disposition",
    "content-length",
    "x-content-type-options",
    "content-security-policy",
    "cache-control",
)


def _plain(message: str, status: int) -> Response:
    return Response(
        message,
        status_code=status,
        media_type="text/plain",
        headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
    )


# The only types the gateway will hand to a browser (what documents' MEDIA_TYPES holds). It
# checks again here, so a bug or a compromise upstream can't make the public port serve HTML.
FILE_MEDIA_TYPES = frozenset(
    {
        "application/pdf",
        "text/csv",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    }
)


def _media_type(content_type: str) -> str:
    return content_type.partition(";")[0].strip().lower()


def _file_headers(upstream: Mapping[str, str]) -> dict[str, str] | None:
    """The headers a browser gets for a document, or None if the upstream type isn't one of
    ours. Safety headers are always set here, whatever documents sent; for anything but a PDF
    the reply is also forced to be a sandboxed download (the upstream filename is kept)."""
    headers = {k: upstream[k] for k in FILE_HEADERS if k in upstream}
    media = _media_type(headers.get("content-type", ""))
    if media not in FILE_MEDIA_TYPES:
        return None
    headers["x-content-type-options"] = "nosniff"
    headers["cache-control"] = "no-store"
    if media != "application/pdf":
        headers["content-security-policy"] = "sandbox"
        params = headers.get("content-disposition", "").partition(";")[2]
        headers["content-disposition"] = "attachment" + (f";{params}" if params else "")
    return headers


class _FileStream(StreamingResponse):
    """The document's bytes as they arrive, with the upstream response always closed (end,
    browser gone, or never started).

    If the upstream breaks mid-file the error is logged and then re-raised, on purpose: the
    response already promised a Content-Length, and ending the body short would look like a
    complete (corrupt) file to some clients. Re-raising makes the server abort the connection,
    so the browser sees a failed download. (uvicorn logs the exception; that is expected.)"""

    def __init__(self, reply: FileReply, **kwargs):
        super().__init__(self._body(reply), **kwargs)
        self._reply = reply

    @staticmethod
    async def _body(reply: FileReply) -> AsyncIterator[bytes]:
        try:
            async for chunk in reply.chunks():
                yield chunk
        except ServiceError as exc:
            log.warning("document stream broke: %s", exc)
            raise

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self._reply.aclose()


@router.get("/sources/{doc_id}")
async def source_file(
    doc_id: str,
    request: Request,
    client: Annotated[DocumentsClient, Depends(get_documents_client)],
) -> Response:
    """Open a cited document. Public like the chat (it is what the answer cites), but only
    this one route to documents, GET only, and the id must look like a real doc id before
    anything is sent upstream; documents then finds the file by id, never by a path."""
    if not DOC_ID.fullmatch(doc_id):
        return _plain(NOT_AVAILABLE, 404)
    try:
        reply = await client.download(doc_id, headers=forwarded_for(request))
    except DocumentsError as exc:
        if exc.status == 404:
            return _plain(NOT_AVAILABLE, 404)
        log.warning("documents service failed (%s %s): %s", exc.status, exc.kind, exc.why)
        return _plain(SOURCE_UNAVAILABLE, 503)
    headers = _file_headers(reply.headers)
    if headers is None:
        log.warning(
            "documents sent an unexpected content type: %r", reply.headers.get("content-type")
        )
        await reply.aclose()
        return _plain(SOURCE_UNAVAILABLE, 503)
    return _FileStream(reply, status_code=200, headers=headers)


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
