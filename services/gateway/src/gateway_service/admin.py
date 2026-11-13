"""Admin panel API: sign-in, documents (list / upload / delete), re-index, feedback.

Documents and re-index are thin proxies to the documents service, feedback to the feedback
service. Calls pass on `X-Forwarded-For` (the address that connected to the gateway).

The page itself is `web/admin.html` (served at /admin); everything it shows comes
from the /admin/api routes below, which all need a signed-in admin session.
"""

import logging
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from askncu_core.clients.documents import DocumentsClient, DocumentsError
from askncu_core.clients.feedback import FeedbackClient
from askncu_core.errors import ServiceError
from gateway_service import auth
from gateway_service.deps import (
    SettingsDep,
    forwarded_for,
    get_documents_client,
    get_feedback_client,
)

log = logging.getLogger(__name__)

# Mutating requests must carry this header. Browsers can't add it cross-site without
# a CORS preflight (which we never allow), on top of the SameSite=Strict cookie.
CSRF_HEADER = "x-askncu-admin"

router = APIRouter(prefix="/admin")


def require_admin(request: Request, settings: SettingsDep) -> None:
    if not auth.admin_configured(settings):
        raise HTTPException(503, "The admin panel isn't set up on this server.")
    if not auth.check_session(request.cookies.get(auth.COOKIE_NAME), settings):
        raise HTTPException(401, "Please sign in.")
    if request.method not in ("GET", "HEAD") and request.headers.get(CSRF_HEADER) != "1":
        raise HTTPException(403, "Missing admin request header.")


Admin = Depends(require_admin)


# ---------- page + session ----------


@router.get("", include_in_schema=False)
@router.get("/", include_in_schema=False)
def admin_page(settings: SettingsDep) -> FileResponse:
    return FileResponse(
        settings.web_dir / "admin.html",
        headers={"Cache-Control": "no-store"},  # anti-framing headers: see app.py
    )


class LoginRequest(BaseModel):
    username: str = Field(max_length=200)
    password: str = Field(max_length=1000)


@router.get("/api/session")
def session(request: Request, settings: SettingsDep) -> dict[str, bool]:
    return {
        "configured": auth.admin_configured(settings),
        "signed_in": auth.check_session(request.cookies.get(auth.COOKIE_NAME), settings),
    }


@router.post("/api/login")
def login(req: LoginRequest, request: Request, response: Response, settings: SettingsDep):
    if not auth.admin_configured(settings):
        raise HTTPException(503, "The admin panel isn't set up on this server.")
    if request.headers.get(CSRF_HEADER) != "1":
        raise HTTPException(403, "Missing admin request header.")
    ok_user = req.username == settings.admin_username
    # Always run the slow hash check, so a wrong username takes as long as a wrong password.
    ok_pw = auth.verify_password(req.password, settings.admin_password_hash.get_secret_value())
    if not (ok_user and ok_pw):
        log.warning("Failed admin sign-in from %s", request.client.host if request.client else "?")
        raise HTTPException(401, "Wrong username or password.")
    response.set_cookie(
        auth.COOKIE_NAME,
        auth.make_session(settings),
        max_age=int(settings.admin_session_hours * 3600),
        path=auth.COOKIE_PATH,
        httponly=True,
        samesite="strict",
        # Not `secure`: the campus server runs on plain http.
    )
    return {"ok": True}


@router.post("/api/logout")
def logout(request: Request, response: Response) -> dict[str, bool]:
    """Removes the cookie from this browser. Sessions are stateless: to sign out
    everywhere, change SESSION_SECRET (or the password) and restart."""
    if request.headers.get(CSRF_HEADER) != "1":
        raise HTTPException(403, "Missing admin request header.")
    response.delete_cookie(auth.COOKIE_NAME, path=auth.COOKIE_PATH)
    return {"ok": True}


# ---------- documents + re-index (proxied to the documents service) ----------
# The documents service owns the sources folder, uploads and the indexer, and replies with
# the same JSON, status codes and messages the admin page has always shown, so the routes
# below pass them straight through.

DocumentsDep = Annotated[DocumentsClient, Depends(get_documents_client)]


def _documents_failed(exc: DocumentsError) -> HTTPException:
    if exc.why:
        log.warning("documents service failed: %s", exc.why)
    return HTTPException(exc.status, exc.detail)


@router.get("/api/documents", dependencies=[Admin])
def list_documents(request: Request, client: DocumentsDep):
    try:
        return client.documents(headers=forwarded_for(request))
    except DocumentsError as exc:
        raise _documents_failed(exc) from exc


@router.post("/api/documents", dependencies=[Admin])
async def upload_document(
    request: Request,
    client: DocumentsDep,
    filename: Annotated[str, Query(min_length=1, max_length=255)],
):
    """Raw file body; the original name comes as `?filename=` (it may not be Latin-1).
    The body is streamed on to the documents service: nothing is buffered or saved here."""
    try:
        return await client.upload(
            filename,
            request.stream(),
            request.headers.get("content-length"),
            headers=forwarded_for(request),
        )
    except DocumentsError as exc:
        raise _documents_failed(exc) from exc


@router.delete("/api/documents/{doc_id}", dependencies=[Admin])
def delete_document(doc_id: str, request: Request, client: DocumentsDep):
    try:
        return client.delete(doc_id, headers=forwarded_for(request))
    except DocumentsError as exc:
        raise _documents_failed(exc) from exc


@router.post("/api/reindex", dependencies=[Admin])
def reindex(request: Request, client: DocumentsDep):
    try:
        return client.reindex(headers=forwarded_for(request))
    except DocumentsError as exc:
        raise _documents_failed(exc) from exc


@router.get("/api/reindex", dependencies=[Admin])
def reindex_status(request: Request, client: DocumentsDep):
    try:
        return client.reindex_status(headers=forwarded_for(request))
    except DocumentsError as exc:
        raise _documents_failed(exc) from exc


# ---------- feedback ----------


@router.get("/api/feedback", dependencies=[Admin])
def feedback(
    request: Request,
    client: Annotated[FeedbackClient, Depends(get_feedback_client)],
    rating: Literal["up", "down", "all"] = "down",
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
):
    try:
        rows = client.recent(rating, limit, headers=forwarded_for(request))
    except ServiceError as exc:
        log.warning("feedback service failed (%s): %s", exc.kind, exc)
        raise HTTPException(503, "Feedback is unavailable right now.") from exc
    return {"feedback": rows}
