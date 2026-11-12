"""Admin panel API: sign-in, documents (list / upload / delete), re-index, feedback.

The page itself is `web/admin.html` (served at /admin); everything it shows comes
from the /admin/api routes below, which all need a signed-in admin session.
"""

import logging
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from askncu import clients
from askncu.api import auth
from askncu.api.deps import get_feedback_client
from askncu.config import Settings, get_settings
from askncu.ingest import library
from askncu.ingest.indexer import Indexer, IndexerBusy, get_indexer
from askncu.ingest.models import doc_id_for
from askncu_core.clients.feedback import FeedbackClient
from askncu_core.clients.search import SearchClient
from askncu_core.errors import ServiceError

log = logging.getLogger(__name__)

WEB_DIR = Path(__file__).resolve().parents[2] / "web"
# Mutating requests must carry this header. Browsers can't add it cross-site without
# a CORS preflight (which we never allow), on top of the SameSite=Strict cookie.
CSRF_HEADER = "x-askncu-admin"

router = APIRouter(prefix="/admin")

SettingsDep = Annotated[Settings, Depends(get_settings)]
IndexerDep = Annotated[Indexer, Depends(get_indexer)]


def _store(settings: SettingsDep) -> SearchClient:
    return clients.get_search_client(settings)


StoreDep = Annotated[SearchClient, Depends(_store)]


def _search_unavailable(exc: ServiceError) -> HTTPException:
    log.warning("search service failed: %s", exc)
    return HTTPException(503, "The search service is unavailable. Try again in a moment.")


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
def admin_page() -> FileResponse:
    return FileResponse(
        WEB_DIR / "admin.html",
        headers={"Cache-Control": "no-store"},  # anti-framing headers: see main.py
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


# ---------- documents ----------


def _documents(settings: Settings, store: SearchClient) -> list[dict[str, Any]]:
    sources_dir = settings.sources_dir
    indexed = store.documents()
    titles = library.load_titles(sources_dir) if sources_dir.is_dir() else {}
    files = library.source_files(sources_dir) if sources_dir.is_dir() else []
    out = []
    for path in files:
        key = library.source_key(sources_dir, path)
        doc_id = doc_id_for(key)
        try:
            stat = path.stat()
        except FileNotFoundError:  # deleted since the folder was scanned
            continue
        summary = indexed.pop(doc_id, None)
        out.append(
            {
                "doc_id": doc_id,
                "title": library.title_for(sources_dir, path, titles),
                "file": key,
                "type": library.FILE_TYPES[path.suffix.lower()],
                "size": stat.st_size,
                "added_at": datetime.fromtimestamp(stat.st_mtime, UTC).isoformat(
                    timespec="seconds"
                ),
                "chunks": summary.chunks if summary else 0,
                "indexed_at": summary.indexed_at if summary else None,
                "status": "indexed" if summary else "not_indexed",
            }
        )
    # In the index, but the file is gone: removed on the next re-index.
    for summary in indexed.values():
        out.append(
            {
                "doc_id": summary.doc_id,
                "title": summary.title if summary.source_type != "faq" else summary.source,
                "file": summary.source,
                "type": summary.source_type,
                "size": None,
                "added_at": None,
                "chunks": summary.chunks,
                "indexed_at": summary.indexed_at,
                "status": "file_missing",
            }
        )
    out.sort(key=lambda d: d["title"].lower())
    return out


@router.get("/api/documents", dependencies=[Admin])
def list_documents(settings: SettingsDep, store: StoreDep, indexer: IndexerDep):
    try:
        documents = _documents(settings, store)
    except ServiceError as exc:
        raise _search_unavailable(exc) from exc
    return {
        "documents": documents,
        "indexer": asdict(indexer.status()),
        "max_upload_mb": settings.max_upload_mb,
        "allowed": sorted(library.FILE_TYPES),
    }


def _too_big(settings: Settings) -> HTTPException:
    return HTTPException(413, f"Files can be at most {settings.max_upload_mb:g} MB.")


def _prepare_sources_dir(settings: Settings, store: SearchClient) -> None:
    sources_dir = settings.sources_dir
    if not sources_dir.is_dir():
        if store.count() > 0:
            # Probably an unmounted or moved folder: creating an empty one here would
            # make the next re-index remove every other document.
            raise HTTPException(503, f"The sources folder ({sources_dir}) is missing.")
        sources_dir.mkdir(parents=True, exist_ok=True)  # first install
    library.remove_stale_temp_files(sources_dir)


@router.post("/api/documents", dependencies=[Admin])
async def upload_document(
    request: Request,
    settings: SettingsDep,
    store: StoreDep,
    indexer: IndexerDep,
    filename: Annotated[str, Query(min_length=1, max_length=255)],
):
    """Raw file body; the original name comes as `?filename=` (it may not be Latin-1)."""
    limit = int(settings.max_upload_mb * 1024 * 1024)
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > limit:
        raise _too_big(settings)
    try:
        library.upload_extension(filename)
    except library.UploadError as exc:
        raise HTTPException(415, str(exc)) from exc
    try:
        await run_in_threadpool(_prepare_sources_dir, settings, store)
    except ServiceError as exc:
        raise _search_unavailable(exc) from exc
    sources_dir = settings.sources_dir
    tmp, final = library.new_upload_path(sources_dir, filename)
    title = library.clean_title(filename)

    size = 0
    head = b""
    fh = await run_in_threadpool(tmp.open, "wb")  # disk I/O off the event loop
    try:
        try:
            async for part in request.stream():
                size += len(part)
                if size > limit:  # also catches a missing or false Content-Length
                    raise _too_big(settings)
                if len(head) < 8:
                    head += part[: 8 - len(head)]
                await run_in_threadpool(fh.write, part)
        finally:
            await run_in_threadpool(fh.close)
        if size == 0:
            raise HTTPException(400, "The file is empty.")
        try:
            library.check_content(final.suffix.lower(), head)
        except library.UploadError as exc:
            raise HTTPException(415, str(exc)) from exc
        dup = await run_in_threadpool(library.find_duplicate, sources_dir, tmp)
        if dup is not None:
            dup_title = library.title_for(sources_dir, dup)
            raise HTTPException(409, f'This file is already uploaded as "{dup_title}".')
        doc_id = await run_in_threadpool(library.publish_upload, sources_dir, tmp, final, title)
    finally:
        await run_in_threadpool(tmp.unlink, True)

    log.info("Admin uploaded %s as %s (%d bytes)", title, final.name, size)
    indexer.start()
    return {"ok": True, "doc_id": doc_id, "file": final.name}


@router.delete("/api/documents/{doc_id}", dependencies=[Admin])
def delete_document(doc_id: str, settings: SettingsDep, store: StoreDep, indexer: IndexerDep):
    sources_dir = settings.sources_dir
    try:
        # No re-index may start (and read this file) while it's being deleted.
        with indexer.exclusive():
            path = library.find_file(sources_dir, doc_id) if sources_dir.is_dir() else None
            if path is None and doc_id not in store.doc_ids():
                raise HTTPException(404, "Document not found.")
            # Index first: if the search service fails, nothing is lost (the file stays and
            # the admin can retry). Answers stop citing the document right away.
            store.delete_doc(doc_id)
            if path is not None:
                try:
                    library.delete_file(sources_dir, path)
                except OSError as exc:
                    log.error(
                        "Removed %s from the index but couldn't delete the file (%s); "
                        "it will be indexed again at the next re-index",
                        path.name,
                        exc,
                    )
                    raise HTTPException(
                        500,
                        "The document was removed from search, but its file couldn't be "
                        "deleted, so it will come back at the next re-index. Try again.",
                    ) from exc
                log.info("Admin deleted %s", path.name)
    except IndexerBusy as exc:
        raise HTTPException(
            409, "Re-indexing or another change is in progress. Try again in a moment."
        ) from exc
    except ServiceError as exc:  # retrying works: the file may be gone but the index entry isn't
        raise _search_unavailable(exc) from exc
    return {"ok": True}


# ---------- re-index ----------


@router.post("/api/reindex", dependencies=[Admin])
def reindex(indexer: IndexerDep):
    started = indexer.start()
    return {"started": started, "queued": not started, "indexer": asdict(indexer.status())}


@router.get("/api/reindex", dependencies=[Admin])
def reindex_status(indexer: IndexerDep):
    return asdict(indexer.status())


# ---------- feedback ----------


@router.get("/api/feedback", dependencies=[Admin])
def feedback(
    client: Annotated[FeedbackClient, Depends(get_feedback_client)],
    rating: Literal["up", "down", "all"] = "down",
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
):
    try:
        rows = client.recent(rating, limit)
    except ServiceError as exc:
        log.warning("feedback service failed (%s): %s", exc.kind, exc)
        raise HTTPException(503, "Feedback is unavailable right now.") from exc
    return {"feedback": rows}
