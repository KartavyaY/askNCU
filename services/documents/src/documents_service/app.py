"""Documents service: the sources folder, ingestion and the background re-index.

Run: uv run uvicorn documents_service.app:app --host 127.0.0.1 --port 8004

ONE WORKER ONLY (the default): the indexer lock and thread live in this process, and this
is the only service that changes the search index. Internal service, no auth of its own:
never publish its port (the gateway/monolith's admin routes are the only way in).

Every error reply is `{"kind": <ErrorKind>, "detail": <message>}` with the status the
monolith used to return. `detail` is the admin-safe text shown in the admin page. `kind`
is "busy" for 409 "busy" and 503 (retrying later can work) and "error" for the rest.

Nothing is created or contacted when the app is built: the sources folder is only created
by the first upload, and clients to other services are built on first use.
"""

import logging
from dataclasses import asdict
from datetime import UTC, datetime
from typing import Annotated, Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from prometheus_client import CollectorRegistry, Counter, Histogram
from starlette.exceptions import HTTPException as StarletteHTTPException

from askncu_core.clients.llm import LLMClient
from askncu_core.clients.search import SearchClient
from askncu_core.errors import ErrorKind, ServiceError
from askncu_core.http import add_internal_guard
from askncu_core.observability import get_metrics_registry, setup_observability
from documents_service import clients, library
from documents_service.download import MEDIA_TYPES, NOT_AVAILABLE, file_headers, servable
from documents_service.indexer import Indexer, IndexerBusy
from documents_service.models import doc_id_for
from documents_service.run import IngestReport, default_ocr, ingest
from documents_service.settings import Settings, get_settings

log = logging.getLogger(__name__)


class ApiError(HTTPException):
    """An error with an explicit `kind` (otherwise: busy for 503, error for the rest)."""

    def __init__(self, status: int, detail: str, kind: ErrorKind | None = None):
        super().__init__(status, detail)
        self.kind: ErrorKind = kind or ("busy" if status == 503 else "error")


def _search_unavailable(exc: ServiceError) -> ApiError:
    log.warning("search service failed: %s", exc)
    return ApiError(503, "The search service is unavailable. Try again in a moment.")


def create_app(
    settings: Settings,
    *,
    indexer: Indexer | None = None,
    search: SearchClient | None = None,
    llm: LLMClient | None = None,
) -> FastAPI:
    """`search` and `llm` are injected in tests; by default they are built from settings on
    first use."""

    def get_search() -> SearchClient:
        return search or clients.get_search_client(settings)

    app = FastAPI(title="askNCU documents")
    setup_observability(
        app,
        service_name="documents",
        otlp_endpoint=settings.otel_exporter_otlp_endpoint or None,
        metrics=settings.metrics_enabled,
        json_logs=settings.log_json,
    )

    add_internal_guard(app, settings.allowed_hosts)
    registry = get_metrics_registry(app) or CollectorRegistry()
    reindex_seconds = Histogram(
        "reindex_duration_seconds",
        "Duration of re-index runs",
        buckets=(1, 5, 15, 30, 60, 120, 300, 600, 1800),
        registry=registry,
    )
    reindex_runs = Counter(
        "reindex_runs",
        "Re-index runs by result (ok, errors, failed)",
        ["result"],
        registry=registry,
    )
    ocr_calls = Counter(
        "ocr_calls",
        "PDF page OCR by outcome (ok, cached, paraphrase, unreadable, busy)",
        ["outcome"],
        registry=registry,
    )

    def on_finish(report: IngestReport | None, seconds: float) -> None:
        reindex_seconds.observe(seconds)
        result = "failed" if report is None else ("errors" if report.errors else "ok")
        reindex_runs.labels(result).inc()

    def run_ingest() -> IngestReport:
        ocr = default_ocr(settings, llm, lambda outcome: ocr_calls.labels(outcome).inc())
        return ingest(settings=settings, store=get_search(), ocr=ocr)

    indexer = indexer or Indexer(run_ingest, on_finish=on_finish)
    app.state.indexer = indexer

    # ---------------------------------------------------------------- errors

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        kind = getattr(exc, "kind", "busy" if exc.status_code == 503 else "error")
        return JSONResponse(
            {"kind": kind, "detail": str(exc.detail)},
            status_code=exc.status_code,
            headers=getattr(exc, "headers", None),
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        # No "input": it could echo file names or bodies.
        detail = [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
        return JSONResponse({"kind": "error", "detail": detail}, status_code=422)

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception) -> JSONResponse:
        # The traceback goes to the server log only; the body stays generic.
        log.error("unhandled error in %s", request.url.path, exc_info=exc)
        return JSONResponse(
            {"kind": "error", "detail": "The documents service hit an internal error."},
            status_code=500,
        )

    # ------------------------------------------------------------ documents

    def merged_documents() -> list[dict[str, Any]]:
        """Files in the sources folder merged with what the index knows about them."""
        sources_dir = settings.sources_dir
        indexed = get_search().documents()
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

    @app.get("/v1/documents")
    def list_documents():
        try:
            documents = merged_documents()
        except ServiceError as exc:
            raise _search_unavailable(exc) from exc
        return {
            "documents": documents,
            "indexer": asdict(indexer.status()),
            "max_upload_mb": settings.max_upload_mb,
            "allowed": sorted(library.FILE_TYPES),
        }

    @app.get("/v1/documents/{doc_id}/file")
    def document_file(doc_id: str):
        """The original file, for the chat page's source chips. Only found by scanning the
        sources folder for this id, so no client text ever becomes a path, and only served
        if the document is in the search index (a leftover or half-uploaded file isn't).
        Not found, not indexed, or its file is gone: the same 404."""
        sources_dir = settings.sources_dir
        path = library.find_file(sources_dir, doc_id) if sources_dir.is_dir() else None
        if path is None or not servable(sources_dir, path):
            raise ApiError(404, NOT_AVAILABLE)
        try:
            indexed = bool(get_search().hashes_for_doc(doc_id))
        except ServiceError as exc:
            raise _search_unavailable(exc) from exc
        if not indexed:
            raise ApiError(404, NOT_AVAILABLE)
        title = library.title_for(sources_dir, path)
        # Content-Disposition is built here (not by FileResponse): see download.file_headers.
        return FileResponse(
            path,
            media_type=MEDIA_TYPES[path.suffix.lower()],
            headers=file_headers(title, path),
        )

    def too_big() -> ApiError:
        return ApiError(413, f"Files can be at most {settings.max_upload_mb:g} MB.")

    def prepare_sources_dir() -> None:
        sources_dir = settings.sources_dir
        if not sources_dir.is_dir():
            if get_search().count() > 0:
                # Probably an unmounted or moved folder: creating an empty one here would
                # make the next re-index remove every other document.
                raise ApiError(503, f"The sources folder ({sources_dir}) is missing.")
            sources_dir.mkdir(parents=True, exist_ok=True)  # first install
        library.remove_stale_temp_files(sources_dir)

    @app.post("/v1/documents")
    async def upload_document(
        request: Request,
        filename: Annotated[str, Query(min_length=1, max_length=255)],
    ):
        """Raw file body; the original name comes as `?filename=` (it may not be Latin-1)."""
        limit = int(settings.max_upload_mb * 1024 * 1024)
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > limit:
            raise too_big()
        try:
            library.upload_extension(filename)
        except library.UploadError as exc:
            raise ApiError(415, str(exc)) from exc
        try:
            await run_in_threadpool(prepare_sources_dir)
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
                        raise too_big()
                    if len(head) < 8:
                        head += part[: 8 - len(head)]
                    await run_in_threadpool(fh.write, part)
            finally:
                await run_in_threadpool(fh.close)
            if size == 0:
                raise ApiError(400, "The file is empty.")
            try:
                library.check_content(final.suffix.lower(), head)
            except library.UploadError as exc:
                raise ApiError(415, str(exc)) from exc
            dup = await run_in_threadpool(library.find_duplicate, sources_dir, tmp)
            if dup is not None:
                dup_title = library.title_for(sources_dir, dup)
                raise ApiError(409, f'This file is already uploaded as "{dup_title}".')
            doc_id = await run_in_threadpool(library.publish_upload, sources_dir, tmp, final, title)
        finally:
            await run_in_threadpool(tmp.unlink, True)

        log.info("Admin uploaded %s as %s (%d bytes)", title, final.name, size)
        indexer.start()
        return {"ok": True, "doc_id": doc_id, "file": final.name}

    @app.delete("/v1/documents/{doc_id}")
    def delete_document(doc_id: str):
        sources_dir = settings.sources_dir
        store = get_search()
        try:
            # No re-index may start (and read this file) while it's being deleted.
            with indexer.exclusive():
                path = library.find_file(sources_dir, doc_id) if sources_dir.is_dir() else None
                if path is None and doc_id not in store.doc_ids():
                    raise ApiError(404, "Document not found.")
                # Index first: if the search service fails, nothing is lost (the file stays
                # and the admin can retry). Answers stop citing the document right away.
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
                        raise ApiError(
                            500,
                            "The document was removed from search, but its file couldn't be "
                            "deleted, so it will come back at the next re-index. Try again.",
                        ) from exc
                    log.info("Admin deleted %s", path.name)
        except IndexerBusy as exc:
            raise ApiError(
                409,
                "Re-indexing or another change is in progress. Try again in a moment.",
                kind="busy",
            ) from exc
        except ServiceError as exc:
            # Retrying works: the file may be gone but the index entry isn't.
            raise _search_unavailable(exc) from exc
        return {"ok": True}

    # -------------------------------------------------------------- re-index

    @app.post("/v1/reindex")
    def reindex():
        started = indexer.start()
        return {"started": started, "queued": not started, "indexer": asdict(indexer.status())}

    @app.get("/v1/reindex")
    def reindex_status():
        return asdict(indexer.status())

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app(get_settings())
