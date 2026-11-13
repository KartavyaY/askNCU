"""Search service: the only process that opens Chroma and loads the embedding model.

Run: uv run uvicorn search_service.app:app --host 127.0.0.1 --port 8003

ONE WORKER ONLY (the default). Chroma's embedded database is not safe across processes,
and the BM25 index lives in this process's memory.

Concurrency, as built:
- Request threads share one model. `LockedEmbedder` locks it per small batch (16 texts),
  so a question's embedding runs between the batches of a large upsert, not after all of it.
- A question is embedded BEFORE taking the index lock, and an upsert's texts are embedded
  before it, so `backend.lock` (index reads vs writes) is only ever held for database work.
- Opening the index and loading the model use separate locks: counting, listing and
  deleting work while the model is still loading. `/health` is liveness; `/ready` says
  both the index and the model are ready.

Question text is never logged or used as a metric label.
"""

import logging
import threading
from contextlib import asynccontextmanager
from dataclasses import asdict

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_client import CollectorRegistry, Counter, Gauge

from askncu_core.http import add_internal_guard
from askncu_core.observability import get_metrics_registry, setup_observability
from askncu_core.schemas import Chunk
from askncu_core.search import (
    MAX_TEXT_CHARS_PER_PUT,
    ChunksIn,
    DeleteIdsIn,
    SearchIn,
)
from search_service import retrieve
from search_service.embed import Embedder, LockedEmbedder, SentenceTransformerEmbedder
from search_service.settings import Settings, get_settings
from search_service.store import VectorStore

log = logging.getLogger(__name__)


class Backend:
    """Chroma store and embedder, opened on first use (so importing the app, or serving
    /health, never loads the model or touches the index)."""

    def __init__(
        self,
        settings: Settings,
        store: VectorStore | None = None,
        embedder: Embedder | None = None,
    ):
        self.settings = settings
        self._store = store
        self._embedder = embedder
        self._store_lock = threading.Lock()  # opening the index
        self._model_lock = threading.Lock()  # loading the model
        self.lock = threading.RLock()  # index reads vs writes
        self._loading = False  # a background load is in progress
        self._loading_lock = threading.Lock()

    @property
    def store(self) -> VectorStore:
        with self._store_lock:
            if self._store is None:
                self._store = VectorStore(self.settings.chroma_dir, self.settings.embedding_model)
            return self._store

    @property
    def embedder(self) -> Embedder:
        with self._model_lock:
            if self._embedder is None:
                self._embedder = LockedEmbedder(
                    SentenceTransformerEmbedder(self.settings.embedding_model)
                )
            return self._embedder

    @property
    def store_open(self) -> bool:
        return self._store is not None

    @property
    def model_ready(self) -> bool:
        return self._embedder is not None

    def kick_load(self) -> None:
        """Start a background load of the index and model unless both are ready or a load
        is already running (at most one at a time). Never blocks the caller."""
        if self.store_open and self.model_ready:
            return
        with self._loading_lock:
            if self._loading:
                return
            self._loading = True

        def run() -> None:
            try:
                self.warm_up()
            finally:
                with self._loading_lock:
                    self._loading = False

        threading.Thread(target=run, name="warmup", daemon=True).start()

    def warm_up(self) -> None:
        try:
            self.store.count()  # the index first: reads work while the model loads
            _ = self.embedder
            log.info("search service ready")
        except Exception:
            log.error("warm-up failed; /ready will retry", exc_info=True)


def _error(status: int) -> JSONResponse:
    return JSONResponse({"kind": "error"}, status_code=status)


def create_app(
    settings: Settings,
    *,
    store: VectorStore | None = None,
    embedder: Embedder | None = None,
) -> FastAPI:
    backend = Backend(settings, store, embedder)
    injected = embedder is not None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # A background thread: /health answers at once and never waits for the model.
        if settings.warmup and not injected:
            backend.kick_load()
        yield

    app = FastAPI(title="askNCU search", lifespan=lifespan)
    setup_observability(
        app,
        service_name="search",
        otlp_endpoint=settings.otel_exporter_otlp_endpoint or None,
        metrics=settings.metrics_enabled,
        json_logs=settings.log_json,
    )
    add_internal_guard(app, settings.allowed_hosts)
    registry = get_metrics_registry(app) or CollectorRegistry()
    gated_total = Counter(
        "retrieval_gated", "Questions stopped before the LLM (nothing relevant)", registry=registry
    )
    index_chunks = Gauge("search_index_chunks", "Chunks in the index", registry=registry)

    def refresh_count() -> int:
        n = backend.store.count()
        index_chunks.set(n)
        return n

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        # Oversized batches/fields are "too large", not malformed: 413. Never "busy".
        if any(e["type"] in ("too_long", "string_too_long") for e in exc.errors()):
            return _error(413)
        # No "input": it would echo question text.
        detail = [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
        return JSONResponse({"kind": "error", "detail": detail}, status_code=422)

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception) -> JSONResponse:
        # The traceback goes to the server log only; the body stays generic.
        log.error("unhandled error in %s", request.url.path, exc_info=exc)
        return _error(500)

    # ---------------------------------------------------------------- retrieval

    @app.post("/v1/search")
    def search(req: SearchIn) -> dict:
        s = settings
        if req.keyword_top_n is not None:
            s = settings.model_copy(update={"keyword_top_n": req.keyword_top_n})
        [vector] = backend.embedder.embed([req.question])  # before taking the index lock
        with backend.lock:
            result = retrieve.search_with_vector(req.question, vector, backend.store, s)
        gated = not result.chunks
        if gated:
            gated_total.inc()
        return {
            "chunks": [asdict(c) for c in result.chunks],
            "best_score": result.best_score,
            "nearest": [asdict(c) for c in result.nearest],
            "gated": gated,
        }

    # -------------------------------------------------------------------- index

    @app.put("/v1/chunks")
    def put_chunks(req: ChunksIn):
        # Count and per-chunk size are validated up front (see askncu_core.search); the
        # total text per request is checked here.
        if sum(len(c.text) for c in req.chunks) > MAX_TEXT_CHARS_PER_PUT:
            return _error(413)
        chunks = [Chunk(**c.model_dump()) for c in req.chunks]
        vectors = backend.embedder.embed([c.text for c in chunks]) if chunks else []
        with backend.lock:
            backend.store.upsert(chunks, vectors)
            refresh_count()
        return {"upserted": len(chunks)}

    @app.post("/v1/chunks/delete")
    def delete_chunks(req: DeleteIdsIn) -> dict:
        with backend.lock:
            backend.store.delete_ids(req.ids)
            refresh_count()
        return {"deleted": len(req.ids)}

    @app.delete("/v1/docs/{doc_id}")
    def delete_doc(doc_id: str) -> dict:
        with backend.lock:
            backend.store.delete_doc(doc_id)
            refresh_count()
        return {"ok": True}

    @app.get("/v1/docs")
    def docs() -> dict:
        with backend.lock:
            found = backend.store.documents()
        return {"docs": {k: asdict(v) for k, v in found.items()}}

    @app.get("/v1/docs/{doc_id}/hashes")
    def hashes(doc_id: str) -> dict:
        with backend.lock:
            return {"hashes": backend.store.hashes_for_doc(doc_id)}

    @app.get("/v1/count")
    def count() -> dict:
        with backend.lock:
            return {"count": refresh_count()}

    @app.get("/v1/info")
    def info() -> dict:
        """Retrieval settings and index size, for eval stamps. No secrets here."""
        with backend.lock:
            chunks = refresh_count()
        return {
            "embedding_model": settings.embedding_model,
            "top_k": settings.top_k,
            "min_score": settings.min_score,
            "keyword_top_n": settings.keyword_top_n,
            "rrf_k": settings.rrf_k,
            "chunks": chunks,
        }

    @app.get("/health")
    async def health() -> dict[str, str | bool]:
        # Liveness: always ok, and never waits for or triggers the model load.
        return {"status": "ok", "model_ready": backend.model_ready}

    @app.get("/ready")
    async def ready():
        """Readiness (for a Compose healthcheck): index open and model loaded. If they
        aren't and nothing is loading (warm-up off, or it failed), this starts a
        background load, so the service recovers without a restart."""
        if backend.store_open and backend.model_ready:
            return {"status": "ready"}
        backend.kick_load()
        return JSONResponse({"kind": "busy"}, status_code=503)

    app.state.backend = backend
    return app


app = create_app(get_settings())
