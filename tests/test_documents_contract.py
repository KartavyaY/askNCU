"""Monolith admin routes -> real DocumentsClient -> real documents service app (in process,
tmp sources and data, in-process search app behind the `store` fixture)."""

import asyncio
from contextlib import contextmanager

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from askncu.api import admin, auth
from askncu.api.deps import get_documents_client
from askncu.api.main import app
from askncu.config import get_settings
from askncu_core.clients.documents import UNAVAILABLE, DocumentsClient
from documents_service import library
from documents_service.app import create_app as create_documents_app
from documents_service.indexer import Indexer, IndexerBusy, IndexerStatus
from documents_service.models import Chunk, doc_id_for
from documents_service.run import IngestReport
from documents_service.settings import Settings as DocumentsSettings

HEADERS = {admin.CSRF_HEADER: "1"}
PASSWORD = "pw-for-tests"


class FakeIndexer:
    def __init__(self):
        self.starts = 0
        self.running = False

    def start(self):
        self.starts += 1
        return True

    @contextmanager
    def exclusive(self):
        if self.running:
            raise IndexerBusy
        yield

    def status(self):
        return IndexerStatus(running=self.running, summary=str(IngestReport()))


def _monolith_settings(settings):
    return settings.model_copy(
        update={
            "admin_password_hash": SecretStr(auth.hash_password(PASSWORD)),
            "session_secret": SecretStr("k" * 40),
        }
    )


@pytest.fixture
def stack(settings, store, tmp_path):
    ds = DocumentsSettings(
        _env_file=None,
        data_dir=tmp_path / "data",
        sources_dir=tmp_path / "sources",
        max_upload_mb=0.001,  # ~1 KB, so the size tests stay small
        allowed_hosts=["testserver", "documents"],
    )
    ds.sources_dir.mkdir(parents=True)
    indexer = FakeIndexer()
    docs_app = create_documents_app(ds, indexer=indexer, search=store)
    async_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=docs_app), base_url="http://documents"
    )
    client = DocumentsClient(client=TestClient(docs_app), async_client=async_client)
    s = _monolith_settings(settings)
    app.dependency_overrides[get_settings] = lambda: s
    app.dependency_overrides[get_documents_client] = lambda: client
    web = TestClient(app)
    login = web.post(
        "/admin/api/login", json={"username": "admin", "password": PASSWORD}, headers=HEADERS
    )
    assert login.status_code == 200
    try:
        yield web, ds, indexer, store, docs_app
    finally:
        app.dependency_overrides.clear()
        asyncio.run(async_client.aclose())


def upload(web, name, body, **kw):
    return web.post(
        "/admin/api/documents", params={"filename": name}, content=body, headers=HEADERS, **kw
    )


def test_upload_then_list(stack):
    web, ds, indexer, _, _ = stack
    r = upload(web, "../Hostel Rules.pdf", b"%PDF-1.4 tiny")
    assert r.status_code == 200, r.text
    saved = library.source_files(ds.sources_dir)
    assert len(saved) == 1 and "Hostel" not in saved[0].name
    assert r.json() == {"ok": True, "doc_id": doc_id_for(saved[0].name), "file": saved[0].name}
    assert library.title_for(ds.sources_dir, saved[0]) == "Hostel Rules"
    assert indexer.starts == 1
    body = web.get("/admin/api/documents").json()
    assert body["documents"][0]["title"] == "Hostel Rules"
    assert body["documents"][0]["status"] == "not_indexed"
    assert set(body) == {"documents", "indexer", "max_upload_mb", "allowed"}
    assert body["max_upload_mb"] == 0.001


@pytest.mark.parametrize(
    "filename,body,status",
    [
        ("virus.exe", b"MZ", 415),  # type
        ("fake.pdf", b"<html>hi</html>", 415),  # magic bytes
        ("sheet.xlsx", b"%PDF-", 415),
        ("empty.pdf", b"", 400),
        ("big.pdf", b"%PDF-" + b"x" * 5000, 413),  # declared Content-Length over the cap
    ],
)
def test_upload_rejections_keep_status_and_a_message(stack, filename, body, status):
    web, ds, indexer, _, _ = stack
    r = upload(web, filename, body)
    assert r.status_code == status, r.text
    assert isinstance(r.json()["detail"], str) and "Traceback" not in r.text
    assert list(ds.sources_dir.iterdir()) == []  # not even temp files
    assert indexer.starts == 0


def test_streamed_upload_over_the_cap_without_content_length(stack):
    web, ds, indexer, _, _ = stack

    def body():
        yield b"%PDF-"
        for _ in range(10):
            yield b"x" * 500

    r = upload(web, "big.pdf", body())
    assert r.status_code == 413 and r.json() == {"detail": "Files can be at most 0.001 MB."}
    assert list(ds.sources_dir.iterdir()) == [] and indexer.starts == 0


def test_duplicate_upload_is_409_with_the_first_title(stack):
    web, ds, _, _, _ = stack
    assert upload(web, "First.pdf", b"%PDF-1.4 same").status_code == 200
    r = upload(web, "Second.pdf", b"%PDF-1.4 same")
    assert r.status_code == 409 and r.json() == {
        "detail": 'This file is already uploaded as "First".'
    }
    assert len(library.source_files(ds.sources_dir)) == 1


def _chunk(doc_id, source, title):
    return Chunk(
        f"{doc_id}-1", doc_id, "Hostel fees are due in July.", "pdf", source, title, 1, "h1"
    )


def test_list_and_delete_then_404(stack):
    web, ds, _, store, _ = stack
    (ds.sources_dir / "Calendar.pdf").write_bytes(b"%PDF-")
    doc_id = doc_id_for("Calendar.pdf")
    store.upsert([_chunk(doc_id, "Calendar.pdf", "Calendar")])
    docs = web.get("/admin/api/documents").json()["documents"]
    assert docs[0]["chunks"] == 1 and docs[0]["status"] == "indexed"
    assert web.delete(f"/admin/api/documents/{doc_id}", headers=HEADERS).json() == {"ok": True}
    assert not (ds.sources_dir / "Calendar.pdf").exists() and store.count() == 0
    r = web.delete(f"/admin/api/documents/{doc_id}", headers=HEADERS)
    assert r.status_code == 404 and r.json() == {"detail": "Document not found."}


@pytest.mark.parametrize("bad", ["..", "%2E%2E", "..%2F..%2F.env", "a%2Fb", "."])
def test_delete_with_odd_ids_is_not_found_not_unavailable(stack, bad):
    web, *_ = stack
    r = web.delete(f"/admin/api/documents/{bad}", headers=HEADERS)
    assert r.status_code in (404, 405), (bad, r.status_code, r.text)


def test_delete_while_reindexing_is_409(stack):
    web, ds, indexer, _, _ = stack
    (ds.sources_dir / "A.pdf").write_bytes(b"%PDF-")
    indexer.running = True
    r = web.delete(f"/admin/api/documents/{doc_id_for('A.pdf')}", headers=HEADERS)
    assert r.status_code == 409
    assert r.json() == {
        "detail": "Re-indexing or another change is in progress. Try again in a moment."
    }
    assert (ds.sources_dir / "A.pdf").exists()


def test_reindex_start_and_status(stack, settings, store, tmp_path):
    web, ds, indexer, _, _ = stack
    assert web.post("/admin/api/reindex", headers=HEADERS).json()["started"] is True
    assert indexer.starts == 1
    assert "running" in web.get("/admin/api/reindex").json()

    # A queued run (one is going): started false, queued true.
    indexer.start = lambda: False
    r = web.post("/admin/api/reindex", headers=HEADERS).json()
    assert (r["started"], r["queued"]) == (False, True)

    # A real indexer behind a second app: the status carries the report the page shows.
    real = Indexer(run=lambda: IngestReport(documents=3, added=5), background=False)
    real_app = create_documents_app(ds, indexer=real, search=store)
    app.dependency_overrides[get_documents_client] = lambda: DocumentsClient(
        client=TestClient(real_app), base_url="http://testserver"
    )
    assert web.post("/admin/api/reindex", headers=HEADERS).json()["started"] is True
    st = web.get("/admin/api/reindex").json()
    assert st["running"] is False and st["summary"] == str(IngestReport(documents=3, added=5))
    assert st["report"]["added"] == 5


def test_search_down_in_documents_is_503_with_its_message(stack, settings):
    web, ds, indexer, store, _ = stack

    class Down:
        def __getattr__(self, name):
            def boom(*a, **k):
                from askncu_core.errors import ServiceError

                raise ServiceError("busy")

            return boom

    down_app = create_documents_app(ds, indexer=indexer, search=Down())
    app.dependency_overrides[get_documents_client] = lambda: DocumentsClient(
        client=TestClient(down_app), base_url="http://testserver"
    )
    r = web.get("/admin/api/documents")
    assert r.status_code == 503
    assert r.json() == {"detail": "The search service is unavailable. Try again in a moment."}
    assert web.delete("/admin/api/documents/abc", headers=HEADERS).status_code == 503


@pytest.mark.parametrize("failure", ["refused", "timeout", "bad-gateway", "restarting"])
def test_documents_service_down_is_the_friendly_503(stack, failure):
    web, *_ = stack

    def handler(request):
        if failure == "refused":
            raise httpx.ConnectError("refused")
        if failure == "timeout":
            raise httpx.ReadTimeout("slow")
        if failure == "bad-gateway":
            return httpx.Response(502, text="<html>Bad gateway</html>")
        return httpx.Response(503, json={"detail": "starting"})  # no kind

    down = DocumentsClient(
        client=httpx.Client(base_url="http://d", transport=httpx.MockTransport(handler)),
        async_client=httpx.AsyncClient(base_url="http://d", transport=httpx.MockTransport(handler)),
    )
    app.dependency_overrides[get_documents_client] = lambda: down
    for r in (
        web.get("/admin/api/documents"),
        web.post("/admin/api/reindex", headers=HEADERS),
        web.delete("/admin/api/documents/abc", headers=HEADERS),
        upload(web, "A.pdf", b"%PDF-1"),
    ):
        assert r.status_code == 503, r.text
        assert r.json() == {"detail": UNAVAILABLE}
        assert "Traceback" not in r.text


def test_the_documents_routes_still_need_the_session_and_header(stack):
    web, *_ = stack
    anon = TestClient(app)
    assert anon.get("/admin/api/documents").status_code == 401
    assert web.post("/admin/api/reindex").status_code == 403  # no CSRF header
