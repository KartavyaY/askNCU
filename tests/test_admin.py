from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient

from askncu.api import admin, auth
from askncu.api.deps import get_feedback_client
from askncu.api.main import app
from askncu.config import get_settings
from askncu.ingest import library
from askncu.ingest.indexer import IndexerBusy, get_indexer
from askncu.ingest.models import Chunk, doc_id_for
from askncu.ingest.run import IngestReport
from tests.fakes import FakeFeedbackClient

PASSWORD = "test-only-password"
HEADERS = {admin.CSRF_HEADER: "1"}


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
        from askncu.ingest.indexer import IndexerStatus

        return IndexerStatus(running=self.running, summary=str(IngestReport()))


@pytest.fixture
def env(settings, store):
    from pydantic import SecretStr

    s = settings.model_copy(
        update={
            "admin_password_hash": SecretStr(auth.hash_password(PASSWORD)),
            "session_secret": SecretStr("k" * 40),
            "max_upload_mb": 0.001,  # ~1 KB, so the size test stays small
        }
    )
    s.sources_dir.mkdir(parents=True)
    fake = FakeIndexer()
    app.dependency_overrides[get_settings] = lambda: s
    app.dependency_overrides[get_indexer] = lambda: fake
    app.dependency_overrides[admin._store] = lambda: store
    try:
        yield s, fake, store
    finally:
        app.dependency_overrides.clear()


def signed_in() -> TestClient:
    c = TestClient(app)
    r = c.post(
        "/admin/api/login", json={"username": "admin", "password": PASSWORD}, headers=HEADERS
    )
    assert r.status_code == 200, r.text
    return c


PROTECTED = [
    ("GET", "/admin/api/documents"),
    ("POST", "/admin/api/documents?filename=a.pdf"),
    ("DELETE", "/admin/api/documents/abc"),
    ("POST", "/admin/api/reindex"),
    ("GET", "/admin/api/reindex"),
    ("GET", "/admin/api/feedback"),
]


@pytest.mark.parametrize("method,url", PROTECTED)
def test_routes_need_a_session(env, method, url):
    c = TestClient(app)
    assert c.request(method, url, headers=HEADERS).status_code == 401
    c.cookies.set(auth.COOKIE_NAME, "forged.cookie", path="/admin")
    assert c.request(method, url, headers=HEADERS).status_code == 401


@pytest.mark.parametrize("method,url", [m for m in PROTECTED if m[0] != "GET"])
def test_mutations_need_the_admin_header(env, method, url):
    c = signed_in()
    assert c.request(method, url).status_code == 403


def test_expired_session_rejected(env):
    s, _, _ = env
    c = TestClient(app)
    c.cookies.set(auth.COOKIE_NAME, auth.make_session(s, now=0), path="/admin")
    assert c.get("/admin/api/documents").status_code == 401


def test_admin_not_configured(env, settings, store):
    app.dependency_overrides[get_settings] = lambda: settings  # no hash, no secret
    c = TestClient(app)
    assert c.get("/admin/api/session").json() == {"configured": False, "signed_in": False}
    r = c.post("/admin/api/login", json={"username": "admin", "password": "x"}, headers=HEADERS)
    assert r.status_code == 503
    assert c.get("/admin/api/documents").status_code == 503


def test_login_logout(env):
    c = TestClient(app)
    bad = c.post(
        "/admin/api/login", json={"username": "admin", "password": "nope"}, headers=HEADERS
    )
    assert bad.status_code == 401
    bad = c.post(
        "/admin/api/login", json={"username": "root", "password": PASSWORD}, headers=HEADERS
    )
    assert bad.status_code == 401
    assert (
        c.post("/admin/api/login", json={"username": "admin", "password": PASSWORD}).status_code
        == 403
    )

    c = signed_in()
    set_cookie = (
        c.post(
            "/admin/api/login", json={"username": "admin", "password": PASSWORD}, headers=HEADERS
        )
        .headers["set-cookie"]
        .lower()
    )
    assert (
        "httponly" in set_cookie and "samesite=strict" in set_cookie and "path=/admin" in set_cookie
    )
    assert c.get("/admin/api/session").json()["signed_in"] is True
    assert c.post("/admin/api/logout").status_code == 403  # other sites can't sign you out
    c.post("/admin/api/logout", headers=HEADERS)
    assert c.get("/admin/api/documents").status_code == 401


def test_admin_page_served(env):
    c = TestClient(app)
    for url in ("/admin", "/admin/"):
        r = c.get(url)
        assert r.status_code == 200 and "askNCU admin" in r.text


def test_upload_saves_generated_name_and_title(env):
    s, fake, _ = env
    c = signed_in()
    r = c.post(
        "/admin/api/documents",
        params={"filename": "../Hostel Rules.pdf"},
        content=b"%PDF-1.4 tiny",
        headers=HEADERS,
    )
    assert r.status_code == 200, r.text
    saved = library.source_files(s.sources_dir)
    assert len(saved) == 1 and "Hostel" not in saved[0].name
    assert library.title_for(s.sources_dir, saved[0]) == "Hostel Rules"
    assert fake.starts == 1
    docs = c.get("/admin/api/documents").json()["documents"]
    assert docs[0]["title"] == "Hostel Rules" and docs[0]["status"] == "not_indexed"


@pytest.mark.parametrize(
    "filename,body,status",
    [
        ("virus.exe", b"MZ", 415),
        ("fake.pdf", b"<html>hi</html>", 415),
        ("sheet.xlsx", b"%PDF-", 415),
        ("empty.pdf", b"", 400),
        ("big.pdf", b"%PDF-" + b"x" * 5000, 413),
    ],
)
def test_upload_rejections(env, filename, body, status):
    s, fake, _ = env
    c = signed_in()
    r = c.post("/admin/api/documents", params={"filename": filename}, content=body, headers=HEADERS)
    assert r.status_code == status
    assert list(s.sources_dir.iterdir()) == []  # nothing left behind, not even temp files
    assert fake.starts == 0


def _chunk(doc_id: str, source: str, title: str) -> Chunk:
    return Chunk(
        id=f"{doc_id}-1",
        doc_id=doc_id,
        text="Hostel fees are due in July.",
        source_type="pdf",
        source=source,
        title=title,
        page=1,
        content_hash="h1",
    )


def test_list_and_delete_hand_copied_document(env, embedder):
    s, _, store = env
    (s.sources_dir / "Calendar.pdf").write_bytes(b"%PDF-")
    doc_id = doc_id_for("Calendar.pdf")
    c1 = _chunk(doc_id, "Calendar.pdf", "Calendar")
    store.upsert([c1])
    c = signed_in()
    docs = c.get("/admin/api/documents").json()["documents"]
    assert docs[0]["chunks"] == 1 and docs[0]["status"] == "indexed" and docs[0]["indexed_at"]

    assert c.delete(f"/admin/api/documents/{doc_id}", headers=HEADERS).status_code == 200
    assert not (s.sources_dir / "Calendar.pdf").exists()
    assert store.count() == 0
    assert c.delete(f"/admin/api/documents/{doc_id}", headers=HEADERS).status_code == 404


def test_delete_blocked_while_indexing(env):
    s, fake, _ = env
    (s.sources_dir / "A.pdf").write_bytes(b"%PDF-")
    fake.running = True
    c = signed_in()
    r = c.delete(f"/admin/api/documents/{doc_id_for('A.pdf')}", headers=HEADERS)
    assert r.status_code == 409
    assert (s.sources_dir / "A.pdf").exists()


def test_delete_path_traversal_ids_are_not_found(env):
    c = signed_in()
    for bad in ("..%2F..%2F.env", "..", "%2E%2E"):
        assert c.delete(f"/admin/api/documents/{bad}", headers=HEADERS).status_code in (404, 405)


def test_reindex_and_feedback(env):
    s, fake, _ = env
    c = signed_in()
    assert c.post("/admin/api/reindex", headers=HEADERS).json()["started"] is True
    assert fake.starts == 1
    assert "running" in c.get("/admin/api/reindex").json()

    fb = FakeFeedbackClient()
    fb.rows = [
        {"rating": "down", "question": "<b>q2</b>", "answer": "a2", "sources": []},
        {"rating": "up", "question": "q1", "answer": "a1", "sources": []},
    ]
    app.dependency_overrides[get_feedback_client] = lambda: fb
    down = c.get("/admin/api/feedback").json()["feedback"]
    assert [f["question"] for f in down] == ["<b>q2</b>"]  # raw text; the page escapes it
    assert len(c.get("/admin/api/feedback", params={"rating": "all"}).json()["feedback"]) == 2


def test_non_ascii_cookie_is_401_not_500(env):
    c = TestClient(app)
    raw = {"cookie": "askncu_admin=\xe9.\xe9".encode("latin-1")}  # as a browser could send it
    r = c.get("/admin/api/documents", headers=raw)
    assert r.status_code == 401
    assert c.get("/admin/api/session", headers=raw).json() == {
        "configured": True,
        "signed_in": False,
    }


def test_pages_cannot_be_framed(env):
    c = TestClient(app)
    for url in ("/admin", "/admin/", "/admin.html", "/admin.js", "/", "/index.html"):
        r = c.get(url)
        assert r.status_code == 200, url
        assert r.headers["x-frame-options"] == "DENY", url
        assert r.headers["content-security-policy"] == "frame-ancestors 'none'", url


def test_streamed_upload_over_limit_without_content_length(env):
    s, fake, _ = env
    c = signed_in()

    def body():
        yield b"%PDF-"
        for _ in range(10):
            yield b"x" * 500

    r = c.post(
        "/admin/api/documents", params={"filename": "big.pdf"}, content=body(), headers=HEADERS
    )
    assert r.status_code == 413
    assert list(s.sources_dir.iterdir()) == []
    assert fake.starts == 0


def test_duplicate_upload_rejected(env):
    s, fake, _ = env
    c = signed_in()
    send = lambda name: c.post(  # noqa: E731
        "/admin/api/documents", params={"filename": name}, content=b"%PDF-1.4 same", headers=HEADERS
    )
    assert send("First.pdf").status_code == 200
    r = send("Second.pdf")
    assert r.status_code == 409 and "First" in r.json()["detail"]
    assert len(library.source_files(s.sources_dir)) == 1
    assert not [p for p in s.sources_dir.iterdir() if p.name.startswith(".upload-")]


def test_upload_into_missing_sources_folder(env, embedder):
    s, fake, store = env
    s.sources_dir.rmdir()
    c = signed_in()
    send = lambda: c.post(  # noqa: E731
        "/admin/api/documents", params={"filename": "New.pdf"}, content=b"%PDF-1", headers=HEADERS
    )
    # First install (empty index): the folder is created.
    assert send().status_code == 200
    assert s.sources_dir.is_dir()

    # Folder gone while the index has documents (e.g. unmounted): refuse, so the
    # next re-index can't sweep everything else away.
    for p in s.sources_dir.iterdir():
        p.unlink()
    s.sources_dir.rmdir()
    c1 = _chunk("d1", "Old.pdf", "Old")
    store.upsert([c1])
    r = send()
    assert r.status_code == 503
    assert not s.sources_dir.exists()
    assert fake.starts == 1


def test_delete_document_whose_file_is_gone(env, embedder):
    _, _, store = env
    c1 = _chunk("gone1", "Gone.pdf", "Gone")
    store.upsert([c1])
    c = signed_in()
    docs = c.get("/admin/api/documents").json()["documents"]
    assert docs[0]["status"] == "file_missing"
    assert c.delete("/admin/api/documents/gone1", headers=HEADERS).status_code == 200
    assert store.count() == 0


def test_delete_with_real_indexer(env, embedder):
    from askncu.ingest.indexer import Indexer

    s, _, store = env
    runs = []
    real = Indexer(run=lambda: runs.append(1) or IngestReport(), background=False)
    app.dependency_overrides[get_indexer] = lambda: real
    (s.sources_dir / "A.pdf").write_bytes(b"%PDF-")
    c = signed_in()
    assert (
        c.delete(f"/admin/api/documents/{doc_id_for('A.pdf')}", headers=HEADERS).status_code == 200
    )
    assert c.delete("/admin/api/documents/nope", headers=HEADERS).status_code == 404
    st = real.status()
    assert not st.running and not st.queued and runs == []


def test_admin_feedback_unavailable_is_503(env):
    from askncu_core.errors import ServiceError

    app.dependency_overrides[get_feedback_client] = lambda: FakeFeedbackClient(ServiceError("busy"))
    r = signed_in().get("/admin/api/feedback")
    assert r.status_code == 503
    assert "Traceback" not in r.text
    assert r.json() == {"detail": "Feedback is unavailable right now."}


def test_admin_feedback_passes_query_params(env):
    fb = FakeFeedbackClient()
    app.dependency_overrides[get_feedback_client] = lambda: fb
    c = signed_in()
    c.get("/admin/api/feedback", params={"rating": "all", "limit": 7})
    c.get("/admin/api/feedback")
    assert fb.recent_calls == [("all", 7), ("down", 50)]
    assert c.get("/admin/api/feedback", params={"limit": 201}).status_code == 422


def _indexed_pdf(s, store, name="A.pdf"):
    from askncu_core.schemas import Chunk

    (s.sources_dir / name).write_bytes(b"%PDF-")
    doc = doc_id_for(name)
    store.upsert([Chunk(f"{doc}:1:0", doc, "Rule one.", "pdf", name, "A", 1, "h1")])
    return doc


def test_delete_index_failure_keeps_the_file(env):
    from askncu_core.errors import ServiceError
    from tests.test_search_down import Flaky

    s, _, store = env
    doc = _indexed_pdf(s, store)
    app.dependency_overrides[admin._store] = lambda: Flaky(store, fail=("delete_doc",))
    r = signed_in().delete(f"/admin/api/documents/{doc}", headers=HEADERS)
    assert r.status_code == 503 and "Traceback" not in r.text
    assert (s.sources_dir / "A.pdf").exists()  # nothing lost: the admin can retry
    assert store.count() == 1
    assert ServiceError  # the failure came from the search client


def test_delete_removes_the_index_entry_before_the_file(env, monkeypatch):
    s, _, store = env
    doc = _indexed_pdf(s, store)
    order = []
    real_delete_doc = store.delete_doc
    store.delete_doc = lambda d: order.append("index") or real_delete_doc(d)
    real_delete_file = library.delete_file
    monkeypatch.setattr(
        library, "delete_file", lambda *a: order.append("file") or real_delete_file(*a)
    )
    assert signed_in().delete(f"/admin/api/documents/{doc}", headers=HEADERS).status_code == 200
    assert order == ["index", "file"]
    assert store.count() == 0 and not (s.sources_dir / "A.pdf").exists()


def test_file_delete_failure_after_index_delete_is_logged_not_a_stack_trace(
    env, monkeypatch, caplog
):
    s, _, store = env
    doc = _indexed_pdf(s, store)

    def broken(*a):
        raise PermissionError("read-only")

    monkeypatch.setattr(library, "delete_file", broken)
    with caplog.at_level("ERROR"):
        r = signed_in().delete(f"/admin/api/documents/{doc}", headers=HEADERS)
    assert r.status_code == 500 and "Traceback" not in r.text
    assert "removed from search" in r.json()["detail"]
    assert store.count() == 0  # the index entry is gone; a re-index would bring the file back
    assert "indexed again at the next re-index" in caplog.text
