import pytest
from fastapi.testclient import TestClient

from askncu.api import admin, auth
from askncu.api.deps import get_documents_client, get_feedback_client
from askncu.api.main import app
from askncu.config import get_settings
from askncu_core.clients.documents import UNAVAILABLE, DocumentsError
from tests.fakes import FakeFeedbackClient

PASSWORD = "test-only-password"
HEADERS = {admin.CSRF_HEADER: "1"}


class RecordingDocuments:
    """Stands in for DocumentsClient: records calls, replies with canned JSON."""

    def __init__(self, error=None):
        self.error = error
        self.calls = []

    def _do(self, name, *args, reply=None):
        self.calls.append((name, *args))
        if self.error:
            raise self.error
        return reply if reply is not None else {"ok": True}

    def documents(self):
        return self._do("documents", reply={"documents": [], "indexer": {}, "allowed": []})

    def delete(self, doc_id):
        return self._do("delete", doc_id)

    def reindex(self):
        return self._do("reindex", reply={"started": True, "queued": False, "indexer": {}})

    def reindex_status(self):
        return self._do("reindex_status", reply={"running": False, "queued": False})

    async def upload(self, filename, body, content_length=None):
        data = b"".join([part async for part in body])
        return self._do("upload", filename, data, content_length, reply={"ok": True, "doc_id": "d"})


@pytest.fixture
def env(settings):
    from pydantic import SecretStr

    s = settings.model_copy(
        update={
            "admin_password_hash": SecretStr(auth.hash_password(PASSWORD)),
            "session_secret": SecretStr("k" * 40),
        }
    )
    docs = RecordingDocuments()
    app.dependency_overrides[get_settings] = lambda: s
    app.dependency_overrides[get_documents_client] = lambda: docs
    try:
        yield s, docs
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
    s, _ = env
    c = TestClient(app)
    c.cookies.set(auth.COOKIE_NAME, auth.make_session(s, now=0), path="/admin")
    assert c.get("/admin/api/documents").status_code == 401


def test_admin_not_configured(env, settings):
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


def test_feedback_view_passes_through_rows(env):
    fb = FakeFeedbackClient()
    fb.rows = [
        {"rating": "down", "question": "<b>q2</b>", "answer": "a2", "sources": []},
        {"rating": "up", "question": "q1", "answer": "a1", "sources": []},
    ]
    app.dependency_overrides[get_feedback_client] = lambda: fb
    c = signed_in()
    down = c.get("/admin/api/feedback").json()["feedback"]
    assert [f["question"] for f in down] == ["<b>q2</b>"]  # raw text; the page escapes it
    assert len(c.get("/admin/api/feedback", params={"rating": "all"}).json()["feedback"]) == 2


# ---- the document routes are thin proxies to the documents service ----


def test_document_routes_pass_the_service_json_through(env):
    _, docs = env
    c = signed_in()
    assert c.get("/admin/api/documents").json() == {"documents": [], "indexer": {}, "allowed": []}
    assert c.delete("/admin/api/documents/abc", headers=HEADERS).json() == {"ok": True}
    assert c.post("/admin/api/reindex", headers=HEADERS).json()["started"] is True
    assert c.get("/admin/api/reindex").json() == {"running": False, "queued": False}
    assert [call[0] for call in docs.calls] == ["documents", "delete", "reindex", "reindex_status"]
    assert docs.calls[1] == ("delete", "abc")


def test_upload_streams_the_body_and_the_filename_to_the_service(env):
    _, docs = env
    c = signed_in()
    r = c.post(
        "/admin/api/documents",
        params={"filename": "Hostel Rules \u00e9.pdf"},
        content=b"%PDF-1.4 tiny",
        headers=HEADERS,
    )
    assert r.status_code == 200 and r.json() == {"ok": True, "doc_id": "d"}
    name, filename, body, declared = docs.calls[0]
    assert (name, filename, body) == ("upload", "Hostel Rules \u00e9.pdf", b"%PDF-1.4 tiny")
    assert declared == str(len(b"%PDF-1.4 tiny"))


def test_upload_needs_a_filename_without_asking_the_service(env):
    _, docs = env
    c = signed_in()
    assert c.post("/admin/api/documents", content=b"x", headers=HEADERS).status_code == 422
    assert (
        c.post("/admin/api/documents", params={"filename": ""}, headers=HEADERS).status_code == 422
    )
    assert docs.calls == []


@pytest.mark.parametrize(
    "method,url",
    [
        ("GET", "/admin/api/documents"),
        ("POST", "/admin/api/documents?filename=a.pdf"),
        ("DELETE", "/admin/api/documents/abc"),
        ("POST", "/admin/api/reindex"),
        ("GET", "/admin/api/reindex"),
    ],
)
def test_service_errors_keep_their_status_and_message(env, method, url):
    _, docs = env
    docs.error = DocumentsError("busy", 409, "Re-indexing or another change is in progress.")
    r = signed_in().request(method, url, content=b"%PDF-", headers=HEADERS)
    assert r.status_code == 409
    assert r.json() == {"detail": "Re-indexing or another change is in progress."}


def test_documents_service_down_gives_the_friendly_503(env):
    _, docs = env
    docs.error = DocumentsError("busy", 503, UNAVAILABLE, why="ConnectError")
    r = signed_in().get("/admin/api/documents")
    assert r.status_code == 503 and r.json() == {"detail": UNAVAILABLE}
    assert "Traceback" not in r.text and "ConnectError" not in r.text
