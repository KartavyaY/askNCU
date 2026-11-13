"""The real client factories (every other test patches them): which setting feeds which
timeout, and that no test reaches a real service by accident."""

import pytest
from fastapi.testclient import TestClient

from gateway_service import auth, clients
from gateway_service.admin import CSRF_HEADER

from .helpers import build_app, make_settings


@pytest.fixture
def real_factories(monkeypatch):
    """Undo the autouse stubs so the real factories run. Building a client never connects."""
    monkeypatch.undo()
    for cached in (clients._chat_client, clients._feedback_client, clients._documents_client):
        cached.cache_clear()
    yield
    for cached in (clients._chat_client, clients._feedback_client, clients._documents_client):
        cached.cache_clear()


def test_chat_client_uses_url_and_the_stream_gap_timeout(real_factories):
    s = make_settings(chat_url="http://chat:1", chat_connect_timeout_s=3, chat_timeout_s=400)
    c = clients.get_chat_client(s)
    assert str(c._client.base_url) == "http://chat:1" and c._client.timeout.read == 400
    assert c._timeout.read == 400 and c._timeout.connect == 3
    assert clients.get_chat_client(s) is c  # cached


def test_feedback_client_uses_url_and_timeout(real_factories):
    s = make_settings(feedback_url="http://fb:1", feedback_timeout_s=7)
    c = clients.get_feedback_client(s)
    assert str(c._client.base_url) == "http://fb:1"
    assert c._client.timeout.read == 7 and c._client.timeout.connect == 7


def test_documents_client_uses_both_timeouts(real_factories):
    s = make_settings(
        documents_url="http://docs:1", documents_timeout_s=77, documents_write_timeout_s=700
    )
    c = clients.get_documents_client(s)
    assert str(c._client.base_url) == "http://docs:1"
    assert c._timeout.read == 77 and c._write_timeout.read == 700


def test_admin_route_without_an_override_hits_the_guard_not_a_real_service():
    app = build_app(
        make_settings(
            admin_password_hash=auth.hash_password("pw-for-tests"), session_secret="k" * 40
        )
    )
    web = TestClient(app)
    h = {CSRF_HEADER: "1"}
    creds = {"username": "admin", "password": "pw-for-tests"}
    assert web.post("/admin/api/login", json=creds, headers=h).status_code == 200
    with pytest.raises(AssertionError, match="real documents service"):
        web.get("/admin/api/documents")


def test_chat_and_feedback_without_an_override_hit_the_guard():
    web = TestClient(build_app())
    with pytest.raises(AssertionError, match="real feedback service"):
        web.post("/feedback", json={"rating": "up", "question": "q", "answer": "a"})
