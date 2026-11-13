"""The real client factories (every other test overrides them): which setting feeds which
timeout, and that no test reaches a real service by accident."""

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from askncu import clients
from askncu.api import admin, auth
from askncu.api.main import app
from askncu.config import Settings, get_settings
from documents_service import clients as documents_clients
from documents_service.settings import Settings as DocumentsSettings

CACHED = (
    clients._documents_client,
    clients._search_client,
    clients._llm_client,
    documents_clients._search_client,
    documents_clients._llm_client,
)


@pytest.fixture
def real_factories(monkeypatch):
    """Undo the autouse fakes so the real factories run. Building a client never connects."""
    monkeypatch.undo()
    for cached in CACHED:
        cached.cache_clear()
    yield
    for cached in CACHED:
        cached.cache_clear()


def test_monolith_documents_client_uses_url_and_timeout(real_factories):
    s = Settings(
        _env_file=None,
        documents_url="http://docs:1",
        documents_timeout_s=77,
        documents_write_timeout_s=700,
    )
    c = clients.get_documents_client(s)
    assert str(c._client.base_url) == "http://docs:1"
    assert c._client.timeout.read == 77 and c._timeout.read == 77
    assert c._write_timeout.read == 700
    assert clients.get_documents_client(s) is c  # cached


def test_default_documents_write_timeout_exceeds_the_services_worst_delete():
    m = Settings(_env_file=None)
    d = DocumentsSettings(_env_file=None)
    assert m.documents_url == "http://127.0.0.1:8004"
    assert (m.documents_timeout_s, m.documents_write_timeout_s) == (30, 660)
    # delete = list ids (connect 5 + read search_timeout) then delete (connect 5 + index_timeout)
    assert m.documents_write_timeout_s > 5 + d.search_timeout_s + 5 + d.index_timeout_s


def test_monolith_search_client_only_reads(real_factories):
    s = Settings(_env_file=None, search_url="http://search:1", search_timeout_s=12)
    c = clients.get_search_client(s)
    assert str(c._client.base_url) == "http://search:1" and c._client.timeout.read == 12
    assert not hasattr(s, "index_timeout_s")  # only the documents service writes


def test_documents_service_search_client_read_and_write_timeouts(real_factories):
    s = DocumentsSettings(
        _env_file=None, search_url="http://search:1", search_timeout_s=11, index_timeout_s=222
    )
    c = documents_clients.get_search_client(s)
    assert str(c._client.base_url) == "http://search:1"
    assert c._client.timeout.read == 11 and c._write_timeout == 222


def test_documents_service_ocr_client_uses_the_ocr_read_timeout(real_factories):
    s = DocumentsSettings(
        _env_file=None, llm_url="http://llm:1", llm_connect_timeout_s=3, ocr_read_timeout_s=99
    )
    c = documents_clients.get_ocr_llm_client(s)
    assert str(c._client.base_url) == "http://llm:1"
    assert c._client.timeout.read == 99 and c._client.timeout.connect == 3


def test_admin_route_without_an_override_hits_the_guard_not_a_real_service(settings):
    s = settings.model_copy(
        update={
            "admin_password_hash": SecretStr(auth.hash_password("pw-for-tests")),
            "session_secret": SecretStr("k" * 40),
        }
    )
    app.dependency_overrides[get_settings] = lambda: s
    try:
        web = TestClient(app)
        h = {admin.CSRF_HEADER: "1"}
        creds = {"username": "admin", "password": "pw-for-tests"}
        assert web.post("/admin/api/login", json=creds, headers=h).status_code == 200
        with pytest.raises(AssertionError, match="real documents service"):
            web.get("/admin/api/documents")
    finally:
        app.dependency_overrides.clear()
