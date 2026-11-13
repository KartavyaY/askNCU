"""The real client factories (every other test overrides them): which setting feeds which
timeout, and that no test reaches a real service by accident."""

import pytest

from askncu import clients
from askncu.config import Settings
from chat_service import clients as chat_clients
from chat_service.settings import Settings as ChatSettings
from documents_service import clients as documents_clients
from documents_service.settings import Settings as DocumentsSettings

CACHED = (
    clients._documents_client,
    clients._search_client,
    clients._llm_client,
    clients._chat_client,
    chat_clients._search_client,
    chat_clients._llm_client,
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


def test_cli_documents_client_uses_url_and_timeout(real_factories):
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


def test_cli_search_client_only_reads(real_factories):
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


def test_cli_chat_client_uses_url_and_the_stream_gap_timeout(real_factories):
    s = Settings(_env_file=None, chat_url="http://chat:1", chat_timeout_s=400)
    c = clients.get_chat_client(s)
    assert str(c._client.base_url) == "http://chat:1" and c._client.timeout.read == 400
    assert c._timeout.read == 400 and c._timeout.connect == 5
    assert clients.get_chat_client(s) is c  # cached


def test_default_chat_timeout_exceeds_the_chat_services_worst_case():
    m = Settings(_env_file=None)
    c = ChatSettings(_env_file=None)
    assert m.chat_url == "http://127.0.0.1:8001"
    # search (connect 5 + read) then the llm's first text (connect 5 + read) is the longest silence
    worst = (
        5 + c.search_timeout_s  # search connect is the client default
        + c.llm_connect_timeout_s + c.llm_read_timeout_s
    )  # fmt: skip
    assert m.chat_timeout_s > worst


def test_chat_service_clients_use_their_own_settings(real_factories):
    s = ChatSettings(
        _env_file=None,
        llm_url="http://llm:1",
        llm_connect_timeout_s=3,
        llm_read_timeout_s=250,
        search_url="http://search:1",
        search_timeout_s=12,
    )
    llm = chat_clients.get_llm_client(s)
    assert str(llm._client.base_url) == "http://llm:1"
    assert llm._client.timeout.read == 250 and llm._client.timeout.connect == 3
    search = chat_clients.get_search_client(s)
    assert str(search._client.base_url) == "http://search:1" and search._client.timeout.read == 12
    assert chat_clients.get_llm_client(s) is llm  # cached


def test_cli_settings_have_no_web_app_fields():
    """The admin sign-in, feedback and observability settings moved to the gateway."""
    s = Settings(_env_file=None)
    for name in (
        "admin_username", "admin_password_hash", "session_secret", "admin_session_hours",
        "feedback_url", "feedback_timeout_s", "metrics_enabled", "otel_exporter_otlp_endpoint",
        "log_json",
    ):  # fmt: skip
        assert not hasattr(s, name), name
    assert (s.chat_url, s.search_url, s.llm_url, s.documents_url) == (
        "http://127.0.0.1:8001", "http://127.0.0.1:8003",
        "http://127.0.0.1:8002", "http://127.0.0.1:8004",
    )  # fmt: skip
