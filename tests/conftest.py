"""Shared fixtures for the root tests (core, evals, CLIs): every service is faked."""

import pytest


@pytest.fixture(autouse=True)
def _fake_search_service(monkeypatch):
    """No test may reach the real search service (127.0.0.1:8003). A test that needs a
    working one patches `clients.get_search_client` again."""
    from askncu import clients
    from tests.fakes import FakeSearchClient

    fake = FakeSearchClient()
    monkeypatch.setattr(clients, "get_search_client", lambda settings=None: fake)


@pytest.fixture(autouse=True)
def _fake_llm_service(monkeypatch):
    """No test may reach the real llm service (127.0.0.1:8002). The default fake says
    Gemini isn't configured and refuses chat/transcribe calls; tests that need a working
    client pass their own or monkeypatch these factories again."""
    from askncu import clients
    from tests.fakes import FakeLLMClient

    fake = FakeLLMClient()
    monkeypatch.setattr(clients, "get_llm_client", lambda settings=None: fake)


@pytest.fixture(autouse=True)
def _fake_documents_service(monkeypatch):
    """No test may reach the real documents service (127.0.0.1:8004), through the ingest
    CLI, which builds its client with `clients.get_documents_client`. Tests that need a
    working one patch it again."""
    from askncu import clients
    from tests.fakes import FakeDocumentsClient

    fake = FakeDocumentsClient()
    monkeypatch.setattr(clients, "get_documents_client", lambda settings=None: fake)


@pytest.fixture(autouse=True)
def _fake_chat_service(monkeypatch):
    """No test may reach the real chat service (127.0.0.1:8001), through the CLI or
    the answer evals: all build their client with
    `clients.get_chat_client`. Tests that need a working one patch it again."""
    from askncu import clients
    from tests.fakes import FakeChatClient

    fake = FakeChatClient()
    monkeypatch.setattr(clients, "get_chat_client", lambda settings=None: fake)
