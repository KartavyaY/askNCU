"""Shared fixtures for the monolith tests (every other service is faked or in-process)."""

from pathlib import Path

import pytest

from askncu.config import Settings
from tests.fakes import FakeEmbedder


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None, admin_password_hash="", session_secret="")


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def store(tmp_path: Path, embedder: FakeEmbedder, monkeypatch):
    """The real search service app (tmp Chroma, fake embedder) behind a SearchClient, in
    process. Code that builds its own search client gets this one too."""
    from fastapi.testclient import TestClient

    from askncu import clients
    from askncu_core.clients.search import SearchClient
    from search_service.app import create_app
    from search_service.settings import Settings as SearchSettings
    from search_service.store import VectorStore

    search_settings = SearchSettings(
        _env_file=None, data_dir=tmp_path / "data", min_score=0.2, warmup=False
    )
    backend = VectorStore(search_settings.chroma_dir, search_settings.embedding_model)
    app = create_app(search_settings, store=backend, embedder=embedder)
    client = SearchClient(client=TestClient(app))
    client.backend = backend  # for tests that look at stored metadata directly
    monkeypatch.setattr(clients, "get_search_client", lambda settings=None: client)
    return client


@pytest.fixture(autouse=True)
def _fake_search_service(monkeypatch):
    """No test may reach the real search service (127.0.0.1:8003). Tests that need an
    index use the `store` fixture, which replaces this."""
    from askncu import clients
    from tests.fakes import FakeSearchClient

    fake = FakeSearchClient()
    monkeypatch.setattr(clients, "get_search_client", lambda settings=None: fake)


@pytest.fixture(autouse=True)
def _fake_feedback_service():
    """No test may reach the real feedback service (127.0.0.1:8005). Tests that want a
    different client set their own override."""
    from askncu.api.deps import get_feedback_client
    from askncu.api.main import app
    from tests.fakes import FakeFeedbackClient

    app.dependency_overrides[get_feedback_client] = lambda: FakeFeedbackClient()
    yield
    app.dependency_overrides.pop(get_feedback_client, None)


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
    """No test may reach the real documents service (127.0.0.1:8004), through the admin
    routes (`deps.get_documents_client`) or the ingest CLI: both build their client with
    `clients.get_documents_client`. Tests that need a working one patch it again."""
    from askncu import clients
    from tests.fakes import FakeDocumentsClient

    fake = FakeDocumentsClient()
    monkeypatch.setattr(clients, "get_documents_client", lambda settings=None: fake)
