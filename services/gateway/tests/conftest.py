"""Fixtures for the gateway tests: no running service, no real .env, no real data."""

import os
from pathlib import Path

import pytest

# The default app is built when gateway_service.app is first imported; give it an absolute
# web dir so the tests don't depend on the working directory.
os.environ.setdefault("GATEWAY_WEB_DIR", str(Path(__file__).resolve().parents[3] / "web"))

from gateway_service import clients  # noqa: E402

from .helpers import FakeEmbedder, RefusingClient, make_settings  # noqa: E402,TID252


@pytest.fixture(autouse=True)
def _no_admin_secrets_from_the_environment(monkeypatch):
    """Admin secrets never come from the shell or the real `.env` in a test."""
    for name in ("ADMIN_USERNAME", "ADMIN_PASSWORD_HASH", "SESSION_SECRET", "ADMIN_SESSION_HOURS"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _no_real_services(monkeypatch):
    """No test may reach the real chat (8001), documents (8004) or feedback (8005) service.
    Tests that need a working client patch these factories or override the dependency."""
    monkeypatch.setattr(clients, "get_chat_client", lambda settings=None: RefusingClient("chat"))
    monkeypatch.setattr(
        clients, "get_feedback_client", lambda settings=None: RefusingClient("feedback")
    )
    monkeypatch.setattr(
        clients, "get_documents_client", lambda settings=None: RefusingClient("documents")
    )


@pytest.fixture
def settings():
    return make_settings()


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def store(tmp_path: Path, embedder: FakeEmbedder):
    """The real search service app (tmp Chroma, fake embedder) behind a SearchClient, in
    process, for the contract tests that run the real documents service."""
    from fastapi.testclient import TestClient

    from askncu_core.clients.search import SearchClient
    from search_service.app import create_app
    from search_service.settings import Settings as SearchSettings
    from search_service.store import VectorStore

    search_settings = SearchSettings(
        _env_file=None,
        data_dir=tmp_path / "data",
        min_score=0.2,
        warmup=False,
        allowed_hosts=["testserver"],
    )
    backend = VectorStore(search_settings.chroma_dir, search_settings.embedding_model)
    app = create_app(search_settings, store=backend, embedder=embedder)
    client = SearchClient(client=TestClient(app))
    client.backend = backend
    return client
