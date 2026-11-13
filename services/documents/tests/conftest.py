"""Fixtures for the documents service tests (no real search service, llm service or model)."""

import pytest

from documents_service import clients
from documents_service.settings import Settings

from .helpers import FakeEmbedder, FakeLLMClient, FakeSearchClient  # noqa: TID252


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        sources_dir=tmp_path / "sources",
        allowed_hosts=["testserver", "documents"],  # TestClient / ASGITransport hosts
        chunk_chars=400,
        chunk_overlap_chars=60,
    )


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def store(settings, embedder, monkeypatch):
    """The real search service app (tmp Chroma, fake embedder) behind a SearchClient, in
    process. Code that builds its own search client gets this one too."""
    from fastapi.testclient import TestClient

    from askncu_core.clients.search import SearchClient
    from search_service.app import create_app
    from search_service.settings import Settings as SearchSettings
    from search_service.store import VectorStore

    search_settings = SearchSettings(
        _env_file=None,
        data_dir=settings.data_dir,
        min_score=0.2,
        warmup=False,
        allowed_hosts=["testserver"],
    )
    backend = VectorStore(search_settings.chroma_dir, search_settings.embedding_model)
    app = create_app(search_settings, store=backend, embedder=embedder)
    client = SearchClient(client=TestClient(app))
    client.backend = backend  # for tests that look at stored metadata directly
    monkeypatch.setattr(clients, "get_search_client", lambda settings=None: client)
    return client


@pytest.fixture(autouse=True)
def _fake_other_services(monkeypatch):
    """No test may reach the real search (127.0.0.1:8003) or llm (127.0.0.1:8002) service.
    Tests that need a working search use the `store` fixture; for OCR they pass their own
    client or monkeypatch `clients.get_ocr_llm_client` again."""
    monkeypatch.setattr(clients, "get_search_client", lambda settings=None: FakeSearchClient())
    monkeypatch.setattr(clients, "get_ocr_llm_client", lambda settings=None: FakeLLMClient())
