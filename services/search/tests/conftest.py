"""Fixtures for the search service tests (no model download, no real index)."""

import hashlib
import math
import re
import threading

import pytest

from search_service.settings import Settings
from search_service.store import VectorStore


class FakeEmbedder:
    """Bag-of-words hashing embedder: similar words -> similar vectors."""

    dim = 256

    def __init__(self):
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        out = []
        for text in texts:
            vec = [0.0] * self.dim
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        warmup=False,
        allowed_hosts=["testserver", "search"],
    )


@pytest.fixture
def store(settings) -> VectorStore:
    return VectorStore(settings.chroma_dir, settings.embedding_model)


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture(autouse=True)
def _no_leaked_warmup_threads():
    """A background load (warm-up or a /ready kick) started by one test must not outlive
    it: wait for it before the next test starts."""
    yield
    for t in threading.enumerate():
        if t.name == "warmup" and t.is_alive():
            t.join(30)
            assert not t.is_alive(), "a warm-up thread is still running after the test"
