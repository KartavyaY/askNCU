"""Shared test helpers: a tiny PDF writer and a fake embedder (no model download)."""

import hashlib
import math
import re
from pathlib import Path

import pytest

from askncu.config import Settings


def write_pdf(path: Path, pages: list[str]) -> Path:
    """Write a minimal valid PDF with one text page per string (Helvetica, ASCII)."""

    def esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    objects: list[bytes] = []
    n_pages = len(pages)
    font_id = 3 + 2 * n_pages
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(n_pages))
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {n_pages} >>".encode())
    for i, text in enumerate(pages):
        lines = text.split("\n")
        ops = ["BT", "/F1 11 Tf", "14 TL", "50 780 Td"]
        for line in lines:
            ops.append(f"({esc(line)}) Tj T*")
        ops.append("ET")
        stream = "\n".join(ops).encode("latin-1")
        content_id = 4 + 2 * i
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 842] "
            f"/Contents {content_id} 0 R /Resources << /Font << /F1 {font_id} 0 R >> >> >>".encode()
        )
        objects.append(
            b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream"
        )
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for num, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{num} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    path.write_bytes(bytes(out))
    return path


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
                h = int(hashlib.md5(word.encode()).hexdigest(), 16)
                vec[h % self.dim] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        sources_dir=tmp_path / "sources",
        admin_password_hash="",
        session_secret="",
        chunk_chars=400,
        chunk_overlap_chars=60,
    )


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def store(settings: Settings, embedder: FakeEmbedder, monkeypatch):
    """The real search service app (tmp Chroma, fake embedder) behind a SearchClient, in
    process. Code that builds its own search client gets this one too."""
    from fastapi.testclient import TestClient

    from askncu import clients
    from askncu_core.clients.search import SearchClient
    from search_service.app import create_app
    from search_service.settings import Settings as SearchSettings
    from search_service.store import VectorStore

    search_settings = SearchSettings(
        _env_file=None, data_dir=settings.data_dir, min_score=0.2, warmup=False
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
    monkeypatch.setattr(clients, "get_ocr_llm_client", lambda settings=None: fake)
