"""Shared test helpers: a tiny PDF writer and a fake embedder (no model download)."""

import hashlib
import math
import os
import re
from pathlib import Path

import pytest

from askncu.config import Settings
from askncu.store import VectorStore

# Observability must never come from the shell or .env during tests. `askncu.api.main`
# builds its app (reading settings) when first imported, so set safe values before any
# test module can import it. Environment variables beat .env in Settings.
_SAFE_OBSERVABILITY_ENV = {
    "OTEL_EXPORTER_OTLP_ENDPOINT": "",
    "METRICS_ENABLED": "false",
    "LOG_JSON": "false",
}
os.environ.update(_SAFE_OBSERVABILITY_ENV)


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
        # Explicitly blank: Settings also reads os.environ, and real keys exported
        # in the shell must never reach a test.
        gemini_api_key="",
        gemini_model="",
        groq_api_key="",
        groq_model="test-model",
        admin_password_hash="",
        session_secret="",
        min_score=0.2,
        chunk_chars=400,
        chunk_overlap_chars=60,
    )


@pytest.fixture
def store(settings: Settings) -> VectorStore:
    return VectorStore(settings.chroma_dir, settings.embedding_model)


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture(autouse=True)
def _no_real_llm_clients(monkeypatch):
    """Safety net: any test that would build a real Gemini/Groq client fails."""
    from askncu.chat import llm

    def forbidden(*args, **kwargs):
        raise AssertionError("tests must not create real LLM clients; fake llm.py instead")

    monkeypatch.setattr(llm, "_gemini_client", forbidden)
    monkeypatch.setattr(llm, "_groq_client", forbidden)


@pytest.fixture(autouse=True)
def _observability_off(monkeypatch):
    for name, value in _SAFE_OBSERVABILITY_ENV.items():
        monkeypatch.setenv(name, value)
