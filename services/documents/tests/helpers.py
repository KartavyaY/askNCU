"""Shared helpers for the documents service tests."""

import hashlib
import math
import re
from pathlib import Path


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


class FakeLLMClient:
    """Stands in for askncu_core.clients.llm.LLMClient. By default it reports Gemini as
    not configured and fails loudly if a test tries to transcribe."""

    def __init__(self, info=None, transcribe=None):
        self._info = info if info is not None else {"ocr_model": None, "providers": []}
        self._transcribe = transcribe

    def info(self):
        if isinstance(self._info, Exception):
            raise self._info
        return self._info

    def transcribe(self, png, prompt):
        if self._transcribe is None:
            raise AssertionError("tests must not call the real llm service")
        return self._transcribe(png, prompt)


class FakeSearchClient:
    """Default search client in tests: any use fails loudly (use the `store` fixture for a
    working in-process search service)."""

    def __getattr__(self, name):
        def refuse(*args, **kwargs):
            raise AssertionError(f"tests must not call the real search service ({name})")

        return refuse


def internal_client(app, **kw):
    """A TestClient that sends the header every real caller sends on changing requests."""
    from fastapi.testclient import TestClient

    from askncu_core.http import INTERNAL_HEADER

    return TestClient(app, headers={INTERNAL_HEADER: "1"}, **kw)
