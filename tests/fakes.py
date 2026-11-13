"""Test doubles for other services' clients."""

import hashlib
import math
import re


class FakeFeedbackClient:
    """Stands in for the feedback service client (override `get_feedback_client`)."""

    def __init__(self, error=None):
        self.error = error
        self.saved = []
        self.rows = []
        self.recent_calls = []

    def save(self, item):
        if self.error:
            raise self.error
        self.saved.append(item)
        return len(self.saved)

    def recent(self, rating="down", limit=50):
        self.recent_calls.append((rating, limit))
        if self.error:
            raise self.error
        return [r for r in self.rows if rating == "all" or r["rating"] == rating][:limit]


class FakeLLMClient:
    """Stands in for askncu_core.clients.llm.LLMClient. By default it reports Gemini as
    not configured and fails loudly if a test tries to chat or transcribe."""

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

    def stream_chat(self, messages):
        raise AssertionError("tests must not call the real llm service")


class FakeSearchClient:
    """Default search client in tests: any use fails loudly (use the `store` fixture for a
    working in-process search service)."""

    def __getattr__(self, name):
        def refuse(*args, **kwargs):
            raise AssertionError(f"tests must not call the real search service ({name})")

        return refuse


class FakeDocumentsClient:
    """Default documents client in tests: any use fails loudly (the contract tests wire the
    real client to the real documents app in process)."""

    def __getattr__(self, name):
        def refuse(*args, **kwargs):
            raise AssertionError(f"tests must not call the real documents service ({name})")

        return refuse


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
