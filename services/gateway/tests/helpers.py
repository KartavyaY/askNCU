"""Shared helpers for the gateway tests (no running service, no real .env)."""

import hashlib
import math
import re
from pathlib import Path

import httpx
from fastapi import FastAPI

from gateway_service.app import create_app
from gateway_service.settings import Settings

REPO = Path(__file__).resolve().parents[3]
WEB_DIR = REPO / "web"


def no_network(request: httpx.Request) -> httpx.Response:
    """The default under the combined /health probe: every service looks down."""
    raise httpx.ConnectError("tests must not reach a running service", request=request)


def make_settings(**kw) -> Settings:
    """Never reads `.env`; the admin secrets are empty unless a test sets them."""
    base = {"web_dir": WEB_DIR, "admin_password_hash": "", "session_secret": ""}
    return Settings(_env_file=None, **{**base, **kw})


def build_app(settings: Settings | None = None, **kw) -> FastAPI:
    kw.setdefault("health_transport", httpx.MockTransport(no_network))
    return create_app(settings or make_settings(), **kw)


class RefusingClient:
    """Any use fails loudly: a test that reaches a default client forgot to inject one."""

    def __init__(self, name: str):
        self._name = name

    def __getattr__(self, attr: str):
        def refuse(*args, **kwargs):
            raise AssertionError(f"tests must not call the real {self._name} service ({attr})")

        return refuse


class FakeFeedbackClient:
    """Stands in for FeedbackClient (override `deps.get_feedback_client`)."""

    def __init__(self, error=None):
        self.error = error
        self.saved = []
        self.save_headers = []
        self.rows = []
        self.recent_calls = []

    def save(self, item, headers=None):
        if self.error:
            raise self.error
        self.saved.append(item)
        self.save_headers.append(headers)
        return len(self.saved)

    def recent(self, rating="down", limit=50, headers=None):
        self.recent_calls.append((rating, limit, headers))
        if self.error:
            raise self.error
        return [r for r in self.rows if rating == "all" or r["rating"] == rating][:limit]


class FakeEmbedder:
    """Bag-of-words hashing embedder: similar words -> similar vectors."""

    dim = 256

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for text in texts:
            vec = [0.0] * self.dim
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out
