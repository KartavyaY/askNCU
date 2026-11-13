"""Repo-wide test guard: observability never comes from the shell or .env.

Apps build themselves (and read settings) when their module is first imported, so the
values are set at import time, before any test module is collected, for every test dir.
Environment variables beat .env in settings. FEEDBACK_METRICS_ENABLED is left unset: the
feedback, llm, documents and chat services default to metrics on; the gateway has no
metrics setting. Admin secrets are never read from the real .env in the gateway tests (see
services/gateway/tests/conftest.py).
"""

import os

import pytest

_SAFE_OBSERVABILITY_ENV = {
    "OTEL_EXPORTER_OTLP_ENDPOINT": "",
    "METRICS_ENABLED": "false",
    "LOG_JSON": "false",
    "FEEDBACK_OTEL_EXPORTER_OTLP_ENDPOINT": "",
    "FEEDBACK_LOG_JSON": "false",
    "LLM_OTEL_EXPORTER_OTLP_ENDPOINT": "",
    "LLM_LOG_JSON": "false",
    "SEARCH_OTEL_EXPORTER_OTLP_ENDPOINT": "",
    "SEARCH_LOG_JSON": "false",
    "SEARCH_WARMUP": "false",
    "CHAT_OTEL_EXPORTER_OTLP_ENDPOINT": "",
    "CHAT_LOG_JSON": "false",
    "DOCUMENTS_OTEL_EXPORTER_OTLP_ENDPOINT": "",
    "DOCUMENTS_LOG_JSON": "false",
    "GATEWAY_OTEL_EXPORTER_OTLP_ENDPOINT": "",
    "GATEWAY_LOG_JSON": "false",
    # Empty, not unset: environment beats .env, so the real admin secrets are never read.
    "ADMIN_PASSWORD_HASH": "",
    "SESSION_SECRET": "",
}
os.environ.update(_SAFE_OBSERVABILITY_ENV)


@pytest.fixture(autouse=True)
def _observability_off(monkeypatch):
    for name, value in _SAFE_OBSERVABILITY_ENV.items():
        monkeypatch.setenv(name, value)


@pytest.fixture(autouse=True)
def _no_real_llm_clients(monkeypatch):
    """Safety net: any test that would build a real Gemini/Groq client fails."""
    from llm_service import llm

    def forbidden(*args, **kwargs):
        raise AssertionError("tests must not create real LLM clients; fake llm.py instead")

    monkeypatch.setattr(llm, "_gemini_client", forbidden)
    monkeypatch.setattr(llm, "_groq_client", forbidden)


@pytest.fixture(autouse=True)
def _no_real_embedding_model(monkeypatch):
    """Safety net: loading the real sentence-transformers model fails the test."""
    from search_service import embed

    def forbidden(self, *args, **kwargs):
        raise AssertionError("tests must not load the real embedding model; use FakeEmbedder")

    monkeypatch.setattr(embed.SentenceTransformerEmbedder, "__init__", forbidden)
