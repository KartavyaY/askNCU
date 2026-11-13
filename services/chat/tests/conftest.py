"""Fixtures for the chat service tests (no real search service, llm service or provider)."""

import pytest

from chat_service import clients
from chat_service.settings import Settings


class RefusingClient:
    """Any use fails loudly: a test that reaches a default client forgot to inject one."""

    def __init__(self, name: str):
        self._name = name

    def __getattr__(self, attr: str):
        def refuse(*args, **kwargs):
            raise AssertionError(f"tests must not call the real {self._name} service ({attr})")

        return refuse


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None, allowed_hosts=["testserver", "chat"])  # TestClient host


@pytest.fixture(autouse=True)
def _fake_other_services(monkeypatch):
    """No test may reach the real search (127.0.0.1:8003) or llm (127.0.0.1:8002) service.
    Tests inject a retriever / stream_chat, or patch these factories again."""
    monkeypatch.setattr(
        clients, "get_search_client", lambda settings=None: RefusingClient("search")
    )
    monkeypatch.setattr(clients, "get_llm_client", lambda settings=None: RefusingClient("llm"))
