"""Search service failures in chat."""

from types import SimpleNamespace

from askncu_core.chat import ERROR_MESSAGE
from askncu_core.errors import ServiceError
from chat_service import clients
from chat_service.answer import answer


def test_answer_gives_the_friendly_error_when_search_is_down(settings, monkeypatch):
    class Down:
        def search(self, q):
            raise ServiceError("busy")

    monkeypatch.setattr(clients, "get_search_client", lambda settings=None: Down())
    events = list(answer("fees?", settings=settings))
    assert events == [
        {"type": "error", "message": ERROR_MESSAGE, "llm_called": False, "provider": None}
    ]


def test_answer_default_retriever_uses_the_search_client_and_gates(settings, monkeypatch):
    class Gated:
        def search(self, q):
            assert q == "fees?"
            return SimpleNamespace(chunks=[])  # what search returns when the gate is closed

    monkeypatch.setattr(clients, "get_search_client", lambda settings=None: Gated())
    events = list(answer("fees?", settings=settings))  # gated: no LLM call (the default
    assert events[-1]["no_match"] is True  # llm client refuses loudly)
    assert events[-1]["llm_called"] is False and events[-1]["provider"] is None
