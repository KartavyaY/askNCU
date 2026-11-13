"""Search service failures in chat."""

from askncu import clients
from askncu.chat.answer import ERROR_MESSAGE, answer
from askncu_core.errors import ServiceError


def test_answer_gives_the_friendly_error_when_search_is_down(settings, monkeypatch):
    class Down:
        def search(self, q):
            raise ServiceError("busy")

    monkeypatch.setattr(clients, "get_search_client", lambda settings=None: Down())
    events = list(answer("fees?", settings=settings))
    assert events == [{"type": "error", "message": ERROR_MESSAGE}]


def test_answer_default_retriever_uses_the_search_client_and_gates(settings, store):
    events = list(answer("fees?", settings=settings))  # empty index: gated, no LLM call
    assert events[-1]["no_match"] is True
