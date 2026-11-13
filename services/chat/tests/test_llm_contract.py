"""Chat service -> LLMClient -> real llm service app (in process, fake providers and Gemini)."""

from fastapi.testclient import TestClient

from askncu_core.chat import BUSY_MESSAGE
from askncu_core.clients.llm import LLMClient
from askncu_core.errors import LLMBusyError
from askncu_core.schemas import StoredChunk
from chat_service import clients
from chat_service.answer import answer
from llm_service import llm
from llm_service.app import create_app
from llm_service.settings import Settings as LLMSettings

CHUNKS = [
    StoredChunk("d:1:0", "Refunds are filed within 30 days.", "Hostel SOP", "h.pdf", "pdf", 1, 0.8),
]


def llm_client(monkeypatch, providers=None, **kw) -> LLMClient:
    settings = LLMSettings(
        _env_file=None,
        allowed_hosts=["testserver"],
        gemini_api_key="k",
        gemini_model="gem-model",
        groq_api_key="k2",
        groq_model="groq-model",
        **kw,
    )
    if providers is not None:
        monkeypatch.setattr(llm, "_PROVIDERS", providers)
    return LLMClient(client=TestClient(create_app(settings)))


def provider(parts, error=None):
    def run(messages, settings):
        if error:
            raise error
        for p in parts:
            yield (p, None)
        yield ("", "stop")

    return run


def events_for(client, settings):
    return list(
        answer(
            "refund?", retriever=lambda q: CHUNKS, stream_chat=client.stream_chat, settings=settings
        )
    )


def test_cited_answer_through_the_service(monkeypatch, settings):
    client = llm_client(monkeypatch, {"gemini": provider(["Refunds within 30 days ", "[1]."])})
    events = events_for(client, settings)
    assert [e["type"] for e in events] == ["delta", "delta", "done"]
    done = events[-1]
    assert done["answer"] == "Refunds within 30 days [1]."
    assert done["verified"] is True and done["truncated"] is False
    assert done["provider"] == "gemini"
    assert [s["n"] for s in done["sources"]] == [1]


def test_fallback_is_invisible_to_chat(monkeypatch, settings):
    table = {"gemini": provider([], LLMBusyError("429")), "groq": provider(["From groq [1]."])}
    done = events_for(llm_client(monkeypatch, table), settings)[-1]
    assert done["answer"] == "From groq [1]." and done["verified"] is True
    assert done["provider"] == "groq" and done["llm_called"] is True


def test_all_busy_gives_the_busy_message(monkeypatch, settings):
    table = {"gemini": provider([], LLMBusyError("429")), "groq": provider([], LLMBusyError("429"))}
    events = events_for(llm_client(monkeypatch, table), settings)
    assert events == [
        {"type": "error", "message": BUSY_MESSAGE, "llm_called": True, "provider": None}
    ]


def test_default_factory_is_used_by_answer(monkeypatch, settings):
    client = llm_client(monkeypatch, {"gemini": provider(["Hi [1]"])})
    monkeypatch.setattr(clients, "get_llm_client", lambda settings=None: client)
    events = list(answer("refund?", retriever=lambda q: CHUNKS, settings=settings))
    assert events[-1]["type"] == "done"


def test_factories_cache_by_url(settings):
    from chat_service.clients import _llm_client

    _llm_client.cache_clear()
    a = _llm_client("http://x:1", 5.0, 120.0)
    assert a is _llm_client("http://x:1", 5.0, 120.0)
    assert a is not _llm_client("http://x:1", 5.0, 180.0)
