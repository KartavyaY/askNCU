"""Monolith -> LLMClient -> real llm service app (in process, fake providers and Gemini)."""

import json

import pytest
from fastapi.testclient import TestClient

from askncu import clients
from askncu.chat.answer import BUSY_MESSAGE, answer
from askncu.ingest import ocr as ocr_mod
from askncu.ingest.run import ingest
from askncu.store import StoredChunk
from askncu_core.clients.llm import LLMClient
from askncu_core.errors import LLMBusyError
from llm_service import llm
from llm_service.app import create_app
from llm_service.settings import Settings as LLMSettings
from tests.test_ocr import TABLE, image_pdf

CHUNKS = [
    StoredChunk("d:1:0", "Refunds are filed within 30 days.", "Hostel SOP", "h.pdf", "pdf", 1, 0.8),
]


def llm_client(monkeypatch, providers=None, **kw) -> LLMClient:
    settings = LLMSettings(
        _env_file=None,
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
    assert [s["n"] for s in done["sources"]] == [1]


def test_fallback_is_invisible_to_the_monolith(monkeypatch, settings):
    table = {"gemini": provider([], LLMBusyError("429")), "groq": provider(["From groq [1]."])}
    done = events_for(llm_client(monkeypatch, table), settings)[-1]
    assert done["answer"] == "From groq [1]." and done["verified"] is True


def test_all_busy_gives_the_busy_message(monkeypatch, settings):
    table = {"gemini": provider([], LLMBusyError("429")), "groq": provider([], LLMBusyError("429"))}
    events = events_for(llm_client(monkeypatch, table), settings)
    assert events == [{"type": "error", "message": BUSY_MESSAGE}]


def test_default_factory_is_used_by_answer(monkeypatch, settings):
    client = llm_client(monkeypatch, {"gemini": provider(["Hi [1]"])})
    monkeypatch.setattr(clients, "get_llm_client", lambda settings=None: client)
    events = list(answer("refund?", retriever=lambda q: CHUNKS, settings=settings))
    assert events[-1]["type"] == "done"


def test_ocr_through_the_service_caches_on_the_reported_model(
    monkeypatch, settings, store, embedder
):
    seen = []

    def fake_transcribe(png, prompt, s):
        seen.append(png)
        return TABLE

    monkeypatch.setattr(llm, "transcribe_image", fake_transcribe)
    client = llm_client(monkeypatch, {})
    monkeypatch.setattr(clients, "get_ocr_llm_client", lambda settings=None: client)
    on = settings.model_copy(update={"ocr_min_interval_s": 0})
    on.sources_dir.mkdir(parents=True)
    image_pdf(on.sources_dir / "FAQ.pdf")

    r = ingest(on.sources_dir, store, embedder, on)
    assert (r.ocr_pages_new, r.errors) == (1, [])
    assert len(seen) == 1 and seen[0].startswith(b"\x89PNG")
    ids = store.query(embedder.embed(["BCA annual fee programme"])[0], 5)
    assert any("1,65,000" in c.text for c in ids)
    # One cache file, keyed on the model the service reported.
    files = list(on.ocr_cache_dir.glob("*.json"))
    assert len(files) == 1
    assert json.loads(files[0].read_text())["text"] == TABLE
    expected = ocr_mod.PageOCR(on.ocr_cache_dir, "gem-model", lambda p, q: "")._key(seen[0])
    assert files[0].stem == expected
    other = ocr_mod.PageOCR(on.ocr_cache_dir, "other-model", lambda p, q: "")._key(seen[0])
    assert files[0].stem != other
    assert len(seen) == 1
    ingest(on.sources_dir, store, embedder, on)  # second run: from the cache
    assert len(seen) == 1


@pytest.mark.usefixtures("settings")
def test_factories_cache_by_url(settings):
    from askncu.clients import _llm_client

    _llm_client.cache_clear()
    a = _llm_client("http://x:1", 5.0, 120.0)
    assert a is _llm_client("http://x:1", 5.0, 120.0)
    assert a is not _llm_client("http://x:1", 5.0, 180.0)
