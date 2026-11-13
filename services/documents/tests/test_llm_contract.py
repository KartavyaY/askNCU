"""documents -> LLMClient -> real llm service app (in process, fake Gemini)."""

import json

from fastapi.testclient import TestClient

from askncu_core.clients.llm import LLMClient
from documents_service import clients
from documents_service import ocr as ocr_mod
from documents_service.run import ingest
from llm_service import llm
from llm_service.app import create_app
from llm_service.settings import Settings as LLMSettings

from .test_ocr import TABLE, image_pdf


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

    r = ingest(on.sources_dir, store, on)
    assert (r.ocr_pages_new, r.errors) == (1, [])
    assert len(seen) == 1 and seen[0].startswith(b"\x89PNG")
    hits = store.search("BCA annual fee programme").chunks
    assert any("1,65,000" in c.text for c in hits)
    # One cache file, keyed on the model the service reported.
    files = list(on.ocr_cache_dir.glob("*.json"))
    assert len(files) == 1
    assert json.loads(files[0].read_text())["text"] == TABLE
    expected = ocr_mod.PageOCR(on.ocr_cache_dir, "gem-model", lambda p, q: "")._key(seen[0])
    assert files[0].stem == expected
    other = ocr_mod.PageOCR(on.ocr_cache_dir, "other-model", lambda p, q: "")._key(seen[0])
    assert files[0].stem != other
    assert len(seen) == 1
    ingest(on.sources_dir, store, on)  # second run: from the cache
    assert len(seen) == 1
