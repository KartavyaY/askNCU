"""Gemini-vision OCR for PDF pages without a usable text layer. No real API calls."""

import json

import pymupdf
import pytest

from askncu_core import errors as llm
from documents_service import ocr as ocr_mod
from documents_service.loaders import load_pdf
from documents_service.models import doc_id_for
from documents_service.ocr import OCRResult, PageOCR, PageUnreadable, _tidy
from documents_service.run import ingest

TABLE = "| Programme | Annual fee |\n|---|---|\n| BCA | 1,65,000 |\n| MCA | 1,90,500 |"


def image_pdf(path, text_pages=("Intro page about NCU admissions.",), image_pages=1, footer=None):
    """PDF with real text pages, then pages whose content is a drawing or picture."""
    doc = pymupdf.open()
    for t in text_pages:
        doc.new_page().insert_text((72, 72), t)
    for i in range(image_pages):
        page = doc.new_page()
        # a different shape per page, so each renders to a different image
        rect = pymupdf.Rect(50, 50, 300 + 40 * i, 200)
        page.draw_rect(rect, color=(0, 0, 0), fill=(0.8, 0.8, 0.8))
        if footer:
            pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 40, 40), False)
            pix.set_rect(pix.irect, (200, 200, 200))
            page.insert_image(page.rect + (20, 20, -20, -60), pixmap=pix)  # covers the page
            page.insert_text((72, 820), footer)
    doc.save(path)
    return path


class FakeTranscriber:
    def __init__(self, reply=TABLE, error=None):
        self.reply, self.error, self.calls = reply, error, 0

    def __call__(self, png, prompt):
        self.calls += 1
        assert png.startswith(b"\x89PNG")
        if isinstance(self.error, list):  # one error per call
            err = self.error.pop(0) if self.error else None
            if err:
                raise err
        elif self.error:
            raise self.error
        return self.reply


# ------------------------------------------------------------- PageOCR


def test_cache_hit_skips_second_call(tmp_path):
    fake = FakeTranscriber()
    png = b"\x89PNG fake image"
    o = PageOCR(tmp_path, "model-a", fake)
    assert o(png) == OCRResult(TABLE, "ocr") and o(png) == OCRResult(TABLE, "ocr")
    assert (fake.calls, o.pages_new, o.pages_cached, o.requests) == (1, 1, 1, 1)
    o2 = PageOCR(tmp_path, "model-a", fake)  # next ingest run
    o2(png)
    assert fake.calls == 1 and o2.pages_cached == 1


def test_cache_key_depends_on_model_and_prompt_version(tmp_path, monkeypatch):
    fake = FakeTranscriber()
    png = b"\x89PNG fake image"
    PageOCR(tmp_path, "model-a", fake)(png)
    PageOCR(tmp_path, "model-b", fake)(png)
    assert fake.calls == 2
    monkeypatch.setattr(ocr_mod, "OCR_PROMPT_VERSION", 99)
    PageOCR(tmp_path, "model-a", fake)(png)
    assert fake.calls == 3


@pytest.mark.parametrize("reply", ["EMPTY", "EMPTY.", "Empty", " empty \n"])
def test_empty_variants(tmp_path, reply):
    assert PageOCR(tmp_path, "m", FakeTranscriber(reply))(b"\x89PNG e").text == ""


@pytest.mark.parametrize("fence", ["```", "```markdown", "```md", "```text"])
def test_code_fences_removed(tmp_path, fence):
    o = PageOCR(tmp_path, "m", FakeTranscriber(f"{fence}\n{TABLE}\n```"))
    assert o(b"\x89PNG f").text == TABLE


def test_busy_is_not_cached(tmp_path):
    o = PageOCR(tmp_path, "m", FakeTranscriber(error=llm.LLMBusyError("429")))
    with pytest.raises(llm.LLMBusyError):
        o(b"\x89PNG x")
    assert not list(tmp_path.glob("*.json"))


def test_recitation_falls_back_and_is_cached_as_paraphrase(tmp_path):
    prompts = []

    def transcribe(png, prompt):
        prompts.append(prompt)
        if len(prompts) == 1:
            raise llm.LLMBlockedError("recitation")
        return TABLE

    o = PageOCR(tmp_path, "m", transcribe)
    assert o(b"\x89PNG r") == OCRResult(TABLE, "ocr-paraphrase")
    assert prompts == [ocr_mod.OCR_PROMPT, ocr_mod.OCR_FALLBACK_PROMPT]
    assert (o.requests, o.pages_new) == (2, 1)
    assert PageOCR(tmp_path, "m", transcribe)(b"\x89PNG r").extraction == "ocr-paraphrase"
    assert len(prompts) == 2  # served from cache


def test_permanent_failure_is_cached_and_not_resent(tmp_path):
    fake = FakeTranscriber(error=llm.LLMBlockedError("recitation"))
    with pytest.raises(PageUnreadable):
        PageOCR(tmp_path, "m", fake)(b"\x89PNG b")
    assert fake.calls == 2  # verbatim + fallback
    with pytest.raises(PageUnreadable):
        PageOCR(tmp_path, "m", fake)(b"\x89PNG b")
    assert fake.calls == 2  # next run: no requests
    entry = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert "unreadable" in entry


def test_pacing_between_requests(tmp_path):
    slept = []
    o = PageOCR(tmp_path, "m", FakeTranscriber(), min_interval_s=5.0, sleep=slept.append)
    o(b"\x89PNG 1")
    o(b"\x89PNG 2")
    assert len(slept) == 1 and 4.5 < slept[0] <= 5.0


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("based on $12^\\text{th}$ grade", "based on 12th grade"),
        ("$2^{nd}$ year and $1^{st}$", "2nd year and 1st"),
        ("Fee Rs 1,65,000$^1$ per year", "Fee Rs 1,65,000$^1$ per year"),  # footnote kept apart
        ("| BCA | 1,65,000$^{2}$ |", "| BCA | 1,65,000$^{2}$ |"),
        ("$10^6$ bytes", "$10^6$ bytes"),
        ("costs $500 or $600", "costs $500 or $600"),
        ("Rs.500^1 and Rs 1,000", "Rs.500^1 and Rs 1,000"),
    ],
)
def test_tidy_only_touches_ordinals(raw, expected):
    assert _tidy(raw) == expected


# ------------------------------------------------------------- load_pdf


def ocr_with(tmp_path, **kw):
    return PageOCR(tmp_path / "cache", "m", FakeTranscriber(**kw))


def test_load_pdf_reads_image_page_with_ocr(tmp_path):
    pdf = image_pdf(tmp_path / "faq.pdf")
    assert [p.page for p in load_pdf(pdf)] == [1]  # without OCR: skipped
    pages = load_pdf(pdf, ocr=ocr_with(tmp_path))
    assert [(p.page, p.extraction) for p in pages] == [(1, "text"), (2, "ocr")]
    assert "| BCA | 1,65,000 |" in pages[1].text


def test_thin_text_page_covered_by_image_is_ocrd(tmp_path):
    pdf = image_pdf(tmp_path / "scan.pdf", image_pages=1, footer="Page 2")
    without = load_pdf(pdf)
    assert without[1].text == "Page 2"  # only the footer
    pages = load_pdf(pdf, ocr=ocr_with(tmp_path))
    assert pages[1].extraction == "ocr" and "1,65,000" in pages[1].text


def test_blank_ocr_page_dropped(tmp_path):
    pdf = image_pdf(tmp_path / "f.pdf")
    assert [p.page for p in load_pdf(pdf, ocr=ocr_with(tmp_path, reply="EMPTY"))] == [1]


def test_unreadable_page_skipped_rest_indexed(tmp_path):
    pdf = image_pdf(tmp_path / "f.pdf")
    warnings = []
    pages = load_pdf(
        pdf, ocr=ocr_with(tmp_path, error=llm.LLMError("400 bad")), warn=warnings.append
    )
    assert [p.page for p in pages] == [1]
    assert "page 2" in warnings[0]


def test_busy_raises_value_error_naming_page(tmp_path):
    pdf = image_pdf(tmp_path / "f.pdf")
    with pytest.raises(ValueError, match="page 2: Gemini busy"):
        load_pdf(pdf, ocr=ocr_with(tmp_path, error=llm.LLMBusyError("429")))


# ------------------------------------------------------------- ingest


def test_ingest_ocr_page_is_searchable_cached_and_flagged(settings, store, embedder):
    src = settings.sources_dir
    src.mkdir(parents=True)
    image_pdf(src / "FAQ.pdf")
    fake = FakeTranscriber()

    def run():
        return ingest(src, store, settings, ocr=PageOCR(settings.ocr_cache_dir, "m", fake))

    r = run()
    assert (r.added, r.ocr_pages_new, r.ocr_pages_cached, r.errors) == (2, 1, 0, [])
    assert "1 pages read from images (1 new, 0 cached, 1 Gemini requests)" in str(r)

    hits = store.search("BCA annual fee programme").chunks
    assert hits[0].page == 2 and "1,65,000" in hits[0].text
    meta = store.backend._col.get(ids=[f"{hits[0].id}"], include=["metadatas"])["metadatas"][0]
    assert meta["extraction"] == "ocr"

    r = run()
    assert (r.unchanged, r.ocr_pages_new, r.ocr_pages_cached, r.ocr_requests) == (2, 0, 1, 0)
    assert fake.calls == 1


def test_busy_on_update_keeps_previous_version(settings, store, embedder):
    src = settings.sources_dir
    src.mkdir(parents=True)
    pdf = image_pdf(src / "FAQ.pdf")
    ingest(src, store, settings, ocr=PageOCR(settings.ocr_cache_dir, "m", FakeTranscriber()))
    image_pdf(pdf, text_pages=("Intro page changed.",), image_pages=2)  # new uncached page
    busy = PageOCR(settings.ocr_cache_dir, "m", FakeTranscriber(error=llm.LLMBusyError("429")))
    r = ingest(src, store, settings, ocr=busy)
    assert (r.removed, r.updated) == (0, 0)
    assert "previous version kept" in r.errors[0]
    assert store.count() == 2


def test_busy_on_first_ingest_says_not_indexed_yet(settings, store, embedder):
    src = settings.sources_dir
    src.mkdir(parents=True)
    image_pdf(src / "FAQ.pdf")
    busy = PageOCR(settings.ocr_cache_dir, "m", FakeTranscriber(error=llm.LLMBusyError("429")))
    r = ingest(src, store, settings, ocr=busy)
    assert "not indexed yet" in r.errors[0] and store.count() == 0


def test_unreadable_page_on_new_pdf_still_indexes_text_pages(settings, store, embedder):
    src = settings.sources_dir
    src.mkdir(parents=True)
    image_pdf(src / "FAQ.pdf")
    blocked = FakeTranscriber(error=llm.LLMBlockedError("recitation"))
    r = ingest(src, store, settings, ocr=PageOCR(settings.ocr_cache_dir, "m", blocked))
    assert (r.added, r.errors) == (1, []) and "page 2" in r.warnings[0]
    r = ingest(src, store, settings, ocr=PageOCR(settings.ocr_cache_dir, "m", blocked))
    assert blocked.calls == 2  # cached failure: no new requests on the second run
    assert r.unchanged == 1


def testdefault_ocr_wiring(settings, monkeypatch, store, embedder):
    from documents_service import clients
    from documents_service.run import LazyPageOCR, default_ocr

    from .helpers import FakeLLMClient

    assert default_ocr(settings.model_copy(update={"pdf_ocr": False})) is None
    lazy = default_ocr(settings)
    assert isinstance(lazy, LazyPageOCR)  # no info() call yet
    with pytest.raises(llm.LLMBusyError, match="no Gemini model configured"):
        lazy(b"png")  # default fake: Gemini isn't configured on the service

    seen = []

    def fake_transcribe(png, prompt):
        seen.append((prompt[:10], len(png) > 0))
        return TABLE

    info = {"ocr_model": "g", "providers": ["gemini"]}
    fake = FakeLLMClient(info=info, transcribe=fake_transcribe)
    monkeypatch.setattr(clients, "get_ocr_llm_client", lambda settings=None: fake)
    on = settings.model_copy(update={"ocr_min_interval_s": 0})
    on.sources_dir.mkdir(parents=True)
    image_pdf(on.sources_dir / "FAQ.pdf")
    r = ingest(on.sources_dir, store, on)  # no ocr= : default wiring
    assert r.ocr_pages_new == 1 and seen == [(ocr_mod.OCR_PROMPT[:10], True)]


def test_model_is_looked_up_once_and_keys_the_cache(settings, monkeypatch):
    from documents_service import clients
    from documents_service.run import default_ocr

    from .helpers import FakeLLMClient

    fake = FakeLLMClient(info={"ocr_model": "g1"}, transcribe=lambda png, prompt: TABLE)
    calls = []
    real_info = fake.info
    fake.info = lambda: calls.append(1) or real_info()
    monkeypatch.setattr(clients, "get_ocr_llm_client", lambda settings=None: fake)
    on = settings.model_copy(update={"ocr_min_interval_s": 0})
    ocr = default_ocr(on)
    ocr(b"one")
    ocr(b"two")
    assert calls == [1] and ocr.model == "g1"
    assert {f.stem for f in on.ocr_cache_dir.glob("*.json")} == {
        ocr._key(b"one"),
        ocr._key(b"two"),
    }
    other = PageOCR(on.ocr_cache_dir, "g2", lambda p, q: TABLE)
    assert other._key(b"one") != ocr._key(b"one")


def test_llm_down_only_the_pdf_keeps_its_previous_version(settings, monkeypatch, store, embedder):
    from askncu_core.errors import ServiceError
    from documents_service import clients

    from .helpers import FakeLLMClient

    src = settings.sources_dir
    src.mkdir(parents=True)
    pdf = image_pdf(src / "FAQ.pdf")
    on = settings.model_copy(update={"ocr_min_interval_s": 0})
    up = FakeLLMClient(info={"ocr_model": "g"}, transcribe=lambda png, prompt: TABLE)
    monkeypatch.setattr(clients, "get_ocr_llm_client", lambda settings=None: up)
    assert ingest(src, store, on).errors == []
    before = store.hashes_for_doc(doc_id_for("FAQ.pdf"))
    assert before

    import docx

    d = docx.Document()
    d.add_paragraph("Hostel rules apply to all residents.")
    d.save(src / "Rules.docx")
    image_pdf(pdf, image_pages=2)  # the PDF changed too, so it must be read again

    down = FakeLLMClient(info=ServiceError("busy"))
    monkeypatch.setattr(clients, "get_ocr_llm_client", lambda settings=None: down)
    r = ingest(src, store, on)
    assert store.hashes_for_doc(doc_id_for("Rules.docx"))  # the docx still indexed
    assert store.hashes_for_doc(doc_id_for("FAQ.pdf")) == before  # PDF untouched
    assert len(r.errors) == 1
    assert "FAQ.pdf" in r.errors[0] and "LLM service unreachable" in r.errors[0]
    assert "PDF_OCR=false" in r.errors[0] and "previous version kept" in r.errors[0]
    assert r.added == 1


def test_outcome_callback_reports_each_kind_of_result(tmp_path):
    seen = []

    def outcomes(transcribe):
        return PageOCR(tmp_path, "m", transcribe, on_outcome=seen.append)

    outcomes(FakeTranscriber())(b"\x89PNG one")  # transcribed
    outcomes(FakeTranscriber())(b"\x89PNG one")  # from the cache
    blocked = FakeTranscriber(error=[llm.LLMBlockedError("RECITATION"), None])
    outcomes(blocked)(b"\x89PNG two")  # verbatim blocked, then the fallback prompt worked
    with pytest.raises(llm.LLMBusyError):
        outcomes(FakeTranscriber(error=llm.LLMBusyError("429")))(b"\x89PNG three")
    with pytest.raises(PageUnreadable):
        outcomes(FakeTranscriber(error=llm.LLMError("bad")))(b"\x89PNG four")
    assert seen == ["ok", "cached", "paraphrase", "busy", "unreadable"]


def test_no_callback_is_fine(tmp_path):
    assert PageOCR(tmp_path, "m", FakeTranscriber())(b"\x89PNG x").text == TABLE
