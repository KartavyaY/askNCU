from askncu.chat.retrieve import retrieve
from askncu.ingest.loaders import load_pdf
from askncu.ingest.run import ingest
from tests.conftest import write_pdf


def test_load_pdf_extracts_pages(tmp_path):
    pdf = write_pdf(tmp_path / "sop.pdf", ["Hostel fee refund policy", "Exam re-evaluation"])
    pages = load_pdf(pdf)
    assert [p.page for p in pages] == [1, 2]
    assert "Hostel fee refund" in pages[0].text


def test_ingest_then_retrieve(settings, store, embedder):
    settings.sources_dir.mkdir(parents=True)
    write_pdf(
        settings.sources_dir / "Hostel SOP.pdf",
        [
            "Hostel fee refund requests must be filed within 30 days.",
            "Library cards are issued at the front desk.",
        ],
    )
    report = ingest(settings.sources_dir, store, embedder, settings)
    assert (report.documents, report.added, report.errors) == (1, 2, [])

    hits = retrieve("hostel fee refund", store, embedder, settings)
    assert hits[0].title == "Hostel SOP"
    assert hits[0].page == 1


def test_reingest_skips_unchanged_and_removes_deleted(settings, store, embedder):
    settings.sources_dir.mkdir(parents=True)
    pdf = write_pdf(settings.sources_dir / "a.pdf", ["Rule one.", "Rule two."])
    ingest(settings.sources_dir, store, embedder, settings)
    embedder.calls.clear()

    report = ingest(settings.sources_dir, store, embedder, settings)
    assert (report.added, report.updated, report.unchanged) == (0, 0, 2)
    assert embedder.calls == []  # nothing re-embedded

    write_pdf(pdf, ["Rule one changed."])  # page 2 gone, page 1 edited
    report = ingest(settings.sources_dir, store, embedder, settings)
    assert (report.updated, report.removed) == (1, 1)

    write_pdf(settings.sources_dir / "b.pdf", ["Other doc."])
    pdf.unlink()
    report = ingest(settings.sources_dir, store, embedder, settings)
    assert report.removed == 1  # a.pdf's one remaining chunk
    assert store.count() == 1  # only b.pdf left


def test_bad_file_does_not_stop_run(settings, store, embedder):
    settings.sources_dir.mkdir(parents=True)
    (settings.sources_dir / "broken.pdf").write_bytes(b"not a pdf")
    write_pdf(settings.sources_dir / "ok.pdf", ["Valid page."])
    report = ingest(settings.sources_dir, store, embedder, settings)
    assert report.documents == 1
    assert len(report.errors) == 1


def test_retrieve_drops_low_scores(settings, store, embedder):
    settings.sources_dir.mkdir(parents=True)
    write_pdf(settings.sources_dir / "a.pdf", ["Hostel fee refund policy."])
    ingest(settings.sources_dir, store, embedder, settings)
    assert retrieve("quantum chromodynamics lecture", store, embedder, settings) == []


def test_failed_reload_keeps_previous_version(settings, store, embedder):
    settings.sources_dir.mkdir(parents=True)
    pdf = write_pdf(settings.sources_dir / "a.pdf", ["Rule one.", "Rule two."])
    ingest(settings.sources_dir, store, embedder, settings)
    pdf.write_bytes(b"half-copied garbage")
    report = ingest(settings.sources_dir, store, embedder, settings)
    assert report.removed == 0
    assert len(report.errors) == 1
    assert store.count() == 2


def test_missing_sources_folder_leaves_index_alone(settings, store, embedder):
    settings.sources_dir.mkdir(parents=True)
    write_pdf(settings.sources_dir / "a.pdf", ["Rule one."])
    ingest(settings.sources_dir, store, embedder, settings)
    report = ingest(settings.sources_dir / "nope", store, embedder, settings)
    assert report.removed == 0 and report.errors
    assert store.count() == 1


def test_empty_sources_folder_leaves_index_alone(settings, store, embedder):
    settings.sources_dir.mkdir(parents=True)
    pdf = write_pdf(settings.sources_dir / "a.pdf", ["Rule one."])
    ingest(settings.sources_dir, store, embedder, settings)
    pdf.unlink()
    report = ingest(settings.sources_dir, store, embedder, settings)
    assert report.removed == 0 and report.errors
    assert store.count() == 1


def test_collection_is_per_embedding_model(settings, embedder):
    from askncu.store import VectorStore, collection_name

    assert collection_name("BAAI/bge-m3") == "askncu-baai-bge-m3"
    settings.sources_dir.mkdir(parents=True)
    write_pdf(settings.sources_dir / "a.pdf", ["Rule one."])
    ingest(settings.sources_dir, VectorStore(settings.chroma_dir, "model-a"), embedder, settings)
    assert VectorStore(settings.chroma_dir, "model-b").count() == 0
    assert VectorStore(settings.chroma_dir, "model-a").count() == 1


def test_uploaded_titles_used_and_documents_summary(settings, store, embedder):
    import json

    from askncu.ingest.models import doc_id_for
    from askncu.ingest.run import ingest

    settings.sources_dir.mkdir(parents=True)
    write_pdf(settings.sources_dir / "3f9a0c1b2d4e5f60.pdf", ["Hostel fees are due in July."])
    (settings.sources_dir / "faq.csv").write_text(
        "Question,Answer\nWhen is the library open?,9 to 9\n"
    )
    (settings.sources_dir / ".titles.json").write_text(
        json.dumps({"3f9a0c1b2d4e5f60.pdf": "Hostel Rules 2026"})
    )
    report = ingest(settings.sources_dir, store, embedder, settings, ocr=lambda png: None)
    assert not report.errors, report.errors

    docs = store.documents()
    pdf = docs[doc_id_for("3f9a0c1b2d4e5f60.pdf")]
    assert pdf.title == "Hostel Rules 2026" and pdf.chunks == 1 and pdf.indexed_at
    faq = docs[doc_id_for("faq.csv")]
    assert faq.source_type == "faq" and faq.chunks == 1
