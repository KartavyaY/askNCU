"""documents service API (the real app in process, tmp sources, in-process search app)."""

from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient

from askncu_core.errors import ServiceError
from documents_service import library
from documents_service.app import create_app
from documents_service.indexer import Indexer, IndexerBusy, IndexerStatus
from documents_service.models import Chunk, doc_id_for
from documents_service.run import IngestReport

from .helpers import internal_client
from .test_ocr import TABLE, FakeTranscriber, image_pdf  # noqa: F401
from .test_search_down import Flaky


class FakeIndexer:
    def __init__(self):
        self.starts = 0
        self.running = False

    def start(self):
        self.starts += 1
        return True

    @contextmanager
    def exclusive(self):
        if self.running:
            raise IndexerBusy
        yield

    def status(self):
        return IndexerStatus(running=self.running, summary=str(IngestReport()))


@pytest.fixture
def env(settings, store):
    s = settings.model_copy(update={"max_upload_mb": 0.001})  # ~1 KB, so the size test is small
    s.sources_dir.mkdir(parents=True)
    fake = FakeIndexer()
    client = internal_client(
        create_app(s, indexer=fake, search=store), raise_server_exceptions=False
    )
    return s, fake, store, client


def _chunk(doc_id: str, source: str, title: str) -> Chunk:
    return Chunk(
        id=f"{doc_id}-1",
        doc_id=doc_id,
        text="Hostel fees are due in July.",
        source_type="pdf",
        source=source,
        title=title,
        page=1,
        content_hash="h1",
    )


def post_file(c, name, body, **kw):
    return c.post("/v1/documents", params={"filename": name}, content=body, **kw)


# ------------------------------------------------------------------ app creation


def test_creating_the_app_touches_nothing(tmp_path, settings):
    s = settings.model_copy(update={"sources_dir": tmp_path / "nowhere" / "sources"})
    app = create_app(s)  # default indexer, default clients: no network, no thread, no mkdir
    assert not s.sources_dir.exists()
    assert not app.state.indexer.running
    assert internal_client(app).get("/health").json() == {"status": "ok"}


def test_module_level_app_exists():
    from documents_service.app import app

    assert app.title == "askNCU documents"


def test_settings_prefix_does_not_read_the_monoliths_client_settings(monkeypatch):
    from documents_service.settings import Settings

    monkeypatch.setenv("DOCUMENTS_URL", "http://monolith-client-setting:1")
    monkeypatch.setenv("DOCUMENTS_TIMEOUT_S", "99")
    monkeypatch.setenv("DOCUMENTS_WRITE_TIMEOUT_S", "99")
    s = Settings(_env_file=None)
    assert not hasattr(s, "url") and not hasattr(s, "timeout_s")
    assert not hasattr(s, "write_timeout_s")
    monkeypatch.setenv("DOCUMENTS_MAX_UPLOAD_MB", "3")
    assert Settings(_env_file=None).max_upload_mb == 3
    monkeypatch.setenv("MAX_UPLOAD_MB", "7")  # the old unprefixed name is not read
    assert Settings(_env_file=None).max_upload_mb == 3


def test_settings_defaults_match_the_old_monolith_ones():
    from documents_service.settings import Settings

    s = Settings(_env_file=None)
    assert (s.chunk_chars, s.chunk_overlap_chars, s.pdf_ocr, s.ocr_dpi) == (3200, 480, True, 150)
    assert (s.ocr_min_interval_s, s.max_upload_mb) == (4.0, 20)
    assert s.ocr_cache_dir == s.data_dir / "ocr_cache"
    with pytest.raises(ValueError):
        Settings(_env_file=None, chunk_chars=100, chunk_overlap_chars=60)


# ------------------------------------------------------------------ upload


def test_upload_saves_generated_name_and_title(env):
    s, fake, _, c = env
    r = post_file(c, "../Hostel Rules.pdf", b"%PDF-1.4 tiny")
    assert r.status_code == 200, r.text
    body = r.json()
    saved = library.source_files(s.sources_dir)
    assert len(saved) == 1 and "Hostel" not in saved[0].name
    assert body == {"ok": True, "doc_id": doc_id_for(saved[0].name), "file": saved[0].name}
    assert library.title_for(s.sources_dir, saved[0]) == "Hostel Rules"
    assert fake.starts == 1
    listing = c.get("/v1/documents").json()
    assert listing["documents"][0]["title"] == "Hostel Rules"
    assert listing["documents"][0]["status"] == "not_indexed"
    assert listing["allowed"] == sorted(library.FILE_TYPES) and listing["max_upload_mb"] == 0.001
    assert "running" in listing["indexer"]


@pytest.mark.parametrize(
    "filename,body,status,detail",
    [
        ("virus.exe", b"MZ", 415, None),
        ("fake.pdf", b"<html>hi</html>", 415, None),
        ("sheet.xlsx", b"%PDF-", 415, None),
        ("empty.pdf", b"", 400, "The file is empty."),
        ("big.pdf", b"%PDF-" + b"x" * 5000, 413, "Files can be at most 0.001 MB."),
    ],
)
def test_upload_rejections(env, filename, body, status, detail):
    s, fake, _, c = env
    r = post_file(c, filename, body)
    assert r.status_code == status
    assert r.json()["kind"] == "error"
    if detail:
        assert r.json()["detail"] == detail
    assert isinstance(r.json()["detail"], str)
    assert list(s.sources_dir.iterdir()) == []  # nothing left behind, not even temp files
    assert fake.starts == 0


def test_declared_content_length_over_the_limit_is_refused_early(env):
    s, fake, _, c = env
    r = post_file(c, "big.pdf", b"%PDF-" + b"x" * 5000, headers={"content-length": "5005"})
    assert r.status_code == 413 and r.json()["detail"] == "Files can be at most 0.001 MB."


def test_streamed_upload_over_limit_without_content_length(env):
    s, fake, _, c = env

    def body():
        yield b"%PDF-"
        for _ in range(10):
            yield b"x" * 500

    r = post_file(c, "big.pdf", body())
    assert r.status_code == 413
    assert list(s.sources_dir.iterdir()) == []
    assert fake.starts == 0


def test_duplicate_upload_rejected_with_the_first_title(env):
    s, fake, _, c = env
    assert post_file(c, "First.pdf", b"%PDF-1.4 same").status_code == 200
    r = post_file(c, "Second.pdf", b"%PDF-1.4 same")
    assert (
        r.status_code == 409 and r.json()["detail"] == 'This file is already uploaded as "First".'
    )
    assert r.json()["kind"] == "error"  # not "busy": retrying won't help
    assert len(library.source_files(s.sources_dir)) == 1
    assert not [p for p in s.sources_dir.iterdir() if p.name.startswith(".upload-")]


def test_upload_into_missing_sources_folder(env):
    s, fake, store, c = env
    s.sources_dir.rmdir()
    # First install (empty index): the folder is created.
    assert post_file(c, "New.pdf", b"%PDF-1").status_code == 200
    assert s.sources_dir.is_dir()

    # Folder gone while the index has documents (e.g. unmounted): refuse, so the next
    # re-index can't sweep everything else away.
    for p in s.sources_dir.iterdir():
        p.unlink()
    s.sources_dir.rmdir()
    store.upsert([_chunk("d1", "Old.pdf", "Old")])
    r = post_file(c, "New.pdf", b"%PDF-1")
    assert r.status_code == 503 and r.json()["kind"] == "busy"
    assert r.json()["detail"] == f"The sources folder ({s.sources_dir}) is missing."
    assert not s.sources_dir.exists()
    assert fake.starts == 1


def test_stale_temp_files_are_cleaned_on_upload(env):
    import os
    import time

    s, _, _, c = env
    stale = s.sources_dir / ".upload-old.pdf"
    stale.write_bytes(b"x")
    old = time.time() - 7200
    os.utime(stale, (old, old))
    assert post_file(c, "A.pdf", b"%PDF-1").status_code == 200
    assert not stale.exists()


def test_upload_when_search_is_down_is_503_busy(env, settings):
    s, fake, store, _ = env
    s.sources_dir.rmdir()
    c = internal_client(
        create_app(s, indexer=fake, search=Flaky(store, fail=("count",))),
        raise_server_exceptions=False,
    )
    r = post_file(c, "A.pdf", b"%PDF-1")
    assert r.status_code == 503 and r.json()["kind"] == "busy"
    assert r.json()["detail"] == "The search service is unavailable. Try again in a moment."
    assert "Traceback" not in r.text


# ------------------------------------------------------------------ list + delete


def test_list_and_delete_hand_copied_document(env):
    s, _, store, c = env
    (s.sources_dir / "Calendar.pdf").write_bytes(b"%PDF-")
    doc_id = doc_id_for("Calendar.pdf")
    store.upsert([_chunk(doc_id, "Calendar.pdf", "Calendar")])
    docs = c.get("/v1/documents").json()["documents"]
    assert docs[0]["chunks"] == 1 and docs[0]["status"] == "indexed" and docs[0]["indexed_at"]

    assert c.delete(f"/v1/documents/{doc_id}").json() == {"ok": True}
    assert not (s.sources_dir / "Calendar.pdf").exists()
    assert store.count() == 0
    r = c.delete(f"/v1/documents/{doc_id}")
    assert r.status_code == 404 and r.json() == {"kind": "error", "detail": "Document not found."}


def test_delete_blocked_while_indexing(env):
    s, fake, _, c = env
    (s.sources_dir / "A.pdf").write_bytes(b"%PDF-")
    fake.running = True
    r = c.delete(f"/v1/documents/{doc_id_for('A.pdf')}")
    assert r.status_code == 409
    assert r.json() == {
        "kind": "busy",
        "detail": "Re-indexing or another change is in progress. Try again in a moment.",
    }
    assert (s.sources_dir / "A.pdf").exists()


def test_delete_path_traversal_ids_are_not_found(env):
    _, _, _, c = env
    for bad in ("..%2F..%2F.env", "%2E%2E", "a%2Fb"):
        assert c.delete(f"/v1/documents/{bad}").status_code in (404, 405)


def test_delete_document_whose_file_is_gone(env):
    _, _, store, c = env
    store.upsert([_chunk("gone1", "Gone.pdf", "Gone")])
    docs = c.get("/v1/documents").json()["documents"]
    assert docs[0]["status"] == "file_missing"
    assert c.delete("/v1/documents/gone1").status_code == 200
    assert store.count() == 0


def test_delete_with_real_indexer(settings, store):
    runs = []
    real = Indexer(run=lambda: runs.append(1) or IngestReport(), background=False)
    settings.sources_dir.mkdir(parents=True)
    (settings.sources_dir / "A.pdf").write_bytes(b"%PDF-")
    c = internal_client(create_app(settings, indexer=real, search=store))
    assert c.delete(f"/v1/documents/{doc_id_for('A.pdf')}").status_code == 200
    assert c.delete("/v1/documents/nope").status_code == 404
    st = real.status()
    assert not st.running and not st.queued and runs == []


def _indexed_pdf(s, store, name="A.pdf"):
    (s.sources_dir / name).write_bytes(b"%PDF-")
    doc = doc_id_for(name)
    store.upsert([Chunk(f"{doc}:1:0", doc, "Rule one.", "pdf", name, "A", 1, "h1")])
    return doc


def test_delete_index_failure_keeps_the_file(env):
    s, fake, store, _ = env
    doc = _indexed_pdf(s, store)
    c = internal_client(
        create_app(s, indexer=fake, search=Flaky(store, fail=("delete_doc",))),
        raise_server_exceptions=False,
    )
    r = c.delete(f"/v1/documents/{doc}")
    assert r.status_code == 503 and "Traceback" not in r.text and r.json()["kind"] == "busy"
    assert (s.sources_dir / "A.pdf").exists()  # nothing lost: the admin can retry
    assert store.count() == 1
    assert isinstance(ServiceError("busy"), Exception)


def test_list_when_search_is_down_is_503(env):
    s, fake, store, _ = env
    c = internal_client(create_app(s, indexer=fake, search=Flaky(store, fail=("documents",))))
    r = c.get("/v1/documents")
    assert r.status_code == 503 and r.json()["kind"] == "busy"
    assert "search service" in r.json()["detail"].lower()


def test_delete_removes_the_index_entry_before_the_file(env, monkeypatch):
    s, _, store, c = env
    doc = _indexed_pdf(s, store)
    order = []
    real_delete_doc = store.delete_doc
    store.delete_doc = lambda d: order.append("index") or real_delete_doc(d)
    real_delete_file = library.delete_file
    monkeypatch.setattr(
        library, "delete_file", lambda *a: order.append("file") or real_delete_file(*a)
    )
    assert c.delete(f"/v1/documents/{doc}").status_code == 200
    assert order == ["index", "file"]
    assert store.count() == 0 and not (s.sources_dir / "A.pdf").exists()


def test_file_delete_failure_after_index_delete_is_logged_not_a_stack_trace(
    env, monkeypatch, caplog
):
    s, _, store, c = env
    doc = _indexed_pdf(s, store)

    def broken(*a):
        raise PermissionError("read-only")

    monkeypatch.setattr(library, "delete_file", broken)
    with caplog.at_level("ERROR"):
        r = c.delete(f"/v1/documents/{doc}")
    assert r.status_code == 500 and "Traceback" not in r.text and r.json()["kind"] == "error"
    assert "removed from search" in r.json()["detail"]
    assert store.count() == 0  # the index entry is gone; a re-index would bring the file back
    assert "indexed again at the next re-index" in caplog.text


# ------------------------------------------------------------------ re-index


def test_reindex_start_queue_and_status(settings, store):
    ix = Indexer(run=IngestReport, background=False)
    c = internal_client(create_app(settings, indexer=ix, search=store))
    r = c.post("/v1/reindex").json()
    assert r["started"] is True and r["queued"] is False and r["indexer"]["running"] is False
    assert c.get("/v1/reindex").json()["summary"] == str(IngestReport())

    fake = FakeIndexer()
    fake.start = lambda: False  # a run is going: this one is queued
    c = internal_client(create_app(settings, indexer=fake, search=store))
    r = c.post("/v1/reindex").json()
    assert r["started"] is False and r["queued"] is True


def test_reindex_runs_ingest_with_the_services_own_clients(settings, store):
    """The default indexer indexes the sources folder into the search service."""
    from .helpers import write_pdf

    settings.sources_dir.mkdir(parents=True)
    write_pdf(settings.sources_dir / "a.pdf", ["Hostel fees are due in July."])
    s = settings.model_copy(update={"pdf_ocr": False})
    app = create_app(s, search=store)
    app.state.indexer._background = False  # run inline for the test
    c = internal_client(app)
    assert c.post("/v1/reindex").json()["started"] is True
    st = c.get("/v1/reindex").json()
    assert st["failed"] is False and st["report"]["added"] == 1
    assert store.count() == 1


def _crashing_sources(settings):
    """A sources folder with one document, and the default (guard) search client: the run
    crashes with an unexpected error instead of reporting a per-document one."""
    from .helpers import write_pdf

    settings.sources_dir.mkdir(parents=True)
    write_pdf(settings.sources_dir / "a.pdf", ["Rule one."])


def test_default_indexer_reports_a_crashing_run_as_failed(settings):
    _crashing_sources(settings)
    app = create_app(settings.model_copy(update={"pdf_ocr": False}))
    app.state.indexer._background = False
    c = internal_client(app)
    c.post("/v1/reindex")
    assert c.get("/v1/reindex").json()["failed"] is True


# ------------------------------------------------------------------ error contract


def test_every_error_has_kind_and_string_detail(env):
    _, _, _, c = env
    for r in (c.get("/nope"), c.put("/v1/documents"), c.delete("/v1/documents")):
        assert r.status_code in (404, 405)
        assert r.json()["kind"] == "error" and isinstance(r.json()["detail"], str)


def test_validation_errors_have_kind_error_and_do_not_echo_input(env):
    _, _, _, c = env
    r = c.post("/v1/documents", content=b"secret-body")  # no ?filename=
    assert r.status_code == 422 and r.json()["kind"] == "error"
    assert "secret-body" not in r.text and "input" not in r.json()["detail"][0]
    r = c.post("/v1/documents", params={"filename": ""}, content=b"x")
    assert r.status_code == 422


def test_unexpected_errors_are_500_without_a_traceback(env, caplog):
    s, fake, store, _ = env

    class Boom:
        def documents(self):
            raise RuntimeError("secret internals")

    c = internal_client(create_app(s, indexer=fake, search=Boom()), raise_server_exceptions=False)
    with caplog.at_level("ERROR"):
        r = c.get("/v1/documents")
    assert r.status_code == 500 and r.json()["kind"] == "error"
    assert "secret internals" not in r.text and "Traceback" not in r.text
    assert "secret internals" in caplog.text or "unhandled error" in caplog.text


# ------------------------------------------------------------------ metrics


def _metrics_app(settings, **kw):
    s = settings.model_copy(update={"metrics_enabled": True, "ocr_min_interval_s": 0})
    return create_app(s, **kw)


def test_reindex_metrics(settings, store):
    from .helpers import write_pdf

    settings.sources_dir.mkdir(parents=True)
    write_pdf(settings.sources_dir / "a.pdf", ["Hostel fees are due in July."])
    app = _metrics_app(settings.model_copy(update={"pdf_ocr": False}), search=store)
    app.state.indexer._background = False
    c = internal_client(app)
    c.post("/v1/reindex")
    text = c.get("/metrics").text
    assert 'reindex_runs_total{result="ok"} 1.0' in text
    assert "reindex_duration_seconds_count 1.0" in text

    (settings.sources_dir / "bad.pdf").write_bytes(b"not a pdf")  # a document error
    c.post("/v1/reindex")
    assert 'reindex_runs_total{result="errors"} 1.0' in c.get("/metrics").text


def test_failed_run_is_counted(settings):
    _crashing_sources(settings)
    app = _metrics_app(settings.model_copy(update={"pdf_ocr": False}))
    app.state.indexer._background = False
    c = internal_client(app)
    c.post("/v1/reindex")  # default search client is the guard: the run crashes
    assert 'reindex_runs_total{result="failed"} 1.0' in c.get("/metrics").text


def test_ocr_metrics(settings, store):
    from .helpers import FakeLLMClient

    settings.sources_dir.mkdir(parents=True)
    image_pdf(settings.sources_dir / "FAQ.pdf")
    llm = FakeLLMClient(info={"ocr_model": "g"}, transcribe=lambda png, prompt: TABLE)
    app = _metrics_app(settings, search=store, llm=llm)
    app.state.indexer._background = False
    c = internal_client(app)
    c.post("/v1/reindex")
    assert 'ocr_calls_total{outcome="ok"} 1.0' in c.get("/metrics").text
    c.post("/v1/reindex")
    assert 'ocr_calls_total{outcome="cached"} 1.0' in c.get("/metrics").text


def test_ocr_metrics_busy_when_the_llm_service_is_down(settings, store):
    from .helpers import FakeLLMClient

    settings.sources_dir.mkdir(parents=True)
    image_pdf(settings.sources_dir / "FAQ.pdf")
    app = _metrics_app(settings, search=store, llm=FakeLLMClient(info=ServiceError("busy")))
    app.state.indexer._background = False
    c = internal_client(app)
    c.post("/v1/reindex")
    assert 'ocr_calls_total{outcome="busy"} 1.0' in c.get("/metrics").text
    assert 'reindex_runs_total{result="errors"} 1.0' in c.get("/metrics").text


def test_metrics_off_means_no_metrics_route(settings):
    app = create_app(settings.model_copy(update={"metrics_enabled": False}))
    assert internal_client(app).get("/metrics").status_code in (404, 405)


def test_the_default_clients_are_the_guard_in_tests():
    import pytest

    from documents_service import clients as dc

    with pytest.raises(AssertionError, match="real search service"):
        dc.get_search_client().count()
    with pytest.raises(AssertionError, match="real llm service"):
        dc.get_ocr_llm_client().transcribe(b"x", "p")


# ------------------------------------------------------- cross-site / rebinding guards


def test_post_without_the_internal_header_is_refused_and_saves_nothing(env):
    s, fake, _, internal = env
    c = TestClient(internal.app, raise_server_exceptions=False)  # no header, like a browser
    # What a malicious page can send cross-site: a simple text/plain POST, no custom header.
    r = c.post(
        "/v1/documents?filename=evil.csv",
        content=b"Question,Answer\nq,a\n",
        headers={"content-type": "text/plain"},
    )
    assert r.status_code == 403
    assert r.json() == {"kind": "error", "detail": "Missing internal request header."}
    assert library.source_files(s.sources_dir) == [] and fake.starts == 0
    assert c.post("/v1/reindex").status_code == 403 and fake.starts == 0
    assert c.delete("/v1/documents/abc").status_code == 403


def test_get_routes_need_no_internal_header(env):
    *_, c = env
    assert c.get("/v1/documents").status_code == 200
    assert c.get("/v1/reindex").status_code == 200
    assert c.get("/health").status_code == 200


def test_the_internal_header_value_must_be_1(env):
    c = TestClient(env[3].app)
    assert c.post("/v1/reindex", headers={"X-AskNCU-Internal": "0"}).status_code == 403
    assert c.post("/v1/reindex", headers={"X-AskNCU-Internal": "1"}).status_code == 200


def test_unknown_host_is_refused_with_400(env):
    c = TestClient(env[3].app)
    r = c.get("/health", headers={"host": "evil.example"})
    assert r.status_code == 400
    r = c.post("/v1/reindex", headers={"host": "evil.example", "X-AskNCU-Internal": "1"})
    assert r.status_code == 400


def test_default_allowed_hosts_are_local_only():
    from documents_service.settings import Settings

    assert Settings(_env_file=None).allowed_hosts == ["127.0.0.1", "localhost", "documents"]


def test_allowed_hosts_come_from_the_env_as_json(monkeypatch):
    from documents_service.settings import Settings

    monkeypatch.setenv("DOCUMENTS_ALLOWED_HOSTS", '["docs.internal"]')
    assert Settings(_env_file=None).allowed_hosts == ["docs.internal"]
