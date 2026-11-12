"""Search service failures while indexing and in the admin panel and chat."""

import pytest

from askncu import clients
from askncu.api import admin
from askncu.chat.answer import ERROR_MESSAGE, answer
from askncu.ingest.models import doc_id_for
from askncu.ingest.run import ingest
from askncu_core.errors import ServiceError
from tests.conftest import write_pdf


class Flaky:
    """Wraps the working in-process client; chosen operations raise ServiceError."""

    def __init__(self, inner, fail_upsert_for=(), fail=()):
        self._inner = inner
        self._fail_upsert_for = set(fail_upsert_for)
        self._fail = set(fail)

    def __getattr__(self, name):
        real = getattr(self._inner, name)
        if name in self._fail:

            def boom(*a, **k):
                raise ServiceError("busy")

            return boom
        if name == "upsert":

            def upsert(chunks):
                if any(c.source in self._fail_upsert_for for c in chunks):
                    raise ServiceError("busy")
                return real(chunks)

            return upsert
        return real


def test_search_failure_on_one_document_keeps_it_and_others_still_index(settings, store):
    src = settings.sources_dir
    src.mkdir(parents=True)
    write_pdf(src / "a.pdf", ["Rule one."])
    write_pdf(src / "b.pdf", ["Rule two."])
    write_pdf(src / "c.pdf", ["Rule three."])
    assert ingest(src, store, settings).errors == []
    before_b = store.hashes_for_doc(doc_id_for("b.pdf"))
    write_pdf(src / "b.pdf", ["Rule two changed."])
    write_pdf(src / "c.pdf", ["Rule three changed."])

    r = ingest(src, Flaky(store, fail_upsert_for={"b.pdf"}), settings)
    assert len(r.errors) == 1
    assert "b.pdf" in r.errors[0] and "search service unavailable" in r.errors[0]
    assert "previous version kept" in r.errors[0]
    assert store.hashes_for_doc(doc_id_for("b.pdf")) == before_b  # untouched
    assert r.updated == 1  # c.pdf still updated in the same run
    assert store.count() == 3

    assert ingest(src, store, settings).errors == []  # the next run retries b
    assert store.hashes_for_doc(doc_id_for("b.pdf")) != before_b


def test_search_down_for_a_whole_run_reports_every_document(settings, store):
    src = settings.sources_dir
    src.mkdir(parents=True)
    write_pdf(src / "a.pdf", ["Rule one."])
    write_pdf(src / "b.pdf", ["Rule two."])
    r = ingest(src, Flaky(store, fail=("hashes_for_doc", "count", "doc_ids")), settings)
    assert r.added == 0
    assert sum("search service unavailable" in e for e in r.errors) >= 2
    assert store.count() == 0


def test_sweep_failure_removes_nothing(settings, store):
    src = settings.sources_dir
    src.mkdir(parents=True)
    write_pdf(src / "a.pdf", ["Rule one."])
    gone = write_pdf(src / "b.pdf", ["Rule two."])
    ingest(src, store, settings)
    gone.unlink()
    r = ingest(src, Flaky(store, fail=("doc_ids",)), settings)
    assert any("search service unavailable" in e for e in r.errors)
    assert store.count() == 2  # b.pdf is still indexed: nothing was deleted
    r = ingest(src, store, settings)  # a later run sweeps it
    assert r.errors == [] and r.removed == 1 and store.count() == 1


def test_count_failure_on_an_empty_folder_leaves_the_index_alone(settings, store):
    src = settings.sources_dir
    src.mkdir(parents=True)
    pdf = write_pdf(src / "a.pdf", ["Rule one."])
    ingest(src, store, settings)
    pdf.unlink()
    r = ingest(src, Flaky(store, fail=("count",)), settings)
    assert r.removed == 0 and r.errors
    assert store.count() == 1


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


@pytest.mark.parametrize("path", ["/admin/api/documents"])
def test_admin_is_503_when_search_is_down(settings, monkeypatch, path):
    from fastapi.testclient import TestClient
    from pydantic import SecretStr

    from askncu.api import auth
    from askncu.api.main import app
    from askncu.config import get_settings

    s = settings.model_copy(
        update={
            "admin_password_hash": SecretStr(auth.hash_password("pw-for-tests")),
            "session_secret": SecretStr("k" * 40),
        }
    )
    s.sources_dir.mkdir(parents=True)

    class Down:
        def __getattr__(self, name):
            def boom(*a, **k):
                raise ServiceError("busy")

            return boom

    app.dependency_overrides[get_settings] = lambda: s
    app.dependency_overrides[admin._store] = lambda: Down()
    try:
        c = TestClient(app)
        h = {admin.CSRF_HEADER: "1"}
        creds = {"username": "admin", "password": "pw-for-tests"}
        assert c.post("/admin/api/login", json=creds, headers=h).status_code == 200
        r = c.get(path)
        assert r.status_code == 503 and "Traceback" not in r.text
        assert "search service" in r.json()["detail"].lower()
        r = c.delete("/admin/api/documents/abc123", headers=h)
        assert r.status_code == 503
    finally:
        app.dependency_overrides.clear()


def test_changed_chunks_go_in_batches_then_stale_ids_are_deleted(settings, store, monkeypatch):
    from askncu.ingest import run as run_mod

    monkeypatch.setattr(run_mod, "UPSERT_BATCH", 2)
    sizes = []

    class Spy(Flaky):
        def __getattr__(self, name):
            if name == "upsert":
                inner = self._inner.upsert
                return lambda chunks: sizes.append(len(chunks)) or inner(chunks)
            return super().__getattr__(name)

    src = settings.sources_dir
    src.mkdir(parents=True)
    write_pdf(src / "a.pdf", [f"Page {i} text." for i in range(5)])
    r = ingest(src, Spy(store), settings)
    assert r.errors == [] and r.added == 5
    assert sizes == [2, 2, 1]
    write_pdf(src / "a.pdf", ["Page 0 text."])  # four pages gone
    r = ingest(src, Spy(store), settings)
    assert (r.removed, r.unchanged) == (4, 1) and store.count() == 1


class FailNthUpsert(Flaky):
    def __init__(self, inner, n):
        super().__init__(inner)
        self._n = n
        self.calls = 0

    def __getattr__(self, name):
        if name == "upsert":
            real = self._inner.upsert

            def upsert(chunks):
                self.calls += 1
                if self.calls == self._n:
                    raise ServiceError("busy")
                return real(chunks)

            return upsert
        return super().__getattr__(name)


def test_first_batch_failing_says_previous_version_kept(settings, store, monkeypatch):
    from askncu.ingest import run as run_mod

    monkeypatch.setattr(run_mod, "UPSERT_BATCH", 2)
    src = settings.sources_dir
    src.mkdir(parents=True)
    write_pdf(src / "a.pdf", [f"Page {i} text." for i in range(5)])
    r = ingest(src, FailNthUpsert(store, 1), settings)
    assert "previous version kept" in r.errors[0]
    assert "partly updated" not in r.errors[0]
    assert store.count() == 0


def test_later_batch_failing_says_partly_updated_and_next_run_finishes(
    settings, store, monkeypatch
):
    from askncu.ingest import run as run_mod

    monkeypatch.setattr(run_mod, "UPSERT_BATCH", 2)
    src = settings.sources_dir
    src.mkdir(parents=True)
    write_pdf(src / "a.pdf", [f"Page {i} text." for i in range(5)])
    r = ingest(src, FailNthUpsert(store, 2), settings)
    assert len(r.errors) == 1
    assert "partly updated" in r.errors[0] and "next re-index" in r.errors[0]
    assert "previous version kept" not in r.errors[0]
    assert store.count() == 2  # the first batch is in
    r = ingest(src, store, settings)
    assert r.errors == [] and store.count() == 5
