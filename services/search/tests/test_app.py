"""search service API, with a fake embedder (no model download)."""

import json
import math

import pytest
from fastapi.testclient import TestClient as RawClient

from askncu_core.http import INTERNAL_HEADER
from search_service.app import create_app
from search_service.settings import Settings
from search_service.store import VectorStore, collection_name

from .conftest import FakeEmbedder  # noqa: TID252


def TestClient(app, **kw):  # noqa: N802
    """Like our clients: sends the internal header the service requires."""
    return RawClient(app, headers={INTERNAL_HEADER: "1"}, **kw)


def chunk(cid, text, doc="d1", page=1, source="a.pdf", title="A", stype="pdf"):
    return {
        "id": cid, "doc_id": doc, "text": text, "source_type": stype, "source": source,
        "title": title, "page": page, "content_hash": f"h-{cid}", "extraction": "text",
    }  # fmt: skip


@pytest.fixture
def parts(settings):
    embedder = FakeEmbedder()
    store = VectorStore(settings.chroma_dir, settings.embedding_model)
    app = create_app(settings, store=store, embedder=embedder)
    return TestClient(app), embedder, store


def put(client, *chunks):
    r = client.put("/v1/chunks", json={"chunks": list(chunks)})
    assert r.status_code == 200, r.text
    return r


def test_search_shape_gated_and_nearest(parts):
    c, _, _ = parts
    put(
        c,
        chunk("a", "Hostel fee refund requests must be filed within 30 days."),
        chunk("b", "Library cards are issued at the front desk.", page=2),
    )
    body = c.post("/v1/search", json={"question": "hostel fee refund"}).json()
    assert body["gated"] is False
    assert body["chunks"][0]["id"] == "a"
    assert set(body["chunks"][0]) == {
        "id",
        "text",
        "title",
        "source",
        "source_type",
        "page",
        "score",
        "doc_id",
    }
    assert body["chunks"][0]["doc_id"] == "d1"
    assert all(n["doc_id"] == "d1" for n in body["nearest"])
    assert isinstance(body["best_score"], float)
    assert [n["id"] for n in body["nearest"]][0] == "a"

    gated = c.post("/v1/search", json={"question": "quantum chromodynamics lecture"}).json()
    assert gated["gated"] is True and gated["chunks"] == []
    assert gated["best_score"] is not None and gated["nearest"]  # near misses for diagnostics


def test_empty_index_is_gated_with_null_score(parts):
    c, _, _ = parts
    body = c.post("/v1/search", json={"question": "anything"}).json()
    assert body == {"chunks": [], "best_score": None, "nearest": [], "gated": True}


def test_scores_are_not_rounded_in_transit(parts):
    c, embedder, store = parts
    put(c, chunk("a", "Hostel fee refund policy."))
    body = c.post("/v1/search", json={"question": "hostel fee refund"}).json()
    [vec] = embedder.embed(["hostel fee refund"])
    direct = store.query(vec, 1)[0].score
    assert body["chunks"][0]["score"] == direct  # bit-for-bit equal
    assert body["best_score"] == direct
    assert json.loads(json.dumps(direct)) == direct and not math.isnan(direct)


def test_keyword_top_n_override(parts):
    c, _, _ = parts
    q = "What is the NIRF rank?"
    put(c, chunk("gate", "what is the rank", page=1))  # close to the question: opens the gate
    put(c, chunk("rank", "NIRF band 100-150", page=2))  # only the keyword "nirf" matches
    put(c, chunk("other", "campus clubs and fests", page=3))
    on = c.post("/v1/search", json={"question": q}).json()
    off = c.post("/v1/search", json={"question": q, "keyword_top_n": 0}).json()
    assert "rank" in [x["id"] for x in on["chunks"]]
    assert "rank" not in [x["id"] for x in off["chunks"]]
    assert [x["id"] for x in off["chunks"]] == ["gate"]
    assert c.post("/v1/search", json={"question": "q", "keyword_top_n": -1}).status_code == 422


def test_upsert_embeds_server_side_and_reports_count(parts):
    c, embedder, _ = parts
    r = put(c, chunk("a", "one"), chunk("b", "two", page=2))
    assert r.json() == {"upserted": 2}
    assert embedder.calls == [["one", "two"]]
    assert c.get("/v1/count").json() == {"count": 2}
    assert put(c).json() == {"upserted": 0}  # empty batch: no embedding call
    assert len(embedder.calls) == 1


def test_docs_hashes_delete_count_info(parts, settings):
    c, _, _ = parts
    faq = chunk("c", "three", doc="d2", source="b.csv", title="Q?", stype="faq", page=None)
    put(c, chunk("a", "one", doc="d1"), chunk("b", "two", doc="d1", page=2), faq)
    docs = c.get("/v1/docs").json()["docs"]
    assert set(docs) == {"d1", "d2"}
    assert docs["d1"]["chunks"] == 2 and docs["d1"]["indexed_at"]
    assert docs["d2"]["source_type"] == "faq"
    assert c.get("/v1/docs/d1/hashes").json() == {"hashes": {"a": "h-a", "b": "h-b"}}
    assert c.get("/v1/docs/nope/hashes").json() == {"hashes": {}}

    assert c.post("/v1/chunks/delete", json={"ids": ["a"]}).status_code == 200
    assert c.get("/v1/docs/d1/hashes").json() == {"hashes": {"b": "h-b"}}
    assert c.delete("/v1/docs/d1").status_code == 200
    assert c.get("/v1/count").json() == {"count": 1}
    assert c.post("/v1/chunks/delete", json={"ids": []}).status_code == 200

    info = c.get("/v1/info").json()
    assert info == {
        "embedding_model": "BAAI/bge-m3", "top_k": 8, "min_score": 0.45,
        "keyword_top_n": 3, "rrf_k": 60, "chunks": 1,
    }  # fmt: skip


def test_batch_caps_are_413_kind_error(parts, monkeypatch):
    import search_service.app as mod

    c, embedder, _ = parts
    many = [chunk(f"c{i}", "t") for i in range(2001)]  # more than MAX_CHUNKS_PER_PUT
    r = c.put("/v1/chunks", json={"chunks": many})
    assert (r.status_code, r.json()) == (413, {"kind": "error"})
    huge = chunk("x", "y" * 100_001)  # one chunk over the per-chunk text cap
    assert c.put("/v1/chunks", json={"chunks": [huge]}).status_code == 413
    assert c.post("/v1/chunks/delete", json={"ids": ["a"] * 10_001}).status_code == 413
    monkeypatch.setattr(mod, "MAX_TEXT_CHARS_PER_PUT", 5)  # total text per request
    r = c.put("/v1/chunks", json={"chunks": [chunk("x", "toolongtext")]})
    assert r.status_code == 413
    assert embedder.calls == []  # rejected before embedding


def test_validation_is_422_kind_error_without_echoing_input(parts):
    c, _, _ = parts
    secret = "my private question"
    r = c.post("/v1/search", json={"question": secret, "keyword_top_n": "x"})
    assert r.status_code == 422 and r.json()["kind"] == "error"
    assert secret not in r.text
    assert c.post("/v1/search", json={"question": ""}).status_code == 422
    assert c.put("/v1/chunks", json={"chunks": [{"id": "x"}]}).status_code == 422


def test_unexpected_error_is_500_kind_error_without_stack(settings):
    class Boom:
        def embed(self, texts):
            raise RuntimeError("secret internal detail")

    app = create_app(
        settings,
        store=VectorStore(settings.chroma_dir, settings.embedding_model),
        embedder=Boom(),
    )
    c = TestClient(app, raise_server_exceptions=False)
    r = c.post("/v1/search", json={"question": "hello"})
    assert (r.status_code, r.json()) == (500, {"kind": "error"})
    assert "secret" not in r.text and "Traceback" not in r.text


def test_health_does_not_load_the_model_or_open_the_index(tmp_path, monkeypatch):
    opened = []
    monkeypatch.setattr(
        "search_service.app.VectorStore", lambda *a, **k: opened.append(a) or pytest.fail("opened")
    )
    s = Settings(
        _env_file=None, data_dir=tmp_path / "data", warmup=False, allowed_hosts=["testserver"]
    )
    c = TestClient(create_app(s))
    assert c.get("/health").json() == {"status": "ok", "model_ready": False}
    assert opened == []
    assert not (tmp_path / "data").exists()


def test_warmup_runs_in_a_background_thread(tmp_path, monkeypatch):
    import threading

    started = threading.Event()
    release = threading.Event()

    def slow_warm(self):
        started.set()
        release.wait(30)

    monkeypatch.setattr("search_service.app.Backend.warm_up", slow_warm)
    s = Settings(
        _env_file=None, data_dir=tmp_path / "data", warmup=True, allowed_hosts=["testserver"]
    )
    with TestClient(create_app(s)) as c:  # runs the lifespan
        assert started.wait(30)
        assert c.get("/health").status_code == 200  # not blocked by the warm-up
        release.set()


def test_metrics_gauge_and_gated_counter(parts):
    c, _, _ = parts
    put(c, chunk("a", "Hostel fee refund policy."))
    c.post("/v1/search", json={"question": "quantum chromodynamics lecture"})
    c.post("/v1/search", json={"question": "hostel fee refund"})
    text = c.get("/metrics").text
    assert "search_index_chunks 1.0" in text
    assert "retrieval_gated_total 1.0" in text
    assert "quantum" not in text and "hostel" not in text  # no question text anywhere


def test_collection_is_per_embedding_model(tmp_path):
    assert collection_name("BAAI/bge-m3") == "askncu-baai-bge-m3"
    chunks = [
        __import__("askncu_core.schemas", fromlist=["Chunk"]).Chunk(
            "a", "d", "Rule one.", "pdf", "a.pdf", "A", 1, "h"
        )
    ]
    a = VectorStore(tmp_path / "chroma", "model-a")
    a.upsert(chunks, [[1.0, 0.0]])
    assert VectorStore(tmp_path / "chroma", "model-b").count() == 0
    assert VectorStore(tmp_path / "chroma", "model-a").count() == 1


def test_settings_prefix_and_defaults(monkeypatch, tmp_path):
    monkeypatch.setenv("TOP_K", "99")  # the monolith's old name: ignored
    monkeypatch.setenv("SEARCH_TOP_K", "5")
    monkeypatch.setenv("SEARCH_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("SEARCH_WARMUP", raising=False)
    monkeypatch.delenv("SEARCH_METRICS_ENABLED", raising=False)
    s = Settings(_env_file=None)
    assert s.top_k == 5 and s.chroma_dir == tmp_path / "chroma"
    assert s.warmup is True and s.metrics_enabled is True
    with pytest.raises(ValueError):
        Settings(_env_file=None, top_k=0)


def test_unexpected_error_is_logged_with_traceback_but_body_stays_generic(settings, caplog):
    class Boom:
        def embed(self, texts):
            raise RuntimeError("secret internal detail")

    app = create_app(
        settings, store=VectorStore(settings.chroma_dir, settings.embedding_model), embedder=Boom()
    )
    with caplog.at_level("ERROR"):
        r = TestClient(app, raise_server_exceptions=False).post(
            "/v1/search", json={"question": "q"}
        )
    assert r.json() == {"kind": "error"}
    rec = next(r for r in caplog.records if "unhandled" in r.getMessage())
    assert rec.exc_info and "secret internal detail" in str(rec.exc_info[1])
    assert "hello" not in caplog.text


def test_health_reports_model_ready_and_ready_needs_both(settings):
    embedder = FakeEmbedder()
    store = VectorStore(settings.chroma_dir, settings.embedding_model)
    c = TestClient(create_app(settings, store=store, embedder=embedder))
    assert c.get("/health").json() == {"status": "ok", "model_ready": True}
    r = c.get("/ready")
    assert (r.status_code, r.json()) == (200, {"status": "ready"})


def test_ready_waits_for_the_model_while_index_reads_already_work(tmp_path, monkeypatch):
    """The model is still loading: /health is ok, /ready is 503 busy, and index reads,
    counts and deletes all work (they only need the index)."""
    import threading

    from search_service import app as mod

    loading = threading.Event()
    finish = threading.Event()

    class SlowModel:
        def __init__(self, name):
            loading.set()
            finish.wait(30)

        def embed(self, texts):
            return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(mod, "SentenceTransformerEmbedder", SlowModel)
    s = Settings(
        _env_file=None, data_dir=tmp_path / "data", warmup=True, allowed_hosts=["testserver"]
    )
    with TestClient(create_app(s)) as c:
        assert loading.wait(30)
        assert c.get("/health").json() == {"status": "ok", "model_ready": False}
        r = c.get("/ready")
        assert (r.status_code, r.json()) == (503, {"kind": "busy"})
        assert c.get("/v1/count").json() == {"count": 0}  # index works while the model loads
        assert c.get("/v1/docs").status_code == 200
        assert c.delete("/v1/docs/x").status_code == 200
        finish.set()
        assert _wait_ready(c)  # the load finishes: ready flips
        assert c.get("/health").json()["model_ready"] is True


def test_search_during_a_big_upsert_runs_between_its_batches(settings):
    """The question's embedding goes between two batches of the upsert; it does not wait
    for the whole upsert. Checked by the order in which the model was called, not by
    wall-clock time."""
    import threading
    import time

    from search_service.embed import LockedEmbedder

    class Recording:
        def __init__(self):
            self.sizes = []
            self.first_batch = threading.Event()

        def embed(self, texts):
            self.sizes.append(len(texts))
            self.first_batch.set()
            time.sleep(0.02)  # a little work per batch, so the threads really overlap
            return [[1.0, 0.0, 0.0] for _ in texts]

    rec = Recording()
    store = VectorStore(settings.chroma_dir, settings.embedding_model)
    app = create_app(settings, store=store, embedder=LockedEmbedder(rec))
    chunks = [chunk(f"c{i}", f"text {i}") for i in range(160)]  # 10 batches of 16
    upsert_status = []

    def big_upsert():
        upsert_status.append(TestClient(app).put("/v1/chunks", json={"chunks": chunks}).status_code)

    t = threading.Thread(target=big_upsert)
    t.start()
    assert rec.first_batch.wait(30)  # the upsert is under way
    r = TestClient(app).post("/v1/search", json={"question": "hello"})
    t.join(60)
    assert r.status_code == 200 and upsert_status == [200]
    assert max(rec.sizes) == 16 and rec.sizes.count(1) == 1  # the question: one text
    # Some upsert batches ran after the question's embedding: it did not wait for them all.
    assert rec.sizes.index(1) < len(rec.sizes) - 1


def test_count_is_not_blocked_by_a_search_waiting_for_the_model(settings):
    import threading

    from search_service.embed import LockedEmbedder

    gate = threading.Event()
    inside = threading.Event()

    class Blocked:
        def embed(self, texts):
            inside.set()
            gate.wait(60)
            return [[1.0, 0.0, 0.0] for _ in texts]

    store = VectorStore(settings.chroma_dir, settings.embedding_model)
    app = create_app(settings, store=store, embedder=LockedEmbedder(Blocked()))
    t = threading.Thread(target=lambda: TestClient(app).post("/v1/search", json={"question": "q"}))
    t.start()
    try:
        assert inside.wait(30)  # the search is stuck in the model
        # The model is still blocked (gate not set) and /v1/count answers anyway.
        assert TestClient(app).get("/v1/count").json() == {"count": 0}
        assert not gate.is_set()
    finally:
        gate.set()
        t.join(60)


def test_locked_embedder_batches_and_keeps_order():
    from search_service.embed import LockedEmbedder

    class Echo:
        def __init__(self):
            self.sizes = []

        def embed(self, texts):
            self.sizes.append(len(texts))
            return [[float(t)] for t in texts]

    inner = Echo()
    out = LockedEmbedder(inner, batch_size=3).embed([str(i) for i in range(7)])
    assert out == [[float(i)] for i in range(7)]
    assert inner.sizes == [3, 3, 1]
    assert LockedEmbedder(Echo()).embed([]) == []


def test_fair_lock_serves_waiters_in_order():
    import threading
    import time

    from search_service.embed import FairLock

    lock = FairLock()
    order = []

    def waiter(name):
        with lock:
            order.append(name)

    with lock:  # holds ticket 0
        threads = []
        for i, name in enumerate("abc", start=1):
            t = threading.Thread(target=waiter, args=(name,))
            t.start()
            threads.append(t)
            deadline = time.monotonic() + 5
            while lock._next < i + 1:  # wait until this thread has taken its ticket
                assert time.monotonic() < deadline
                time.sleep(0.001)
    for t in threads:
        t.join(5)
    assert order == ["a", "b", "c"]


def _kick_app(tmp_path, model_cls, monkeypatch):
    from search_service import app as mod

    monkeypatch.setattr(mod, "SentenceTransformerEmbedder", model_cls)
    s = Settings(
        _env_file=None, data_dir=tmp_path / "data", warmup=False, allowed_hosts=["testserver"]
    )
    return TestClient(create_app(s))


def _wait_ready(c, seconds=30):
    import time

    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if c.get("/ready").status_code == 200:
            return True
        time.sleep(0.01)
    return False


def test_ready_starts_a_background_load_when_warmup_is_off(tmp_path, monkeypatch):
    import threading

    loads = []
    started = threading.Event()
    finish = threading.Event()

    class SlowModel:
        def __init__(self, name):
            loads.append(name)
            started.set()
            finish.wait(30)

        def embed(self, texts):
            return [[1.0, 0.0] for _ in texts]

    c = _kick_app(tmp_path, SlowModel, monkeypatch)
    r = c.get("/ready")  # kicks off the load, does not wait for it
    assert (r.status_code, r.json()) == (503, {"kind": "busy"})
    assert started.wait(30)  # the background load has really begun
    for _ in range(5):  # polling while the load runs never starts a second one
        assert c.get("/ready").status_code == 503
    assert len(loads) == 1
    finish.set()
    assert _wait_ready(c)
    assert len(loads) == 1


def test_failed_load_is_logged_and_retried_by_ready(tmp_path, monkeypatch, caplog):
    attempts = []

    class FlakyModel:
        def __init__(self, name):
            attempts.append(1)
            if len(attempts) == 1:
                raise RuntimeError("download failed")

        def embed(self, texts):
            return [[1.0, 0.0] for _ in texts]

    c = _kick_app(tmp_path, FlakyModel, monkeypatch)
    with caplog.at_level("ERROR"):
        assert c.get("/ready").status_code == 503
        assert _wait_ready(c)  # the failed attempt was retried by a later /ready
    rec = next(r for r in caplog.records if "warm-up failed" in r.getMessage())
    assert rec.exc_info and "download failed" in str(rec.exc_info[1])
    assert len(attempts) == 2


def test_ready_does_not_start_a_load_when_everything_is_ready(settings):
    embedder = FakeEmbedder()
    store = VectorStore(settings.chroma_dir, settings.embedding_model)
    app = create_app(settings, store=store, embedder=embedder)
    c = TestClient(app)
    assert c.get("/ready").status_code == 200
    assert app.state.backend._loading is False


# ------------------------------------------------------------ internal guard


def test_changes_without_the_internal_header_are_403_and_do_nothing(settings):
    embedder = FakeEmbedder()
    store = VectorStore(settings.chroma_dir, settings.embedding_model)
    app = create_app(settings, store=store, embedder=embedder)
    raw = RawClient(app)  # no header, like a forged browser request
    body = {"chunks": [chunk("a", "text")]}
    for r in (
        raw.post("/v1/search", json={"question": "q"}),
        raw.put("/v1/chunks", json=body),
        raw.post("/v1/chunks/delete", json={"ids": ["a"]}),
        raw.delete("/v1/docs/d1"),
        raw.put("/v1/chunks", json=body, headers={INTERNAL_HEADER: "0"}),
    ):
        assert r.status_code == 403
        assert r.json() == {"kind": "error", "detail": "Missing internal request header."}
    assert embedder.calls == []
    assert store.count() == 0
    # with the header the same request works
    ok = RawClient(app, headers={INTERNAL_HEADER: "1"}).put("/v1/chunks", json=body)
    assert ok.status_code == 200 and store.count() == 1


def test_bad_host_is_400(settings):
    app = create_app(settings, store=None, embedder=FakeEmbedder())
    c = RawClient(app, headers={INTERNAL_HEADER: "1"})
    assert c.get("/health", headers={"host": "evil.example"}).status_code == 400
    assert (
        c.post("/v1/search", json={"question": "q"}, headers={"host": "evil.example"}).status_code
        == 400
    )


def test_read_only_routes_need_no_header(parts, settings):
    c = RawClient(create_app(settings, embedder=FakeEmbedder()))
    assert c.get("/health").status_code == 200
    assert c.get("/metrics").status_code == 200
    assert c.get("/ready").status_code in (200, 503)  # open to GET either way (not 403)
    assert c.get("/v1/count").status_code == 200


def test_default_allowed_hosts_include_the_compose_name(monkeypatch):
    monkeypatch.delenv("SEARCH_ALLOWED_HOSTS", raising=False)
    assert Settings(_env_file=None).allowed_hosts == ["127.0.0.1", "localhost", "search"]


def test_allowed_hosts_come_from_the_env_as_json(monkeypatch):
    monkeypatch.setenv("SEARCH_ALLOWED_HOSTS", '["search.internal"]')
    assert Settings(_env_file=None).allowed_hosts == ["search.internal"]
