"""Hybrid retrieval: vector gate + BM25 keyword rescue + rank fusion."""

import math

import pytest

from askncu.chat.keyword import BM25, KeywordIndex, tokenize
from askncu.chat.retrieve import retrieve, rrf, search
from askncu.ingest.models import Chunk, sha256

DIM = 4


def unit(*xs: float) -> list[float]:
    v = list(xs) + [0.0] * (DIM - len(xs))
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v]


class MapEmbedder:
    """Returns a fixed vector per text, so vector and keyword signals can be set apart."""

    def __init__(self, vectors: dict[str, list[float]], default: list[float]):
        self.vectors = vectors
        self.default = default

    def embed(self, texts):
        return [self.vectors.get(t, self.default) for t in texts]


def add(store, cid: str, text: str, vector: list[float], page: int = 1) -> None:
    store.upsert(
        [
            Chunk(
                id=cid,
                doc_id="d",
                text=text,
                source_type="pdf",
                source="f.pdf",
                title="F",
                page=page,
                content_hash=sha256(text),
            )
        ],
        [vector],
    )


@pytest.fixture
def hybrid(settings):
    return settings.model_copy(update={"min_score": 0.45, "top_k": 3, "keyword_top_n": 3})


Q = "What is the NIRF rank?"
QV = unit(1, 0)


def fill(store):
    # Two chunks close to the question in vector space but without the answer,
    # and one long list page that holds the answer but scores low on vectors.
    add(store, "fees", "Annual fee table for every programme.", unit(1, 0.3), page=4)
    add(store, "rank", "Accreditations: NAAC A, NIRF band 100-150, QS 5 stars.", unit(0.3, 1), 3)
    add(store, "misc", "Hostel and transport facilities.", unit(1, 0.6), page=12)
    add(store, "other", "Unrelated page about clubs.", unit(0, 0, 1), page=16)


def test_keyword_rescues_chunk_below_threshold(settings, store, hybrid):
    fill(store)
    emb = MapEmbedder({}, QV)
    vector_only = retrieve(Q, store, emb, hybrid.model_copy(update={"keyword_top_n": 0}))
    assert "rank" not in [c.id for c in vector_only]  # cosine ~0.29, filtered out

    result = search(Q, store, emb, hybrid)
    ids = [c.id for c in result.chunks]
    assert "rank" in ids
    assert result.best_score == pytest.approx(max(c.score for c in result.chunks))
    rescued = next(c for c in result.chunks if c.id == "rank")
    assert rescued.score < hybrid.min_score  # kept by keyword match, true cosine reported
    assert "other" not in ids  # neither vector-relevant nor a keyword match


def test_gate_stays_on_vector_score(settings, store, hybrid):
    fill(store)
    off_topic = MapEmbedder({}, unit(0, 0, 0, 1))  # far from every chunk
    result = search("NIRF NAAC QS", store, off_topic, hybrid)
    assert result.chunks == []  # strong keyword match, but the gate is closed
    assert result.best_score is not None and result.best_score < hybrid.min_score


def test_query_without_latin_tokens_uses_vector_order(settings, store, hybrid):
    fill(store)
    assert tokenize("एनसीयू की फीस क्या है") == []
    got = retrieve("एनसीयू की फीस क्या है", store, MapEmbedder({}, QV), hybrid)
    assert [c.id for c in got] == ["fees", "misc"]  # vector order, filtered


def test_reindex_is_picked_up(settings, store, hybrid):
    fill(store)
    emb = MapEmbedder({}, QV)
    q = "When is Momentum fest?"
    assert "fest" not in [c.id for c in retrieve(q, store, emb, hybrid)]
    add(store, "fest", "Momentum and Cerebration fest dates.", unit(0, 1), page=2)
    assert "fest" in [c.id for c in retrieve(q, store, emb, hybrid)]
    store.delete_ids(["fest"])
    assert "fest" not in [c.id for c in retrieve(q, store, emb, hybrid)]


def test_empty_index(settings, store, hybrid):
    result = search(Q, store, MapEmbedder({}, QV), hybrid)
    assert result.chunks == [] and result.best_score is None


def test_fused_order_and_gate_chunk_always_sent(settings, store, hybrid):
    fill(store)
    emb = MapEmbedder({}, QV)
    # In both lists ("rank" is the keyword hit) vs vector only: keyword hit fuses first.
    assert [c.id for c in retrieve(Q, store, emb, hybrid)] == ["rank", "fees", "misc"]
    # Even when TOP_K leaves room for one chunk, it is the one that opened the gate.
    got = retrieve(Q, store, emb, hybrid.model_copy(update={"top_k": 1}))
    assert [c.id for c in got] == ["fees"]
    got = retrieve(Q, store, emb, hybrid.model_copy(update={"top_k": 2}))
    assert [c.id for c in got] == ["rank", "fees"]


def test_keyword_hit_outside_vector_pool(settings, store, hybrid):
    """With more chunks than the vector pool (32), a keyword hit far down the
    vector ranking is fetched and scored, and still sent."""
    add(store, "best", "Annual fee table for every programme.", unit(1, 0.05), page=4)
    for i in range(40):
        add(store, f"filler{i}", f"General campus information page {i}.", unit(1, 0.2 + i / 100))
    add(store, "rank", "NIRF band 100-150.", unit(0.05, 1), page=3)  # far from the question
    emb = MapEmbedder({}, QV)
    pool_ids = [c.id for c in store.query(QV, 32)]
    assert "rank" not in pool_ids
    result = search(Q, store, emb, hybrid)
    ids = [c.id for c in result.chunks]
    assert ids[:2] == ["best", "rank"]  # ties with vector #1, which wins the tie
    rescued = next(c for c in result.chunks if c.id == "rank")
    assert isinstance(rescued.score, float) and rescued.score < 0.1


def test_get_scored_matches_query_scores(settings, store):
    fill(store)
    by_query = {c.id: c.score for c in store.query(QV, 10)}
    for c in store.get_scored(["rank", "fees", "missing"], QV):
        assert c.score == pytest.approx(by_query[c.id], abs=1e-5)
    assert [c.id for c in store.get_scored(["rank", "fees"], QV)] == ["rank", "fees"]


def test_bm25_prefers_rare_terms_and_skips_stopwords():
    bm = BM25(
        ["a", "b", "c"],
        ["NCU fees and hostel", "NCU NIRF ranking band", "NCU clubs and fests"],
    )
    assert bm.search("What is the NIRF ranking of NCU?", 3)[0][0] == "b"
    assert bm.search("what is the", 3) == []
    assert tokenize("What is NCU's NIRF?") == ["ncu", "nirf"]
    # "ncu" is in every chunk: on its own it is not a keyword hit
    assert bm.search("Tell me about NCU", 3) == []


def test_keyword_index_rebuilds_only_when_rows_change(monkeypatch):
    built = []
    real = BM25.__init__

    def counting(self, ids, texts, **kw):
        built.append(ids)
        real(self, ids, texts, **kw)

    monkeypatch.setattr(BM25, "__init__", counting)
    idx = KeywordIndex()
    rows = [("a", "h1", "nirf rank"), ("b", "h2", "hostel fee")]
    idx.search(rows, "nirf", 3)
    idx.search(list(reversed(rows)), "hostel", 3)  # same set, different order
    assert len(built) == 1
    idx.search([("a", "h1-changed", "nirf rank"), rows[1]], "nirf", 3)
    assert len(built) == 2


def test_rrf():
    scores = rrf([["a", "b"], ["b", "c"]], k=60)
    assert scores["b"] > scores["a"] > scores["c"]
    assert scores["a"] == pytest.approx(1 / 61)
