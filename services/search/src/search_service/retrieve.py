"""Find the chunks most relevant to a question: hybrid vector + keyword search.

1. Vector search ranks a pool of candidates by cosine similarity.
2. Gate: if even the best vector score is below MIN_SCORE, nothing is relevant
   (the grounding rule; keyword matches alone never open the gate).
3. BM25 keyword search adds its top KEYWORD_TOP_N chunks.
4. The two rankings are fused (reciprocal rank fusion). A chunk is kept if its
   vector score clears MIN_SCORE or keyword search found it; the best TOP_K go
   to the prompt. The best vector chunk (the one that opened the gate) is always
   among them, whatever TOP_K is.
Measured in the retrieval evals: keyword rescue fixes narrow questions about long,
list-like pages that vector search ranks low.
"""

from askncu_core.schemas import Retrieval, StoredChunk
from search_service.embed import Embedder
from search_service.keyword import KeywordIndex
from search_service.settings import Settings
from search_service.store import VectorStore

_keyword_index = KeywordIndex()


def rrf(rankings: list[list[str]], k: int) -> dict[str, float]:
    """Reciprocal rank fusion: sum of 1 / (k + rank) over the rankings."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return scores


def search(question: str, store: VectorStore, embedder: Embedder, settings: Settings) -> Retrieval:
    [vector] = embedder.embed([question])
    return search_with_vector(question, vector, store, settings)


def search_with_vector(
    question: str, vector: list[float], store: VectorStore, settings: Settings
) -> Retrieval:
    """Everything after embedding, so callers can embed outside any index lock."""
    pool = store.query(vector, max(settings.top_k * 4, 32))
    if not pool:
        return Retrieval([], None)
    best = pool[0].score
    nearest = tuple(pool[:3])
    if best < settings.min_score:
        return Retrieval([], best, nearest)

    keyword_ids: list[str] = []
    if settings.keyword_top_n > 0:
        hits = _keyword_index.search(store.keyword_rows(), question, settings.keyword_top_n)
        keyword_ids = [cid for cid, _ in hits]

    by_id = {c.id: c for c in pool}
    missing = [cid for cid in keyword_ids if cid not in by_id]
    for c in store.get_scored(missing, vector):
        by_id[c.id] = c

    vector_rank = [c.id for c in pool]
    fused = rrf([vector_rank, keyword_ids], settings.rrf_k)
    position = {cid: i for i, cid in enumerate(vector_rank)}
    order = sorted(fused, key=lambda cid: (-fused[cid], position.get(cid, len(position))))
    rescued = set(keyword_ids)
    kept = [
        by_id[cid]
        for cid in order
        if cid in by_id and (by_id[cid].score >= settings.min_score or cid in rescued)
    ]
    out = kept[: settings.top_k]
    if pool[0] not in out:  # keyword hits outranked it; never drop the gate chunk
        out = [*out[: settings.top_k - 1], pool[0]]
    return Retrieval(out, best, nearest)


def retrieve(
    question: str, store: VectorStore, embedder: Embedder, settings: Settings
) -> list[StoredChunk]:
    """Chunks for the prompt, best first; empty if nothing is relevant."""
    return search(question, store, embedder, settings).chunks
