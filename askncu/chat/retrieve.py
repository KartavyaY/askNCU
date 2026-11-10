"""Find the chunks most relevant to a question."""

from askncu.config import Settings, get_settings
from askncu.ingest.embed import Embedder, get_embedder
from askncu.store import StoredChunk, VectorStore, get_store


def retrieve(
    question: str,
    store: VectorStore | None = None,
    embedder: Embedder | None = None,
    settings: Settings | None = None,
) -> list[StoredChunk]:
    """Top-k chunks whose similarity is at least `min_score`, best first."""
    settings = settings or get_settings()
    store = store or get_store()
    embedder = embedder or get_embedder()

    [vector] = embedder.embed([question])
    hits = store.query(vector, settings.top_k)
    return [h for h in hits if h.score >= settings.min_score]
