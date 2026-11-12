"""Text embeddings (local sentence-transformers model)."""

import threading
from typing import Protocol


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str):
        # Imported lazily: loading torch is slow and tests don't need it.
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(
            texts, normalize_embeddings=True, batch_size=16, show_progress_bar=False
        )
        return vectors.tolist()


class FairLock:
    """First come, first served. A plain `threading.Lock` lets the thread that just
    released it take it straight back, so a long upsert could starve a waiting question."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._next = 0  # next ticket to hand out
        self._serving = 0  # ticket allowed to hold the lock

    def __enter__(self) -> None:
        with self._cond:
            ticket = self._next
            self._next += 1
            while self._serving != ticket:
                self._cond.wait()

    def __exit__(self, *exc: object) -> None:
        with self._cond:
            self._serving += 1
            self._cond.notify_all()


EMBED_BATCH = 16  # same as the model's own encode batch size


class LockedEmbedder:
    """Serialises use of one model instance across request threads, one small batch at a
    time: a question can run between the batches of a big upsert instead of waiting for
    all of it."""

    def __init__(self, inner: Embedder, batch_size: int = EMBED_BATCH):
        self._inner = inner
        self._batch = batch_size
        self._lock = FairLock()

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self._batch):
            with self._lock:
                out.extend(self._inner.embed(texts[i : i + self._batch]))
        return out
