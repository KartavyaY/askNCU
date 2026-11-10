"""Chroma vector store: the single place that reads and writes the index."""

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings

from askncu.config import get_settings
from askncu.ingest.models import Chunk

COLLECTION_PREFIX = "askncu"


def collection_name(embedding_model: str) -> str:
    """One collection per embedding model: vectors from different models must
    never be mixed, so changing EMBEDDING_MODEL starts a fresh (empty) index."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", embedding_model).strip("-").lower()
    return f"{COLLECTION_PREFIX}-{slug}"[:63]


@dataclass(frozen=True)
class StoredChunk:
    id: str
    text: str
    title: str
    source: str
    source_type: str
    page: int | None
    score: float  # cosine similarity, higher is more relevant


class VectorStore:
    def __init__(self, path: Path, embedding_model: str):
        path.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(
            path=str(path), settings=ChromaSettings(anonymized_telemetry=False)
        )
        self._col = client.get_or_create_collection(
            collection_name(embedding_model), metadata={"hnsw:space": "cosine"}
        )

    def count(self) -> int:
        return self._col.count()

    def hashes_for_doc(self, doc_id: str) -> dict[str, str]:
        """Chunk id -> content hash for every chunk of a document."""
        got = self._col.get(where={"doc_id": doc_id}, include=["metadatas"])
        return {i: m["content_hash"] for i, m in zip(got["ids"], got["metadatas"], strict=True)}

    def doc_ids(self) -> set[str]:
        got = self._col.get(include=["metadatas"])
        return {m["doc_id"] for m in got["metadatas"]}

    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if not chunks:
            return
        self._col.upsert(
            ids=[c.id for c in chunks],
            documents=[c.text for c in chunks],
            metadatas=[c.metadata() for c in chunks],
            embeddings=embeddings,
        )

    def delete_ids(self, ids: list[str]) -> None:
        if ids:
            self._col.delete(ids=ids)

    def delete_doc(self, doc_id: str) -> None:
        self._col.delete(where={"doc_id": doc_id})

    def query(self, embedding: list[float], k: int) -> list[StoredChunk]:
        if self._col.count() == 0:
            return []
        res = self._col.query(
            query_embeddings=[embedding],
            n_results=min(k, self._col.count()),
            include=["documents", "metadatas", "distances"],
        )
        out: list[StoredChunk] = []
        for cid, text, meta, dist in zip(
            res["ids"][0],
            res["documents"][0],
            res["metadatas"][0],
            res["distances"][0],
            strict=True,
        ):
            out.append(
                StoredChunk(
                    id=cid,
                    text=text,
                    title=meta["title"],
                    source=meta["source"],
                    source_type=meta["source_type"],
                    page=meta.get("page"),
                    score=1.0 - dist,
                )
            )
        return out


@lru_cache
def get_store() -> VectorStore:
    s = get_settings()
    return VectorStore(s.chroma_dir, s.embedding_model)
