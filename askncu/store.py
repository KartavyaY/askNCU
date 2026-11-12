"""Chroma vector store: the single place that reads and writes the index."""

import re
from dataclasses import dataclass
from datetime import UTC, datetime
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


@dataclass
class DocSummary:
    doc_id: str
    source: str
    source_type: str
    title: str  # for FAQ sheets, a question; callers use the file's title instead
    chunks: int
    indexed_at: str | None  # ISO time the newest chunk changed; None if indexed before tracking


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

    def documents(self) -> dict[str, "DocSummary"]:
        """doc_id -> summary of every indexed document."""
        got = self._col.get(include=["metadatas"])
        out: dict[str, DocSummary] = {}
        for m in got["metadatas"]:
            d = out.get(m["doc_id"])
            indexed_at = m.get("indexed_at")
            if d is None:
                out[m["doc_id"]] = DocSummary(
                    doc_id=m["doc_id"],
                    source=m["source"],
                    source_type=m["source_type"],
                    title=m["title"],
                    chunks=1,
                    indexed_at=indexed_at,
                )
                continue
            d.chunks += 1
            if indexed_at and (d.indexed_at is None or indexed_at > d.indexed_at):
                d.indexed_at = indexed_at
            if m["source_type"] != "faq":
                d.title = m["title"]  # FAQ chunks are titled by their question
        return out

    def doc_ids(self) -> set[str]:
        got = self._col.get(include=["metadatas"])
        return {m["doc_id"] for m in got["metadatas"]}

    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if not chunks:
            return
        now = datetime.now(UTC).isoformat(timespec="seconds")
        self._col.upsert(
            ids=[c.id for c in chunks],
            documents=[c.text for c in chunks],
            # indexed_at: when this chunk's text last changed (shown in the admin panel)
            metadatas=[{**c.metadata(), "indexed_at": now} for c in chunks],
            embeddings=embeddings,
        )

    def delete_ids(self, ids: list[str]) -> None:
        if ids:
            self._col.delete(ids=ids)

    def delete_doc(self, doc_id: str) -> None:
        self._col.delete(where={"doc_id": doc_id})

    def keyword_rows(self) -> list[tuple[str, str, str]]:
        """(id, content_hash, text) of every chunk, for the keyword index."""
        got = self._col.get(include=["documents", "metadatas"])
        return [
            (i, m["content_hash"], d)
            for i, d, m in zip(got["ids"], got["documents"], got["metadatas"], strict=True)
        ]

    def get_scored(self, ids: list[str], embedding: list[float]) -> list[StoredChunk]:
        """Chunks by id, scored by cosine similarity to `embedding` (same scale
        as `query`), in the order of `ids`."""
        if not ids:
            return []
        got = self._col.get(ids=ids, include=["documents", "metadatas", "embeddings"])
        q = _unit(embedding)
        by_id = {
            cid: StoredChunk(
                id=cid,
                text=text,
                title=meta["title"],
                source=meta["source"],
                source_type=meta["source_type"],
                page=meta.get("page"),
                score=float(sum(a * b for a, b in zip(q, _unit(list(vec)), strict=True))),
            )
            for cid, text, meta, vec in zip(
                got["ids"], got["documents"], got["metadatas"], got["embeddings"], strict=True
            )
        }
        return [by_id[i] for i in ids if i in by_id]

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


def _unit(v: list[float]) -> list[float]:
    norm = sum(x * x for x in v) ** 0.5
    return [x / norm for x in v] if norm else v


@lru_cache
def get_store() -> VectorStore:
    s = get_settings()
    return VectorStore(s.chroma_dir, s.embedding_model)
