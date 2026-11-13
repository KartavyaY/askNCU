"""Record types that cross service boundaries."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    text: str
    source_type: str  # "pdf", "docx", "faq"
    source: str  # file path relative to the sources folder
    title: str
    page: int | None
    content_hash: str
    extraction: str = "text"  # "text", "ocr" (image, verbatim), "ocr-paraphrase"

    def metadata(self) -> dict[str, str | int]:
        """Metadata stored next to the vector in Chroma (no None values allowed)."""
        meta: dict[str, str | int] = {
            "doc_id": self.doc_id,
            "source_type": self.source_type,
            "source": self.source,
            "title": self.title,
            "content_hash": self.content_hash,
            "extraction": self.extraction,
        }
        if self.page is not None:
            meta["page"] = self.page
        return meta


@dataclass(frozen=True)
class StoredChunk:
    id: str
    text: str
    title: str
    source: str
    source_type: str
    page: int | None
    score: float  # cosine similarity, higher is more relevant
    doc_id: str = ""  # the document the chunk belongs to ("" if unknown, e.g. old result files)


@dataclass
class DocSummary:
    doc_id: str
    source: str
    source_type: str
    title: str  # for FAQ sheets, a question; callers use the file's title instead
    chunks: int
    indexed_at: str | None  # ISO time the newest chunk changed; None if indexed before tracking


@dataclass(frozen=True)
class Retrieval:
    chunks: list[StoredChunk]  # what goes to the prompt, best first
    best_score: float | None  # best vector similarity (the gate); None if the index is empty
    nearest: tuple[StoredChunk, ...] = ()  # top vector candidates, for eval diagnostics
