"""Shared record types for ingestion."""

import hashlib
from dataclasses import dataclass


@dataclass(frozen=True)
class PageText:
    """Text of one page (or one logical section) of a source document."""

    page: int | None  # 1-based page number; None for sources without pages
    text: str


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    text: str
    source_type: str  # "pdf", "docx", "web", "faq"
    source: str  # relative file path or URL
    title: str
    page: int | None
    content_hash: str

    def metadata(self) -> dict[str, str | int]:
        """Metadata stored next to the vector in Chroma (no None values allowed)."""
        meta: dict[str, str | int] = {
            "doc_id": self.doc_id,
            "source_type": self.source_type,
            "source": self.source,
            "title": self.title,
            "content_hash": self.content_hash,
        }
        if self.page is not None:
            meta["page"] = self.page
        return meta


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def doc_id_for(source: str) -> str:
    """Stable ID for a document, derived from its relative path or URL."""
    return hashlib.sha1(source.encode("utf-8")).hexdigest()[:12]
