"""Shared record types for ingestion."""

import hashlib
from dataclasses import dataclass


@dataclass(frozen=True)
class PageText:
    """Text of one page (or one logical section) of a source document."""

    page: int | None  # 1-based page number; None for sources without pages
    text: str
    key: str | None = None  # stable section key for page-less sources (e.g. heading hash)
    extraction: str = "text"  # "text", "ocr" (image, verbatim), "ocr-paraphrase"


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
    extraction: str = "text"  # see PageText.extraction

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


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def doc_id_for(source: str) -> str:
    """Stable ID for a document, derived from its path relative to the sources folder."""
    return hashlib.sha1(source.encode("utf-8")).hexdigest()[:12]
