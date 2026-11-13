"""Shared record types for ingestion. `Chunk` now lives in askncu_core (re-exported here)."""

import hashlib
from dataclasses import dataclass

from askncu_core.schemas import Chunk


@dataclass(frozen=True)
class PageText:
    """Text of one page (or one logical section) of a source document."""

    page: int | None  # 1-based page number; None for sources without pages
    text: str
    key: str | None = None  # stable section key for page-less sources (e.g. heading hash)
    extraction: str = "text"  # "text", "ocr" (image, verbatim), "ocr-paraphrase"


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def doc_id_for(source: str) -> str:
    """Stable ID for a document, derived from its path relative to the sources folder."""
    return hashlib.sha1(source.encode("utf-8")).hexdigest()[:12]


__all__ = ["Chunk", "PageText", "doc_id_for", "sha256"]
