"""Index every document in the sources folder, skipping unchanged chunks."""

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from askncu.chat import llm
from askncu.config import Settings, get_settings
from askncu.ingest.chunking import chunk_pages, faq_chunks
from askncu.ingest.embed import Embedder, get_embedder
from askncu.ingest.loaders import load_docx, load_faq_sheet, load_pdf
from askncu.ingest.models import Chunk, doc_id_for
from askncu.ingest.ocr import OCRResult, PageOCR
from askncu.store import VectorStore, get_store

log = logging.getLogger(__name__)

OCR = Callable[[bytes], OCRResult]

# File extension -> source type. Spreadsheets are always FAQ sheets.
FILE_TYPES = {".pdf": "pdf", ".docx": "docx", ".csv": "faq", ".xlsx": "faq"}


@dataclass
class IngestReport:
    documents: int = 0
    added: int = 0
    updated: int = 0
    unchanged: int = 0
    removed: int = 0
    ocr_pages_new: int = 0  # PDF pages read by Gemini vision this run
    ocr_pages_cached: int = 0  # PDF pages read from the OCR cache
    ocr_requests: int = 0  # Gemini requests (a recitation fallback counts twice)
    errors: list[str] = field(default_factory=list)  # whole document not (re)indexed
    warnings: list[str] = field(default_factory=list)  # indexed, but something was skipped

    def __str__(self) -> str:
        line = (
            f"{self.documents} documents: {self.added} chunks added, {self.updated} updated, "
            f"{self.unchanged} unchanged, {self.removed} removed"
        )
        if self.ocr_pages_new or self.ocr_pages_cached:
            line += (
                f"; {self.ocr_pages_new + self.ocr_pages_cached} pages read from images "
                f"({self.ocr_pages_new} new, {self.ocr_pages_cached} cached, "
                f"{self.ocr_requests} Gemini requests)"
            )
        if self.errors:
            line += f", {len(self.errors)} errors"
        if self.warnings:
            line += f", {len(self.warnings)} warnings"
        return line


def _file_chunks(
    path: Path,
    source: str,
    doc_id: str,
    settings: Settings,
    ocr: OCR | None,
    warn: Callable[[str], None],
) -> list[Chunk]:
    source_type = FILE_TYPES[path.suffix.lower()]
    if source_type == "faq":
        return faq_chunks(doc_id=doc_id, source=source, pairs=load_faq_sheet(path))
    if source_type == "pdf":
        pages = load_pdf(path, ocr=ocr, ocr_dpi=settings.ocr_dpi, warn=warn)
    else:
        pages = load_docx(path)
    return chunk_pages(
        doc_id=doc_id,
        title=path.stem,
        source=source,
        source_type=source_type,
        pages=pages,
        max_chars=settings.chunk_chars,
        overlap_chars=settings.chunk_overlap_chars,
    )


def _default_ocr(settings: Settings) -> OCR | None:
    if not settings.pdf_ocr:
        return None
    if "gemini" not in llm.provider_order(settings):
        log.warning("PDF_OCR is on but Gemini isn't configured; image-only pages are skipped")
        return None
    return PageOCR(
        settings.ocr_cache_dir,
        settings.gemini_model,
        lambda png, prompt: llm.transcribe_image(png, prompt, settings),
        min_interval_s=settings.ocr_min_interval_s,
    )


def _count_ocr(ocr: OCR | None, report: IngestReport) -> None:
    report.ocr_pages_new = getattr(ocr, "pages_new", 0)
    report.ocr_pages_cached = getattr(ocr, "pages_cached", 0)
    report.ocr_requests = getattr(ocr, "requests", 0)


def _sync_document(
    doc_id: str, chunks: list[Chunk], store: VectorStore, embedder: Embedder, report: IngestReport
) -> None:
    """Make the index match `chunks` for one document, embedding only changes."""
    report.documents += 1
    existing = store.hashes_for_doc(doc_id)
    new_ids = {c.id for c in chunks}

    changed = [c for c in chunks if existing.get(c.id) != c.content_hash]
    report.added += sum(1 for c in changed if c.id not in existing)
    report.updated += sum(1 for c in changed if c.id in existing)
    report.unchanged += len(chunks) - len(changed)

    if changed:
        store.upsert(changed, embedder.embed([c.text for c in changed]))
    stale = [cid for cid in existing if cid not in new_ids]
    store.delete_ids(stale)
    report.removed += len(stale)


def ingest(
    sources_dir: Path | None = None,
    store: VectorStore | None = None,
    embedder: Embedder | None = None,
    settings: Settings | None = None,
    ocr: OCR | None = None,
) -> IngestReport:
    """`ocr` reads PDF pages without a text layer; by default a cached Gemini
    reader when PDF_OCR is on and Gemini is configured (tests pass a fake)."""
    settings = settings or get_settings()
    sources_dir = sources_dir or settings.sources_dir
    store = store or get_store()
    embedder = embedder or get_embedder()
    if ocr is None:
        ocr = _default_ocr(settings)

    report = IngestReport()
    if not sources_dir.is_dir():
        # Never treat a missing/unmounted folder as "all documents deleted".
        report.errors.append(f"sources folder not found: {sources_dir}; index left unchanged")
        return report

    seen_docs: set[str] = set()

    files = sorted(
        p
        for p in sources_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in FILE_TYPES
        # Office lock files (~$faq.xlsx) and macOS metadata (._x.pdf, .DS_Store)
        and not p.name.startswith(("~$", "."))
    )
    for path in files:
        source = path.relative_to(sources_dir).as_posix()
        doc_id = doc_id_for(source)
        # Mark the document as present *before* loading, so a file that fails to
        # load (half-copied, locked) keeps its old chunks instead of being swept.
        seen_docs.add(doc_id)
        try:
            chunks = _file_chunks(path, source, doc_id, settings, ocr, report.warnings.append)
            if not chunks:
                # e.g. a header-only sheet or an empty/scanned document; don't
                # let a half-saved file wipe the version that's already indexed.
                raise ValueError("no text or FAQ rows found")
        except Exception as exc:  # one bad file must not stop the whole run
            if isinstance(exc, ValueError):  # expected problems: no stack trace
                log.warning("Failed to load %s: %s", path, exc)
            else:
                log.exception("Failed to load %s", path)
            kept = (
                "previous version kept in the index"
                if store.hashes_for_doc(doc_id)
                else "not indexed yet; will retry on the next run"
            )
            report.errors.append(f"{path.name}: {exc}; {kept}")
            continue
        _sync_document(doc_id, chunks, store, embedder, report)

    # --- sweep documents that no longer exist
    if not files and store.count() > 0:
        _count_ocr(ocr, report)
        report.errors.append(
            f"no documents found in {sources_dir}; index left unchanged (delete documents "
            "from the admin panel instead)"
        )
        return report

    _count_ocr(ocr, report)
    for doc_id in store.doc_ids() - seen_docs:
        report.removed += len(store.hashes_for_doc(doc_id))
        store.delete_doc(doc_id)

    return report
