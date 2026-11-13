"""Index every document in the sources folder, skipping unchanged chunks."""

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from askncu_core.clients.llm import LLMClient
from askncu_core.clients.search import SearchClient
from askncu_core.errors import LLMBusyError, ServiceError
from documents_service import clients
from documents_service.chunking import chunk_pages, faq_chunks
from documents_service.library import FILE_TYPES, load_titles, source_files, source_key
from documents_service.loaders import load_docx, load_faq_sheet, load_pdf
from documents_service.models import Chunk, doc_id_for
from documents_service.ocr import OCRResult, PageOCR
from documents_service.settings import Settings, get_settings

log = logging.getLogger(__name__)

OCR = Callable[[bytes], OCRResult]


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
    title: str,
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
        title=title,
        source=source,
        source_type=source_type,
        pages=pages,
        max_chars=settings.chunk_chars,
        overlap_chars=settings.chunk_overlap_chars,
    )


class LazyPageOCR(PageOCR):
    """`PageOCR` that asks the llm service which model reads images on its first page,
    once per run (the model is part of the cache key).

    - Service unreachable: raises LLMBusyError from that page, so only that PDF keeps its
      previous version; other documents still index.
    - No Gemini model on the service: also LLMBusyError (with a hint), so the PDF keeps its
      previous version instead of silently losing its OCR'd pages."""

    def __init__(
        self,
        settings: Settings,
        client: LLMClient,
        on_outcome: Callable[[str], None] | None = None,
    ):
        super().__init__(
            settings.ocr_cache_dir,
            "",
            client.transcribe,
            min_interval_s=settings.ocr_min_interval_s,
            on_outcome=on_outcome,
        )
        self._client = client
        self._url = settings.llm_url
        self._resolved = False

    def _resolve(self) -> None:
        try:
            info = self._client.info()
        except ServiceError as exc:
            self._on_outcome("busy")
            raise LLMBusyError(
                f"LLM service unreachable at {self._url}; PDF OCR needs it "
                "- start it or set DOCUMENTS_PDF_OCR=false"
            ) from exc
        model = info.get("ocr_model")
        if model:
            self.model = str(model)
        else:
            # Skipping OCR here would drop pages read earlier from the next version.
            self._on_outcome("busy")
            raise LLMBusyError(
                "the LLM service has no Gemini model configured; set "
                "GEMINI_API_KEY/GEMINI_MODEL for it, or DOCUMENTS_PDF_OCR=false"
            )
        self._resolved = True

    def __call__(self, png: bytes) -> OCRResult:
        if not self._resolved:
            self._resolve()
        return super().__call__(png)


def default_ocr(
    settings: Settings,
    llm: LLMClient | None = None,
    on_outcome: Callable[[str], None] | None = None,
) -> OCR | None:
    if not settings.pdf_ocr:
        return None
    return LazyPageOCR(settings, llm or clients.get_ocr_llm_client(settings), on_outcome)


def _count_ocr(ocr: OCR | None, report: IngestReport) -> None:
    report.ocr_pages_new = getattr(ocr, "pages_new", 0)
    report.ocr_pages_cached = getattr(ocr, "pages_cached", 0)
    report.ocr_requests = getattr(ocr, "requests", 0)


UPSERT_BATCH = 64  # chunks per PUT to the search service (it has per-request size caps)


class SyncFailed(Exception):
    """The search service failed while one document was being synced.
    `partial`: some of its chunks were already written, so the index may be half-updated."""

    def __init__(self, cause: ServiceError, partial: bool):
        super().__init__(str(cause))
        self.cause = cause
        self.partial = partial


def _sync_document(
    doc_id: str, chunks: list[Chunk], store: SearchClient, report: IngestReport
) -> None:
    """Make the index match `chunks` for one document. The search service embeds only
    what is sent, so unchanged chunks are skipped here; changed ones go in batches, then
    stale ids are deleted."""
    written = False
    try:
        existing = store.hashes_for_doc(doc_id)
        new_ids = {c.id for c in chunks}
        changed = [c for c in chunks if existing.get(c.id) != c.content_hash]
        for i in range(0, len(changed), UPSERT_BATCH):
            store.upsert(changed[i : i + UPSERT_BATCH])
            written = True
        stale = [cid for cid in existing if cid not in new_ids]
        store.delete_ids(stale)
    except ServiceError as exc:
        raise SyncFailed(exc, partial=written) from exc
    report.documents += 1
    report.added += sum(1 for c in changed if c.id not in existing)
    report.updated += sum(1 for c in changed if c.id in existing)
    report.unchanged += len(chunks) - len(changed)
    report.removed += len(stale)


def _search_down(exc: ServiceError) -> str:
    return f"search service unavailable ({exc.kind})"


def ingest(
    sources_dir: Path | None = None,
    store: SearchClient | None = None,
    settings: Settings | None = None,
    ocr: OCR | None = None,
    on_ocr_outcome: Callable[[str], None] | None = None,
) -> IngestReport:
    """`ocr` reads PDF pages without a text layer; by default a cached Gemini
    reader when DOCUMENTS_PDF_OCR is on and Gemini is configured (tests pass a fake)."""
    settings = settings or get_settings()
    sources_dir = sources_dir or settings.sources_dir
    store = store or clients.get_search_client(settings)
    if ocr is None:
        ocr = default_ocr(settings, on_outcome=on_ocr_outcome)

    report = IngestReport()
    if not sources_dir.is_dir():
        # Never treat a missing/unmounted folder as "all documents deleted".
        report.errors.append(f"sources folder not found: {sources_dir}; index left unchanged")
        return report

    seen_docs: set[str] = set()

    files = source_files(sources_dir)
    titles = load_titles(sources_dir)  # display names of uploaded files
    for path in files:
        source = source_key(sources_dir, path)
        doc_id = doc_id_for(source)
        # Mark the document as present *before* loading, so a file that fails to
        # load (half-copied, locked) keeps its old chunks instead of being swept.
        seen_docs.add(doc_id)
        try:
            title = titles.get(source) or path.stem
            chunks = _file_chunks(
                path, source, doc_id, title, settings, ocr, report.warnings.append
            )
            if not chunks:
                # e.g. a header-only sheet or an empty/scanned document; don't
                # let a half-saved file wipe the version that's already indexed.
                raise ValueError("no text or FAQ rows found")
        except Exception as exc:  # one bad file must not stop the whole run
            if isinstance(exc, ValueError):  # expected problems: no stack trace
                log.warning("Failed to load %s: %s", path, exc)
            else:
                log.exception("Failed to load %s", path)
            try:
                indexed = bool(store.hashes_for_doc(doc_id))
                kept = (
                    "previous version kept in the index"
                    if indexed
                    else "not indexed yet; will retry on the next run"
                )
            except ServiceError:
                kept = "index left unchanged; will retry on the next run"
            report.errors.append(f"{path.name}: {exc}; {kept}")
            continue
        try:
            _sync_document(doc_id, chunks, store, report)
        except SyncFailed as exc:
            log.warning("Search service failed while indexing %s: %s", path, exc)
            outcome = (
                "the index may be partly updated for this document; the next re-index finishes it"
                if exc.partial
                else "previous version kept, will retry next run"
            )
            report.errors.append(f"{path.name}: {_search_down(exc.cause)}; {outcome}")

    # --- sweep documents that no longer exist
    try:
        indexed_count = store.count() if not files else 0
    except ServiceError as exc:
        _count_ocr(ocr, report)
        report.errors.append(f"{_search_down(exc)}; deleted documents not swept, index left as is")
        return report
    if not files and indexed_count > 0:
        _count_ocr(ocr, report)
        report.errors.append(
            f"no documents found in {sources_dir}; index left unchanged (delete documents "
            "from the admin panel instead)"
        )
        return report

    _count_ocr(ocr, report)
    try:
        for doc_id in store.doc_ids() - seen_docs:
            report.removed += len(store.hashes_for_doc(doc_id))
            store.delete_doc(doc_id)
    except ServiceError as exc:
        report.errors.append(f"{_search_down(exc)}; some deleted documents were not removed")

    return report
