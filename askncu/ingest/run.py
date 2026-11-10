"""Index everything under the sources folder, skipping unchanged chunks."""

import logging
from dataclasses import dataclass, field
from pathlib import Path

from askncu.config import Settings, get_settings
from askncu.ingest.chunking import chunk_pages
from askncu.ingest.embed import Embedder, get_embedder
from askncu.ingest.loaders import load_pdf
from askncu.ingest.models import Chunk, doc_id_for
from askncu.store import VectorStore, get_store

log = logging.getLogger(__name__)

LOADERS = {".pdf": ("pdf", load_pdf)}


@dataclass
class IngestReport:
    documents: int = 0
    added: int = 0
    updated: int = 0
    unchanged: int = 0
    removed: int = 0
    errors: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        line = (
            f"{self.documents} documents: {self.added} chunks added, {self.updated} updated, "
            f"{self.unchanged} unchanged, {self.removed} removed"
        )
        if self.errors:
            line += f", {len(self.errors)} errors"
        return line


def _chunks_for_file(path: Path, sources_dir: Path, settings: Settings) -> tuple[str, list[Chunk]]:
    source_type, loader = LOADERS[path.suffix.lower()]
    source = path.relative_to(sources_dir).as_posix()
    doc_id = doc_id_for(source)
    chunks = chunk_pages(
        doc_id=doc_id,
        title=path.stem,
        source=source,
        source_type=source_type,
        pages=loader(path),
        max_chars=settings.chunk_chars,
        overlap_chars=settings.chunk_overlap_chars,
    )
    return doc_id, chunks


def ingest(
    sources_dir: Path | None = None,
    store: VectorStore | None = None,
    embedder: Embedder | None = None,
    settings: Settings | None = None,
) -> IngestReport:
    settings = settings or get_settings()
    sources_dir = sources_dir or settings.sources_dir
    store = store or get_store()
    embedder = embedder or get_embedder()

    report = IngestReport()
    if not sources_dir.is_dir():
        # Never treat a missing/unmounted folder as "all documents deleted".
        report.errors.append(f"sources folder not found: {sources_dir}; index left unchanged")
        return report

    seen_docs: set[str] = set()
    files = sorted(p for p in sources_dir.rglob("*") if p.is_file() and p.suffix.lower() in LOADERS)

    for path in files:
        # Mark the document as present *before* loading, so a file that fails to
        # load (half-copied, locked) keeps its old chunks instead of being swept.
        seen_docs.add(doc_id_for(path.relative_to(sources_dir).as_posix()))
        try:
            doc_id, chunks = _chunks_for_file(path, sources_dir, settings)
        except Exception as exc:  # one bad file must not stop the whole run
            log.exception("Failed to load %s", path)
            report.errors.append(f"{path.name}: {exc}; previous version kept in the index")
            continue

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

    if not files and store.count() > 0:
        report.errors.append(
            f"no documents found in {sources_dir}; index left unchanged (delete documents "
            "from the admin panel instead)"
        )
        return report

    for doc_id in store.doc_ids() - seen_docs:
        report.removed += len(store.hashes_for_doc(doc_id))
        store.delete_doc(doc_id)

    return report
