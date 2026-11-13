"""The sources folder: which files get indexed, their display titles, and uploads.

Uploaded files are saved under a generated name (e.g. `3f9a0c1b2d4e5f60.pdf`), never
the name the browser sent. The original name, cleaned up, is kept as the document's
display title in `.titles.json` inside the sources folder (ingestion skips dot-files).
Files copied into the folder by hand have no entry and are titled by their file name.
"""

import hashlib
import json
import logging
import os
import re
import secrets
import threading
import time
import unicodedata
from pathlib import Path

from documents_service.models import doc_id_for

log = logging.getLogger(__name__)

# File extension -> source type. Spreadsheets are always FAQ sheets.
FILE_TYPES = {".pdf": "pdf", ".docx": "docx", ".csv": "faq", ".xlsx": "faq"}

TITLES_FILE = ".titles.json"
MAX_TITLE_CHARS = 120
TEMP_PREFIXES = (".upload-", ".titles-")
STALE_TEMP_S = 3600

_titles_lock = threading.Lock()


def source_files(sources_dir: Path) -> list[Path]:
    """Every file ingestion should index, sorted."""
    return sorted(
        p
        for p in sources_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in FILE_TYPES
        # Office lock files (~$faq.xlsx), macOS metadata (._x.pdf, .DS_Store) and
        # uploads still being written (.upload-*) are skipped.
        and not p.name.startswith(("~$", "."))
    )


def source_key(sources_dir: Path, path: Path) -> str:
    return path.relative_to(sources_dir).as_posix()


def find_file(sources_dir: Path, doc_id: str) -> Path | None:
    """The file for a document id, looked up by scanning the folder (never a client path)."""
    for path in source_files(sources_dir):
        if doc_id_for(source_key(sources_dir, path)) == doc_id:
            return path
    return None


# ---------- titles ----------


def load_titles(sources_dir: Path) -> dict[str, str]:
    """source key -> display title. A missing or broken file means no titles."""
    path = sources_dir / TITLES_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        log.warning("Ignoring unreadable %s", path)
        return {}
    if not isinstance(data, dict):
        return {}
    return {k: v for k, v in data.items() if isinstance(k, str) and isinstance(v, str)}


def title_for(sources_dir: Path, path: Path, titles: dict[str, str] | None = None) -> str:
    titles = load_titles(sources_dir) if titles is None else titles
    return titles.get(source_key(sources_dir, path)) or path.stem


def _write_titles(sources_dir: Path, titles: dict[str, str]) -> None:
    tmp = sources_dir / f".titles-{secrets.token_hex(4)}.tmp"
    tmp.write_text(json.dumps(titles, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, sources_dir / TITLES_FILE)


def _update_titles(sources_dir: Path, key: str, title: str | None) -> None:
    with _titles_lock:
        titles = load_titles(sources_dir)
        if title is None:
            if titles.pop(key, None) is None:
                return
        else:
            titles[key] = title
        _write_titles(sources_dir, titles)


def clean_title(filename: str) -> str:
    """A display title from a browser-supplied file name: no path, no control characters."""
    name = re.split(r"[\\/]", filename)[-1]
    stem = name.rsplit(".", 1)[0] if "." in name else name
    stem = unicodedata.normalize("NFC", stem)
    # Control characters (newlines, tabs) become spaces; invisible ones (e.g. RTL overrides) go.
    stem = "".join(
        " " if unicodedata.category(ch) == "Cc" else ch
        for ch in stem
        if unicodedata.category(ch) == "Cc" or unicodedata.category(ch)[0] != "C"
    )
    stem = " ".join(stem.split())[:MAX_TITLE_CHARS].strip()
    return stem or "Untitled document"


# ---------- uploads ----------


class UploadError(ValueError):
    """The upload was rejected; the message is safe to show the admin."""


def check_content(ext: str, head: bytes) -> None:
    """Reject files whose first bytes don't match their extension."""
    if ext == ".pdf" and not head.startswith(b"%PDF-"):
        raise UploadError("This file doesn't look like a PDF.")
    if ext in (".docx", ".xlsx") and not head.startswith(b"PK\x03\x04"):
        raise UploadError(f"This file doesn't look like a {ext[1:].upper()} file.")
    if ext == ".csv" and b"\x00" in head:
        # Only NUL bytes are checked: CSVs saved by Excel may be cp1252, not UTF-8.
        raise UploadError("This file doesn't look like a CSV text file.")


def upload_extension(filename: str) -> str:
    ext = Path(re.split(r"[\\/]", filename)[-1]).suffix.lower()
    if ext not in FILE_TYPES:
        allowed = ", ".join(sorted(e[1:].upper() for e in FILE_TYPES))
        raise UploadError(f"Only {allowed} files can be uploaded.")
    return ext


def remove_stale_temp_files(sources_dir: Path, now: float | None = None) -> None:
    """Delete temp files left behind by a crash mid-upload (older than an hour)."""
    now = time.time() if now is None else now
    for p in sources_dir.glob(".*"):
        try:
            if p.name.startswith(TEMP_PREFIXES) and now - p.stat().st_mtime > STALE_TEMP_S:
                p.unlink()
        except OSError:
            pass


def new_upload_path(sources_dir: Path, filename: str) -> tuple[Path, Path]:
    """(temporary path, final path) for an upload, both under generated names.
    The sources folder must already exist."""
    ext = upload_extension(filename)
    while True:
        final = sources_dir / f"{secrets.token_hex(8)}{ext}"
        if not final.exists():
            break
    tmp = sources_dir / f".upload-{final.name}"
    return tmp, final


def publish_upload(sources_dir: Path, tmp: Path, final: Path, title: str) -> str:
    """Make a fully written upload visible to ingestion. Returns its document id."""
    key = source_key(sources_dir, final)
    _update_titles(sources_dir, key, title)  # title first, so the first index uses it
    try:
        os.replace(tmp, final)
    except OSError:
        _update_titles(sources_dir, key, None)
        raise
    return doc_id_for(key)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def find_duplicate(sources_dir: Path, path: Path) -> Path | None:
    """An existing source file with exactly the same bytes as `path`, if any."""
    size = path.stat().st_size
    digest = None
    for other in source_files(sources_dir):
        try:
            if other.stat().st_size != size:
                continue
            digest = digest or file_sha256(path)
            if file_sha256(other) == digest:
                return other
        except OSError:
            continue
    return None


def delete_file(sources_dir: Path, path: Path) -> None:
    key = source_key(sources_dir, path)
    path.unlink(missing_ok=True)
    _update_titles(sources_dir, key, None)
