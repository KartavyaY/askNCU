"""Headers for serving a source document back to a reader (the chat page's source chips).

The file is whatever an admin uploaded, so it is treated as untrusted: the content type is
fixed by extension (never sniffed), only PDFs are shown inline, everything else is a
download. Nothing here takes a path from a client."""

import re
import unicodedata
from pathlib import Path
from urllib.parse import quote

MEDIA_TYPES = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".csv": "text/csv; charset=utf-8",  # charset only for text; binary types have none
}

NOT_AVAILABLE = "This document is no longer available."


def _clean(name: str) -> str:
    """No control or invisible characters, no path separators, quotes or backslashes."""
    out = []
    for ch in unicodedata.normalize("NFC", name):
        if unicodedata.category(ch)[0] == "C":
            out.append(" ")
        elif ch in '\\/"':
            out.append("_")
        else:
            out.append(ch)
    return " ".join("".join(out).split()).strip(" .") or "document"


def download_name(title: str, suffix: str) -> str:
    return f"{_clean(title)}{suffix.lower()}"


def content_disposition(title: str, path: Path) -> str:
    """`inline` for a PDF, `attachment` otherwise. The name is the display title plus the
    file's real extension: an ASCII-only `filename=` for old clients, and the exact name as
    RFC 5987 `filename*` (percent-encoded, so no quote, CR, LF or `;` can escape the header)."""
    name = download_name(title, path.suffix)
    ascii_name = re.sub(r"[^A-Za-z0-9._ -]", "_", name)
    kind = "inline" if path.suffix.lower() == ".pdf" else "attachment"
    return f"{kind}; filename=\"{ascii_name}\"; filename*=UTF-8''{quote(name, safe='')}"


def file_headers(title: str, path: Path) -> dict[str, str]:
    """Response headers for a document file.

    - `nosniff` plus the fixed type: a browser must not guess "html" from the bytes.
    - `Content-Security-Policy: sandbox` on every download (a fallback if it is ever opened
      anyway: no scripts, unique origin). Not on PDFs: as far as we know, Chromium's PDF
      viewer does not render a document served with `sandbox` (known Chromium behaviour;
      NOT verified locally, a headless run could not render even the control). A PDF is
      instead kept safe by its fixed type, nosniff, and the browser's PDF viewer, which runs
      isolated from askNCU's origin.
    - `no-store`: a deleted or replaced document must stop being served at once, and
      the files are small enough that re-fetching costs nothing."""
    headers = {
        "Content-Disposition": content_disposition(title, path),
        "X-Content-Type-Options": "nosniff",
        "Cache-Control": "no-store",
    }
    if path.suffix.lower() != ".pdf":
        headers["Content-Security-Policy"] = "sandbox"
    return headers


def servable(sources_dir: Path, path: Path) -> bool:
    """Only a real file that sits inside the sources folder once symlinks are resolved, with
    no dot-prefixed folder on the way (hidden folders, `.upload-*` leftovers). Anything else
    is "not available", whatever scan found it."""
    try:
        root = sources_dir.resolve()
        real = path.resolve()
        parts = path.relative_to(sources_dir).parts
    except (OSError, ValueError, RuntimeError):
        return False
    if not real.is_relative_to(root) or not real.is_file():
        return False
    # Dot-prefixed or Office lock names anywhere on the path (the file's own name too).
    return not any(part.startswith((".", "~$")) for part in parts)
