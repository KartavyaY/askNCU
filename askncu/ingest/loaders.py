"""Source loaders. Each returns the document's text split by page/section."""

import logging
import re
import unicodedata
from pathlib import Path

import pymupdf

from askncu.ingest.models import PageText

log = logging.getLogger(__name__)

# Zero-width characters and private-use glyphs (some PDF fonts map ligatures there).
_INVISIBLE = re.compile("[\\u200b-\\u200d\\u2060\\ufeff\\ue000-\\uf8ff]")


def _clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)  # expands real ligatures like "ﬁ" -> "fi"
    text = _INVISIBLE.sub("", text).replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_pdf(path: Path) -> list[PageText]:
    """Extract text per page. Pages with no extractable text (scans) are skipped.

    PyMuPDF is used instead of pypdf because it rebuilds words correctly in
    designed PDFs (e.g. Canva exports) where pypdf returns "S C H O O L".
    """
    pages: list[PageText] = []
    skipped: list[int] = []
    with pymupdf.open(path) as doc:
        for page in doc:
            text = _clean(page.get_text(sort=True))
            if text:
                pages.append(PageText(page=page.number + 1, text=text))
            else:
                skipped.append(page.number + 1)
    if not pages:
        log.warning("No extractable text in %s (scanned PDF? OCR is out of scope)", path)
    elif skipped:
        log.warning(
            "%s: pages %s have no text layer (images/scans) and were skipped",
            path.name,
            ", ".join(map(str, skipped)),
        )
    return pages
