"""Source loaders. Each returns the document's text split by page/section."""

import csv
import io
import logging
import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import pymupdf

from documents_service.models import PageText, sha256

if TYPE_CHECKING:
    from documents_service.ocr import OCRResult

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


# A page with less text than this whose images cover most of it (a scan or a
# picture of a table with a stray footer/page number) is read from its image.
THIN_TEXT_CHARS = 100
IMAGE_COVERAGE = 0.5


def _image_coverage(page: pymupdf.Page) -> float:
    area = page.rect.width * page.rect.height or 1.0
    covered = sum(pymupdf.Rect(i["bbox"]).get_area() for i in page.get_image_info())
    return min(covered / area, 1.0)


def load_pdf(
    path: Path,
    ocr: Callable[[bytes], "OCRResult"] | None = None,
    ocr_dpi: int = 150,
    warn: Callable[[str], None] | None = None,
) -> list[PageText]:
    """Extract text per page.

    PyMuPDF is used instead of pypdf because it rebuilds words correctly in
    designed PDFs (e.g. Canva exports) where pypdf returns "S C H O O L".

    Pages with no usable text layer are read by `ocr(png)` when given (Gemini
    vision, see `ocr.py`); otherwise they are skipped with a warning.
    - Gemini busy: raises ValueError, so the caller keeps the document's previous
      version and retries next run.
    - Page permanently unreadable: the page is skipped, `warn()` is told, and the
      rest of the document is still indexed.
    """
    from askncu_core.errors import LLMBusyError
    from documents_service.ocr import PageUnreadable, render_page_png

    warn = warn or (lambda msg: log.warning(msg))
    pages: list[PageText] = []
    skipped: list[int] = []
    with pymupdf.open(path) as doc:
        for page in doc:
            number = page.number + 1
            text = _clean(page.get_text(sort=True))
            needs_ocr = not text or (
                len(text) < THIN_TEXT_CHARS and _image_coverage(page) >= IMAGE_COVERAGE
            )
            if not needs_ocr:
                pages.append(PageText(page=number, text=text))
                continue
            if ocr is None:
                if text:
                    pages.append(PageText(page=number, text=text))
                skipped.append(number)
                continue
            try:
                result = ocr(render_page_png(page, ocr_dpi))
            except LLMBusyError as exc:
                raise ValueError(f"page {number}: Gemini busy, try again later ({exc})") from exc
            except PageUnreadable as exc:
                warn(f"{path.name} page {number}: could not be read from its image ({exc})")
                if text:
                    pages.append(PageText(page=number, text=text))
                continue
            ocr_text = _clean(result.text)
            if len(ocr_text) > len(text):
                pages.append(PageText(page=number, text=ocr_text, extraction=result.extraction))
            elif text:
                pages.append(PageText(page=number, text=text))
            else:
                log.info("%s: page %d is blank", path.name, number)
    if not pages:
        log.warning("No extractable text in %s", path)
    elif skipped:
        log.warning(
            "%s: pages %s are images/scans and were not read "
            "(set DOCUMENTS_PDF_OCR=true and Gemini)",
            path.name,
            ", ".join(map(str, skipped)),
        )
    return pages


# ------------------------------------------------------------------ DOCX


def _docx_table_text(table) -> str:
    """Rows as "a | b | c". Every row keeps all its columns (empty cells stay
    empty) so values never slide into the wrong column. Horizontally merged
    cells are the same underlying cell and are written once; vertically merged
    cells repeat their value on each row, which keeps every row self-contained."""
    rows = []
    for row in table.rows:
        cells: list[str] = []
        prev_tc = None
        for cell in row.cells:
            if cell._tc is prev_tc:  # same cell spanning several columns
                continue
            prev_tc = cell._tc
            cells.append(" ".join(cell.text.split()))
        if any(cells):
            cells = [c or "-" for c in cells]  # "-" marks an empty cell
            rows.append(" | ".join(cells))
    return "\n".join(rows)


def load_docx(path: Path) -> list[PageText]:
    """One section per heading, with tables kept in reading order.

    Word files have no reliable page numbers, so sections have `page=None` and
    are keyed by their heading text (stable when sections are added above them).
    """
    import docx
    from docx.table import Table

    document = docx.Document(str(path))
    sections: list[tuple[str, list[str]]] = [("", [])]
    for block in document.iter_inner_content():
        if isinstance(block, Table):
            text = _docx_table_text(block)
            if text:
                sections[-1][1].append(text)
            continue
        text = block.text.strip()
        if not text:
            continue
        style = (block.style.name if block.style is not None else "") or ""
        if style.startswith(("Heading", "Title")):
            if sections[-1][1]:
                sections.append((text, []))  # a heading starts a new section
            else:
                sections[-1] = (text, [])
        sections[-1][1].append(text)

    out: list[PageText] = []
    seen: dict[str, int] = {}
    for heading, parts in sections:
        text = _clean("\n".join(parts))
        if not text:
            continue
        key = "h" + sha256(heading.lower())[:8]
        seen[key] = seen.get(key, 0) + 1
        if seen[key] > 1:
            key = f"{key}-{seen[key]}"
        out.append(PageText(page=None, text=text, key=key))
    if not out:
        log.warning("No text in %s", path)
    return out


# ------------------------------------------------------------- FAQ sheet

_Q_HEADERS = {"question", "questions", "q", "faq"}
_A_HEADERS = {"answer", "answers", "a", "response"}
_CAT_HEADERS = {"category", "topic", "section"}
LONG_FAQ_CHARS = 4000


@dataclass(frozen=True)
class FaqPair:
    question: str
    answer: str
    category: str | None
    row: int  # 1-based spreadsheet row, for error messages


def _norm(v: object) -> str:
    if v is None:
        return ""
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    elif isinstance(v, datetime):
        v = v.date().isoformat() if v.time() == datetime.min.time() else v.isoformat(" ")
    elif isinstance(v, date):
        v = v.isoformat()
    return _clean(str(v))


def _cell(row: list[object], i: int | None) -> str:
    return _norm(row[i]) if i is not None and i < len(row) else ""


def _faq_from_rows(rows: list[list[object]], name: str) -> list[FaqPair]:
    for header_idx, header in enumerate(rows[:10]):  # header within the first 10 rows
        keys = [_norm(h).lower().rstrip(":") for h in header]
        q = next((i for i, k in enumerate(keys) if k in _Q_HEADERS), None)
        a = next((i for i, k in enumerate(keys) if k in _A_HEADERS), None)
        if q is None or a is None:
            continue
        c = next((i for i, k in enumerate(keys) if k in _CAT_HEADERS), None)
        pairs: list[FaqPair] = []
        category: str | None = None
        for row_no, row in enumerate(rows[header_idx + 1 :], start=header_idx + 2):
            # A category cell merged down several rows only has a value in the
            # first row; carry it down.
            category = _cell(row, c) or category
            question, answer = _cell(row, q), _cell(row, a)
            if question and answer:
                pairs.append(FaqPair(question, answer, category, row_no))
                if len(question) + len(answer) > LONG_FAQ_CHARS:
                    log.warning(
                        "%s row %d: very long answer (%d chars) is kept as one chunk",
                        name,
                        row_no,
                        len(answer),
                    )
            elif question or answer:
                log.warning("%s row %d: question or answer missing, skipped", name, row_no)
        return pairs
    raise ValueError(
        f"{name}: no header row with 'Question' and 'Answer' columns found in the first 10 rows"
    )


def _read_csv_rows(path: Path) -> list[list[object]]:
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        # Excel's plain "CSV (Comma delimited)" on Windows saves as cp1252.
        try:
            text = raw.decode("cp1252")
        except UnicodeDecodeError as exc:
            raise ValueError(f"{path.name}: unknown text encoding; save it as 'CSV UTF-8'") from exc
    return [list(r) for r in csv.reader(io.StringIO(text, newline=""))]


def load_faq_sheet(path: Path) -> list[FaqPair]:
    """Read question/answer pairs from a CSV or XLSX file with a header row.

    For XLSX, every non-empty sheet must have a Question/Answer header, except
    sheets whose name starts with "_" (e.g. "_Notes"), which are skipped.
    Otherwise the whole file is rejected (and its previous version kept), so a
    broken sheet can never silently delete its FAQs.
    """
    if path.suffix.lower() == ".csv":
        return _faq_from_rows(_read_csv_rows(path), path.name)

    import openpyxl

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        pairs: list[FaqPair] = []
        errors: list[str] = []
        for sheet in wb.worksheets:
            rows = [list(r) for r in sheet.iter_rows(values_only=True)]
            if sheet.title.startswith("_") or not any(_norm(v) for r in rows for v in r):
                continue  # empty sheet, or marked as not-FAQ with a leading "_"
            try:
                pairs.extend(_faq_from_rows(rows, f"{path.name} [{sheet.title}]"))
            except ValueError as exc:
                errors.append(str(exc))
        if errors:
            raise ValueError("; ".join(errors))
        return pairs
    finally:
        wb.close()
