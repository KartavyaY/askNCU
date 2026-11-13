"""Split page text into overlapping chunks, preferring paragraph boundaries."""

import re
from typing import TYPE_CHECKING

from documents_service.models import Chunk, PageText, sha256

if TYPE_CHECKING:
    from documents_service.loaders import FaqPair


def split_text(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Split text into windows of at most `max_chars`, cutting at paragraph or
    sentence boundaries where possible, with roughly `overlap_chars` of overlap."""
    text = text.strip()
    if len(text) <= max_chars:
        return [text] if text else []

    pieces: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            window = text[start:end]
            # Prefer the last paragraph break, then sentence end, then space,
            # but only if it keeps at least half the window.
            for sep in ("\n\n", "\n", ". ", " "):
                cut = window.rfind(sep)
                if cut >= max_chars // 2:
                    end = start + cut + len(sep)
                    break
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= len(text):
            break
        next_start = end - overlap_chars
        # Start the overlap at a line start if there is one (keeps table rows
        # whole), otherwise at a word boundary.
        newline = text.find("\n", next_start, end)
        space = text.find(" ", next_start, end)
        if newline != -1:
            new_start = newline + 1
        elif space != -1:
            new_start = space + 1
        else:
            new_start = next_start
        start = max(new_start, start + 1)  # always make progress
    return pieces


_TABLE_SEP = re.compile(r"^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")


def _repeat_table_headers(text: str, pieces: list[str]) -> list[str]:
    """When a Markdown table is split across chunks, start each later chunk with
    the table's header and separator rows, so every fee row keeps its column names."""
    out: list[str] = []
    pos = 0
    for i, piece in enumerate(pieces):
        start = text.find(piece, pos)
        if start == -1:  # shouldn't happen; leave the piece as is
            out.append(piece)
            continue
        pos = start + 1
        first = piece.split("\n", 1)[0]
        if i == 0 or not first.startswith("|") or _TABLE_SEP.match(first):
            out.append(piece)
            continue
        # Walk back over the contiguous table rows above this piece.
        before = text[:start].rstrip("\n").split("\n")
        block: list[str] = []
        for line in reversed(before):
            if not line.startswith("|"):
                break
            block.append(line)
        block.reverse()
        if len(block) >= 2 and _TABLE_SEP.match(block[1]) and not piece.startswith(block[0]):
            piece = f"{block[0]}\n{block[1]}\n{piece}"
        out.append(piece)
    return out


def chunk_pages(
    *,
    doc_id: str,
    title: str,
    source: str,
    source_type: str,
    pages: list[PageText],
    max_chars: int,
    overlap_chars: int,
) -> list[Chunk]:
    """Chunk each page/section separately so every chunk keeps an exact page
    number (PDF) or section key (DOCX)."""
    chunks: list[Chunk] = []
    for section_no, page in enumerate(pages):
        # PDFs key chunks by page number; DOCX by heading key (or position).
        if page.page is not None:
            key = str(page.page)
        else:
            key = page.key or f"s{section_no}"
        pieces = _repeat_table_headers(page.text, split_text(page.text, max_chars, overlap_chars))
        for i, piece in enumerate(pieces):
            chunks.append(
                Chunk(
                    id=f"{doc_id}:{key}:{i}",
                    doc_id=doc_id,
                    text=piece,
                    source_type=source_type,
                    source=source,
                    title=title,
                    page=page.page,
                    content_hash=sha256(f"{page.extraction}\n{title}\n{piece}"),
                    extraction=page.extraction,
                )
            )
    return chunks


def faq_chunks(*, doc_id: str, source: str, pairs: list["FaqPair"]) -> list[Chunk]:
    """One chunk per question/answer pair, never split, titled by the question.

    IDs come from the question text, so reordering rows in the sheet doesn't
    re-embed everything; duplicate questions get a numeric suffix.
    """
    chunks: list[Chunk] = []
    seen: dict[str, int] = {}
    for pair in pairs:
        qid = sha256(pair.question.lower())[:12]
        seen[qid] = seen.get(qid, 0) + 1
        if seen[qid] > 1:
            qid = f"{qid}-{seen[qid]}"
        prefix = f"[{pair.category}] " if pair.category else ""
        text = f"{prefix}Q: {pair.question}\nA: {pair.answer}"
        chunks.append(
            Chunk(
                id=f"{doc_id}:q{qid}",
                doc_id=doc_id,
                text=text,
                source_type="faq",
                source=source,
                title=f"FAQ: {pair.question[:120]}",
                page=None,
                content_hash=sha256(text),
            )
        )
    return chunks
