"""Split page text into overlapping chunks, preferring paragraph boundaries."""

from askncu.ingest.models import Chunk, PageText, sha256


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
        # Start the overlap on a word boundary.
        space = text.find(" ", next_start, end)
        new_start = space + 1 if space != -1 else next_start
        start = max(new_start, start + 1)  # always make progress
    return pieces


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
    """Chunk each page separately so every chunk keeps an exact page number."""
    chunks: list[Chunk] = []
    for page in pages:
        for i, piece in enumerate(split_text(page.text, max_chars, overlap_chars)):
            page_key = page.page if page.page is not None else 0
            chunks.append(
                Chunk(
                    id=f"{doc_id}:{page_key}:{i}",
                    doc_id=doc_id,
                    text=piece,
                    source_type=source_type,
                    source=source,
                    title=title,
                    page=page.page,
                    content_hash=sha256(piece),
                )
            )
    return chunks
