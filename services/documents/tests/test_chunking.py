from documents_service.chunking import chunk_pages, split_text
from documents_service.models import PageText


def test_short_text_kept_whole():
    assert split_text("Hostel fee is due in July.", 400, 60) == ["Hostel fee is due in July."]


def test_empty_text_gives_no_chunks():
    assert split_text("   ", 400, 60) == []


def test_long_text_split_with_limit_and_overlap():
    text = " ".join(f"word{i}" for i in range(500))
    pieces = split_text(text, 400, 60)
    assert len(pieces) > 1
    assert all(len(p) <= 400 for p in pieces)
    # consecutive pieces overlap
    for a, b in zip(pieces, pieces[1:], strict=False):
        assert b.split()[0] in a
    # nothing lost: the last word survives
    assert pieces[-1].endswith("word499")


def test_prefers_paragraph_boundary():
    para1 = "A" * 300
    para2 = "B" * 300
    pieces = split_text(f"{para1}\n\n{para2}", 400, 60)
    assert pieces[0] == para1


def test_chunk_pages_keeps_page_numbers_and_stable_ids():
    pages = [PageText(1, "Fee refund rules."), PageText(3, "Exam re-evaluation steps.")]
    chunks = chunk_pages(
        doc_id="d1",
        title="SOP",
        source="sop.pdf",
        source_type="pdf",
        pages=pages,
        max_chars=400,
        overlap_chars=60,
    )
    assert [(c.id, c.page) for c in chunks] == [("d1:1:0", 1), ("d1:3:0", 3)]
    assert chunks[0].content_hash != chunks[1].content_hash


def test_split_table_repeats_header_and_keeps_rows_whole():
    from documents_service.chunking import _repeat_table_headers

    rows = "\n".join(f"| Course {i} | {i * 1000} |" for i in range(300))
    text = "Fee table\n| Course | Fee |\n|---|---|\n" + rows
    pieces = _repeat_table_headers(text, split_text(text, 3200, 480))
    assert len(pieces) > 1
    for p in pieces[1:]:
        lines = p.split("\n")
        assert lines[:2] == ["| Course | Fee |", "|---|---|"]
        assert all(ln.startswith("| ") and ln.endswith(" |") for ln in lines[2:])  # whole rows
