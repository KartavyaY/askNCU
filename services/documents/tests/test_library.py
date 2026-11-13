import json
import os
from pathlib import Path

import pytest

from documents_service import library
from documents_service.models import doc_id_for


def test_clean_title():
    assert library.clean_title("..\\..\\etc/Fee Rules 2026.pdf") == "Fee Rules 2026"
    assert library.clean_title("a\x00b‮\nc.docx") == "a b c"
    assert library.clean_title(".pdf") == "Untitled document"
    assert library.clean_title("छात्रवृत्ति नियम.pdf") == "छात्रवृत्ति नियम"
    assert len(library.clean_title("x" * 500 + ".pdf")) == library.MAX_TITLE_CHARS


def test_new_upload_path_rejects_types_and_generates_names(tmp_path):
    with pytest.raises(library.UploadError):
        library.new_upload_path(tmp_path, "evil.exe")
    with pytest.raises(library.UploadError):
        library.new_upload_path(tmp_path, "notes.pdf.html")
    tmp, final = library.new_upload_path(tmp_path, "../../My Notes.PDF")
    assert final.parent == tmp_path and final.suffix == ".pdf"
    assert "My" not in final.name and tmp.name.startswith(".")


@pytest.mark.parametrize(
    "ext,head,ok",
    [
        (".pdf", b"%PDF-1.7", True),
        (".pdf", b"<html>", False),
        (".docx", b"PK\x03\x04xx", True),
        (".xlsx", b"%PDF-", False),
        (".csv", b"Question,Answer", True),
        (".csv", b"\x93cp1252\x94", True),
        (".csv", b"MZ\x00\x00", False),
    ],
)
def test_check_content(ext, head, ok):
    if ok:
        library.check_content(ext, head)
    else:
        with pytest.raises(library.UploadError):
            library.check_content(ext, head)


def test_publish_and_delete_keep_titles(tmp_path):
    tmp, final = library.new_upload_path(tmp_path, "Hostel SOP.pdf")
    tmp.write_bytes(b"%PDF-1.4")
    assert library.source_files(tmp_path) == []  # temp file isn't indexed
    doc_id = library.publish_upload(tmp_path, tmp, final, "Hostel SOP")
    assert library.source_files(tmp_path) == [final]
    assert library.title_for(tmp_path, final) == "Hostel SOP"
    assert library.find_file(tmp_path, doc_id) == final
    library.delete_file(tmp_path, final)
    assert not final.exists()
    assert library.load_titles(tmp_path) == {}


def test_titles_file_problems_fall_back(tmp_path):
    (tmp_path / "Manual.pdf").write_bytes(b"%PDF-")
    (tmp_path / library.TITLES_FILE).write_text("{not json")
    assert library.title_for(tmp_path, tmp_path / "Manual.pdf") == "Manual"
    (tmp_path / library.TITLES_FILE).write_text(json.dumps(["a"]))
    assert library.load_titles(tmp_path) == {}


def test_find_file_for_hand_copied_file(tmp_path):
    (tmp_path / "sub").mkdir()
    f = tmp_path / "sub" / "Calendar.pdf"
    f.write_bytes(b"%PDF-")
    assert library.find_file(tmp_path, doc_id_for("sub/Calendar.pdf")) == f
    assert library.find_file(tmp_path, "nope") is None


def test_stale_temp_files_removed(tmp_path):
    old = tmp_path / ".upload-abc.pdf"
    new = tmp_path / ".upload-def.pdf"
    keep = tmp_path / ".titles.json"
    for p in (old, new, keep):
        p.write_bytes(b"x")
    os.utime(old, (0, 0))
    os.utime(keep, (0, 0))
    library.remove_stale_temp_files(tmp_path)
    assert not old.exists() and new.exists() and keep.exists()


def test_find_duplicate(tmp_path):
    (tmp_path / "a.pdf").write_bytes(b"%PDF-same")
    (tmp_path / "b.pdf").write_bytes(b"%PDF-diff")
    probe = tmp_path / ".upload-x.pdf"
    probe.write_bytes(b"%PDF-same")
    assert library.find_duplicate(tmp_path, probe) == tmp_path / "a.pdf"
    probe.write_bytes(b"%PDF-new!")
    assert library.find_duplicate(tmp_path, probe) is None


def test_publish_failure_removes_title(tmp_path, monkeypatch):
    tmp, final = library.new_upload_path(tmp_path, "Doc.pdf")
    tmp.write_bytes(b"%PDF-")

    real_replace = os.replace

    def fail_for_upload(src, dst):
        if Path(dst) == final:
            raise OSError("disk full")
        real_replace(src, dst)  # titles file writes still work

    monkeypatch.setattr(library.os, "replace", fail_for_upload)
    with pytest.raises(OSError):
        library.publish_upload(tmp_path, tmp, final, "Doc")
    assert library.load_titles(tmp_path) == {}
