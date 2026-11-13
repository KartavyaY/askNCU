"""GET /v1/documents/{doc_id}/file: serving the original file back (real app, tmp sources)."""

import re
from urllib.parse import unquote

import pytest

from documents_service import library
from documents_service.app import create_app
from documents_service.download import MEDIA_TYPES, NOT_AVAILABLE, content_disposition, file_headers
from documents_service.models import doc_id_for

from .helpers import internal_client

PDF = b"%PDF-1.4 tiny pdf body"
CSV = b"Question,Answer\nWhen?,Now\n"


@pytest.fixture
def client(settings, store):
    settings.sources_dir.mkdir(parents=True)
    return internal_client(create_app(settings, search=store), raise_server_exceptions=False)


def index(store, name):
    from documents_service.models import Chunk

    doc_id = doc_id_for(name)
    store.upsert([Chunk(f"{doc_id}-1", doc_id, "Some text.", "pdf", name, "T", 1, "h")])


def put_file(settings, name, body, title=None, store=None):
    """Write a source file; it is also put in the search index unless `store` is None."""
    path = settings.sources_dir / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    if title is not None:
        library._update_titles(settings.sources_dir, name, title)
    if store is not None:
        index(store, name)
    return doc_id_for(name)


def test_pdf_is_inline_with_a_fixed_type_and_no_sandbox(client, settings, store):
    doc_id = put_file(settings, "3f9a0c1b2d4e5f60.pdf", PDF, "Hostel Rules", store=store)
    r = client.get(f"/v1/documents/{doc_id}/file")
    assert r.status_code == 200 and r.content == PDF
    assert r.headers["content-type"] == "application/pdf"
    assert r.headers["content-disposition"].startswith("inline;")
    assert 'filename="Hostel Rules.pdf"' in r.headers["content-disposition"]
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["cache-control"] == "no-store"
    # no sandbox on PDFs (Chromium's viewer): see download.file_headers
    assert "content-security-policy" not in r.headers


def test_csv_is_an_attachment_with_charset_and_sandbox(client, settings, store):
    doc_id = put_file(settings, "aaaaaaaaaaaaaaaa.csv", CSV, "Campus FAQ", store=store)
    r = client.get(f"/v1/documents/{doc_id}/file")
    assert r.status_code == 200 and r.content == CSV
    assert r.headers["content-type"] == "text/csv; charset=utf-8"
    assert r.headers["content-disposition"].startswith("attachment;")
    assert 'filename="Campus FAQ.csv"' in r.headers["content-disposition"]
    assert r.headers["content-security-policy"] == "sandbox"
    assert r.headers["x-content-type-options"] == "nosniff"


@pytest.mark.parametrize(
    "ext,media",
    [
        (".docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
        (".xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
    ],
)
def test_office_files_are_attachments_without_a_charset(client, settings, store, ext, media):
    doc_id = put_file(settings, f"bbbbbbbbbbbbbbbb{ext}", b"PK\x03\x04zip", "Rules", store=store)
    r = client.get(f"/v1/documents/{doc_id}/file")
    assert r.headers["content-type"] == media
    assert r.headers["content-disposition"].startswith("attachment;")
    assert r.headers["content-security-policy"] == "sandbox"


def test_without_a_stored_title_the_file_name_is_used(client, settings, store):
    doc_id = put_file(settings, "Hand copied.pdf", PDF, store=store)
    r = client.get(f"/v1/documents/{doc_id}/file")
    assert 'filename="Hand copied.pdf"' in r.headers["content-disposition"]


def test_unicode_title_gets_an_ascii_fallback_and_filename_star(client, settings, store):
    doc_id = put_file(settings, "cccccccccccccccc.pdf", PDF, "छात्रावास नियम – Café", store=store)
    header = client.get(f"/v1/documents/{doc_id}/file").headers["content-disposition"]
    assert header.isascii()
    assert 'filename="' in header and "filename*=UTF-8''" in header
    star = header.split("filename*=UTF-8''")[1]
    assert unquote(star) == "छात्रावास नियम – Café.pdf"


def test_a_hostile_title_cannot_break_out_of_the_header(settings, tmp_path):
    nasty = 'x"; filename=evil.exe\r\nSet-Cookie: a=b\n;/..\\..\\etc/passwd'
    header = content_disposition(nasty, tmp_path / "f.pdf")
    assert "\r" not in header and "\n" not in header
    assert header.count('"') == 2  # only the two around the fallback name
    name = re.search(r'filename="([^"]*)"', header).group(1)
    assert "/" not in name and "\\" not in name and ";" not in name
    star = unquote(header.split("filename*=UTF-8''")[1])
    assert "/" not in star and "\\" not in star and '"' not in star and "\n" not in star


def test_hostile_title_end_to_end(client, settings, store):
    doc_id = put_file(settings, "dddddddddddddddd.csv", CSV, 'a"\r\nX-Evil: 1', store=store)
    r = client.get(f"/v1/documents/{doc_id}/file")
    assert r.status_code == 200 and "x-evil" not in r.headers


def test_unknown_id_is_404_with_the_friendly_message(client):
    r = client.get("/v1/documents/ffffffffffff/file")
    assert r.status_code == 404
    assert r.json() == {"kind": "error", "detail": "This document is no longer available."}


def test_indexed_but_file_missing_is_404(client, store):
    from documents_service.models import Chunk

    store.upsert([Chunk("e-1", "eeeeeeeeeeee", "Gone text.", "pdf", "gone.pdf", "Gone", 1, "h")])
    assert "eeeeeeeeeeee" in store.doc_ids()
    r = client.get("/v1/documents/eeeeeeeeeeee/file")
    assert r.status_code == 404
    assert r.json()["detail"] == "This document is no longer available."


def test_missing_sources_folder_is_404(settings, store):
    c = internal_client(create_app(settings, search=store), raise_server_exceptions=False)
    assert c.get("/v1/documents/ffffffffffff/file").status_code == 404


@pytest.mark.parametrize(
    "doc_id",
    ["..%2F..%2Fetc%2Fpasswd", "%2E%2E", "a%2Fb", "..%5C..%5Cx", "3f9a0c1b2d4e5f60.pdf"],
)
def test_no_path_from_the_client_is_ever_used(client, settings, store, tmp_path, doc_id):
    (tmp_path / "secret.pdf").write_bytes(PDF)
    put_file(settings, "3f9a0c1b2d4e5f60.pdf", PDF, "T", store=store)  # the file name is not an id
    r = client.get(f"/v1/documents/{doc_id}/file")
    assert r.status_code == 404


def test_hidden_and_unsupported_files_are_not_served(client, settings, store):
    (settings.sources_dir / ".titles.json").write_text("{}")
    (settings.sources_dir / "notes.txt").write_text("x")
    for name in (".titles.json", "notes.txt"):
        assert client.get(f"/v1/documents/{doc_id_for(name)}/file").status_code == 404


def test_file_headers_pdf_vs_other(tmp_path):
    assert "Content-Security-Policy" not in file_headers("T", tmp_path / "a.PDF")
    assert file_headers("T", tmp_path / "a.docx")["Content-Security-Policy"] == "sandbox"


def test_media_types_cover_exactly_the_uploadable_types():
    assert MEDIA_TYPES.keys() == library.FILE_TYPES.keys()


def test_an_unindexed_file_is_not_served(client, settings):
    doc_id = put_file(settings, "1212121212121212.pdf", PDF, "Not yet")  # on disk, not indexed
    r = client.get(f"/v1/documents/{doc_id}/file")
    assert r.status_code == 404 and r.json()["detail"] == NOT_AVAILABLE


def test_search_down_is_503_busy(settings, store, monkeypatch):
    from askncu_core.errors import ServiceError

    c = internal_client(create_app(settings, search=store), raise_server_exceptions=False)
    settings.sources_dir.mkdir(parents=True, exist_ok=True)
    doc_id = put_file(settings, "3434343434343434.pdf", PDF, "T")

    def boom(_doc_id):
        raise ServiceError("busy", "down")

    monkeypatch.setattr(store, "hashes_for_doc", boom)
    r = c.get(f"/v1/documents/{doc_id}/file")
    assert r.status_code == 503 and r.json()["kind"] == "busy"
    assert r.json()["detail"].startswith("The search service is unavailable")


@pytest.mark.parametrize("name", [".upload-x.pdf", "~$x.xlsx", ".hidden/a.pdf", "ok/.h/a.pdf"])
def test_temp_lock_and_hidden_folder_files_are_not_served_even_if_indexed(
    client, settings, store, name
):
    doc_id = put_file(settings, name, PDF, store=store)
    assert client.get(f"/v1/documents/{doc_id}/file").status_code == 404


def test_a_normal_subfolder_file_is_served(client, settings, store):
    doc_id = put_file(settings, "sub/a.pdf", PDF, store=store)
    assert client.get(f"/v1/documents/{doc_id}/file").status_code == 200


def test_a_symlink_out_of_the_sources_folder_is_not_served(client, settings, store, tmp_path):
    outside = tmp_path / "outside.pdf"
    outside.write_bytes(PDF)
    link = settings.sources_dir / "link.pdf"
    link.symlink_to(outside)
    index(store, "link.pdf")
    assert client.get(f"/v1/documents/{doc_id_for('link.pdf')}/file").status_code == 404


def test_a_symlinked_folder_out_of_sources_is_not_served(client, settings, store, tmp_path):
    outside = tmp_path / "outdir"
    outside.mkdir()
    (outside / "a.pdf").write_bytes(PDF)
    (settings.sources_dir / "dir").symlink_to(outside, target_is_directory=True)
    index(store, "dir/a.pdf")
    r = client.get(f"/v1/documents/{doc_id_for('dir/a.pdf')}/file")
    assert r.status_code == 404
