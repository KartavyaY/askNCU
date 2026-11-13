import json

import httpx
import pytest

from askncu_core.clients.search import SearchClient
from askncu_core.errors import ServiceError
from askncu_core.schemas import Chunk, DocSummary, StoredChunk

STORED = {
    "id": "d:1:0", "text": "t", "title": "T", "source": "a.pdf", "source_type": "pdf",
    "page": 1, "score": 0.12345678901234567, "doc_id": "0123456789ab",
}  # fmt: skip


def _client(handler) -> SearchClient:
    return SearchClient(
        client=httpx.Client(base_url="http://s", transport=httpx.MockTransport(handler))
    )


def test_search_round_trips_floats_exactly():
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(
            200,
            content=json.dumps(
                {
                    "chunks": [STORED],
                    "best_score": 0.9999999999999999,
                    "nearest": [{**STORED, "score": 1e-17}],
                    "gated": False,
                }
            ),
        )

    r = _client(handler).search("q", keyword_top_n=0)
    assert seen == [{"question": "q", "keyword_top_n": 0}]
    assert r.chunks == [StoredChunk(**STORED)]
    assert r.chunks[0].score == 0.12345678901234567
    assert r.best_score == 0.9999999999999999
    assert r.nearest[0].score == 1e-17
    assert isinstance(r.nearest, tuple)


def test_search_omits_override_when_not_given():
    seen = []
    c = _client(
        lambda r: (
            seen.append(json.loads(r.content))
            or httpx.Response(
                200, json={"chunks": [], "best_score": None, "nearest": [], "gated": True}
            )
        )
    )
    assert c.search("q").best_score is None
    assert seen == [{"question": "q"}]


def test_index_operations():
    calls = []

    def handler(request):
        calls.append((request.method, request.url.raw_path.decode().split("?")[0], request.content))
        path = request.url.path
        if path == "/v1/count":
            return httpx.Response(200, json={"count": 7})
        if path.endswith("/hashes"):
            return httpx.Response(200, json={"hashes": {"c1": "h1"}})
        if path == "/v1/docs" and request.method == "GET":
            doc = {"doc_id": "d", "source": "a.pdf", "source_type": "pdf", "title": "A",
                   "chunks": 2, "indexed_at": None}  # fmt: skip
            return httpx.Response(200, json={"docs": {"d": doc}})
        return httpx.Response(200, json={"ok": True})

    c = _client(handler)
    assert c.count() == 7
    assert c.hashes_for_doc("d") == {"c1": "h1"}
    docs = c.documents()
    assert docs == {"d": DocSummary("d", "a.pdf", "pdf", "A", 2, None)}
    assert c.doc_ids() == {"d"}
    c.upsert([Chunk("c1", "d", "text", "pdf", "a.pdf", "A", None, "h1")])
    c.delete_ids(["c1"])
    c.delete_doc("d/../x")
    method, path, body = calls[-3]
    assert (method, path) == ("PUT", "/v1/chunks")
    assert json.loads(body)["chunks"][0] == {
        "id": "c1", "doc_id": "d", "text": "text", "source_type": "pdf", "source": "a.pdf",
        "title": "A", "page": None, "content_hash": "h1", "extraction": "text",
    }  # fmt: skip
    assert calls[-1][1] == "/v1/docs/d%2F..%2Fx"  # the id can't change the path


def test_empty_writes_make_no_request():
    c = _client(lambda r: pytest.fail("no request expected"))
    c.upsert([])
    c.delete_ids([])


@pytest.mark.parametrize(
    "resp,kind",
    [
        (httpx.Response(503, json={"kind": "busy"}), "busy"),
        (httpx.Response(500, json={"kind": "error"}), "error"),
        (httpx.Response(502, text="bad gateway"), "busy"),
        (httpx.Response(422, json={"detail": []}), "busy"),
        (httpx.Response(200, text="not json"), "busy"),
    ],
)
def test_failures_map_to_service_error(resp, kind):
    with pytest.raises(ServiceError) as e:
        _client(lambda r: resp).count()
    assert e.value.kind == kind


def test_bad_success_bodies_are_busy():
    for call in (lambda c: c.count(), lambda c: c.search("q"), lambda c: c.documents()):
        with pytest.raises(ServiceError) as e:
            call(_client(lambda r: httpx.Response(200, json={"unexpected": 1})))
        assert e.value.kind == "busy"


def test_timeouts_and_connection_errors_are_busy():
    def timeout(request):
        raise httpx.ReadTimeout("slow")

    def refused(request):
        raise httpx.ConnectError("refused")

    for handler in (timeout, refused):
        for call in (
            lambda c: c.search("q"),
            lambda c: c.upsert([Chunk("a", "d", "t", "pdf", "s", "T", 1, "h")]),
        ):
            with pytest.raises(ServiceError) as e:
                call(_client(handler))
            assert e.value.kind == "busy"


def test_writes_use_the_long_timeout_and_reads_the_short_one():
    timeouts = []

    def handler(request):
        timeouts.append(request.extensions["timeout"]["read"])
        return httpx.Response(200, json={"count": 0, "upserted": 1})

    http = httpx.Client(base_url="http://s", transport=httpx.MockTransport(handler), timeout=30)
    c = SearchClient(client=http, write_timeout=600)
    c.count()
    c.upsert([Chunk("a", "d", "t", "pdf", "s", "T", 1, "h")])
    assert timeouts == [30, 600]


def test_info_and_construction():
    assert _client(lambda r: httpx.Response(200, json={"top_k": 8})).info() == {"top_k": 8}
    with pytest.raises(ValueError):
        SearchClient()
    c = SearchClient("http://127.0.0.1:1", read_timeout=30, write_timeout=600)
    assert c._write_timeout == 600


def test_every_request_sends_the_internal_header_and_it_wins():
    from askncu_core.http import INTERNAL_HEADER

    seen = []

    def handler(request):
        seen.append((request.method, request.url.path, request.headers.get(INTERNAL_HEADER)))
        return httpx.Response(
            200,
            json={"chunks": [], "best_score": None, "nearest": [], "count": 0, "docs": {},
                  "hashes": {}},
        )  # fmt: skip

    c = _client(handler)
    c.search("q")
    c.count()
    c.documents()
    c.hashes_for_doc("d")
    c.info()
    c.upsert([Chunk("d:0", "d", "t", "pdf", "a.pdf", "T", 1, "h")])
    c.delete_ids(["d:0"])
    c.delete_doc("d")
    assert len(seen) == 8 and all(h == "1" for _, _, h in seen)
    # a caller header can't override it
    c._request("POST", "/v1/search", json={}, headers={INTERNAL_HEADER: "0"})
    assert seen[-1][2] == "1"


def test_lower_case_caller_internal_header_is_replaced_not_duplicated():
    seen = []

    def handler(request):
        seen.append(request.headers.get_list("x-askncu-internal"))
        return httpx.Response(200, json={"count": 0})

    _client(handler)._request("POST", "/v1/search", json={}, headers={"x-askncu-internal": "0"})
    assert seen == [["1"]]


def test_stored_chunks_without_doc_id_still_parse():
    old = {k: v for k, v in STORED.items() if k != "doc_id"}  # a reply from an older service
    r = _client(
        lambda request: httpx.Response(
            200, json={"chunks": [old], "best_score": 0.5, "nearest": [], "gated": False}
        )
    ).search("q")
    assert r.chunks[0].doc_id == ""
