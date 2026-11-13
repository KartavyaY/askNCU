import httpx
import pytest

from askncu_core.clients.feedback import FeedbackClient
from askncu_core.errors import ServiceError
from askncu_core.feedback import FeedbackIn

ITEM = FeedbackIn(rating="up", question="q", answer="a")


def _client(handler) -> FeedbackClient:
    http = httpx.Client(base_url="http://fb", transport=httpx.MockTransport(handler))
    return FeedbackClient(client=http)


def test_save_and_recent_ok():
    seen = []

    def handler(request):
        seen.append(request)
        if request.method == "POST":
            return httpx.Response(200, json={"ok": True, "id": 7})
        return httpx.Response(200, json={"feedback": [{"id": 7}]})

    c = _client(handler)
    assert c.save(ITEM) == 7
    assert c.recent("all", 3) == [{"id": 7}]
    assert seen[0].url.path == "/feedback"
    assert b'"rating":"up"' in seen[0].content.replace(b" ", b"")
    assert dict(seen[1].url.params) == {"rating": "all", "limit": "3"}


def test_error_replies_map_to_kinds():
    with pytest.raises(ServiceError) as e:
        _client(lambda r: httpx.Response(503, json={"kind": "busy"})).save(ITEM)
    assert e.value.kind == "busy"
    with pytest.raises(ServiceError) as e:
        _client(lambda r: httpx.Response(500, json={"kind": "error"})).recent()
    assert e.value.kind == "error"
    with pytest.raises(ServiceError) as e:  # no known kind -> busy
        _client(lambda r: httpx.Response(422, json={"detail": []})).save(ITEM)
    assert e.value.kind == "busy"


def test_timeout_and_connection_errors_are_busy():
    def timeout(request):
        raise httpx.ReadTimeout("slow")

    def down(request):
        raise httpx.ConnectError("refused")

    for handler in (timeout, down):
        with pytest.raises(ServiceError) as e:
            _client(handler).save(ITEM)
        assert e.value.kind == "busy"


def test_bad_success_body_is_busy():
    with pytest.raises(ServiceError):
        _client(lambda r: httpx.Response(200, text="not json")).recent()
    with pytest.raises(ServiceError):
        _client(lambda r: httpx.Response(200, json={"ok": True})).save(ITEM)


def test_needs_url_or_client():
    with pytest.raises(ValueError):
        FeedbackClient()
    assert FeedbackClient("http://127.0.0.1:1") is not None


def test_extra_headers_are_sent_per_call():
    seen = []

    def handler(request):
        seen.append(request.headers.get("x-forwarded-for"))
        return httpx.Response(200, json={"id": 1, "feedback": []})

    c = _client(handler)
    c.save(ITEM, headers={"X-Forwarded-For": "10.1.2.3"})
    c.recent(headers={"X-Forwarded-For": "10.1.2.4"})
    c.save(ITEM)
    assert seen == ["10.1.2.3", "10.1.2.4", None]


def test_every_request_sends_the_internal_header_and_it_wins():
    from askncu_core.http import INTERNAL_HEADER

    seen = []

    def handler(request):
        seen.append(request.headers)
        return httpx.Response(200, json={"id": 1, "feedback": []})

    c = _client(handler)
    c.save(ITEM, headers={"X-Forwarded-For": "10.1.2.3", INTERNAL_HEADER: "0"})
    c.recent()
    assert [h[INTERNAL_HEADER] for h in seen] == ["1", "1"]
    assert seen[0]["x-forwarded-for"] == "10.1.2.3"


def test_lower_case_caller_internal_header_is_replaced_not_duplicated():
    seen = []

    def handler(request):
        seen.append(request.headers.get_list("x-askncu-internal"))
        return httpx.Response(200, json={"id": 1})

    _client(handler).save(ITEM, headers={"x-askncu-internal": "0"})
    assert seen == [["1"]]
