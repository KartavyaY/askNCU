import json

import httpx
import pytest

from askncu_core.clients.llm import LLMClient
from askncu_core.errors import LLMBlockedError, LLMBusyError, LLMError, ServiceError


def _client(handler) -> LLMClient:
    http = httpx.Client(base_url="http://llm", transport=httpx.MockTransport(handler))
    return LLMClient(client=http)


def nd(*events) -> bytes:
    return b"".join(json.dumps(e).encode() + b"\n" for e in events)


DONE = {"type": "done", "finish_reason": "stop", "provider": "groq", "model": "m"}


def test_stream_parses_deltas_and_done():
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        body = nd({"type": "delta", "text": "Hi "}, {"type": "delta", "text": "[1]"}, DONE)
        return httpx.Response(200, content=body)

    stream = _client(handler).stream_chat([{"role": "user", "content": "q"}])
    assert (stream.provider, stream.finish_reason) == (None, None)
    assert list(stream) == ["Hi ", "[1]"]
    assert (stream.provider, stream.finish_reason, stream.model) == ("groq", "stop", "m")
    assert seen == [{"messages": [{"role": "user", "content": "q"}]}]


def test_request_is_lazy():
    calls = []
    c = _client(lambda r: calls.append(r) or httpx.Response(200, content=nd(DONE)))
    stream = c.stream_chat([])
    assert calls == []
    assert list(stream) == []
    assert len(calls) == 1


@pytest.mark.parametrize(
    "resp,exc",
    [
        (httpx.Response(503, json={"kind": "busy"}), LLMBusyError),
        (httpx.Response(502, text="bad gateway"), LLMBusyError),  # unknown reply
        (httpx.Response(500, json={"kind": "weird"}), LLMBusyError),
        (httpx.Response(502, json={"kind": "error"}), LLMError),
        (httpx.Response(503, json={"kind": "unavailable"}), LLMError),
    ],
)
def test_error_replies_before_text(resp, exc):
    with pytest.raises(exc) as info:
        list(_client(lambda r: resp).stream_chat([]))
    assert isinstance(info.value, LLMBusyError) is (exc is LLMBusyError)


def test_timeout_and_connection_errors_are_busy():
    def timeout(request):
        raise httpx.ReadTimeout("slow")

    def refused(request):
        raise httpx.ConnectError("refused")

    for handler in (timeout, refused):
        with pytest.raises(LLMBusyError):
            list(_client(handler).stream_chat([]))


def test_mid_stream_error_lines():
    for kind, exc in (("busy", LLMBusyError), ("error", LLMError)):
        body = nd({"type": "delta", "text": "a"}, {"type": "error", "kind": kind})
        got = []
        with pytest.raises(exc) as info:
            for t in _client(lambda r, b=body: httpx.Response(200, content=b)).stream_chat([]):
                got.append(t)
        assert got == ["a"]
        assert isinstance(info.value, LLMBusyError) is (kind == "busy")


def test_connection_dropped_mid_stream_is_busy():
    class Dropping(httpx.SyncByteStream):
        def __iter__(self):
            yield nd({"type": "delta", "text": "a"})
            raise httpx.RemoteProtocolError("peer closed")

    c = _client(lambda r: httpx.Response(200, stream=Dropping()))
    got = []
    with pytest.raises(LLMBusyError):
        for t in c.stream_chat([]):
            got.append(t)
    assert got == ["a"]


def test_stream_without_done_is_busy():
    c = _client(lambda r: httpx.Response(200, content=nd({"type": "delta", "text": "a"})))
    with pytest.raises(LLMBusyError):
        list(c.stream_chat([]))


def test_garbage_line_is_busy():
    c = _client(lambda r: httpx.Response(200, content=b"not json\n"))
    with pytest.raises(LLMBusyError):
        list(c.stream_chat([]))


def test_transcribe_ok_sends_base64():
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"text": "| a |", "model": "g"})

    assert _client(handler).transcribe(b"\x89PNG", "read") == "| a |"
    assert seen == [{"png_b64": "iVBORw==", "prompt": "read"}]


@pytest.mark.parametrize(
    "resp,exc",
    [
        (httpx.Response(503, json={"kind": "busy"}), LLMBusyError),
        (httpx.Response(503, json={"kind": "unavailable"}), LLMBusyError),
        (httpx.Response(500, text="boom"), LLMBusyError),  # unknown 500 without kind
        (httpx.Response(500, json={"kind": "error"}), LLMBusyError),
        (httpx.Response(422, json={"detail": []}), LLMBusyError),
        (httpx.Response(502, json={"kind": "unreadable"}), LLMError),
        (httpx.Response(200, text="not json"), LLMBusyError),
    ],
)
def test_transcribe_error_mapping(resp, exc):
    with pytest.raises(exc) as info:
        _client(lambda r: resp).transcribe(b"x", "p")
    assert isinstance(info.value, LLMBusyError) is (exc is LLMBusyError)


def test_transcribe_blocked_carries_reason():
    resp = httpx.Response(422, json={"kind": "blocked", "reason": "RECITATION"})
    with pytest.raises(LLMBlockedError) as info:
        _client(lambda r: resp).transcribe(b"x", "p")
    assert info.value.reason == "RECITATION"


def test_transcribe_transport_errors_are_busy():
    def timeout(request):
        raise httpx.ReadTimeout("slow")

    with pytest.raises(LLMBusyError):
        _client(timeout).transcribe(b"x", "p")


def test_info_ok_and_failures():
    c = _client(lambda r: httpx.Response(200, json={"ocr_model": "g"}))
    assert c.info() == {"ocr_model": "g"}
    with pytest.raises(ServiceError) as e:
        _client(lambda r: httpx.Response(503, json={"kind": "busy"})).info()
    assert e.value.kind == "busy"

    def down(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(ServiceError) as e:
        _client(down).info()
    assert e.value.kind == "busy"


def test_needs_url_or_client():
    with pytest.raises(ValueError):
        LLMClient()
    assert LLMClient("http://127.0.0.1:1") is not None


def test_stream_and_transcribe_send_the_internal_header():
    from askncu_core.http import INTERNAL_HEADER

    seen = []

    def handler(request):
        seen.append((request.url.path, request.headers.get(INTERNAL_HEADER)))
        if request.url.path == "/v1/transcribe":
            return httpx.Response(200, json={"text": "t", "model": "m"})
        return httpx.Response(200, content=nd({"type": "delta", "text": "Hi"}, DONE))

    c = _client(handler)
    assert "".join(c.stream_chat([{"role": "user", "content": "q"}])) == "Hi"
    assert c.transcribe(b"png", "p") == "t"
    assert seen == [("/v1/chat/stream", "1"), ("/v1/transcribe", "1")]
