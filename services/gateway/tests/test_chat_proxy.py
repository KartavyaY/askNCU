"""Gateway /chat proxy -> real ChatClient -> real chat service app, in process.

The chat app gets a fake retriever and fake LLM stream. Nothing here reaches a running
service."""

import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from askncu_core.chat import ERROR_MESSAGE
from askncu_core.clients.chat import ChatClient
from askncu_core.http import INTERNAL_HEADER
from askncu_core.schemas import StoredChunk
from chat_service.app import create_app as create_chat_app
from chat_service.settings import Settings as ChatSettings
from gateway_service import clients

from .helpers import build_app, make_settings

CHUNKS = [StoredChunk("d:1:0", "Refunds in 30 days.", "Hostel SOP", "h.pdf", "pdf", 1, 0.8)]
SERVER_DOWN = "askNCU couldn't answer right now."


class Stream:
    finish_reason = "stop"
    provider = "gemini"

    def __init__(self, parts):
        self.parts = parts

    def __iter__(self):
        yield from self.parts


def use_transport(monkeypatch, transport) -> None:
    client = ChatClient("http://chat", async_transport=transport)
    monkeypatch.setattr(clients, "get_chat_client", lambda settings=None: client)


def use_chat_app(monkeypatch, retriever=lambda q: CHUNKS, parts=("Refunds in 30 days [1].",)):
    chat = create_chat_app(
        ChatSettings(_env_file=None, allowed_hosts=["chat"]),
        retriever=retriever,
        stream_chat=lambda m: Stream(list(parts)),
    )
    use_transport(monkeypatch, httpx.ASGITransport(app=chat))


def parse_sse(body: str) -> list[dict]:
    return [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: ")]


@pytest.fixture
def web() -> TestClient:
    return TestClient(build_app())


def test_cited_answer_through_the_proxy(web, monkeypatch):
    use_chat_app(monkeypatch)
    for _ in range(2):  # twice: a client cached across event loops would crash the second
        r = web.post("/chat", json={"question": "refund?", "history": []})
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        assert r.headers["cache-control"] == "no-cache" and r.headers["x-accel-buffering"] == "no"
        assert r.headers["x-frame-options"] == "DENY"  # the gateway's own middleware
        events = parse_sse(r.text)
        assert [e["type"] for e in events] == ["delta", "done"]
        assert events[-1]["verified"] is True and events[-1]["sources"][0]["n"] == 1
        assert events[-1]["provider"] == "gemini"  # additive fields pass through untouched


def test_gated_answer_through_the_proxy(web, monkeypatch):
    use_chat_app(monkeypatch, retriever=lambda q: [])
    done = parse_sse(web.post("/chat", json={"question": "write my essay"}).text)[-1]
    assert done["no_match"] is True and done["llm_called"] is False


def test_validation_error_passes_through_as_422(web, monkeypatch):
    use_chat_app(monkeypatch)
    r = web.post("/chat", json={"question": "x" * 1001})
    assert r.status_code == 422
    assert r.headers["content-type"].startswith("application/json")
    body = r.json()
    assert body["kind"] == "error" and "xxxx" not in r.text
    assert web.post("/chat", json={"question": "   "}).status_code == 422
    assert web.post("/chat", content=b"not json").status_code == 422


@pytest.mark.parametrize(
    "handler",
    [
        pytest.param(lambda r: (_ for _ in ()).throw(httpx.ConnectError("refused")), id="down"),
        pytest.param(lambda r: (_ for _ in ()).throw(httpx.ReadTimeout("slow")), id="timeout"),
        pytest.param(lambda r: httpx.Response(500, text="boom"), id="500-without-kind"),
        pytest.param(lambda r: httpx.Response(502, json={"kind": "busy", "detail": "x"}), id="502"),
        pytest.param(lambda r: httpx.Response(403, json={"kind": "error"}), id="guard-403"),
        pytest.param(lambda r: httpx.Response(400, text="Invalid host header"), id="bad-host"),
    ],
)
def test_chat_failures_are_503(web, monkeypatch, handler):
    use_transport(monkeypatch, httpx.MockTransport(handler))
    r = web.post("/chat", json={"question": "hi"})
    assert r.status_code == 503
    assert r.json() == {"detail": SERVER_DOWN}


def test_body_over_the_cap_is_413_and_never_forwarded(web, monkeypatch):
    def handler(request):
        raise AssertionError("must not be forwarded")

    use_transport(monkeypatch, httpx.MockTransport(handler))
    big = json.dumps({"question": "hi", "history": [], "pad": "x" * 1_100_000})
    assert web.post("/chat", content=big).status_code == 413
    declared = {"content-length": "1100000"}
    assert web.post("/chat", content=big, headers=declared).status_code == 413


def test_forwards_the_connecting_address_not_the_browsers_header(web, monkeypatch):
    seen = {}

    def handler(request: httpx.Request):
        seen.update(request.headers)
        seen["body"] = request.content
        done = {"type": "done", "answer": "a", "sources": [], "verified": False,
                "truncated": False, "no_match": True}  # fmt: skip
        return httpx.Response(200, content=f"data: {json.dumps(done)}\n\n".encode())

    use_transport(monkeypatch, httpx.MockTransport(handler))
    r = web.post("/chat", json={"question": "hi"}, headers={"X-Forwarded-For": "6.6.6.6"})
    assert r.status_code == 200
    assert seen["x-forwarded-for"] == "testclient"  # request.client.host, not the browser's
    assert seen[INTERNAL_HEADER.lower()] == "1"
    assert json.loads(seen["body"]) == {"question": "hi"}  # body passes through untouched


def test_stream_that_breaks_after_it_started_ends_with_the_error_event(web, monkeypatch):
    class Broken(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"type": "delta", "text": "Hi"}\n\n'
            raise httpx.ReadError("connection dropped")

    use_transport(monkeypatch, httpx.MockTransport(lambda r: httpx.Response(200, stream=Broken())))
    events = parse_sse(web.post("/chat", json={"question": "hi"}).text)
    assert [e["type"] for e in events] == ["delta", "error"]
    assert events[-1]["message"] == ERROR_MESSAGE


def _drive_and_disconnect_after_first_chunk(path_body: bytes, closed: list):
    async def run():
        sent = []
        disconnect = asyncio.Event()
        delivered = []

        async def receive():
            if not delivered:
                delivered.append(True)
                return {"type": "http.request", "body": path_body, "more_body": False}
            await disconnect.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            sent.append(message)
            if message["type"] == "http.response.body" and message.get("body"):
                disconnect.set()

        scope = {
            "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
            "path": "/chat", "raw_path": b"/chat", "query_string": b"",
            "headers": [(b"content-type", b"application/json")], "scheme": "http",
            "server": ("t", 80), "client": ("10.1.2.3", 1),
        }  # fmt: skip
        await asyncio.wait_for(build_app()(scope, receive, send), 60)
        # Checked here, before asyncio.run() finalises leftover async generators on its way
        # out, which would close the response late and hide a missing close.
        assert closed == [True]
        return sent

    return asyncio.run(run())


def test_browser_disconnect_closes_the_upstream_response(monkeypatch):
    closed = []

    class Body(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"type": "delta", "text": "Hi"}\n\n'
            await asyncio.sleep(30)  # the chat service is still generating
            yield b'data: {"type": "delta", "text": " there"}\n\n'

        async def aclose(self):
            closed.append(True)

    use_transport(monkeypatch, httpx.MockTransport(lambda r: httpx.Response(200, stream=Body())))
    sent = _drive_and_disconnect_after_first_chunk(json.dumps({"question": "hi"}).encode(), closed)
    first = next(m for m in sent if m["type"] == "http.response.body" and m.get("body"))
    assert first["body"] == b'data: {"type": "delta", "text": "Hi"}\n\n'


def test_disconnect_with_a_fast_upstream_also_closes(monkeypatch):
    closed = []

    class Body(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"type": "delta", "text": "Hi"}\n\n'
            yield b'data: {"type": "delta", "text": " there"}\n\n'

        async def aclose(self):
            closed.append(True)

    use_transport(monkeypatch, httpx.MockTransport(lambda r: httpx.Response(200, stream=Body())))
    _drive_and_disconnect_after_first_chunk(json.dumps({"question": "hi"}).encode(), closed)


def test_the_body_cap_comes_from_settings(monkeypatch):
    def handler(request):
        raise AssertionError("must not be forwarded")

    use_transport(monkeypatch, httpx.MockTransport(handler))
    web = TestClient(build_app(make_settings(max_chat_body_bytes=100)))
    assert web.post("/chat", json={"question": "x" * 200}).status_code == 413


def test_the_pages_largest_real_payload_is_forwarded_not_413(web, monkeypatch):
    """6 turns of 4000 Devanagari chars (3 bytes each in UTF-8) plus a 1000-char question."""
    seen = {}

    def handler(request: httpx.Request):
        seen["body"] = request.content
        done = {"type": "done", "answer": "a", "sources": [], "verified": False,
                "truncated": False, "no_match": True}  # fmt: skip
        return httpx.Response(200, content=f"data: {json.dumps(done)}\n\n".encode())

    use_transport(monkeypatch, httpx.MockTransport(handler))
    turns = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": "\u0905" * 4000}
        for i in range(6)
    ]
    payload = {"question": "\u0905" * 1000, "history": turns}
    body = json.dumps(payload, ensure_ascii=False).encode()
    assert len(body) > 64 * 1024  # the old cap would have refused it
    r = web.post("/chat", content=body, headers={"content-type": "application/json"})
    assert r.status_code == 200
    assert seen["body"] == body


def browser_parse(body: bytes) -> list[dict]:
    """What web/lib.js does: split on blank lines, JSON-parse data: blocks, skip malformed."""
    events = []
    for block in body.decode().split("\n\n"):
        data = "".join(ln[5:].strip() for ln in block.splitlines() if ln.startswith("data:"))
        try:
            events.append(json.loads(data))
        except ValueError:
            continue
    return events


def test_break_in_the_middle_of_a_frame_still_yields_the_error_event(web, monkeypatch):
    class Broken(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"type": "delta", "text": "Hi"}\n\n'
            yield b'data: {"type": "delta"'  # partial frame, no newline
            raise httpx.ReadError("connection dropped")

    use_transport(monkeypatch, httpx.MockTransport(lambda r: httpx.Response(200, stream=Broken())))
    r = web.post("/chat", json={"question": "hi"})
    events = browser_parse(r.content)
    assert [e["type"] for e in events] == ["delta", "error"]
    assert events[-1]["message"] == ERROR_MESSAGE
