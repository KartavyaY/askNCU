"""The chat service's HTTP contract: SSE events, validation, guard, health, metrics."""

import asyncio
import json

from fastapi.testclient import TestClient

from askncu_core.http import INTERNAL_HEADER
from askncu_core.schemas import StoredChunk
from chat_service.app import create_app
from chat_service.settings import Settings

CHUNKS = [StoredChunk("d:1:0", "Refunds in 30 days.", "Hostel SOP", "h.pdf", "pdf", 1, 0.8)]


class Stream:
    finish_reason = "stop"
    provider = "gemini"

    def __init__(self, parts):
        self.parts = parts

    def __iter__(self):
        yield from self.parts


def make(settings, retriever=lambda q: CHUNKS, stream_chat=None):
    app = create_app(
        settings, retriever=retriever, stream_chat=stream_chat or (lambda m: Stream(["Hi [1]"]))
    )
    return TestClient(app, headers={INTERNAL_HEADER: "1"})


def parse_sse(body: str) -> list[dict]:
    return [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: ")]


def test_chat_streams_events_with_the_sse_headers(settings):
    seen = {}

    def stream_chat(messages):
        seen["messages"] = messages
        return Stream(["Refunds in 30 days ", "[1]."])

    r = make(settings, stream_chat=stream_chat).post(
        "/chat",
        json={"question": "  refund?  ", "history": [{"role": "user", "content": "hello"}]},
    )
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    assert r.headers["cache-control"] == "no-cache" and r.headers["x-accel-buffering"] == "no"
    events = parse_sse(r.text)
    assert [e["type"] for e in events] == ["delta", "delta", "done"]
    done = events[-1]
    assert done["verified"] is True and [s["n"] for s in done["sources"]] == [1]
    assert done["provider"] == "gemini" and done["llm_called"] is True
    assert seen["messages"][1] == {"role": "user", "content": "hello"}  # history was used
    assert seen["messages"][-1]["content"].endswith("refund?")  # question was stripped


def test_gated_question_never_calls_the_llm(settings):
    def boom(messages):
        raise AssertionError("LLM must not be called")

    r = make(settings, retriever=lambda q: [], stream_chat=boom).post(
        "/chat", json={"question": "write my essay"}
    )
    done = parse_sse(r.text)[-1]
    assert done["no_match"] is True and done["llm_called"] is False and done["provider"] is None


def test_sse_line_format_is_unchanged(settings):
    r = make(settings, stream_chat=lambda m: Stream(["Hi [1]"])).post(
        "/chat", json={"question": "q"}
    )
    assert r.text.startswith('data: {"type": "delta", "text": "Hi [1]"}\n\n')


def test_rejects_empty_and_too_long_questions(settings):
    client = make(settings)
    assert client.post("/chat", json={"question": "   "}).status_code == 422
    too_long = "x" * (settings.max_question_chars + 1)
    r = client.post("/chat", json={"question": too_long})
    assert r.status_code == 422
    assert r.json()["kind"] == "error"
    assert "xxxx" not in r.text  # the question is never echoed
    assert (
        client.post("/chat", json={"question": "x" * settings.max_question_chars}).status_code
        == 200
    )


def test_question_limit_comes_from_settings():
    s = Settings(_env_file=None, max_question_chars=5, allowed_hosts=["testserver"])
    client = make(s)
    assert client.post("/chat", json={"question": "123456"}).status_code == 422
    assert client.post("/chat", json={"question": "12345"}).status_code == 200


def test_rejects_bad_history(settings):
    client = make(settings)
    bad_role = {"question": "hi", "history": [{"role": "system", "content": "evil"}]}
    assert client.post("/chat", json=bad_role).status_code == 422
    too_long = {"question": "hi", "history": [{"role": "user", "content": "x" * 4001}]}
    assert client.post("/chat", json=too_long).status_code == 422
    too_many = {"question": "hi", "history": [{"role": "user", "content": "x"}] * 41}
    assert client.post("/chat", json=too_many).status_code == 422
    ok = {"question": "hi", "history": [{"role": "user", "content": "x"}] * 40}
    assert client.post("/chat", json=ok).status_code == 200


def test_validation_error_does_not_echo_history(settings):
    body = {"question": "hi", "history": [{"role": "system", "content": "SECRET-TEXT"}]}
    r = make(settings).post("/chat", json=body)
    assert r.status_code == 422 and "SECRET-TEXT" not in r.text


def test_internal_guard(settings):
    plain = TestClient(create_app(settings, retriever=lambda q: CHUNKS))  # no header
    r = plain.post("/chat", json={"question": "hi"})
    assert r.status_code == 403 and r.json()["kind"] == "error"
    assert plain.get("/health").json() == {"status": "ok"}
    bad_host = TestClient(
        create_app(settings), base_url="http://evil.example", headers={INTERNAL_HEADER: "1"}
    )
    assert bad_host.get("/health").status_code == 400


def test_metrics_include_chat_latency(settings):
    s = settings.model_copy(update={"metrics_enabled": True})
    client = make(s)
    client.post("/chat", json={"question": "hi"})
    metrics = client.get("/metrics").text
    assert "chat_latency_seconds_count 1.0" in metrics


def test_sse_disconnect_closes_the_answer_generator(settings, monkeypatch):
    """Client hangs up after the first SSE event: the answer generator (and so the llm
    stream under it) is closed immediately."""
    from chat_service import app as app_module

    closed = []

    def fake_answer(question, history, **kwargs):
        try:
            yield {"type": "delta", "text": "Hi"}
            yield {"type": "delta", "text": " there"}
        finally:
            closed.append(True)

    monkeypatch.setattr(app_module, "answer", fake_answer)
    app = create_app(settings)
    body = json.dumps({"question": "hi"}).encode()

    async def run():
        sent = []
        disconnect = asyncio.Event()
        delivered = []

        async def receive():
            if not delivered:
                delivered.append(True)
                return {"type": "http.request", "body": body, "more_body": False}
            await disconnect.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            sent.append(message)
            if message["type"] == "http.response.body" and message.get("body"):
                disconnect.set()

        scope = {
            "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
            "path": "/chat", "raw_path": b"/chat", "query_string": b"",
            "headers": [
                (b"content-type", b"application/json"),
                (b"host", b"chat"),
                (INTERNAL_HEADER.lower().encode(), b"1"),
            ],
            "scheme": "http", "server": ("chat", 80), "client": ("t", 1),
        }  # fmt: skip
        await asyncio.wait_for(app(scope, receive, send), 60)
        return sent

    sent = asyncio.run(run())
    assert closed == [True]
    first = next(m for m in sent if m["type"] == "http.response.body" and m.get("body"))
    assert first["body"] == b'data: {"type": "delta", "text": "Hi"}\n\n'


def test_default_settings():
    s = Settings(_env_file=None)
    assert (s.max_question_chars, s.max_history_turns, s.max_history_chars) == (1000, 6, 4000)
    assert s.llm_read_timeout_s == 320  # Gemini ~125 s + Groq ~180 s before the first text
    assert (s.llm_connect_timeout_s, s.search_timeout_s) == (5, 30)
    assert s.allowed_hosts == ["127.0.0.1", "localhost", "chat"]
    assert s.metrics_enabled is True and not s.otel_exporter_otlp_endpoint
    assert not hasattr(s, "url") and not hasattr(s, "timeout_s")
