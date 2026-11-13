"""The e2e stub llm must keep honouring the real LLMClient contract (no Docker needed)."""

import pytest
from fastapi.testclient import TestClient

from askncu_core.clients.llm import LLMClient
from askncu_core.errors import LLMBusyError, LLMError
from askncu_core.http import INTERNAL_HEADER
from tests.e2e.stub_llm.app import create_app


def _client() -> LLMClient:
    http = TestClient(create_app(), base_url="http://llm")
    return LLMClient(client=http)


def test_stream_through_real_client():
    stream = _client().stream_chat([{"role": "user", "content": "q"}])
    text = "".join(stream)
    assert "[1]" in text
    assert stream.provider == "stub"
    assert stream.finish_reason == "stop"
    assert stream.model == "stub"


def test_info_through_real_client():
    info = _client().info()
    assert info["providers"] == ["stub"]
    assert info["ocr_model"] is None


def test_transcribe_is_busy_never_cached():
    # "unavailable" maps to busy in the real client: OCR off, nothing cached as unreadable.
    with pytest.raises(LLMBusyError):
        _client().transcribe(b"x", "p")


def test_internal_guard_applies():
    http = TestClient(create_app(), base_url="http://llm")
    assert http.post("/v1/chat/stream", json={"messages": []}).status_code == 403
    assert http.get("/health", headers={INTERNAL_HEADER: "1"}).status_code == 200
    assert TestClient(create_app(), base_url="http://evil").get("/health").status_code == 400


@pytest.mark.parametrize(
    "messages",
    [
        [],
        [{"role": "tool", "content": "x"}],
        [{"role": "user"}],
        [{"role": "user", "content": "x" * 100_001}],
        [{"role": "user", "content": "x"}] * 61,
    ],
    ids=["empty", "bad-role", "no-content", "too-long", "too-many"],
)
def test_invalid_stream_bodies_get_the_real_422_with_kind_error(messages):
    http = TestClient(create_app(), base_url="http://llm")
    r = http.post("/v1/chat/stream", json={"messages": messages}, headers={INTERNAL_HEADER: "1"})
    assert r.status_code == 422
    body = r.json()
    assert body["kind"] == "error"
    assert all(set(d) == {"loc", "msg", "type"} for d in body["detail"])  # no echoed input
    with pytest.raises(LLMError):  # the real client maps it to a plain error, never busy
        "".join(_client().stream_chat(messages))


def test_limit_sized_bodies_are_accepted():
    http = TestClient(create_app(), base_url="http://llm")
    msgs = [{"role": "assistant", "content": "x" * 100_000}] * 60
    r = http.post("/v1/chat/stream", json={"messages": msgs}, headers={INTERNAL_HEADER: "1"})
    assert r.status_code == 200
