"""llm service API. Providers are faked at the llm.py layer; no real API calls."""

import base64
import json

import pytest
from fastapi.testclient import TestClient

from askncu_core.errors import LLMBlockedError, LLMBusyError, LLMConfigError, LLMError
from askncu_core.http import INTERNAL_HEADER
from llm_service import llm
from llm_service.app import create_app
from llm_service.settings import Settings

KEY = "sk-secret-key-123"
MSGS = {"messages": [{"role": "user", "content": "hi"}]}


def make_settings(**kw) -> Settings:
    base = dict(
        _env_file=None,
        allowed_hosts=["testserver", "llm"],
        provider="gemini",
        gemini_api_key=KEY,
        gemini_model="gemini-test",
        groq_api_key="groq-" + KEY,
        groq_model="groq-test",
        metrics_enabled=True,
    )
    return Settings(**{**base, **kw})


def fake(parts, finish="stop", error=None, error_after=None):
    def provider(messages, settings):
        for i, p in enumerate(parts):
            if error_after is not None and i == error_after:
                raise error
            yield (p, None)
        if error is not None and error_after is None:
            raise error
        yield ("", finish)

    return provider


@pytest.fixture
def providers(monkeypatch):
    table = {}
    monkeypatch.setattr(llm, "_PROVIDERS", table)
    return table


def lines(resp) -> list[dict]:
    return [json.loads(x) for x in resp.text.splitlines() if x.strip()]


def client(**kw) -> TestClient:
    return TestClient(create_app(make_settings(**kw)), headers={INTERNAL_HEADER: "1"})


def test_stream_happy_path(providers):
    providers["gemini"] = fake(["Hello ", "[1]"])
    r = client().post("/v1/chat/stream", json=MSGS)
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("application/x-ndjson")
    assert lines(r) == [
        {"type": "delta", "text": "Hello "},
        {"type": "delta", "text": "[1]"},
        {"type": "done", "finish_reason": "stop", "provider": "gemini", "model": "gemini-test"},
    ]


def test_fallback_when_primary_busy_before_text(providers):
    providers["gemini"] = fake([], error=LLMBusyError("429"))
    providers["groq"] = fake(["From groq"], finish="length")
    c = client()
    r = c.post("/v1/chat/stream", json=MSGS)
    assert lines(r)[-1] == {
        "type": "done", "finish_reason": "length", "provider": "groq", "model": "groq-test",
    }  # fmt: skip
    text = c.get("/metrics").text
    assert 'llm_requests_total{outcome="busy",provider="gemini"} 1.0' in text
    assert 'llm_requests_total{outcome="fallback",provider="groq"} 1.0' in text
    assert "llm_time_to_first_token_seconds_count 1.0" in text


def test_ok_outcome_counted(providers):
    providers["gemini"] = fake(["x"])
    c = client()
    c.post("/v1/chat/stream", json=MSGS)
    assert 'llm_requests_total{outcome="ok",provider="gemini"} 1.0' in c.get("/metrics").text


def test_all_busy_is_503_busy(providers):
    providers["gemini"] = fake([], error=LLMBusyError("429"))
    providers["groq"] = fake([], error=LLMBusyError("429"))
    r = client().post("/v1/chat/stream", json=MSGS)
    assert (r.status_code, r.json()) == (503, {"kind": "busy"})


def test_llm_error_before_text_is_502(providers):
    providers["gemini"] = fake([], error=LLMError("400 bad"))
    providers["groq"] = fake(["not used"])
    c = client()
    r = c.post("/v1/chat/stream", json=MSGS)
    assert (r.status_code, r.json()) == (502, {"kind": "error"})
    assert 'llm_requests_total{outcome="error",provider="gemini"} 1.0' in c.get("/metrics").text


def test_not_configured_is_503_unavailable():
    r = client(gemini_api_key="", groq_api_key="").post("/v1/chat/stream", json=MSGS)
    assert (r.status_code, r.json()) == (503, {"kind": "unavailable"})


def test_busy_after_text_is_an_error_line(providers):
    providers["gemini"] = fake(["partial", "more"], error=LLMBusyError("503"), error_after=1)
    providers["groq"] = fake(["not used"])
    r = client().post("/v1/chat/stream", json=MSGS)
    assert r.status_code == 200
    assert lines(r) == [{"type": "delta", "text": "partial"}, {"type": "error", "kind": "busy"}]


def test_other_error_after_text_is_error_kind_error(providers):
    providers["gemini"] = fake(["partial", "more"], error=LLMError("boom"), error_after=1)
    r = client().post("/v1/chat/stream", json=MSGS)
    assert lines(r)[-1] == {"type": "error", "kind": "error"}


def test_empty_stream_is_only_done(providers):
    providers["gemini"] = fake([], finish="stop")
    r = client().post("/v1/chat/stream", json=MSGS)
    assert r.status_code == 200
    assert lines(r) == [
        {"type": "done", "finish_reason": "stop", "provider": "gemini", "model": "gemini-test"}
    ]


def test_chat_validation(providers):
    c = client()
    bad = {"messages": [{"role": "tool", "content": "x"}]}
    assert c.post("/v1/chat/stream", json=bad).status_code == 422
    huge = {"messages": [{"role": "user", "content": "x" * 100_001}]}
    assert c.post("/v1/chat/stream", json=huge).status_code == 422
    assert c.post("/v1/chat/stream", json={"messages": []}).status_code == 422
    r = c.post("/v1/chat/stream", json={})
    assert r.status_code == 422
    assert r.json()["kind"] == "error"  # shown as a generic error, never as "busy"


# ---------------------------------------------------------------- transcribe


def b64(data: bytes = b"\x89PNG") -> str:
    return base64.b64encode(data).decode()


def patch_transcribe(monkeypatch, result=None, error=None):
    def fake_transcribe(png, prompt, settings):
        if error:
            raise error
        return result

    monkeypatch.setattr(llm, "transcribe_image", fake_transcribe)


def test_transcribe_ok(monkeypatch):
    seen = []

    def fake_transcribe(png, prompt, settings):
        seen.append((png, prompt))
        return "| a | b |"

    monkeypatch.setattr(llm, "transcribe_image", fake_transcribe)
    c = client()
    r = c.post("/v1/transcribe", json={"png_b64": b64(), "prompt": "read"})
    assert (r.status_code, r.json()) == (200, {"text": "| a | b |", "model": "gemini-test"})
    assert seen == [(b"\x89PNG", "read")]
    assert 'llm_requests_total{outcome="ok",provider="gemini"} 1.0' in c.get("/metrics").text


@pytest.mark.parametrize(
    "error,status,body",
    [
        (LLMBusyError("429"), 503, {"kind": "busy"}),
        (LLMBlockedError("RECITATION"), 422, {"kind": "blocked", "reason": "RECITATION"}),
        (LLMError("400"), 502, {"kind": "unreadable"}),
    ],
)
def test_transcribe_errors(monkeypatch, error, status, body):
    patch_transcribe(monkeypatch, error=error)
    r = client().post("/v1/transcribe", json={"png_b64": b64(), "prompt": "p"})
    assert (r.status_code, r.json()) == (status, body)


def test_transcribe_unavailable_without_gemini(monkeypatch):
    patch_transcribe(monkeypatch, result="x")
    r = client(gemini_api_key="").post("/v1/transcribe", json={"png_b64": b64(), "prompt": "p"})
    assert (r.status_code, r.json()) == (503, {"kind": "unavailable"})


def test_transcribe_too_large_and_bad_base64(monkeypatch):
    patch_transcribe(monkeypatch, result="x")
    c = client()
    big = b64(b"\0" * (20 * 1024 * 1024 + 1))
    assert c.post("/v1/transcribe", json={"png_b64": big, "prompt": "p"}).status_code == 413
    assert c.post("/v1/transcribe", json={"png_b64": "!!!", "prompt": "p"}).status_code == 422


# ---------------------------------------------------------------- info


def test_info_lists_providers_and_never_a_key():
    r = client().get("/v1/info")
    assert r.json() == {
        "providers": ["gemini", "groq"],
        "primary": "gemini",
        "models": {"gemini": "gemini-test", "groq": "groq-test"},
        "ocr_model": "gemini-test",
    }
    assert KEY not in r.text
    r = client(provider="groq", gemini_api_key="").get("/v1/info")
    assert r.json()["providers"] == ["groq"]
    assert r.json()["ocr_model"] is None
    assert KEY not in r.text


def test_health_and_metrics_default_on():
    c = client()
    assert c.get("/health").json() == {"status": "ok"}
    assert c.get("/metrics").status_code == 200


# ---------------------------------------------------------------- settings


def test_settings_env_names(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GEMINI_API_KEY", "k1")
    monkeypatch.setenv("GEMINI_MODEL", "m1")
    monkeypatch.setenv("GROQ_API_KEY", "k2")
    monkeypatch.setenv("GROQ_MODEL", "m2")
    monkeypatch.setenv("LLM_MAX_TOKENS", "123")
    monkeypatch.setenv("LLM_TEMPERATURE", "0.5")
    monkeypatch.delenv("LLM_METRICS_ENABLED", raising=False)
    s = Settings(_env_file=None)
    assert s.provider == "groq"
    assert s.gemini_api_key.get_secret_value() == "k1"
    assert (s.gemini_model, s.groq_model) == ("m1", "m2")
    assert s.groq_api_key.get_secret_value() == "k2"
    assert (s.max_tokens, s.temperature) == (123, 0.5)
    assert s.metrics_enabled is True
    assert "k1" not in repr(s)


def test_validation_errors_do_not_echo_the_prompt(providers):
    secret = "my private question"
    r = client().post("/v1/chat/stream", json={"messages": [{"role": "robot", "content": secret}]})
    assert r.status_code == 422 and r.json()["kind"] == "error"
    assert secret not in r.text


def test_oversize_png_is_rejected_before_decoding_as_unreadable(monkeypatch):
    patch_transcribe(monkeypatch, result="x")
    too_big = "A" * (20 * 1024 * 1024 * 4 // 3 + 8)
    r = client().post("/v1/transcribe", json={"png_b64": too_big, "prompt": "p"})
    assert (r.status_code, r.json()["kind"]) == (413, "unreadable")


def test_provider_header_is_sent_with_the_response(providers):
    providers["gemini"] = fake([], error=LLMBusyError("429"))
    providers["groq"] = fake(["x"])
    r = client().post("/v1/chat/stream", json=MSGS)
    assert r.headers["x-llm-provider"] == "groq"


def test_config_errors_map_to_error_and_unavailable(providers, monkeypatch, caplog):
    providers["gemini"] = fake([], error=LLMConfigError("gemini 401"))
    providers["groq"] = fake(["not used"])  # a bad key is not retried elsewhere
    r = client().post("/v1/chat/stream", json=MSGS)
    assert (r.status_code, r.json()) == (502, {"kind": "error"})

    patch_transcribe(monkeypatch, error=LLMConfigError("gemini 404"))
    r = client().post("/v1/transcribe", json={"png_b64": b64(), "prompt": "p"})
    assert (r.status_code, r.json()) == (503, {"kind": "unavailable"})


def test_health_and_info_do_not_use_the_threadpool():
    import inspect

    routes = {
        r.path: r.endpoint for r in create_app(make_settings()).routes if hasattr(r, "endpoint")
    }
    assert inspect.iscoroutinefunction(routes["/health"])
    assert inspect.iscoroutinefunction(routes["/v1/info"])


def test_abandoned_ndjson_stream_closes_the_provider_stream(monkeypatch):
    """The client disconnects after the first line: the provider generator is closed
    right away, without waiting for garbage collection."""
    import asyncio

    closed = []

    def provider(messages, settings):
        try:
            for part in ("one", "two", "three"):
                yield (part, None)
        finally:
            closed.append(True)

    monkeypatch.setattr(llm, "_PROVIDERS", {"gemini": provider})
    app = create_app(make_settings(groq_api_key=""))
    body = json.dumps(MSGS).encode()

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
                disconnect.set()  # hang up after the first line

        scope = {
            "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
            "path": "/v1/chat/stream", "raw_path": b"/v1/chat/stream", "query_string": b"",
            "headers": [
                (b"content-type", b"application/json"), (b"host", b"testserver"),
                (INTERNAL_HEADER.lower().encode(), b"1"),
            ], "scheme": "http",
            "server": ("t", 80), "client": ("t", 1),
        }  # fmt: skip
        await asyncio.wait_for(app(scope, receive, send), 60)

    asyncio.run(run())
    assert closed == [True]


# ------------------------------------------------------------ internal guard


def test_changes_without_the_internal_header_are_403_kind_error_and_call_no_provider(providers):
    called = []

    def spy(messages, settings):
        called.append(1)
        yield ("x", None)
        yield ("", "stop")

    providers["gemini"] = spy
    raw = TestClient(create_app(make_settings()))  # no header
    for path, body in (
        ("/v1/chat/stream", MSGS),
        ("/v1/transcribe", {"png_b64": "AAAA", "prompt": "p"}),
    ):
        r = raw.post(path, json=body)
        assert r.status_code == 403
        # callers branch on kind: a missing header is a caller bug, so plain "error"
        assert r.json() == {"kind": "error", "detail": "Missing internal request header."}
        r = raw.post(path, json=body, headers={INTERNAL_HEADER: "no"})
        assert r.status_code == 403
    assert called == []
    assert (
        TestClient(create_app(make_settings()), headers={INTERNAL_HEADER: "1"})
        .post("/v1/chat/stream", json=MSGS)
        .status_code
        == 200
    )
    assert called == [1]


def test_bad_host_is_400(providers):
    c = client()
    r = c.post("/v1/chat/stream", json=MSGS, headers={"host": "evil.example"})
    assert r.status_code == 400
    assert c.get("/health", headers={"host": "evil.example"}).status_code == 400


def test_read_only_routes_need_no_header():
    raw = TestClient(create_app(make_settings()))
    assert raw.get("/health").status_code == 200
    assert raw.get("/metrics").status_code == 200
    assert raw.get("/v1/info").status_code == 200


def test_default_allowed_hosts_include_the_compose_name(monkeypatch):
    monkeypatch.delenv("LLM_ALLOWED_HOSTS", raising=False)
    assert Settings(_env_file=None).allowed_hosts == ["127.0.0.1", "localhost", "llm"]


def test_allowed_hosts_come_from_the_env_as_json(monkeypatch):
    monkeypatch.setenv("LLM_ALLOWED_HOSTS", '["llm.internal"]')
    assert Settings(_env_file=None).allowed_hosts == ["llm.internal"]
