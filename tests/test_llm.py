"""llm.py provider order and fallback. No real API calls: providers are faked."""

import pytest

from askncu.chat import llm
from askncu.config import Settings


def make_settings(**kw) -> Settings:
    base = dict(
        _env_file=None,
        llm_provider="gemini",
        gemini_api_key="g-key",
        gemini_model="gemini-test",
        groq_api_key="q-key",
        groq_model="groq-test",
    )
    base.update(kw)
    return Settings(**base)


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


def test_order_primary_first_then_configured_fallback():
    assert llm.provider_order(make_settings()) == ["gemini", "groq"]
    assert llm.provider_order(make_settings(llm_provider="groq")) == ["groq", "gemini"]
    assert llm.provider_order(make_settings(groq_api_key="")) == ["gemini"]
    assert llm.provider_order(make_settings(gemini_model="")) == ["groq"]


def test_no_provider_configured_raises():
    s = make_settings(gemini_api_key="", groq_api_key="")
    with pytest.raises(llm.LLMError):
        llm.stream_chat([{"role": "user", "content": "hi"}], s)


def test_primary_used_when_healthy(providers):
    providers["gemini"] = fake(["Hello ", "[1]"])
    providers["groq"] = fake(["should not run"])
    stream = llm.stream_chat([], make_settings())
    assert "".join(stream) == "Hello [1]"
    assert (stream.provider, stream.finish_reason) == ("gemini", "stop")


def test_falls_back_when_primary_busy_before_text(providers):
    providers["gemini"] = fake([], error=llm.LLMBusyError("429"))
    providers["groq"] = fake(["From groq"], finish="length")
    stream = llm.stream_chat([], make_settings())
    assert "".join(stream) == "From groq"
    assert (stream.provider, stream.finish_reason) == ("groq", "length")


def test_no_fallback_once_text_started(providers):
    providers["gemini"] = fake(["partial", "more"], error=llm.LLMBusyError("503"), error_after=1)
    providers["groq"] = fake(["should not run"])
    stream = llm.stream_chat([], make_settings())
    got = []
    with pytest.raises(llm.LLMBusyError):
        for t in stream:
            got.append(t)
    assert got == ["partial"]


def test_all_busy_raises_busy(providers):
    providers["gemini"] = fake([], error=llm.LLMBusyError("429"))
    providers["groq"] = fake([], error=llm.LLMBusyError("429"))
    with pytest.raises(llm.LLMBusyError):
        list(llm.stream_chat([], make_settings()))


def test_non_busy_error_does_not_fall_back(providers):
    providers["gemini"] = fake([], error=llm.LLMError("400 bad request"))
    providers["groq"] = fake(["should not run"])
    with pytest.raises(llm.LLMError) as info:
        list(llm.stream_chat([], make_settings()))
    assert not isinstance(info.value, llm.LLMBusyError)


def test_gemini_message_conversion():
    system, contents = llm._to_gemini(
        [
            {"role": "system", "content": "rules"},
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "q2"},
        ]
    )
    assert system == "rules"
    assert [(c.role, c.parts[0].text) for c in contents] == [
        ("user", "q1"),
        ("model", "a1"),
        ("user", "q2"),
    ]


def test_gemini_finish_reason_mapping():
    class R:
        def __init__(self, name):
            self.name = name

    assert llm._gemini_finish(R("STOP")) == "stop"
    assert llm._gemini_finish(R("MAX_TOKENS")) == "length"
    assert llm._gemini_finish(R("SAFETY")) == "safety"
    assert llm._gemini_finish(None) is None


# ---- SDK-level error mapping (fake clients, no network) ----

from types import SimpleNamespace  # noqa: E402

import groq  # noqa: E402
import httpx  # noqa: E402
from google.genai import errors as genai_errors  # noqa: E402


class _FakeGemini:
    def __init__(self, behaviour):
        self.models = SimpleNamespace(generate_content_stream=behaviour)


def _gemini_with(monkeypatch, behaviour):
    monkeypatch.setattr(llm, "_gemini_client", lambda key: _FakeGemini(behaviour))


def _gemini_chunk(text, finish=None):
    cand = SimpleNamespace(finish_reason=SimpleNamespace(name=finish) if finish else None)
    return SimpleNamespace(text=text, candidates=[cand])


def test_gemini_stream_parses_chunks(monkeypatch):
    _gemini_with(
        monkeypatch, lambda **kw: iter([_gemini_chunk("Hi "), _gemini_chunk("[1]", "STOP")])
    )
    out = list(llm._gemini_stream([{"role": "user", "content": "q"}], make_settings()))
    assert out == [("Hi ", None), ("[1]", "stop")]


def test_gemini_blocked_prompt_yields_nothing(monkeypatch):
    _gemini_with(monkeypatch, lambda **kw: iter([SimpleNamespace(text=None, candidates=[])]))
    assert list(llm._gemini_stream([], make_settings())) == [("", None)]


@pytest.mark.parametrize("code,busy", [(429, True), (503, True), (400, False)])
def test_gemini_api_errors_mapped(monkeypatch, code, busy):
    def raise_(**kw):
        raise genai_errors.APIError(code, {"error": {"message": "x", "status": "X"}})

    _gemini_with(monkeypatch, raise_)
    with pytest.raises(llm.LLMError) as info:
        list(llm._gemini_stream([], make_settings()))
    assert isinstance(info.value, llm.LLMBusyError) is busy


def test_gemini_network_error_is_busy_so_fallback_runs(monkeypatch):
    def raise_(**kw):
        raise httpx.ConnectTimeout("timed out")

    _gemini_with(monkeypatch, raise_)
    with pytest.raises(llm.LLMBusyError):
        list(llm._gemini_stream([], make_settings()))


def _groq_with(monkeypatch, create):
    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(llm, "_groq_client", lambda key: fake)


_REQ = httpx.Request("POST", "https://api.groq.com/x")


@pytest.mark.parametrize(
    "exc,busy",
    [
        (groq.RateLimitError("rl", response=httpx.Response(429, request=_REQ), body=None), True),
        (groq.APIConnectionError(request=_REQ), True),
        (
            groq.InternalServerError("x", response=httpx.Response(503, request=_REQ), body=None),
            True,
        ),
        (groq.BadRequestError("x", response=httpx.Response(400, request=_REQ), body=None), False),
    ],
)
def test_groq_errors_mapped(monkeypatch, exc, busy):
    def create(**kw):
        raise exc

    _groq_with(monkeypatch, create)
    with pytest.raises(llm.LLMError) as info:
        list(llm._groq_stream([], make_settings()))
    assert isinstance(info.value, llm.LLMBusyError) is busy


def test_groq_stream_skips_empty_choices_and_none_delta(monkeypatch):
    chunks = [
        SimpleNamespace(choices=[]),
        SimpleNamespace(choices=[SimpleNamespace(delta=None, finish_reason=None)]),
        SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content="ok"), finish_reason="stop")]
        ),
    ]
    _groq_with(monkeypatch, lambda **kw: iter(chunks))
    assert list(llm._groq_stream([], make_settings())) == [("", None), ("ok", "stop")]
