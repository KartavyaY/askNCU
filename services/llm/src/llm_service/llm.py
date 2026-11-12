"""The only module that talks to LLM providers (Gemini and Groq). Lives in the llm service.

`stream_chat(messages)` takes OpenAI-style messages (system/user/assistant) and
returns an `LLMStream`. Providers are tried in order: the configured primary,
then the other one if it is configured. A provider that is busy (rate limit or
overload) *before producing any text* is skipped in favour of the next one.
"""

import logging
from collections.abc import Callable, Iterator
from functools import lru_cache

import groq
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from askncu_core.errors import LLMBlockedError, LLMBusyError, LLMConfigError, LLMError
from llm_service.settings import Provider, Settings, get_settings

log = logging.getLogger(__name__)

Messages = list[dict[str, str]]

# HTTP status codes that mean "try again later / try another provider".
_BUSY_CODES = {429, 500, 503}
# Credentials or model name rejected: a setup problem, never retried or cached.
_CONFIG_CODES = {401, 403, 404}
_TIMEOUT_S = 60


def _warn_config(provider: str, code: int, what: str) -> None:
    log.warning("%s rejected the request (HTTP %s): check %s", provider, code, what)


def _network_errors() -> tuple[type[BaseException], ...]:
    """Transport-level errors (timeouts, connection failures) from any HTTP
    library the SDKs may use."""
    errors: list[type[BaseException]] = [TimeoutError, ConnectionError]
    for module in ("httpx", "httpx2", "requests", "aiohttp"):
        try:
            mod = __import__(module)
        except ImportError:
            continue
        for name in ("TransportError", "RequestException", "ClientError"):
            if isinstance(getattr(mod, name, None), type):
                errors.append(getattr(mod, name))
    return tuple(errors)


_NETWORK_ERRORS = _network_errors()


class LLMStream:
    """Iterate to get text deltas; `finish_reason` ("stop", "length", ...) and
    `provider` are set once text starts or iteration ends."""

    def __init__(
        self,
        attempts: list[tuple[str, Callable[[], Iterator[tuple[str, str | None]]]]],
        on_attempt: Callable[[str, str], None] | None = None,
    ):
        """`on_attempt(provider, outcome)` is told how each provider went: "ok",
        "fallback" (answered after an earlier provider was busy), "busy" or "error"."""
        self._attempts = attempts
        self._on_attempt = on_attempt or (lambda provider, outcome: None)
        self.finish_reason: str | None = None
        self.provider: str | None = None

    def __iter__(self) -> Iterator[str]:
        last_busy: LLMBusyError | None = None
        for name, start in self._attempts:
            produced = False
            try:
                for text, finish in start():
                    if text:
                        if not produced:
                            self.provider = name
                        produced = True
                        yield text
                    if finish:
                        self.finish_reason = finish
                self.provider = self.provider or name
                self._on_attempt(name, "fallback" if last_busy else "ok")
                return
            except LLMBusyError as exc:
                self._on_attempt(name, "busy")
                if produced:  # can't switch providers mid-answer
                    raise
                log.warning("%s is busy (%s); trying next provider", name, exc)
                last_busy = exc
            except LLMError:
                self._on_attempt(name, "error")
                raise
        raise last_busy or LLMBusyError("no LLM provider configured")


# ---------------------------------------------------------------- Gemini


@lru_cache
def _gemini_client(api_key: str) -> genai.Client:
    return genai.Client(
        api_key=api_key,
        http_options=genai_types.HttpOptions(
            timeout=_TIMEOUT_S * 1000,  # milliseconds
            # Brief retry on rate limit / overload before falling back.
            retry_options=genai_types.HttpRetryOptions(
                attempts=2, initial_delay=1.0, max_delay=4.0, http_status_codes=[429, 503]
            ),
        ),
    )


def _gemini_finish(reason: object) -> str | None:
    if reason is None:
        return None
    name = getattr(reason, "name", str(reason)).upper()
    if name in ("FINISH_REASON_UNSPECIFIED", ""):
        return None
    return {"STOP": "stop", "MAX_TOKENS": "length"}.get(name, name.lower())


def _to_gemini(messages: Messages) -> tuple[str | None, list[genai_types.Content]]:
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system") or None
    contents = [
        genai_types.Content(
            role="model" if m["role"] == "assistant" else "user",
            parts=[genai_types.Part(text=m["content"])],
        )
        for m in messages
        if m["role"] in ("user", "assistant")
    ]
    return system, contents


def _gemini_stream(messages: Messages, s: Settings) -> Iterator[tuple[str, str | None]]:
    system, contents = _to_gemini(messages)
    config = genai_types.GenerateContentConfig(
        system_instruction=system,
        max_output_tokens=s.max_tokens,
        temperature=s.temperature,
    )
    try:
        client = _gemini_client(s.gemini_api_key.get_secret_value())
        for chunk in client.models.generate_content_stream(
            model=s.gemini_model, contents=contents, config=config
        ):
            finish = _gemini_finish(chunk.candidates[0].finish_reason) if chunk.candidates else None
            yield (chunk.text or "", finish)
    except genai_errors.APIError as exc:
        if exc.code in _BUSY_CODES:
            raise LLMBusyError(f"gemini {exc.code}") from exc
        if exc.code in _CONFIG_CODES:
            _warn_config("gemini", exc.code, "GEMINI_API_KEY / GEMINI_MODEL")
            raise LLMConfigError(f"gemini {exc.code}") from exc
        raise LLMError(f"gemini {exc.code}: {exc.message}") from exc
    except _NETWORK_ERRORS as exc:
        # Timeouts / connection errors come from the HTTP library, not as
        # APIError. Treat them as "unavailable" so the fallback can answer.
        raise LLMBusyError(f"gemini unreachable: {type(exc).__name__}") from exc


# ------------------------------------------------------------------ Groq


@lru_cache
def _groq_client(api_key: str) -> groq.Groq:
    # max_retries: the SDK retries 429/5xx with backoff before raising.
    return groq.Groq(api_key=api_key, max_retries=2, timeout=_TIMEOUT_S)


def _groq_stream(messages: Messages, s: Settings) -> Iterator[tuple[str, str | None]]:
    try:
        raw = _groq_client(s.groq_api_key.get_secret_value()).chat.completions.create(
            model=s.groq_model,
            messages=messages,
            max_tokens=s.max_tokens,
            temperature=s.temperature,
            stream=True,
        )
        for chunk in raw:
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            yield ((choice.delta.content if choice.delta else None) or "", choice.finish_reason)
    except groq.RateLimitError as exc:
        raise LLMBusyError("groq 429") from exc
    except groq.APIConnectionError as exc:  # includes APITimeoutError
        raise LLMBusyError(f"groq unreachable: {type(exc).__name__}") from exc
    except groq.APIStatusError as exc:
        if exc.status_code in _BUSY_CODES:
            raise LLMBusyError(f"groq {exc.status_code}") from exc
        if exc.status_code in _CONFIG_CODES:
            _warn_config("groq", exc.status_code, "GROQ_API_KEY / GROQ_MODEL")
            raise LLMConfigError(f"groq {exc.status_code}") from exc
        raise LLMError(f"groq {exc.status_code}") from exc
    except groq.APIError as exc:
        raise LLMError(str(exc)) from exc


# ---------------------------------------------------------------- public

_PROVIDERS: dict[Provider, Callable[[Messages, Settings], Iterator[tuple[str, str | None]]]] = {
    "gemini": _gemini_stream,
    "groq": _groq_stream,
}


def _configured(name: Provider, s: Settings) -> bool:
    if name == "gemini":
        return bool(s.gemini_api_key.get_secret_value() and s.gemini_model)
    return bool(s.groq_api_key.get_secret_value() and s.groq_model)


def provider_order(s: Settings) -> list[Provider]:
    """Primary first, then the other provider; only configured ones."""
    others = [p for p in _PROVIDERS if p != s.provider]
    return [p for p in [s.provider, *others] if _configured(p, s)]


def stream_chat(
    messages: Messages,
    settings: Settings | None = None,
    on_attempt: Callable[[str, str], None] | None = None,
) -> LLMStream:
    s = settings or get_settings()
    order = provider_order(s)
    if not order:
        raise LLMError("No LLM provider configured: set GEMINI_* or GROQ_* in .env")
    attempts = [(name, lambda fn=_PROVIDERS[name]: fn(messages, s)) for name in order]
    return LLMStream(attempts, on_attempt)


# ---------------------------------------------------------- image → text


def transcribe_image(png: bytes, prompt: str, settings: Settings | None = None) -> str:
    """Ask Gemini to read a page image (used for PDF pages with no text layer).

    Gemini only: none of the configured Groq models accept images.
    Raises LLMBusyError (retry later) or LLMError.
    """
    s = settings or get_settings()
    if not _configured("gemini", s):
        raise LLMError("Reading page images needs GEMINI_API_KEY and GEMINI_MODEL in .env")
    config = genai_types.GenerateContentConfig(max_output_tokens=8000, temperature=0.0)
    contents = [genai_types.Part.from_bytes(data=png, mime_type="image/png"), prompt]
    try:
        client = _gemini_client(s.gemini_api_key.get_secret_value())
        resp = client.models.generate_content(
            model=s.gemini_model, contents=contents, config=config
        )
    except genai_errors.APIError as exc:
        if exc.code in _BUSY_CODES:
            raise LLMBusyError(f"gemini {exc.code}") from exc
        if exc.code in _CONFIG_CODES:
            _warn_config("gemini", exc.code, "GEMINI_API_KEY / GEMINI_MODEL")
            raise LLMConfigError(f"gemini {exc.code}") from exc
        raise LLMError(f"gemini {exc.code}: {exc.message}") from exc
    except _NETWORK_ERRORS as exc:
        raise LLMBusyError(f"gemini unreachable: {type(exc).__name__}") from exc

    feedback = getattr(resp, "prompt_feedback", None)
    if not resp.candidates and feedback is not None and feedback.block_reason:
        raise LLMBlockedError(str(getattr(feedback.block_reason, "name", feedback.block_reason)))
    finish = _gemini_finish(resp.candidates[0].finish_reason) if resp.candidates else None
    text = (resp.text or "").strip()
    if finish in ("recitation", "safety", "prohibited_content", "blocklist", "spii"):
        raise LLMBlockedError(finish)
    if not text:
        raise LLMError(f"gemini returned no text for the image (finish={finish})")
    if finish != "stop":
        raise LLMError(f"gemini stopped early reading the image (finish={finish})")
    return text
