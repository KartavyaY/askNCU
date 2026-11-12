"""LLM error classes and the error kinds services use on the wire."""

from typing import Literal, get_args

ErrorKind = Literal["busy", "blocked", "unreadable", "unavailable", "error"]
ERROR_KINDS: tuple[str, ...] = get_args(ErrorKind)


class LLMError(Exception):
    """The LLM call failed for a reason the user can't fix."""


class LLMConfigError(LLMError):
    """The provider rejected our credentials or model (HTTP 401/403/404): a setup
    problem on the llm service, not something a retry fixes."""


class LLMBusyError(LLMError):
    """Rate-limited or overloaded, even after retries and fallbacks."""


class LLMBlockedError(LLMError):
    """The provider refused to produce output (e.g. Gemini's recitation or
    safety filter). Retrying the same request won't help; rephrasing might."""

    def __init__(self, reason: str):
        super().__init__(f"output blocked ({reason})")
        self.reason = reason


def kind_for(exc: BaseException) -> ErrorKind:
    if isinstance(exc, LLMBusyError):
        return "busy"
    if isinstance(exc, LLMBlockedError):
        return "blocked"
    return "error"


class ServiceError(Exception):
    """A call to another askNCU service failed; `kind` says how callers should react."""

    def __init__(self, kind: ErrorKind, message: str = ""):
        super().__init__(message or kind)
        self.kind: ErrorKind = kind
