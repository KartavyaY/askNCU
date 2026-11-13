"""Answer a question: retrieve -> (gate) -> LLM -> validate citations.

Yields events the API turns into server-sent events:
  {"type": "delta", "text": "..."}                 streamed answer text
  {"type": "done", "answer", "sources", "verified", "truncated", "no_match",
   "provider", "llm_called"}   the last two are for the evals; the chat page ignores them
  {"type": "error", "message": "...", "llm_called", "provider"}   friendly message, no internals

`provider` is the LLM that answered (None when the question was gated); `llm_called` says
whether the LLM service was asked at all (False when gated or retrieval failed).
"""

import logging
from collections.abc import Callable, Iterator
from typing import Any

from askncu_core.chat import BUSY_MESSAGE, ERROR_MESSAGE
from askncu_core.clients.llm import TextStream
from askncu_core.errors import LLMBusyError
from askncu_core.schemas import StoredChunk
from chat_service import clients
from chat_service.citations import validate_citations
from chat_service.prompt import (
    NO_MATCH_MESSAGE,
    NOT_FOUND_PHRASE,
    Turn,
    build_messages,
    source_label,
)
from chat_service.settings import Settings, get_settings

log = logging.getLogger(__name__)

Event = dict[str, Any]


def _source_entry(n: int, chunk: StoredChunk) -> dict[str, Any]:
    return {
        "n": n,
        "label": source_label(chunk),
        "title": chunk.title,
        "source": chunk.source,
        "page": chunk.page,
        "doc_id": chunk.doc_id,
    }


def _error(message: str, llm_called: bool, stream: TextStream | None) -> Event:
    """An error event; `provider` is the LLM that was trying (None if it isn't known)."""
    return {
        "type": "error",
        "message": message,
        "llm_called": llm_called,
        "provider": getattr(stream, "provider", None),
    }


def answer(
    question: str,
    history: list[Turn] | None = None,
    *,
    retriever: Callable[[str], list[StoredChunk]] | None = None,
    stream_chat: Callable[[list[dict[str, str]]], TextStream] | None = None,
    settings: Settings | None = None,
) -> Iterator[Event]:
    settings = settings or get_settings()
    stream_chat = stream_chat or clients.get_llm_client(settings).stream_chat
    retriever = retriever or (lambda q: clients.get_search_client(settings).search(q).chunks)
    history = history or []

    try:
        chunks = retriever(question)
    except Exception:
        log.exception("Retrieval failed")
        yield {"type": "error", "message": ERROR_MESSAGE, "llm_called": False, "provider": None}
        return

    if not chunks:
        # Gate: nothing relevant in the documents, so don't call the LLM at all.
        yield {"type": "delta", "text": NO_MATCH_MESSAGE}
        yield {
            "type": "done",
            "answer": NO_MATCH_MESSAGE,
            "sources": [],
            "verified": False,
            "truncated": False,
            "no_match": True,
            "provider": None,
            "llm_called": False,
        }
        return

    messages = build_messages(
        question, chunks, history, settings.max_history_turns, settings.max_history_chars
    )
    parts: list[str] = []
    stream: TextStream | None = None
    llm_called = False
    deltas = None
    try:
        llm_called = True
        stream = stream_chat(messages)
        deltas = iter(stream)
        for delta in deltas:
            parts.append(delta)
            yield {"type": "delta", "text": delta}
    except LLMBusyError:
        log.warning("All LLM providers busy")
        yield _error(BUSY_MESSAGE, llm_called, stream)
        return
    except Exception:  # LLMError or anything unexpected: never a stack trace to the user
        log.exception("LLM call failed (provider=%s)", getattr(stream, "provider", None))
        yield _error(ERROR_MESSAGE, llm_called, stream)
        return
    finally:
        # If the consumer stops early (client disconnected), close the stream now so the
        # HTTP request to the llm service is released, not left to garbage collection.
        close = getattr(deltas, "close", None)
        if close is not None:
            close()

    text = "".join(parts).strip()
    if not text:  # e.g. prompt blocked by a safety filter
        log.warning("Empty LLM answer (finish=%s)", stream.finish_reason)
        yield _error(ERROR_MESSAGE, True, stream)
        return

    result = validate_citations(text, num_sources=len(chunks))
    normalised = result.text.lower().replace("’", "'")
    not_found = NOT_FOUND_PHRASE.lower().rstrip(".") in normalised
    yield {
        "type": "done",
        # The UI must replace the streamed text with this cleaned answer: raw
        # deltas may contain citation markers that failed validation.
        "answer": result.text,
        "sources": [_source_entry(n, chunks[n - 1]) for n in result.cited],
        "verified": bool(result.cited),
        # Cut off by length, or stopped for another reason (safety filter, unknown).
        "truncated": stream.finish_reason != "stop",
        "no_match": not_found and not result.cited,
        "provider": getattr(stream, "provider", None),
        "llm_called": True,
    }
