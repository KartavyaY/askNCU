"""Answer a question: retrieve -> (gate) -> LLM -> validate citations.

Yields events the API turns into server-sent events:
  {"type": "delta", "text": "..."}                 streamed answer text
  {"type": "done", "answer", "sources", "verified", "truncated", "no_match"}
  {"type": "error", "message": "..."}              friendly message, no internals
"""

import logging
from collections.abc import Callable, Iterator
from typing import Any

from askncu import clients
from askncu.chat.citations import validate_citations
from askncu.chat.prompt import (
    NO_MATCH_MESSAGE,
    NOT_FOUND_PHRASE,
    Turn,
    build_messages,
    source_label,
)
from askncu.config import Settings, get_settings
from askncu_core.clients.llm import TextStream
from askncu_core.errors import LLMBusyError
from askncu_core.schemas import StoredChunk

log = logging.getLogger(__name__)

BUSY_MESSAGE = "askNCU is busy right now. Please try again in a minute."
ERROR_MESSAGE = "Something went wrong while answering. Please try again."

Event = dict[str, Any]


def _source_entry(n: int, chunk: StoredChunk) -> dict[str, Any]:
    return {
        "n": n,
        "label": source_label(chunk),
        "title": chunk.title,
        "source": chunk.source,
        "page": chunk.page,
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
        yield {"type": "error", "message": ERROR_MESSAGE}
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
        }
        return

    messages = build_messages(
        question, chunks, history, settings.max_history_turns, settings.max_history_chars
    )
    parts: list[str] = []
    stream: TextStream | None = None
    deltas = None
    try:
        stream = stream_chat(messages)
        deltas = iter(stream)
        for delta in deltas:
            parts.append(delta)
            yield {"type": "delta", "text": delta}
    except LLMBusyError:
        log.warning("All LLM providers busy")
        yield {"type": "error", "message": BUSY_MESSAGE}
        return
    except Exception:  # LLMError or anything unexpected: never a stack trace to the user
        log.exception("LLM call failed (provider=%s)", getattr(stream, "provider", None))
        yield {"type": "error", "message": ERROR_MESSAGE}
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
        yield {"type": "error", "message": ERROR_MESSAGE}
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
    }
