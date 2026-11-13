import dataclasses

import askncu_core.errors as errors
import askncu_core.schemas as schemas
import documents_service.models as models
from askncu_core.errors import kind_for


def test_reexports_are_the_same_objects():
    assert models.Chunk is schemas.Chunk
    from search_service import store

    assert store.StoredChunk is schemas.StoredChunk
    assert store.DocSummary is schemas.DocSummary
    from llm_service import llm

    assert llm.LLMError is errors.LLMError
    assert llm.LLMBusyError is errors.LLMBusyError
    assert llm.LLMBlockedError is errors.LLMBlockedError


def test_dataclass_shape_unchanged():
    assert dataclasses.is_dataclass(schemas.Chunk)
    assert [f.name for f in dataclasses.fields(schemas.Chunk)] == [
        "id", "doc_id", "text", "source_type", "source", "title", "page", "content_hash",
        "extraction",
    ]  # fmt: skip
    chunk = schemas.Chunk("c", "d", "t", "pdf", "a.pdf", "A", None, "h")
    assert chunk.extraction == "text"
    assert "page" not in chunk.metadata()
    assert dataclasses.replace(chunk, page=3).metadata()["page"] == 3
    assert schemas.Chunk.__dataclass_params__.frozen
    assert schemas.StoredChunk.__dataclass_params__.frozen
    assert not schemas.DocSummary.__dataclass_params__.frozen


def test_error_hierarchy_and_kind_for():
    assert issubclass(errors.LLMBusyError, errors.LLMError)
    assert issubclass(errors.LLMBlockedError, errors.LLMError)
    blocked = errors.LLMBlockedError("RECITATION")
    assert blocked.reason == "RECITATION"
    assert kind_for(errors.LLMBusyError("x")) == "busy"
    assert kind_for(blocked) == "blocked"
    assert kind_for(errors.LLMError("x")) == "error"
    assert kind_for(ValueError("x")) == "error"
