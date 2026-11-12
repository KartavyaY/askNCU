"""Wire models for the search service."""

from pydantic import BaseModel, Field

MAX_QUESTION_CHARS = 4000
MAX_CHUNKS_PER_PUT = 2000
MAX_TEXT_CHARS_PER_PUT = 20_000_000


class SearchIn(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    # Optional override of the service's KEYWORD_TOP_N (0 = vector only; used by evals).
    keyword_top_n: int | None = Field(default=None, ge=0)


MAX_IDS_PER_DELETE = 10_000
MAX_CHUNK_TEXT_CHARS = 100_000


class ChunkIn(BaseModel):
    """Same fields as `askncu_core.schemas.Chunk`, with size limits so an oversized body
    fails validation up front."""

    id: str = Field(max_length=200)
    doc_id: str = Field(max_length=100)
    text: str = Field(max_length=MAX_CHUNK_TEXT_CHARS)
    source_type: str = Field(max_length=20)
    source: str = Field(max_length=1000)
    title: str = Field(max_length=1000)
    page: int | None
    content_hash: str = Field(max_length=100)
    extraction: str = Field(default="text", max_length=30)


class ChunksIn(BaseModel):
    chunks: list[ChunkIn] = Field(max_length=MAX_CHUNKS_PER_PUT)


class DeleteIdsIn(BaseModel):
    ids: list[str] = Field(max_length=MAX_IDS_PER_DELETE)
