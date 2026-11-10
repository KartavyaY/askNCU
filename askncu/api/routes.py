"""Chat routes."""

import json
from collections.abc import Iterator
from typing import Annotated, Literal

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from askncu.chat import answer as answer_module
from askncu.chat.prompt import Turn
from askncu.config import Settings, get_settings
from askncu.feedback import save_feedback

router = APIRouter()


class HistoryTurn(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(max_length=4000)


class ChatRequest(BaseModel):
    question: str
    history: list[HistoryTurn] = Field(default_factory=list, max_length=40)

    @field_validator("question")
    @classmethod
    def check_question(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question must not be empty")
        limit = get_settings().max_question_chars
        if len(value) > limit:
            raise ValueError(f"question must be at most {limit} characters")
        return value


def _sse(events: Iterator[dict]) -> Iterator[str]:
    for event in events:
        yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


@router.post("/chat")
def chat(req: ChatRequest) -> StreamingResponse:
    history = [Turn(role=t.role, content=t.content) for t in req.history]
    events = answer_module.answer(req.question, history)
    return StreamingResponse(
        _sse(events),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


class FeedbackSource(BaseModel):
    n: int = Field(ge=1, le=50)
    label: str = Field(max_length=500)


class FeedbackRequest(BaseModel):
    # Anyone on the campus network can post here: treat every field as untrusted
    # text (the admin view must escape it).
    model_config = ConfigDict(str_strip_whitespace=True)

    rating: Literal["up", "down"]
    question: str = Field(min_length=1, max_length=4000)
    answer: str = Field(min_length=1, max_length=20000)
    sources: list[FeedbackSource] = Field(default_factory=list, max_length=50)


@router.post("/feedback")
def feedback(
    req: FeedbackRequest, settings: Annotated[Settings, Depends(get_settings)]
) -> dict[str, bool]:
    save_feedback(
        settings.db_path,
        rating=req.rating,
        question=req.question,
        answer=req.answer,
        sources=[s.model_dump() for s in req.sources],
    )
    return {"ok": True}
