"""Chat routes."""

import json
import logging
from collections.abc import Iterator
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator

from askncu.api.deps import get_feedback_client
from askncu.chat import answer as answer_module
from askncu.chat.prompt import Turn
from askncu.config import get_settings
from askncu_core.clients.feedback import FeedbackClient
from askncu_core.errors import ServiceError
from askncu_core.feedback import FeedbackIn

log = logging.getLogger(__name__)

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


@router.post("/feedback")
def feedback(
    req: FeedbackIn, client: Annotated[FeedbackClient, Depends(get_feedback_client)]
) -> dict[str, bool]:
    try:
        client.save(req)
    except ServiceError as exc:
        log.warning("feedback service failed (%s): %s", exc.kind, exc)
        raise HTTPException(503, "Couldn't save feedback, try again.") from exc
    return {"ok": True}
