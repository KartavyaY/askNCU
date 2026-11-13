"""Wire models and fixed messages for the chat service (shared by chat and its callers)."""

from pydantic import BaseModel, Field

BUSY_MESSAGE = "askNCU is busy right now. Please try again in a minute."
ERROR_MESSAGE = "Something went wrong while answering. Please try again."


class HistoryTurn(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(max_length=4000)


class ChatRequest(BaseModel):
    """The body of POST /chat. The question's length limit is a chat-service setting
    (`max_question_chars`), so it is checked there, not here."""

    question: str
    history: list[HistoryTurn] = Field(default_factory=list, max_length=40)
