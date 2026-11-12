"""Wire models for the feedback service (shared by the monolith/gateway and the service)."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class FeedbackSource(BaseModel):
    n: int = Field(ge=1, le=50)
    label: str = Field(max_length=500)


class FeedbackIn(BaseModel):
    # Anyone on the campus network can post here: treat every field as untrusted
    # text (the admin view must escape it).
    model_config = ConfigDict(str_strip_whitespace=True)

    rating: Literal["up", "down"]
    question: str = Field(min_length=1, max_length=4000)
    answer: str = Field(min_length=1, max_length=20000)
    sources: list[FeedbackSource] = Field(default_factory=list, max_length=50)
