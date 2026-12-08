"""Модели HTTP-запросов и ответов."""

from datetime import date

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    reference_date: date | None = None


class ChatResponse(BaseModel):
    answer: str
    intent: str
    blocked: bool
    citations: list[str] = []
    action: dict | None = None
    trace: list[str]
    latency_ms: float


class Health(BaseModel):
    status: str
    components: dict[str, str]
