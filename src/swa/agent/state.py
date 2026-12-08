"""Состояние графа."""

from datetime import date
from typing import TypedDict

from swa.rag.retriever import Hit


class AgentState(TypedDict, total=False):
    message: str
    reference_date: date
    intent: str
    blocked: bool
    injection_probability: float
    query: str
    rewrites: int
    hits: list[Hit]
    answer: str
    citations: list[str]
    action: dict | None
    trace: list[str]
