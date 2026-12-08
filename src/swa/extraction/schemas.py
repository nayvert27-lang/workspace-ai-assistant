"""Контракт, общий для данных SFT, экстрактора и инструментов."""

from datetime import date, time
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CalendarEvent(_Strict):
    type: Literal["calendar_event"]
    title: str
    date: date
    start_time: time
    location: str | None
    attendees: list[str]


class ShoppingItem(_Strict):
    name: str
    quantity: float | None
    unit: Literal["l", "kg", "pack", "pcs"] | None


class ShoppingList(_Strict):
    type: Literal["shopping_list"]
    items: list[ShoppingItem] = Field(min_length=1)


class Task(_Strict):
    type: Literal["task"]
    title: str
    due_date: date | None


class NoAction(_Strict):
    type: Literal["none"]


Extraction = Annotated[
    CalendarEvent | ShoppingList | Task | NoAction, Field(discriminator="type")
]
extraction_adapter: TypeAdapter[Extraction] = TypeAdapter(Extraction)
