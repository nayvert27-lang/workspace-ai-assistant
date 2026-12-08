"""Превращает сырой вывод модели в проверенный `Extraction`."""

import json

from pydantic import ValidationError

from swa.extraction.schemas import Extraction, extraction_adapter


class ExtractionError(ValueError):
    """В выводе нет ни одного действия, валидного по схеме.

    Отличается от допустимого `{"type": "none"}`.
    """


def parse_strict(raw: str) -> Extraction:
    """Весь вывод должен быть одним JSON-объектом, валидным по схеме."""
    try:
        return extraction_adapter.validate_json(raw.strip())
    except ValidationError as exc:
        raise ExtractionError(str(exc)) from exc


def parse_lenient(raw: str) -> Extraction:
    """Принимает также JSON-объект, обёрнутый в текст или блок кода."""
    start = raw.find("{")
    if start < 0:
        raise ExtractionError("no JSON object in model output")
    try:
        obj, _ = json.JSONDecoder().raw_decode(raw[start:])
        return extraction_adapter.validate_python(obj)
    except (json.JSONDecodeError, ValidationError) as exc:
        raise ExtractionError(str(exc)) from exc
