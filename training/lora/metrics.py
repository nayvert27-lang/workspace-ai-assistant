"""Метрики по полям. Каждое извлечение превращается в мультимножество атомов (поле, значение)."""

import json
from collections import Counter

from swa.extraction.schemas import Extraction

GROUPS = {
    "type": "type",
    "title": "title",
    "date": "datetime",
    "start_time": "datetime",
    "due_date": "datetime",
    "items": "items",
    "location": "location",
    "attendees": "attendees",
}


def _norm(value):
    if isinstance(value, str):
        return " ".join(value.casefold().split())
    if isinstance(value, dict):
        return json.dumps({k: _norm(v) for k, v in value.items()}, sort_keys=True,
                          ensure_ascii=False)
    return value


def atoms(extraction: Extraction | None) -> Counter:
    """Невалидный вывод (None) ничего не даёт, поэтому снижает recall по каждому полю."""
    if extraction is None:
        return Counter()
    out: Counter = Counter()
    for field, value in extraction.model_dump(mode="json").items():
        for item in value if isinstance(value, list) else [value]:
            if item is not None:
                out[(field, _norm(item))] += 1
    return out


def exact_match(pred: Extraction | None, gold: Extraction) -> bool:
    """Порядок элементов и участников не важен."""
    return pred is not None and atoms(pred) == atoms(gold)


def field_f1(pairs: list[tuple[Extraction | None, Extraction]]) -> dict[str, float]:
    """Микроусреднённый F1 по группам полей и в целом."""
    hit, n_pred, n_gold = Counter(), Counter(), Counter()
    for pred, gold in pairs:
        p, g = atoms(pred), atoms(gold)
        for counter, source in ((hit, p & g), (n_pred, p), (n_gold, g)):
            for (field, _), count in source.items():
                counter[GROUPS[field]] += count
                counter["overall"] += count
    return {
        group: 2 * hit[group] / (n_pred[group] + n_gold[group])
        for group in [*dict.fromkeys(GROUPS.values()), "overall"]
        if n_pred[group] + n_gold[group]
    }
