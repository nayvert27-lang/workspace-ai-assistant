"""Вспомогательные функции, общие для построителей наборов данных."""

import json
import random
from pathlib import Path

SPLITS = ("train", "val", "test")


def split_templates(templates: list, rng: random.Random) -> dict[str, list]:
    """Назначает выборкам шаблоны целиком, чтобы формулировки из val/test не встречались в train."""
    if len(templates) < 5:
        raise ValueError(f"need at least 5 templates to split, got {len(templates)}")
    shuffled = rng.sample(templates, len(templates))
    n_eval = max(1, round(len(shuffled) * 0.18))
    return {
        "val": shuffled[:n_eval],
        "test": shuffled[n_eval : 2 * n_eval],
        "train": shuffled[2 * n_eval :],
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
