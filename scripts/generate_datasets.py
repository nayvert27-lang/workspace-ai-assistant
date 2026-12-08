#!/usr/bin/env python3
"""Генерирует все синтетические данные.

Только стандартная библиотека, результат детерминирован при заданном seed.

    python scripts/generate_datasets.py [--out data] [--seed 42]
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from datagen import classification, extraction, knowledge
from datagen.common import SPLITS, write_jsonl

# Строк на метку (классификатор) и общее число строк (извлечение).
CLASSIFIER_SIZES = {"train": 600, "val": 100, "test": 100}
EXTRACTION_SIZES = {"train": 1200, "val": 150, "test": 150}


def _check_no_leakage(name: str, data: dict[str, list[dict]], template_of) -> None:
    ids = {s: {template_of(r) for r in data[s]} for s in SPLITS}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if overlap := ids[a] & ids[b]:
            raise RuntimeError(f"{name}: templates shared by {a} and {b}: {sorted(overlap)[:3]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Отдельные потоки случайных чисел: изменение одного набора не перемешивает остальные.
    clf = classification.build(CLASSIFIER_SIZES, random.Random(args.seed))
    ext = extraction.build(EXTRACTION_SIZES, random.Random(args.seed + 1))
    _check_no_leakage("classifier", clf, lambda r: r["template_id"])
    _check_no_leakage("extraction", ext, lambda r: r["meta"]["template_id"])

    for split in SPLITS:
        write_jsonl(args.out / "classifier" / f"{split}.jsonl", clf[split])
        write_jsonl(args.out / "extraction" / f"{split}.jsonl", ext[split])

    kb_dir = args.out / "knowledge_base"
    kb_dir.mkdir(parents=True, exist_ok=True)
    for doc_id, body in knowledge.DOCS.items():
        (kb_dir / f"{doc_id}.md").write_text(body, encoding="utf-8")
    questions = knowledge.build_questions()
    write_jsonl(args.out / "eval" / "rag_questions.jsonl", questions)

    label_map = {i: label for i, label in enumerate(classification.LABELS)}
    (args.out / "classifier" / "labels.json").write_text(json.dumps(label_map, indent=2))

    for split in SPLITS:
        print(f"classifier/{split}: {len(clf[split])} "
              f"{dict(sorted(Counter(r['label'] for r in clf[split]).items()))}")
        print(f"extraction/{split}: {len(ext[split])} "
              f"{dict(sorted(Counter(r['meta']['type'] for r in ext[split]).items()))}")
    print(f"knowledge_base: {len(knowledge.DOCS)} docs, {len(questions)} eval questions")


if __name__ == "__main__":
    main()
