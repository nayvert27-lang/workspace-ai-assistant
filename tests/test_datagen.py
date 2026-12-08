import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from datagen import classification, extraction, knowledge  # noqa: E402

SIZES = {"train": 100, "val": 40, "test": 40}


def test_generation_is_deterministic():
    for module in (classification, extraction):
        assert module.build(SIZES, random.Random(1)) == module.build(SIZES, random.Random(1))


def test_splits_share_no_text():
    data = classification.build(SIZES, random.Random(1))
    texts = {split: {r["text"] for r in rows} for split, rows in data.items()}
    assert not texts["train"] & (texts["val"] | texts["test"])
    assert not texts["val"] & texts["test"]


def test_gold_evidence_exists():
    assert knowledge.build_questions()
