"""Инференс обученного guardrail и роутера интентов (CPU)."""

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoTokenizer

from swa.guardrails.model import IntentClassifier

INJECTION = "prompt_injection"


@dataclass(frozen=True)
class GuardResult:
    intent: str
    injection_probability: float
    blocked: bool


class Guardrail:
    """Загрузка громко падает, если модели нет: сервис не должен работать без защиты."""

    def __init__(self, model_dir: Path):
        config = json.loads((model_dir / "guardrail.json").read_text())
        self.labels: list[str] = config["labels"]
        self.threshold: float = config["injection_threshold"]
        self.max_length: int = config["max_length"]
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = IntentClassifier.load(model_dir, len(self.labels))

    @torch.inference_mode()
    def check(self, text: str) -> GuardResult:
        # Перекрывающиеся окна по всему сообщению: при усечении инъекция,
        # дописанная в конец длинного письма, прошла бы незамеченной.
        encoded = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            stride=self.max_length // 4,
            return_overflowing_tokens=True,
            padding=True,
            return_tensors="pt",
        )
        encoded.pop("overflow_to_sample_mapping", None)
        probs = self.model(**encoded).softmax(dim=-1)
        injection_id = self.labels.index(INJECTION)
        p_injection = float(probs[:, injection_id].max())
        blocked = p_injection >= self.threshold or int(probs[0].argmax()) == injection_id
        intent = INJECTION if blocked else self.labels[int(probs[0].argmax())]
        return GuardResult(intent, p_injection, blocked)
