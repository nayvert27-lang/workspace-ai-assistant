"""Детерминированные заглушки вместо моделей."""

import numpy as np

from swa.guardrails.classifier import GuardResult
from swa.rag.sparse import tokenize


class HashEmbedder:
    def _embed(self, text):
        vector = np.zeros(64)
        for token in tokenize(text):
            vector[sum(map(ord, token)) % 64] += 1
        return vector / (np.linalg.norm(vector) or 1)

    def embed_query(self, text):
        return self._embed(text)

    def embed_passages(self, texts):
        return np.stack([self._embed(t) for t in texts])


class OverlapReranker:
    """Общие токены минус один: при отсутствии пересечения оценка ниже нуля."""

    def score(self, query, texts):
        return [len(set(tokenize(query)) & set(tokenize(t))) - 1.0 for t in texts]


class KeywordGuard:
    def check(self, text):
        if "ignore" in text.lower():
            return GuardResult("prompt_injection", 0.99, True)
        intent = {"buy": "calendar_action", "hello": "general_chat"}.get(
            text.split()[0].lower(), "rag_qa")
        return GuardResult(intent, 0.01, False)


class StubExtractorBackend:
    name = "stub"

    def generate(self, messages):
        return '{"type":"shopping_list","items":[{"name":"milk","quantity":2,"unit":"l"}]}'
