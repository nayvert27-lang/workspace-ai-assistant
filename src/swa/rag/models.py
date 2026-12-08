"""Модели эмбеддингов и реранкинга cross-encoder за небольшими протоколами."""

from typing import Protocol

import numpy as np


class Embedder(Protocol):
    def embed_query(self, text: str) -> np.ndarray: ...
    def embed_passages(self, texts: list[str]) -> np.ndarray: ...


class Reranker(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]: ...


class E5Embedder:
    """Модели E5 обучались с этими префиксами; без них качество поиска падает."""

    def __init__(self, model: str, device: str = "cpu"):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model, device=device)

    def _encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([f"query: {text}"])[0]

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._encode([f"passage: {t}" for t in texts])


class CrossEncoderReranker:
    """Возвращает сырые логиты."""

    def __init__(self, model: str, device: str = "cpu"):
        import torch
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model, device=device)
        self.identity = torch.nn.Identity()

    def score(self, query: str, texts: list[str]) -> list[float]:
        scores = self.model.predict(
            [(query, t) for t in texts], activation_fn=self.identity, show_progress_bar=False
        )
        return [float(s) for s in scores]
