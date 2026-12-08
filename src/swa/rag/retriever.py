"""Плотный поиск + BM25 -> RRF -> cross-encoder."""

import asyncio
import logging
from dataclasses import dataclass

from swa.rag.chunking import Chunk
from swa.rag.fusion import reciprocal_rank_fusion
from swa.rag.models import Embedder, Reranker
from swa.rag.sparse import BM25Index
from swa.rag.stores import DenseStore, InMemoryStore, PgVectorStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class HybridRetriever:
    def __init__(
        self,
        chunks: list[Chunk],
        embedder: Embedder,
        reranker: Reranker,
        store: DenseStore,
        candidates: int = 10,
    ):
        self.chunks = chunks
        self.by_key = {c.key: c for c in chunks}
        self.embedder, self.reranker, self.store = embedder, reranker, store
        self.candidates = candidates
        self.bm25 = BM25Index([c.content for c in chunks])

    async def index(self) -> None:
        vectors = await asyncio.to_thread(
            self.embedder.embed_passages, [c.content for c in self.chunks]
        )
        await self.store.replace(self.chunks, vectors)

    async def dense(self, query: str) -> list[str]:
        vector = await asyncio.to_thread(self.embedder.embed_query, query)
        return await self.store.search(vector, self.candidates)

    def sparse(self, query: str) -> list[str]:
        return [self.chunks[i].key for i in self.bm25.search(query, self.candidates)]

    async def fused(self, query: str) -> list[str]:
        return reciprocal_rank_fusion([await self.dense(query), self.sparse(query)])

    async def search(self, query: str, top_k: int = 3) -> list[Hit]:
        # Ключи, неизвестные BM25, означали бы устаревшую базу данных; они пропускаются.
        keys = [k for k in await self.fused(query) if k in self.by_key][: self.candidates]
        chunks = [self.by_key[k] for k in keys]
        if not chunks:
            return []
        scores = await asyncio.to_thread(self.reranker.score, query, [c.content for c in chunks])
        ranked = sorted(zip(chunks, scores, strict=True), key=lambda p: p[1], reverse=True)
        return [Hit(c, s) for c, s in ranked[:top_k]]


async def build_retriever(
    chunks: list[Chunk], embedder: Embedder, reranker: Reranker, database_url: str | None
) -> HybridRetriever:
    """Индексирует в pgvector или в памяти, если база данных не настроена или недоступна."""
    if database_url:
        retriever = HybridRetriever(chunks, embedder, reranker, PgVectorStore(database_url))
        try:
            await retriever.index()
            return retriever
        except Exception as exc:
            logger.warning("pgvector unavailable (%s); using memory", type(exc).__name__)
            await retriever.store.close()
    retriever = HybridRetriever(chunks, embedder, reranker, InMemoryStore())
    await retriever.index()
    return retriever
