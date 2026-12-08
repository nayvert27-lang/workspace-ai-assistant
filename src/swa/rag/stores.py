"""Хранилища плотных векторов: pgvector и эквивалент в памяти."""

from typing import Protocol

import numpy as np
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from swa.rag.chunking import Chunk


class DenseStore(Protocol):
    name: str

    async def replace(self, chunks: list[Chunk], vectors: np.ndarray) -> None: ...
    async def search(self, vector: np.ndarray, k: int) -> list[str]: ...
    async def close(self) -> None: ...


class InMemoryStore:
    name = "memory"

    def __init__(self):
        self.keys: list[str] = []
        self.vectors = np.empty((0, 0))

    async def replace(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        self.keys, self.vectors = [c.key for c in chunks], np.asarray(vectors)

    async def search(self, vector: np.ndarray, k: int) -> list[str]:
        # Векторы нормированы по L2, поэтому скалярное произведение равно косинусной близости.
        order = np.argsort(-(self.vectors @ vector), kind="stable")[:k]
        return [self.keys[i] for i in order]

    async def close(self) -> None:
        pass


def _literal(vector: np.ndarray) -> str:
    return "[" + ",".join(f"{x:.7f}" for x in vector) + "]"


class PgVectorStore:
    """Схема создаётся в deploy/postgres/init.sql."""

    name = "pgvector"

    def __init__(self, url: str):
        self.engine = create_async_engine(url, pool_pre_ping=True)

    async def replace(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        rows = [
            {"d": c.doc_id, "s": c.section, "i": c.chunk_index, "c": c.content, "e": _literal(v)}
            for c, v in zip(chunks, vectors, strict=True)
        ]
        # Одна транзакция: читатели видят либо старый индекс, либо новый, но не половину.
        async with self.engine.begin() as conn:
            await conn.execute(text("DELETE FROM chunks"))
            await conn.execute(
                text("INSERT INTO chunks (doc_id, section, chunk_index, content, embedding) "
                     "VALUES (:d, :s, :i, :c, CAST(:e AS vector))"),
                rows,
            )

    async def search(self, vector: np.ndarray, k: int) -> list[str]:
        async with self.engine.connect() as conn:
            result = await conn.execute(
                text("SELECT doc_id, section, chunk_index FROM chunks "
                     "ORDER BY embedding <=> CAST(:e AS vector) LIMIT :k"),
                {"e": _literal(vector), "k": k},
            )
            return [f"{d}#{s}#{i}" for d, s, i in result]

    async def close(self) -> None:
        await self.engine.dispose()
