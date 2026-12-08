"""Разбивает базу знаний на чанки, считает эмбеддинги и загружает их в pgvector.

Завершается ошибкой, если Postgres недоступен.

    python scripts/ingest.py
"""

import asyncio

from swa.config import Settings
from swa.rag.chunking import load_knowledge_base
from swa.rag.models import CrossEncoderReranker, E5Embedder
from swa.rag.retriever import HybridRetriever
from swa.rag.stores import PgVectorStore


async def main() -> None:
    settings = Settings()
    if not settings.database_url:
        raise SystemExit("DATABASE_URL is not set")
    chunks = load_knowledge_base(settings.knowledge_base_dir)
    store = PgVectorStore(settings.database_url)
    retriever = HybridRetriever(
        chunks,
        E5Embedder(settings.embedding_model),
        CrossEncoderReranker(settings.reranker_model),
        store,
    )
    await retriever.index()
    await store.close()
    print(f"indexed {len(chunks)} chunks into pgvector")


if __name__ == "__main__":
    asyncio.run(main())
