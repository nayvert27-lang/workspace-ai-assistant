"""Общая настройка для скриптов оценки."""

from swa.config import Settings
from swa.rag.chunking import load_knowledge_base
from swa.rag.models import CrossEncoderReranker, E5Embedder
from swa.rag.retriever import build_retriever


async def load_retriever():
    settings = Settings()
    retriever = await build_retriever(
        load_knowledge_base(settings.knowledge_base_dir),
        E5Embedder(settings.embedding_model),
        CrossEncoderReranker(settings.reranker_model),
        settings.database_url,
    )
    return retriever, settings
