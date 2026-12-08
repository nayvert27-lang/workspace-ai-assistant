"""Собирает настоящие компоненты из настроек."""

import logging
from dataclasses import dataclass
from typing import Any

from swa.agent.graph import build_graph
from swa.agent.nodes import Nodes
from swa.config import Settings
from swa.extraction.extractor import Extractor, OpenAIBackend
from swa.extraction.local import LocalBackend
from swa.guardrails.classifier import Guardrail
from swa.llm.client import LLMClient
from swa.rag.chunking import load_knowledge_base
from swa.rag.models import CrossEncoderReranker, E5Embedder
from swa.rag.retriever import build_retriever
from swa.tools.workspace import Workspace

logger = logging.getLogger(__name__)


@dataclass
class Services:
    graph: Any
    components: dict[str, str]
    retriever: Any = None

    async def close(self) -> None:
        if self.retriever is not None:
            await self.retriever.store.close()


def build_extractor(settings: Settings) -> Extractor:
    backends = []
    if (settings.lora_adapter_dir / "adapter_config.json").exists():
        backends.append(LocalBackend(adapter_dir=settings.lora_adapter_dir))
    if settings.llm_base_url and (settings.extractor_api_fallback or not backends):
        backends.append(
            OpenAIBackend(settings.llm_base_url, settings.llm_api_key, settings.llm_model)
        )
    if not backends:
        raise RuntimeError("no extractor: train the LoRA adapter or set LLM_BASE_URL")
    return Extractor(backends)


async def build_services(settings: Settings) -> Services:
    guardrail = Guardrail(settings.guardrail_model_dir)
    retriever = await build_retriever(
        load_knowledge_base(settings.knowledge_base_dir),
        E5Embedder(settings.embedding_model),
        CrossEncoderReranker(settings.reranker_model),
        settings.database_url,
    )
    extractor = build_extractor(settings)
    llm = None
    if settings.llm_base_url:
        llm = LLMClient(settings.llm_base_url, settings.llm_api_key, settings.llm_model)
    nodes = Nodes(guardrail, retriever, extractor, Workspace(), llm,
                  settings.relevance_threshold, settings.top_k)
    components = {
        "guardrail": "loaded",
        "retriever": retriever.store.name,
        "extractor": ",".join(b.name for b in extractor.backends),
        "llm": "configured" if llm else "offline",
    }
    return Services(build_graph(nodes), components, retriever)
