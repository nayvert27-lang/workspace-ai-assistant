"""Единый интерфейс извлечения поверх локальной LoRA-модели и OpenAI-совместимых эндпоинтов.

    extractor = Extractor([LocalBackend(adapter_dir=Path("artifacts/lora")),
                           OpenAIBackend(base_url, api_key, model)])
    result = await extractor.extract("Lunch with Anna tomorrow at 13:00", date.today())

Бэкенды пробуются по порядку. Следующий запускается, если предыдущий упал или вернул
некорректный результат. Удалённый резервный бэкенд отправляет текст сообщения на этот
эндпоинт, поэтому включается только явно.
"""

import asyncio
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Protocol

from openai import AsyncOpenAI

from swa.extraction.parsing import ExtractionError, parse_lenient
from swa.extraction.prompts import build_messages
from swa.extraction.schemas import Extraction

logger = logging.getLogger(__name__)


class Backend(Protocol):
    name: str

    def generate(self, messages: list[dict[str, str]]) -> str: ...


class AsyncBackend(Protocol):
    name: str

    async def agenerate(self, messages: list[dict[str, str]]) -> str: ...


class OpenAIBackend:
    """vLLM, llama.cpp, Ollama или облачный API."""

    name = "openai-compatible"

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 30.0,
        client: AsyncOpenAI | None = None,
    ):
        self.model = model
        self.client = client or AsyncOpenAI(
            base_url=base_url, api_key=api_key, timeout=timeout, max_retries=1
        )

    async def agenerate(self, messages: list[dict[str, str]]) -> str:
        response = await self.client.chat.completions.create(
            model=self.model, messages=messages, temperature=0, max_tokens=256
        )
        return response.choices[0].message.content or ""


@dataclass(frozen=True)
class ExtractionResult:
    extraction: Extraction
    backend: str
    latency_ms: float


class Extractor:
    def __init__(self, backends: Sequence[Backend | AsyncBackend]):
        if not backends:
            raise ValueError("at least one backend is required")
        self.backends = list(backends)

    async def extract(self, text: str, reference_date: date) -> ExtractionResult:
        messages = build_messages(text, reference_date)
        errors = []
        for backend in self.backends:
            start = time.perf_counter()
            try:
                if hasattr(backend, "agenerate"):
                    raw = await backend.agenerate(messages)
                else:
                    # Локальная генерация блокирует поток; не занимаем цикл событий.
                    raw = await asyncio.to_thread(backend.generate, messages)
                extraction = parse_lenient(raw)
            except Exception as exc:  # любой сбой бэкенда ведёт к следующему
                # Только тип: текст исключения может содержать сообщение пользователя.
                logger.warning("backend %s failed: %s", backend.name, type(exc).__name__)
                errors.append(f"{backend.name}: {type(exc).__name__}")
                continue
            elapsed = (time.perf_counter() - start) * 1000
            return ExtractionResult(extraction, backend.name, elapsed)
        raise ExtractionError("all backends failed: " + "; ".join(errors))
