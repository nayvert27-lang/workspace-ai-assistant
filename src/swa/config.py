"""Настройки из переменных окружения или `.env`."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_ignore_empty=True)

    database_url: str | None = None  # не задано: плотный индекс в памяти
    knowledge_base_dir: Path = Path("data/knowledge_base")
    guardrail_model_dir: Path = Path("artifacts/guardrail")
    lora_adapter_dir: Path = Path("artifacts/lora")

    embedding_model: str = "intfloat/multilingual-e5-small"
    reranker_model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    # Логит реранкера, ниже которого чанк считается нерелевантным; см. `python -m eval.calibrate`.
    relevance_threshold: float = -0.32
    top_k: int = 3

    # не задано: /chat открыт; задано: нужен заголовок X-API-Key
    api_key: str | None = None

    llm_base_url: str | None = None  # не задано: экстрактивные ответы, без вызовов LLM
    llm_api_key: str = "not-needed"
    llm_model: str = "qwen2.5:1.5b"

    judge_base_url: str | None = None
    judge_api_key: str = "not-needed"
    judge_model: str | None = None

    # Включается явно: отправляет сообщение пользователя на LLM_BASE_URL,
    # если локальное извлечение не удалось.
    extractor_api_fallback: bool = False
