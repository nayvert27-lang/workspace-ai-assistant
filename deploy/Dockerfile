FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

# CPU-сборки torch делают образ намного меньше, чем CUDA-версия по умолчанию.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install .

RUN useradd --create-home app && install -d -o app -g app /home/app/.cache/huggingface
USER app

EXPOSE 8000
CMD ["uvicorn", "swa.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
