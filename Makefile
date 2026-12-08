COMPOSE = docker compose -f deploy/docker-compose.yml

data:
	python3.12 scripts/generate_datasets.py

train-guardrail:
	.venv/bin/python -m training.classifier.train

ingest:
	.venv/bin/python scripts/ingest.py

serve:
	.venv/bin/uvicorn swa.api.main:app

eval:
	.venv/bin/python -m eval.run_all

test:
	.venv/bin/pytest -q && .venv/bin/ruff check .

db-up:
	$(COMPOSE) up -d --wait postgres

db-down:
	$(COMPOSE) down

.PHONY: data ingest serve eval test train-guardrail db-up db-down
