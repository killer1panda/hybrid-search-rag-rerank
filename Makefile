.PHONY: install dev build-ui test lint benchmark docker-up clean

PYTHON ?= .venv/bin/python
UVICORN ?= .venv/bin/uvicorn

install:
	uv venv --python 3.11 .venv
	uv pip install --python .venv/bin/python -e ".[dev]"
	cd frontend && npm install --no-audit --no-fund

build-ui:
	cd frontend && npm run build

dev:
	$(UVICORN) rag.api.app:app --reload --port 8000

test:
	.venv/bin/pytest -v

lint:
	.venv/bin/ruff check src tests

benchmark:
	$(PYTHON) -m rag.eval.run_benchmark --sweep-weights --min-recall5 0.90 --min-mrr10 0.90

docker-up:
	docker compose up --build -d

clean:
	rm -rf .pytest_cache .ruff_cache storage
