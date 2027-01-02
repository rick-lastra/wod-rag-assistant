.PHONY: help sync sync-rerank format lint test pipeline up down logs ps check-stack init-db fetch-corpus ingest validate-eval bench-retrieval bench-llm mlflow-ui run-api eval-safety gateway-install gateway-build gateway-start clean

UV ?= uv

help:
	@echo "Comandos disponibles (Fases 1-4):"
	@echo "  make sync            - Instala dependencias base con uv"
	@echo "  make sync-rerank     - Instala extra opcional para reranker en CPU"
	@echo "  make format          - Formatea código con ruff"
	@echo "  make lint            - Ejecuta linter y check de formato con ruff"
	@echo "  make test            - Ejecuta pruebas offline con pytest"
	@echo "  make up              - Levanta PostgreSQL + pgvector y LiteLLM"
	@echo "  make down            - Detiene los servicios de Docker Compose"
	@echo "  make logs            - Muestra logs de Docker Compose"
	@echo "  make ps              - Lista el estado de los contenedores"
	@echo "  make check-stack     - Verifica PostgreSQL, extensiones, LiteLLM y Ollama"
	@echo "  make init-db         - Aplica el esquema SQL de RAG en PostgreSQL"
	@echo "  make fetch-corpus    - Descarga corpus CrossFit Wikipedia ES/EN a data/raw/"
	@echo "  make ingest          - Fragmenta e ingesta idempotentemente con bge-m3"
	@echo "  make validate-eval   - Valida el set de referencia contra PostgreSQL"
	@echo "  make bench-retrieval - Compara vector vs hybrid vs hybrid_rerank"
	@echo "  make bench-llm       - Compara los 3 LLMs (uno a la vez; MODEL=<name>)"
	@echo "  make mlflow-ui       - Abre MLflow UI local (sqlite:///mlflow.db)"
	@echo "  make run-api         - Inicia FastAPI en http://127.0.0.1:8000"
	@echo "  make eval-safety     - Evalúa ataques bloqueados y falsos bloqueos"
	@echo "  make gateway-install - Instala dependencias del gateway NestJS"
	@echo "  make gateway-build   - Compila el gateway NestJS (TypeScript)"
	@echo "  make gateway-start   - Inicia el gateway NestJS en http://127.0.0.1:3000"
	@echo "  make clean           - Limpia cachés locales de Python/pytest/ruff"

sync:
	$(UV) sync --dev

sync-rerank:
	$(UV) sync --dev --extra rerank

format:
	$(UV) run ruff format src scripts tests
	$(UV) run ruff check --fix src scripts tests

lint:
	$(UV) run ruff check src scripts tests
	$(UV) run ruff format --check src scripts tests

test:
	$(UV) run pytest

pipeline:
	bash scripts/run_pipeline.sh

up:
	docker compose up -d

down:
	docker compose down

logs:
	docker compose logs -f --tail=100

ps:
	docker compose ps

check-stack:
	$(UV) run python scripts/verify_stack.py

init-db:
	docker compose exec -T postgres psql -v ON_ERROR_STOP=1 -U $${POSTGRES_USER:-wod_user} -d $${POSTGRES_DB:-wod_rag} < sql/01_rag_schema.sql

fetch-corpus:
	$(UV) run python scripts/fetch_corpus.py

ingest:
	$(UV) run python scripts/ingest_corpus.py

validate-eval:
	$(UV) run python scripts/validate_eval_set.py

bench-retrieval:
	$(UV) run python scripts/run_retrieval_benchmark.py

bench-llm:
	$(UV) run python scripts/run_llm_benchmark.py $(if $(MODEL),--model $(MODEL),--all-models)

mlflow-ui:
	$(UV) run mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000

run-api:
	$(UV) run uvicorn wod_rag.api:create_app --factory --host 127.0.0.1 --port 8000 --reload

eval-safety:
	$(UV) run python scripts/run_safety_eval.py

gateway-install:
	cd gateway && npm install

gateway-build:
	cd gateway && npm run build

gateway-start:
	cd gateway && npm run start:prod

clean:
	rm -rf .pytest_cache .ruff_cache
	find . -type d -name "__pycache__" -exec rm -rf {} +