.PHONY: help sync format lint test up down logs ps check-stack init-db fetch-corpus ingest validate-eval clean

UV ?= uv

help:
	@echo "Comandos disponibles (Fases 1-2):"
	@echo "  make sync           - Instala dependencias reproducibles con uv"
	@echo "  make format         - Formatea código con ruff"
	@echo "  make lint           - Ejecuta linter y check de formato con ruff"
	@echo "  make test           - Ejecuta pruebas offline con pytest"
	@echo "  make up             - Levanta PostgreSQL + pgvector y LiteLLM"
	@echo "  make down           - Detiene los servicios de Docker Compose"
	@echo "  make logs           - Muestra logs de Docker Compose"
	@echo "  make ps             - Lista el estado de los contenedores"
	@echo "  make check-stack    - Verifica PostgreSQL, extensiones, LiteLLM y Ollama"
	@echo "  make init-db        - Aplica el esquema SQL de RAG en PostgreSQL"
	@echo "  make fetch-corpus   - Descarga corpus Wikipedia ES/EN a data/raw/"
	@echo "  make ingest         - Fragmenta e ingesta idempotentemente con bge-m3"
	@echo "  make validate-eval  - Valida el set de referencia contra PostgreSQL"
	@echo "  make clean          - Limpia cachés locales de Python/pytest/ruff"

sync:
	$(UV) sync --dev

format:
	$(UV) run ruff format src scripts tests
	$(UV) run ruff check --fix src scripts tests

lint:
	$(UV) run ruff check src scripts tests
	$(UV) run ruff format --check src scripts tests

test:
	$(UV) run pytest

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

clean:
	rm -rf .pytest_cache .ruff_cache
	find . -type d -name "__pycache__" -exec rm -rf {} +