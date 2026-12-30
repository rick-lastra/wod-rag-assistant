.PHONY: help sync format lint test up down logs ps check-stack clean

UV ?= uv

help:
	@echo "Comandos disponibles (Fase 1):"
	@echo "  make sync         - Instala dependencias reproducibles con uv"
	@echo "  make format       - Formatea código con ruff"
	@echo "  make lint         - Ejecuta linter y check de formato con ruff"
	@echo "  make test         - Ejecuta pruebas offline con pytest"
	@echo "  make up           - Levanta PostgreSQL + pgvector y LiteLLM"
	@echo "  make down         - Detiene los servicios de Docker Compose"
	@echo "  make logs         - Muestra logs de Docker Compose"
	@echo "  make ps           - Lista el estado de los contenedores"
	@echo "  make check-stack  - Verifica Ollama (Windows), LiteLLM y PostgreSQL"
	@echo "  make clean        - Limpia cachés locales de Python/pytest/ruff"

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

clean:
	rm -rf .pytest_cache .ruff_cache
	find . -type d -name "__pycache__" -exec rm -rf {} +