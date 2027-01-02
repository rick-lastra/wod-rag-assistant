#!/usr/bin/env bash
set -euo pipefail

echo "[1/3] Formateando código con ruff..."
make format

echo "[2/3] Verificando linting y formato..."
make lint

echo "[3/3] Ejecutando suite de pruebas offline..."
make test

echo "[OK] Pipeline de calidad completado."
