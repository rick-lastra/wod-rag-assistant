"""Verifica la ruta real del stack: PostgreSQL/pgvector, LiteLLM y Ollama (Windows)."""

import json
import socket
import subprocess
import sys

import httpx

from wod_rag.config import load_settings

REQUIRED_MODELS = (
    "qwen3.5:4b",
    "llama3.2:3b",
    "gemma3:4b",
    "bge-m3",
    "llama-guard3:1b",
)
REQUIRED_EXTENSIONS = ("pg_trgm", "unaccent", "vector")


def check_tcp(host: str, port: int, timeout: float = 3.0) -> tuple[bool, str]:
    """Comprueba si un puerto TCP acepta conexiones."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True, f"TCP accesible en {host}:{port}"
    except OSError as exc:
        return False, f"Sin acceso TCP a {host}:{port} ({exc})"


def check_http_ok(url: str, timeout: float = 5.0) -> tuple[bool, str]:
    """Comprueba un endpoint HTTP GET y reporta el código de estado."""
    try:
        response = httpx.get(url, timeout=timeout)
        ok = response.status_code == 200
        return ok, f"HTTP {response.status_code} en {url}"
    except httpx.HTTPError as exc:
        return False, f"Error HTTP en {url} ({exc})"


def check_postgres_extensions(user: str, database: str) -> tuple[bool, str]:
    """Verifica las extensiones requeridas en el contenedor de PostgreSQL."""
    sql = (
        "SELECT extname FROM pg_extension "
        "WHERE extname IN ('vector', 'pg_trgm', 'unaccent') ORDER BY extname;"
    )
    cmd = [
        "docker",
        "compose",
        "exec",
        "-T",
        "postgres",
        "psql",
        "-U",
        user,
        "-d",
        database,
        "-tAc",
        sql,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"No se pudo consultar PostgreSQL vía Docker ({exc})"

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        return False, f"psql retornó error ({detail})"

    installed = {line.strip() for line in proc.stdout.splitlines() if line.strip()}
    missing = [ext for ext in REQUIRED_EXTENSIONS if ext not in installed]
    if missing:
        return False, f"Faltan extensiones: {', '.join(missing)}"
    return True, f"Extensiones activas: {', '.join(sorted(installed))}"


def check_ollama_via_litellm() -> tuple[bool, str]:
    """Verifica que el contenedor LiteLLM alcance Ollama y vea los 5 modelos base."""
    script = (
        "import json, os, urllib.request; "
        "url = os.environ['OLLAMA_DOCKER_BASE_URL'].rstrip('/') + '/api/tags'; "
        "data = json.loads(urllib.request.urlopen(url, timeout=5).read()); "
        "print(json.dumps([m['name'] for m in data.get('models', [])]))"
    )
    cmd = ["docker", "compose", "exec", "-T", "litellm", "python", "-c", script]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"No se pudo consultar Ollama desde LiteLLM ({exc})"

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        return False, f"Error alcanzando Ollama desde LiteLLM ({detail})"

    try:
        available_raw = json.loads(proc.stdout.strip())
    except json.JSONDecodeError as exc:
        return False, f"Respuesta inválida de /api/tags ({exc})"

    available_set = set(available_raw)
    missing = [
        model
        for model in REQUIRED_MODELS
        if model not in available_set and f"{model}:latest" not in available_set
    ]
    if missing:
        return False, f"Faltan modelos en Ollama: {', '.join(missing)}"
    return True, f"Ollama accesible desde LiteLLM; modelos OK: {', '.join(REQUIRED_MODELS)}"


def main() -> int:
    """Ejecuta las verificaciones base del stack de Fase 1."""
    settings = load_settings()
    checks = [
        ("PostgreSQL (TCP)", check_tcp(settings.postgres_host, settings.postgres_port)),
        (
            "PostgreSQL (extensiones)",
            check_postgres_extensions(settings.postgres_user, settings.postgres_db),
        ),
        (
            "LiteLLM Proxy (HTTP /health/liveliness)",
            check_http_ok(f"{settings.litellm_base_url}/health/liveliness"),
        ),
        ("LiteLLM -> Ollama Windows (modelos)", check_ollama_via_litellm()),
    ]

    all_ok = True
    for label, (ok, detail) in checks:
        status = "OK" if ok else "FAIL"
        print(f"[{status}] {label}: {detail}")
        if not ok:
            all_ok = False

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
