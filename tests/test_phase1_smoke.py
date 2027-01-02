"""Pruebas offline de humo para la Fase 1."""

from pathlib import Path

import yaml

from wod_rag import __version__
from wod_rag.config import PROJECT_ROOT, Settings

EXPECTED_MODELS = {
    "qwen3.5:4b",
    "llama3.2:3b",
    "gemma3:4b",
    "bge-m3",
    "llama-guard3:1b",
}


def test_package_version() -> None:
    assert __version__ == "0.1.0"


def test_required_directories_exist() -> None:
    required = [
        "configs",
        "data",
        "docs/capturas",
        "scripts",
        "sql",
        "src/wod_rag",
        "tests",
    ]
    for relative_path in required:
        assert (PROJECT_ROOT / relative_path).is_dir(), f"Falta directorio: {relative_path}"


def test_settings_defaults_without_env_file(monkeypatch) -> None:
    monkeypatch.setenv("POSTGRES_PORT", "5433")
    monkeypatch.setenv("LITELLM_PORT", "4001")
    settings = Settings(_env_file=None)
    assert settings.postgres_port == 5433
    assert settings.litellm_base_url == "http://localhost:4001"
    assert "***" in settings.postgres_dsn


def test_litellm_config_contains_blueprint_models() -> None:
    config_path = Path(PROJECT_ROOT / "configs" / "litellm_config.yaml")
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    configured_models = {entry["model_name"] for entry in data["model_list"]}
    assert configured_models == EXPECTED_MODELS
    for entry in data["model_list"]:
        assert entry["litellm_params"]["api_base"] == "os.environ/OLLAMA_DOCKER_BASE_URL"


def test_docker_compose_forbids_latest_tag() -> None:
    compose_path = Path(PROJECT_ROOT / "docker-compose.yml")
    data = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
    assert "postgres" in data["services"]
    assert "litellm" in data["services"]
    for name, service in data["services"].items():
        if "build" in service:
            continue
        image = str(service.get("image", ""))
        assert image, f"Servicio sin imagen ni build: {name}"
        assert ":latest" not in image, f"No se permite :latest en {name}: {image}"
