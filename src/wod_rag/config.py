"""Configuración centralizada cargada desde variables de entorno."""

from pathlib import Path
from urllib.parse import quote_plus

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Parámetros de conexión y entorno del proyecto."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = Field(default="local")
    log_level: str = Field(default="INFO")

    postgres_user: str = Field(default="wod_user")
    postgres_password: str = Field(default="")
    postgres_db: str = Field(default="wod_rag")
    postgres_host: str = Field(default="localhost")
    postgres_port: int = Field(default=5432, ge=1, le=65535)

    litellm_host: str = Field(default="localhost")
    litellm_port: int = Field(default=4000, ge=1, le=65535)
    litellm_master_key: str = Field(default="")

    ollama_host_base_url: str = Field(default="http://localhost:11434")
    ollama_docker_base_url: str = Field(default="http://host.docker.internal:11434")

    embedding_model: str = Field(default="bge-m3")
    embedding_dim: int = Field(default=1024, ge=1)
    embedding_batch_size: int = Field(default=16, ge=1, le=128)

    default_chat_model: str = Field(default="qwen3.5:4b")
    safety_model: str = Field(default="llama-guard3:1b")
    default_retrieval_strategy: str = Field(default="hybrid")
    default_top_k: int = Field(default=5, ge=1, le=20)
    enable_safety_classifier: bool = Field(default=True)

    @property
    def litellm_base_url(self) -> str:
        """Retorna la URL base del proxy LiteLLM."""
        return f"http://{self.litellm_host}:{self.litellm_port}"

    @property
    def postgres_dsn(self) -> str:
        """Retorna el DSN de conexión a PostgreSQL sin exponer la clave en logs."""
        return (
            f"postgresql://{self.postgres_user}:***@"
            f"{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def postgres_connection_url(self) -> str:
        """Retorna la URL real de conexión a PostgreSQL (uso interno, no imprimir)."""
        user = quote_plus(self.postgres_user)
        password = quote_plus(self.postgres_password)
        return (
            f"postgresql://{user}:{password}@"
            f"{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


def load_settings() -> Settings:
    """Construye una instancia de configuración desde el entorno actual."""
    return Settings()
