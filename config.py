"""Environment configuration. Secrets and model names come from .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent


class Settings(BaseSettings):
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "llama3.2"
    ollama_timeout_seconds: float = 180
    embedding_provider: str = "chromadb"
    embedding_model: str = "all-MiniLM-L6-v2"
    chroma_path: str = "./data/chroma"
    database_url: str = "sqlite:///./data/tickets.db"
    knowledge_dir: str = "./knowledge"
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    supervisor_token: str = ""
    a2a_base_url: str = "http://127.0.0.1:8000"
    a2a_timeout_seconds: float = 180
    n8n_base_url: str = ""
    log_level: str = "INFO"
    retrieval_top_k: int = 4
    log_file: str = "./data/logs/novacart.log"

    model_config = SettingsConfigDict(
        env_file=str(ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()


def resolve_path(value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = ROOT / path
    return path


def sqlite_path(database_url: str | None = None) -> Path:
    url = database_url if database_url is not None else get_settings().database_url
    prefix = "sqlite:///"
    if not url.startswith(prefix):
        raise ValueError(f"Unsupported DATABASE_URL '{url}'. Use sqlite:///./data/tickets.db")
    return resolve_path(url[len(prefix) :])
