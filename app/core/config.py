from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ChatProvider = Literal["local", "openai", "anthropic"]
EmbeddingProviderKind = Literal["deterministic", "local", "openai"]
VectorStoreBackend = Literal["chromadb", "noop"]

DEFAULT_CHROMA_DIR = Path("./data/chroma")
DEFAULT_MANIFEST_DIR = Path("./data/manifests")
DEFAULT_OBSERVABILITY_DB = Path("./data/observability/metrics.db")
DEFAULT_EVAL_DATASET = Path("./data/eval/benchmark.jsonl")


def _default_ignored_directories() -> list[str]:
    return [
        ".git",
        ".hg",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        ".venv",
        "__pycache__",
        "build",
        "dist",
        "node_modules",
        "site-packages",
        "venv",
    ]


class Settings(BaseSettings):
    """Environment-backed application settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # App
    app_name: str = "Codebase Assistant"
    app_env: str = "development"
    log_level: str = "INFO"
    api_prefix: str = ""

    # Storage
    vector_store_backend: VectorStoreBackend = "chromadb"
    chroma_persist_dir: Path = DEFAULT_CHROMA_DIR
    manifest_dir: Path = DEFAULT_MANIFEST_DIR
    observability_db_path: Path = DEFAULT_OBSERVABILITY_DB
    eval_dataset_path: Path = DEFAULT_EVAL_DATASET

    # Ingestion
    max_file_bytes: int = 1_048_576
    ignored_directories: list[str] = Field(default_factory=_default_ignored_directories)

    # Retrieval
    retrieval_top_k: int = 6
    retrieval_max_context_chars: int = 12_000
    retrieval_initial_k: int = 10
    retrieval_expansion_limit: int = 4
    retrieval_max_citations: int = 6

    # Chat / completion
    chat_provider: ChatProvider = "local"
    chat_model: str = "gemma-4-e4b-it"
    chat_base_url: str = "http://127.0.0.1:1234/v1"
    chat_api_key: str = "lm-studio"
    chat_timeout_seconds: float = 60.0
    chat_temperature: float = 0.1
    chat_max_tokens: int = 900
    anthropic_api_version: str = "2023-06-01"
    validate_remote_models: bool = True
    chat_prompt_cost_per_1k_tokens: float = 0.0
    chat_completion_cost_per_1k_tokens: float = 0.0

    # Embeddings
    embedding_provider: EmbeddingProviderKind = "local"
    embedding_model: str = "text-embedding-embeddinggemma-300m-qat"
    embedding_base_url: str = "http://127.0.0.1:1234/v1"
    embedding_api_key: str = "lm-studio"
    embedding_timeout_seconds: float = 180.0
    embedding_batch_size: int = 16

    def ensure_data_directories(self) -> None:
        """Create the configured data directories when needed."""

        self.chroma_persist_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_dir.mkdir(parents=True, exist_ok=True)
        self.observability_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.eval_dataset_path.parent.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def reload_settings() -> Settings:
    get_settings.cache_clear()
    return get_settings()


__all__ = [
    "ChatProvider",
    "EmbeddingProviderKind",
    "Settings",
    "VectorStoreBackend",
    "get_settings",
    "reload_settings",
]
