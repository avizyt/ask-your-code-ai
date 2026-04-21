from __future__ import annotations

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str


class IngestionRequest(BaseModel):
    local_path: str
    repo_name: str | None = None
    persist_vectors: bool = True


class IngestionSummary(BaseModel):
    repo_name: str
    repo_path: str
    python_files_scanned: int
    chunks_created: int
    files_with_parse_errors: int
    parse_errors: list[dict[str, str]] = Field(default_factory=list)
    manifest_path: str
    vector_store_backend: str
