from __future__ import annotations

from typing import Any

from pydantic import BaseModel, model_validator

from app.models.chunks import ChunkMetadata


class Citation(BaseModel):
    file_path: str
    symbol_name: str
    qualified_name: str
    symbol_type: str
    start_line: int
    end_line: int


class RetrievedChunk(BaseModel):
    content: str
    metadata: ChunkMetadata
    distance: float | None = None


class QueryRequest(BaseModel):
    repo_name: str | None = None
    local_path: str | None = None
    query: str
    top_k: int | None = None

    @model_validator(mode="after")
    def validate_repo_reference(self) -> "QueryRequest":
        if not self.repo_name and not self.local_path:
            raise ValueError("Either repo_name or local_path must be provided.")
        return self


class QueryResponse(BaseModel):
    request_id: str
    repo_name: str
    query: str
    plan: list[str]
    analyzed_context: str
    dependency_context: dict[str, Any]
    answer: str
    cited_file_paths: list[str]
    citations: list[Citation]
    retrieved_chunks: list[RetrievedChunk]
    metrics: dict[str, Any]
    eval_results: dict[str, Any]
    logs: list[dict[str, Any]]
    errors: list[str]
    chat_provider: str
    chat_model: str
