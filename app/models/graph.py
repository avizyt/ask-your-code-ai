from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.models.query import Citation, RetrievedChunk


class AgentGraphState(BaseModel):
    query: str
    repo_id: str
    plan: list[str] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    analyzed_context: str = ""
    dependency_context: dict[str, Any] = Field(default_factory=dict)
    answer: str = ""
    citations: list[Citation] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)
    eval_results: dict[str, Any] = Field(default_factory=dict)
    logs: list[dict[str, Any]] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
