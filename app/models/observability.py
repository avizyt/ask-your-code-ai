from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class QueryRunRecord(BaseModel):
    request_id: str
    repo_id: str
    query: str
    latency_ms: float
    total_tokens: int
    estimated_cost_usd: float


class NodeEventRecord(BaseModel):
    node: str
    timestamp: str
    duration_ms: float
    details: dict[str, Any] = Field(default_factory=dict)


class MetricsSummary(BaseModel):
    total_queries: int
    average_latency_ms: float
    average_total_tokens: float
    total_estimated_cost_usd: float
    recent_queries: list[QueryRunRecord] = Field(default_factory=list)


class MetricsResponse(BaseModel):
    summary: MetricsSummary
    request_details: dict[str, list[NodeEventRecord]] = Field(default_factory=dict)


class BenchmarkRunRecord(BaseModel):
    run_id: str
    dataset_path: str
    total_cases: int
    passed_cases: int = 0
    failed_cases: int = 0
    pass_rate: float = 0.0
    average_evidence_recall: float
    average_citation_precision: float
    average_groundedness: float
    average_answer_quality: float
    average_answer_match_score: float = 0.0
    average_latency_ms: float = 0.0
    average_total_tokens: float = 0.0
    failure_reason_counts: dict[str, int] = Field(default_factory=dict)
    action_items: list[str] = Field(default_factory=list)


class BenchmarkCaseRecord(BaseModel):
    run_id: str
    case_id: str
    repo_name: str
    query: str
    request_id: str
    tags: list[str] = Field(default_factory=list)
    difficulty: str = "medium"
    evidence_recall: float
    citation_precision: float
    groundedness: float
    answer_quality: float
    answer_match_score: float = 1.0
    latency_ms: float = 0.0
    total_tokens: int = 0
    retrieved_chunk_count: int = 0
    overall_pass: bool = True
    failure_reasons: list[str] = Field(default_factory=list)
    matched_file_paths: list[str] = Field(default_factory=list)
    matched_symbols: list[str] = Field(default_factory=list)
    missing_file_paths: list[str] = Field(default_factory=list)
    missing_symbols: list[str] = Field(default_factory=list)
    unexpected_file_paths: list[str] = Field(default_factory=list)
    unexpected_symbols: list[str] = Field(default_factory=list)
    missing_answer_phrases: list[str] = Field(default_factory=list)
    missing_answer_any_group: list[str] = Field(default_factory=list)
    forbidden_answer_hits: list[str] = Field(default_factory=list)


class ExperimentsResponse(BaseModel):
    benchmark_runs: list[BenchmarkRunRecord] = Field(default_factory=list)
    recent_case_results: list[BenchmarkCaseRecord] = Field(default_factory=list)
