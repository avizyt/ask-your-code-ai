from __future__ import annotations

from pydantic import BaseModel, Field


class EvaluationCase(BaseModel):
    case_id: str
    repo_name: str
    query: str
    tags: list[str] = Field(default_factory=list)
    difficulty: str = "medium"
    expected_file_paths: list[str] = Field(default_factory=list)
    expected_symbols: list[str] = Field(default_factory=list)
    forbidden_file_paths: list[str] = Field(default_factory=list)
    forbidden_symbols: list[str] = Field(default_factory=list)
    expected_answer_contains_all: list[str] = Field(default_factory=list)
    expected_answer_contains_any: list[str] = Field(default_factory=list)
    forbidden_answer_contains: list[str] = Field(default_factory=list)
    minimum_groundedness: float = 0.0
    minimum_answer_quality: float = 0.0
    notes: str | None = None


class EvaluationCaseResult(BaseModel):
    case_id: str
    repo_name: str
    query: str
    request_id: str
    tags: list[str] = Field(default_factory=list)
    difficulty: str = "medium"
    matched_file_paths: list[str] = Field(default_factory=list)
    matched_symbols: list[str] = Field(default_factory=list)
    missing_file_paths: list[str] = Field(default_factory=list)
    missing_symbols: list[str] = Field(default_factory=list)
    unexpected_file_paths: list[str] = Field(default_factory=list)
    unexpected_symbols: list[str] = Field(default_factory=list)
    missing_answer_phrases: list[str] = Field(default_factory=list)
    missing_answer_any_group: list[str] = Field(default_factory=list)
    forbidden_answer_hits: list[str] = Field(default_factory=list)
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


class EvaluationTagSummary(BaseModel):
    tag: str
    total_cases: int
    passed_cases: int
    failed_cases: int
    pass_rate: float
    average_evidence_recall: float
    average_citation_precision: float
    average_groundedness: float
    average_answer_quality: float
    average_answer_match_score: float


class EvaluationRunSummary(BaseModel):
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
    tag_summaries: list[EvaluationTagSummary] = Field(default_factory=list)
    action_items: list[str] = Field(default_factory=list)
    case_results: list[EvaluationCaseResult] = Field(default_factory=list)
