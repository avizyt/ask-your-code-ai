from __future__ import annotations

from pathlib import Path
from typing import Any

from app.models.chunks import CodeChunk
from app.models.evaluation import EvaluationRunSummary
from app.models.query import RetrievedChunk
from app.services.llm import ChatMessage, CompletionResult


class InMemoryManifestStore:
    def __init__(self) -> None:
        self.last_repo_name: str | None = None
        self.last_repo_path: str | None = None
        self.last_chunks: list[CodeChunk] = []
        self.last_parse_errors: list[dict[str, str]] = []

    def persist(
        self,
        repo_name: str,
        repo_path: Path,
        chunks: list[CodeChunk],
        parse_errors: list[dict[str, str]],
    ) -> Path:
        self.last_repo_name = repo_name
        self.last_repo_path = str(repo_path)
        self.last_chunks = list(chunks)
        self.last_parse_errors = list(parse_errors)
        return Path("memory_summary.json")

    def load_chunks(self, repo_name: str) -> list[CodeChunk]:
        return list(self.last_chunks)

    def resolve_repo_name(
        self,
        repo_name: str | None = None,
        local_path: str | None = None,
        *,
        allow_basename_fallback: bool = True,
    ) -> str | None:
        if repo_name:
            if any(token in repo_name for token in ("\\", "/", ":")):
                if allow_basename_fallback:
                    return Path(repo_name).name
                return None
            return repo_name
        if local_path:
            if self.last_repo_path and Path(local_path).resolve() == Path(self.last_repo_path).resolve():
                return self.last_repo_name
            if allow_basename_fallback:
                return Path(local_path).name
            return None
        return self.last_repo_name


class NoOpVectorStore:
    def upsert_chunks(self, repo_name: str, chunks: list[CodeChunk]) -> None:
        return None

    def query_chunks(
        self,
        repo_name: str,
        query_text: str,
        limit: int,
    ) -> list[RetrievedChunk]:
        return []


class FakeVectorStore:
    def upsert_chunks(self, repo_name: str, chunks: list[CodeChunk]) -> None:
        return None

    def query_chunks(
        self,
        repo_name: str,
        query_text: str,
        limit: int,
    ) -> list[RetrievedChunk]:
        return [
            RetrievedChunk(
                content="def add(left: int, right: int) -> int:\n    return left + right",
                metadata={
                    "repo_name": repo_name,
                    "repo_path": "/tmp/repo",
                    "file_path": "package/math_utils.py",
                    "symbol_name": "add",
                    "qualified_name": "add",
                    "symbol_type": "function",
                    "start_line": 12,
                    "end_line": 13,
                    "imports": ["math"],
                    "referenced_symbols": [],
                    "parent_symbol": None,
                    "language": "python",
                    "chunk_index": 3,
                },
                distance=0.12,
            )
        ][:limit]


class InMemoryChunkCatalog:
    def __init__(self, chunks: list[CodeChunk]) -> None:
        self.chunks = chunks

    def load_chunks(self, repo_name: str) -> list[CodeChunk]:
        return list(self.chunks)


class FakeChatCompletionClient:
    def __init__(self, response_text: str) -> None:
        self.response_text = response_text
        self.messages: list[ChatMessage] = []

    def complete(self, messages: list[ChatMessage]) -> CompletionResult:
        self.messages = messages
        return CompletionResult(
            text=self.response_text,
            provider="local",
            model="fake-model",
            usage={"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
        )


class InMemoryObservabilityStore:
    def __init__(self) -> None:
        self.query_runs: list[dict[str, Any]] = []
        self.node_events: dict[str, list[dict[str, Any]]] = {}
        self.evaluation_runs: list[EvaluationRunSummary] = []

    def persist_query_run(
        self,
        request_id: str,
        repo_id: str,
        query: str,
        answer: str,
        metrics: dict[str, Any],
        eval_results: dict[str, Any],
        chat_provider: str,
        chat_model: str,
    ) -> None:
        self.query_runs.append(
            {
                "request_id": request_id,
                "repo_id": repo_id,
                "query": query,
                "answer": answer,
                "metrics": metrics,
                "eval_results": eval_results,
                "chat_provider": chat_provider,
                "chat_model": chat_model,
            }
        )

    def persist_node_events(
        self,
        request_id: str,
        node_logs: list[dict[str, Any]],
    ) -> None:
        self.node_events[request_id] = list(node_logs)

    def persist_evaluation_run(self, summary: EvaluationRunSummary) -> None:
        self.evaluation_runs.append(summary)

    def list_query_runs(self) -> list[dict[str, Any]]:
        return [
            {
                "request_id": item["request_id"],
                "repo_id": item["repo_id"],
                "query": item["query"],
                "latency_ms": float(item["metrics"].get("latency_ms", 0.0)),
                "total_tokens": int(item["metrics"].get("model_usage", {}).get("total_tokens", 0)),
                "estimated_cost_usd": float(item["metrics"].get("estimated_cost_usd", 0.0)),
            }
            for item in reversed(self.query_runs)
        ]

    def list_node_events(self, request_id: str) -> list[dict[str, Any]]:
        return list(self.node_events.get(request_id, []))

    def list_benchmark_runs(self) -> list[dict[str, Any]]:
        return [
            {
                "run_id": item.run_id,
                "dataset_path": item.dataset_path,
                "total_cases": item.total_cases,
                "passed_cases": item.passed_cases,
                "failed_cases": item.failed_cases,
                "pass_rate": item.pass_rate,
                "average_evidence_recall": item.average_evidence_recall,
                "average_citation_precision": item.average_citation_precision,
                "average_groundedness": item.average_groundedness,
                "average_answer_quality": item.average_answer_quality,
                "average_answer_match_score": item.average_answer_match_score,
                "average_latency_ms": item.average_latency_ms,
                "average_total_tokens": item.average_total_tokens,
                "failure_reason_counts": dict(item.failure_reason_counts),
                "action_items": list(item.action_items),
            }
            for item in reversed(self.evaluation_runs)
        ]

    def list_benchmark_case_results(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for summary in reversed(self.evaluation_runs):
            for case in reversed(summary.case_results):
                rows.append(
                    {
                        "run_id": summary.run_id,
                        "case_id": case.case_id,
                        "repo_name": case.repo_name,
                        "query": case.query,
                        "request_id": case.request_id,
                        "tags": list(case.tags),
                        "difficulty": case.difficulty,
                        "evidence_recall": case.evidence_recall,
                        "citation_precision": case.citation_precision,
                        "groundedness": case.groundedness,
                        "answer_quality": case.answer_quality,
                        "answer_match_score": case.answer_match_score,
                        "latency_ms": case.latency_ms,
                        "total_tokens": case.total_tokens,
                        "retrieved_chunk_count": case.retrieved_chunk_count,
                        "overall_pass": case.overall_pass,
                        "failure_reasons": list(case.failure_reasons),
                        "matched_file_paths": list(case.matched_file_paths),
                        "matched_symbols": list(case.matched_symbols),
                        "missing_file_paths": list(case.missing_file_paths),
                        "missing_symbols": list(case.missing_symbols),
                        "unexpected_file_paths": list(case.unexpected_file_paths),
                        "unexpected_symbols": list(case.unexpected_symbols),
                        "missing_answer_phrases": list(case.missing_answer_phrases),
                        "missing_answer_any_group": list(case.missing_answer_any_group),
                        "forbidden_answer_hits": list(case.forbidden_answer_hits),
                    }
                )
        return rows
