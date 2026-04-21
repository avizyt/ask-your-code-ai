from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from app.models.evaluation import EvaluationRunSummary


class SQLiteObservabilityStore:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        self._connection: sqlite3.Connection | None = None
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._initialize_schema()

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
        usage = metrics.get("model_usage", {})
        with self._connect() as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO query_runs (
                    request_id, repo_id, query, answer, chat_provider, chat_model,
                    prompt_tokens, completion_tokens, total_tokens, estimated_cost_usd,
                    latency_ms, retrieval_relevance, groundedness, answer_quality,
                    metrics_json, eval_results_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    request_id,
                    repo_id,
                    query,
                    answer,
                    chat_provider,
                    chat_model,
                    int(usage.get("prompt_tokens", 0)),
                    int(usage.get("completion_tokens", 0)),
                    int(usage.get("total_tokens", 0)),
                    float(metrics.get("estimated_cost_usd", 0.0)),
                    float(metrics.get("latency_ms", 0.0)),
                    float(eval_results.get("retrieval_relevance", 0.0)),
                    float(eval_results.get("groundedness", 0.0)),
                    float(eval_results.get("answer_quality", 0.0)),
                    json.dumps(metrics, default=str),
                    json.dumps(eval_results, default=str),
                ),
            )
            connection.commit()

    def persist_node_events(
        self,
        request_id: str,
        node_logs: list[dict[str, Any]],
    ) -> None:
        if not node_logs:
            return
        with self._connect() as connection:
            connection.executemany(
                """
                INSERT INTO node_events (
                    request_id, node_name, timestamp, duration_ms, details_json
                ) VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (
                        request_id,
                        str(entry.get("node", "")),
                        str(entry.get("timestamp", "")),
                        float(entry.get("duration_ms", 0.0)),
                        json.dumps(entry.get("details", {}), default=str),
                    )
                    for entry in node_logs
                ],
            )
            connection.commit()

    def persist_evaluation_run(self, summary: EvaluationRunSummary) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO benchmark_runs (
                    run_id, dataset_path, total_cases, average_evidence_recall,
                    average_citation_precision, average_groundedness, average_answer_quality,
                    summary_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    summary.run_id,
                    summary.dataset_path,
                    summary.total_cases,
                    summary.average_evidence_recall,
                    summary.average_citation_precision,
                    summary.average_groundedness,
                    summary.average_answer_quality,
                    summary.model_dump_json(),
                ),
            )
            connection.executemany(
                """
                INSERT INTO benchmark_case_results (
                    run_id, case_id, repo_name, query, request_id,
                    evidence_recall, citation_precision, groundedness, answer_quality,
                    matched_file_paths_json, matched_symbols_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        summary.run_id,
                        case.case_id,
                        case.repo_name,
                        case.query,
                        case.request_id,
                        case.evidence_recall,
                        case.citation_precision,
                        case.groundedness,
                        case.answer_quality,
                        json.dumps(case.matched_file_paths),
                        json.dumps(case.matched_symbols),
                    )
                    for case in summary.case_results
                ],
            )
            connection.commit()

    def list_query_runs(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT request_id, repo_id, query, latency_ms, total_tokens, estimated_cost_usd
                FROM query_runs
                ORDER BY rowid DESC
                """
            ).fetchall()
        return [
            {
                "request_id": row[0],
                "repo_id": row[1],
                "query": row[2],
                "latency_ms": row[3],
                "total_tokens": row[4],
                "estimated_cost_usd": row[5],
            }
            for row in rows
        ]

    def list_node_events(self, request_id: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT node_name, timestamp, duration_ms, details_json
                FROM node_events
                WHERE request_id = ?
                ORDER BY rowid ASC
                """,
                (request_id,),
            ).fetchall()
        return [
            {
                "node": row[0],
                "timestamp": row[1],
                "duration_ms": row[2],
                "details": json.loads(row[3]),
            }
            for row in rows
        ]

    def list_benchmark_runs(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT
                    run_id,
                    dataset_path,
                    total_cases,
                    average_evidence_recall,
                    average_citation_precision,
                    average_groundedness,
                    average_answer_quality,
                    summary_json
                FROM benchmark_runs
                ORDER BY rowid DESC
                """
            ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            payload: dict[str, Any] = {}
            try:
                payload = json.loads(row[7])
            except Exception:
                payload = {}
            results.append(
                {
                    "run_id": row[0],
                    "dataset_path": row[1],
                    "total_cases": row[2],
                    "passed_cases": int(payload.get("passed_cases", 0) or 0),
                    "failed_cases": int(payload.get("failed_cases", 0) or 0),
                    "pass_rate": float(payload.get("pass_rate", 0.0) or 0.0),
                    "average_evidence_recall": row[3],
                    "average_citation_precision": row[4],
                    "average_groundedness": row[5],
                    "average_answer_quality": row[6],
                    "average_answer_match_score": float(
                        payload.get("average_answer_match_score", 0.0) or 0.0
                    ),
                    "average_latency_ms": float(
                        payload.get("average_latency_ms", 0.0) or 0.0
                    ),
                    "average_total_tokens": float(
                        payload.get("average_total_tokens", 0.0) or 0.0
                    ),
                    "failure_reason_counts": dict(
                        payload.get("failure_reason_counts", {})
                    ),
                    "action_items": list(payload.get("action_items", [])),
                }
            )
        return results

    def list_benchmark_case_results(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT run_id, summary_json
                FROM benchmark_runs
                ORDER BY rowid DESC
                """
            ).fetchall()
        case_results: list[dict[str, Any]] = []
        for run_id, summary_json in rows:
            try:
                payload = json.loads(summary_json)
            except Exception:
                continue
            for case in reversed(payload.get("case_results", [])):
                case_results.append(
                    {
                        "run_id": run_id,
                        "case_id": str(case.get("case_id", "")),
                        "repo_name": str(case.get("repo_name", "")),
                        "query": str(case.get("query", "")),
                        "request_id": str(case.get("request_id", "")),
                        "tags": list(case.get("tags", [])),
                        "difficulty": str(case.get("difficulty", "medium")),
                        "evidence_recall": float(case.get("evidence_recall", 0.0) or 0.0),
                        "citation_precision": float(
                            case.get("citation_precision", 0.0) or 0.0
                        ),
                        "groundedness": float(case.get("groundedness", 0.0) or 0.0),
                        "answer_quality": float(case.get("answer_quality", 0.0) or 0.0),
                        "answer_match_score": float(
                            case.get("answer_match_score", 1.0) or 0.0
                        ),
                        "latency_ms": float(case.get("latency_ms", 0.0) or 0.0),
                        "total_tokens": int(case.get("total_tokens", 0) or 0),
                        "retrieved_chunk_count": int(
                            case.get("retrieved_chunk_count", 0) or 0
                        ),
                        "overall_pass": bool(case.get("overall_pass", True)),
                        "failure_reasons": list(case.get("failure_reasons", [])),
                        "matched_file_paths": list(case.get("matched_file_paths", [])),
                        "matched_symbols": list(case.get("matched_symbols", [])),
                        "missing_file_paths": list(case.get("missing_file_paths", [])),
                        "missing_symbols": list(case.get("missing_symbols", [])),
                        "unexpected_file_paths": list(
                            case.get("unexpected_file_paths", [])
                        ),
                        "unexpected_symbols": list(case.get("unexpected_symbols", [])),
                        "missing_answer_phrases": list(
                            case.get("missing_answer_phrases", [])
                        ),
                        "missing_answer_any_group": list(
                            case.get("missing_answer_any_group", [])
                        ),
                        "forbidden_answer_hits": list(
                            case.get("forbidden_answer_hits", [])
                        ),
                    }
                )
        return case_results

    def _initialize_schema(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS query_runs (
                    request_id TEXT PRIMARY KEY,
                    repo_id TEXT NOT NULL,
                    query TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    chat_provider TEXT NOT NULL,
                    chat_model TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL,
                    total_tokens INTEGER NOT NULL,
                    estimated_cost_usd REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    retrieval_relevance REAL NOT NULL,
                    groundedness REAL NOT NULL,
                    answer_quality REAL NOT NULL,
                    metrics_json TEXT NOT NULL,
                    eval_results_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS node_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id TEXT NOT NULL,
                    node_name TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    duration_ms REAL NOT NULL,
                    details_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS benchmark_runs (
                    run_id TEXT PRIMARY KEY,
                    dataset_path TEXT NOT NULL,
                    total_cases INTEGER NOT NULL,
                    average_evidence_recall REAL NOT NULL,
                    average_citation_precision REAL NOT NULL,
                    average_groundedness REAL NOT NULL,
                    average_answer_quality REAL NOT NULL,
                    summary_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS benchmark_case_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    case_id TEXT NOT NULL,
                    repo_name TEXT NOT NULL,
                    query TEXT NOT NULL,
                    request_id TEXT NOT NULL,
                    evidence_recall REAL NOT NULL,
                    citation_precision REAL NOT NULL,
                    groundedness REAL NOT NULL,
                    answer_quality REAL NOT NULL,
                    matched_file_paths_json TEXT NOT NULL,
                    matched_symbols_json TEXT NOT NULL
                );
                """
            )
            connection.commit()

    def _connect(self) -> sqlite3.Connection:
        if self.db_path == ":memory:":
            if self._connection is None:
                self._connection = sqlite3.connect(":memory:")
            return self._connection
        return sqlite3.connect(self.db_path)
