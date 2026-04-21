from __future__ import annotations

from app.models.observability import (
    BenchmarkCaseRecord,
    BenchmarkRunRecord,
    ExperimentsResponse,
    MetricsResponse,
    MetricsSummary,
    NodeEventRecord,
    QueryRunRecord,
)
from app.storage.observability import SQLiteObservabilityStore


class ObservabilityQueryService:
    def __init__(self, store: SQLiteObservabilityStore) -> None:
        self.store = store

    def get_metrics(self, request_ids: list[str] | None = None) -> MetricsResponse:
        query_runs = [QueryRunRecord(**row) for row in self.store.list_query_runs()]
        total_queries = len(query_runs)
        average_latency_ms = (
            round(sum(run.latency_ms for run in query_runs) / total_queries, 3)
            if total_queries
            else 0.0
        )
        average_total_tokens = (
            round(sum(run.total_tokens for run in query_runs) / total_queries, 3)
            if total_queries
            else 0.0
        )
        total_estimated_cost_usd = round(
            sum(run.estimated_cost_usd for run in query_runs),
            8,
        )
        selected_request_ids = request_ids or [run.request_id for run in query_runs[:5]]
        request_details = {
            request_id: [
                NodeEventRecord(**event) for event in self.store.list_node_events(request_id)
            ]
            for request_id in selected_request_ids
        }
        return MetricsResponse(
            summary=MetricsSummary(
                total_queries=total_queries,
                average_latency_ms=average_latency_ms,
                average_total_tokens=average_total_tokens,
                total_estimated_cost_usd=total_estimated_cost_usd,
                recent_queries=query_runs[:10],
            ),
            request_details=request_details,
        )

    def get_experiments(self) -> ExperimentsResponse:
        benchmark_runs = [
            BenchmarkRunRecord(**row) for row in self.store.list_benchmark_runs()
        ]
        recent_case_results = [
            BenchmarkCaseRecord(**row) for row in self.store.list_benchmark_case_results()
        ]
        return ExperimentsResponse(
            benchmark_runs=benchmark_runs,
            recent_case_results=recent_case_results,
        )
