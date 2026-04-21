from __future__ import annotations

from app.models.evaluation import EvaluationCaseResult, EvaluationRunSummary
from app.services.observability import ObservabilityQueryService
from app.storage.observability import SQLiteObservabilityStore


def test_sqlite_observability_store_persists_runs_and_events() -> None:
    store = SQLiteObservabilityStore(":memory:")
    store.persist_query_run(
        request_id="req-1",
        repo_id="tiny-repo",
        query="Where is add implemented?",
        answer="In package/math_utils.py",
        metrics={
            "latency_ms": 12.3,
            "estimated_cost_usd": 0.001,
            "model_usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        },
        eval_results={
            "retrieval_relevance": 1.0,
            "groundedness": 1.0,
            "answer_quality": 1.0,
        },
        chat_provider="local",
        chat_model="fake-model",
    )
    store.persist_node_events(
        request_id="req-1",
        node_logs=[
            {
                "node": "planner_node",
                "timestamp": "2026-01-01T00:00:00+00:00",
                "duration_ms": 1.2,
                "details": {"plan_steps": 6},
            }
        ],
    )

    runs = store.list_query_runs()
    events = store.list_node_events("req-1")

    assert runs[0]["request_id"] == "req-1"
    assert runs[0]["total_tokens"] == 15
    assert events[0]["node"] == "planner_node"


def test_observability_service_builds_metrics_and_experiments_views() -> None:
    store = SQLiteObservabilityStore(":memory:")
    store.persist_query_run(
        request_id="req-2",
        repo_id="cross-ref-repo",
        query="How does handle_request build its response?",
        answer="It calls build_message.",
        metrics={
            "latency_ms": 20.5,
            "estimated_cost_usd": 0.002,
            "model_usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
        },
        eval_results={
            "retrieval_relevance": 1.0,
            "groundedness": 1.0,
            "answer_quality": 1.0,
        },
        chat_provider="local",
        chat_model="fake-model",
    )
    store.persist_node_events(
        request_id="req-2",
        node_logs=[
            {
                "node": "retriever_node",
                "timestamp": "2026-01-01T00:00:02+00:00",
                "duration_ms": 2.3,
                "details": {"retrieved_chunk_count": 2},
            }
        ],
    )
    store.persist_evaluation_run(
        EvaluationRunSummary(
            run_id="run-1",
            dataset_path="data/eval/benchmark.jsonl",
            total_cases=1,
            passed_cases=1,
            failed_cases=0,
            pass_rate=1.0,
            average_evidence_recall=1.0,
            average_citation_precision=1.0,
            average_groundedness=1.0,
            average_answer_quality=1.0,
            average_answer_match_score=1.0,
            average_latency_ms=20.5,
            average_total_tokens=30.0,
            failure_reason_counts={},
            action_items=["No benchmark failures detected."],
            case_results=[
                EvaluationCaseResult(
                    case_id="case-1",
                    repo_name="cross-ref-repo",
                    query="How does handle_request build its response?",
                    request_id="req-2",
                    tags=["cross_file"],
                    difficulty="medium",
                    matched_file_paths=["package/api.py"],
                    matched_symbols=["handle_request"],
                    missing_file_paths=[],
                    missing_symbols=[],
                    unexpected_file_paths=[],
                    unexpected_symbols=[],
                    missing_answer_phrases=[],
                    missing_answer_any_group=[],
                    forbidden_answer_hits=[],
                    evidence_recall=1.0,
                    citation_precision=1.0,
                    groundedness=1.0,
                    answer_quality=1.0,
                    answer_match_score=1.0,
                    latency_ms=20.5,
                    total_tokens=30,
                    retrieved_chunk_count=2,
                    overall_pass=True,
                    failure_reasons=[],
                )
            ],
        )
    )

    service = ObservabilityQueryService(store)
    metrics = service.get_metrics(request_ids=["req-2"])
    experiments = service.get_experiments()

    assert metrics.summary.total_queries == 1
    assert metrics.request_details["req-2"][0].node == "retriever_node"
    assert experiments.benchmark_runs[0].run_id == "run-1"
    assert experiments.benchmark_runs[0].pass_rate == 1.0
    assert experiments.recent_case_results[0].case_id == "case-1"
    assert experiments.recent_case_results[0].overall_pass is True
