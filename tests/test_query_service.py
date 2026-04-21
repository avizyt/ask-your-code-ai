from __future__ import annotations

from pathlib import Path

import pytest

from app.core.config import Settings
from app.core.exceptions import ResourceNotFoundError
from app.evaluation.runner import BenchmarkEvaluator
from app.models.query import QueryRequest
from app.services.llm import OpenAICompatibleChatClient
from app.services.query import RepositoryQueryService
from app.services.symbols import RepositorySymbolLookup
from tests.test_doubles import (
    FakeChatCompletionClient,
    FakeVectorStore,
    InMemoryChunkCatalog,
    InMemoryManifestStore,
    InMemoryObservabilityStore,
    NoOpVectorStore,
)


def test_query_service_returns_answer_and_citations() -> None:
    settings = Settings(vector_store_backend="noop")
    fake_client = FakeChatCompletionClient("The `add` function is in package/math_utils.py.")
    parser_chunks = _load_repo_chunks("tiny-repo", "tiny_repo", ["package/math_utils.py"])
    observability_store = InMemoryObservabilityStore()
    service = RepositoryQueryService(
        vector_store=FakeVectorStore(),
        completion_client=fake_client,
        settings=settings,
        symbol_lookup=RepositorySymbolLookup(InMemoryChunkCatalog(parser_chunks)),
        manifest_store=_build_manifest_store("tiny-repo", "tiny_repo", parser_chunks),
        observability_store=observability_store,
    )

    response = service.query(
        QueryRequest(repo_name="tiny-repo", query="Where is add implemented?")
    )

    assert response.request_id
    assert response.answer == "The `add` function is in package/math_utils.py."
    assert response.cited_file_paths == ["package/math_utils.py"]
    assert response.citations[0].qualified_name == "add"
    assert response.retrieved_chunks[0].metadata.file_path == "package/math_utils.py"
    assert response.plan
    assert response.analyzed_context
    assert response.dependency_context["files"] == ["package/math_utils.py"]
    assert response.metrics["model_usage"]["total_tokens"] == 18
    assert response.metrics["latency_ms"] >= 0
    assert response.metrics["estimated_cost_usd"] == 0.0
    assert response.logs[-1]["node"] == "logger_node"
    assert response.eval_results["groundedness"] == 1.0
    assert observability_store.query_runs[0]["request_id"] == response.request_id
    assert len(observability_store.node_events[response.request_id]) == 7
    assert "Where is add implemented?" in fake_client.messages[1].content


def test_query_service_handles_empty_retrieval() -> None:
    settings = Settings(vector_store_backend="noop")
    service = RepositoryQueryService(
        vector_store=NoOpVectorStore(),
        completion_client=FakeChatCompletionClient("unused"),
        settings=settings,
        symbol_lookup=RepositorySymbolLookup(InMemoryChunkCatalog([])),
        manifest_store=_build_manifest_store("missing-repo", "tiny_repo", []),
        observability_store=InMemoryObservabilityStore(),
    )

    response = service.query(QueryRequest(repo_name="missing-repo", query="Anything here?"))

    assert response.retrieved_chunks == []
    assert response.citations == []
    assert response.plan
    assert response.logs[-1]["node"] == "logger_node"
    assert "could not find any indexed chunks" in response.answer.lower()


def test_benchmark_evaluator_runs_dataset_cases() -> None:
    settings = Settings(vector_store_backend="noop")
    parser_chunks = _load_repo_chunks("tiny-repo", "tiny_repo", ["package/math_utils.py"])
    observability_store = InMemoryObservabilityStore()
    service = RepositoryQueryService(
        vector_store=FakeVectorStore(),
        completion_client=FakeChatCompletionClient("The `add` function is in package/math_utils.py."),
        settings=settings,
        symbol_lookup=RepositorySymbolLookup(InMemoryChunkCatalog(parser_chunks)),
        manifest_store=_build_manifest_store("tiny-repo", "tiny_repo", parser_chunks),
        observability_store=observability_store,
    )
    evaluator = BenchmarkEvaluator(service, observability_store=observability_store)

    summary = evaluator.run("data/eval/benchmark.jsonl")

    assert summary.total_cases == 6
    assert summary.failed_cases >= 1
    assert summary.failure_reason_counts
    assert summary.action_items
    assert observability_store.evaluation_runs[0].run_id == summary.run_id


def test_query_service_resolves_repo_by_local_path() -> None:
    settings = Settings(vector_store_backend="noop")
    parser_chunks = _load_repo_chunks("tiny-repo", "tiny_repo", ["package/math_utils.py"])
    repo_path = str(Path("data/sample_repos/tiny_repo").resolve())
    service = RepositoryQueryService(
        vector_store=FakeVectorStore(),
        completion_client=FakeChatCompletionClient("The `add` function is in package/math_utils.py."),
        settings=settings,
        symbol_lookup=RepositorySymbolLookup(InMemoryChunkCatalog(parser_chunks)),
        manifest_store=_build_manifest_store("tiny-repo", "tiny_repo", parser_chunks),
        observability_store=InMemoryObservabilityStore(),
    )

    response = service.query(
        QueryRequest(local_path=repo_path, query="Where is add implemented?")
    )

    assert response.repo_name == "tiny-repo"
    assert response.answer == "The `add` function is in package/math_utils.py."


def test_query_service_rejects_uningested_local_path() -> None:
    settings = Settings(vector_store_backend="noop")
    service = RepositoryQueryService(
        vector_store=NoOpVectorStore(),
        completion_client=FakeChatCompletionClient("unused"),
        settings=settings,
        symbol_lookup=RepositorySymbolLookup(InMemoryChunkCatalog([])),
        manifest_store=InMemoryManifestStore(),
        observability_store=InMemoryObservabilityStore(),
    )

    with pytest.raises(ResourceNotFoundError) as exc_info:
        service.query(
            QueryRequest(
                local_path=str(Path("data/sample_repos/tiny_repo").resolve()),
                query="Where is add implemented?",
            )
        )

    assert exc_info.value.error_code == "resource_not_found"


def test_openai_compatible_chat_client_normalizes_lmstudio_chat_base_url() -> None:
    client = OpenAICompatibleChatClient(
        provider="local",
        model="fake-model",
        base_url="http://127.0.0.1:1234/v1/chat",
        api_key="lm-studio",
        timeout_seconds=10,
        temperature=0.1,
        max_tokens=128,
    )

    assert client.base_url == "http://127.0.0.1:1234/v1"


def _load_repo_chunks(
    repo_name: str,
    repo_folder: str,
    file_paths: list[str],
) -> list:
    from app.services.parser import PythonAstChunker

    parser = PythonAstChunker()
    repo_path = Path(f"data/sample_repos/{repo_folder}").resolve()
    chunks = []
    for file_path in file_paths:
        parsed = parser.parse_file(
            repo_name=repo_name,
            repo_path=repo_path,
            file_path=repo_path / file_path.replace("/", "\\"),
        )
        chunks.extend(parsed.chunks)
    return chunks


def _build_manifest_store(repo_name: str, repo_folder: str, chunks: list) -> InMemoryManifestStore:
    manifest_store = InMemoryManifestStore()
    manifest_store.last_repo_name = repo_name
    manifest_store.last_repo_path = str(Path(f"data/sample_repos/{repo_folder}").resolve())
    manifest_store.last_chunks = list(chunks)
    return manifest_store
