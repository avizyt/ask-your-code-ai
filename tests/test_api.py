from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.services.observability import ObservabilityQueryService
from app.services.ingestion import RepositoryIngestionService
from app.services.parser import PythonAstChunker
from app.services.query import RepositoryQueryService
from app.services.scanner import RepositoryScanner
from app.services.symbols import RepositorySymbolLookup
from tests.test_doubles import (
    FakeChatCompletionClient,
    FakeVectorStore,
    InMemoryChunkCatalog,
    InMemoryManifestStore,
    InMemoryObservabilityStore,
    NoOpVectorStore,
)


def build_test_service(tmp_path: Path) -> RepositoryIngestionService:
    return RepositoryIngestionService(
        scanner=RepositoryScanner(ignored_directories={".git", "__pycache__"}, max_file_bytes=500_000),
        chunker=PythonAstChunker(),
        manifest_store=InMemoryManifestStore(),
        vector_store=NoOpVectorStore(),
        vector_store_backend="noop",
    )


def build_query_service(
    observability_store: InMemoryObservabilityStore | None = None,
) -> RepositoryQueryService:
    parser = PythonAstChunker()
    repo_path = Path("data/sample_repos/tiny_repo").resolve()
    parsed = parser.parse_file(
        repo_name="tiny-repo",
        repo_path=repo_path,
        file_path=repo_path / "package" / "math_utils.py",
    )
    manifest_store = InMemoryManifestStore()
    manifest_store.last_repo_name = "tiny-repo"
    manifest_store.last_repo_path = str(repo_path)
    manifest_store.last_chunks = list(parsed.chunks)
    return RepositoryQueryService(
        vector_store=FakeVectorStore(),
        completion_client=FakeChatCompletionClient("Sample answer from test double."),
        settings=Settings(vector_store_backend="noop"),
        symbol_lookup=RepositorySymbolLookup(InMemoryChunkCatalog(parsed.chunks)),
        manifest_store=manifest_store,
        observability_store=observability_store or InMemoryObservabilityStore(),
    )


def test_healthcheck() -> None:
    observability_store = InMemoryObservabilityStore()
    client = TestClient(
        create_app(
            ingestion_service=build_test_service(Path(".")),
            query_service=build_query_service(observability_store),
            observability_store=observability_store,
            observability_service=ObservabilityQueryService(observability_store),
        )
    )
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ingest_repo_endpoint() -> None:
    repo_path = Path("data/sample_repos/tiny_repo").resolve()
    observability_store = InMemoryObservabilityStore()

    client = TestClient(
        create_app(
            ingestion_service=build_test_service(repo_path),
            query_service=build_query_service(observability_store),
            observability_store=observability_store,
            observability_service=ObservabilityQueryService(observability_store),
        )
    )
    response = client.post(
        "/ingest-repo",
        json={"local_path": str(repo_path), "repo_name": "test-repo"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["repo_name"] == "test-repo"
    assert payload["python_files_scanned"] == 2
    assert payload["chunks_created"] == 6


def test_query_endpoint() -> None:
    observability_store = InMemoryObservabilityStore()
    client = TestClient(
        create_app(
            ingestion_service=build_test_service(Path(".")),
            query_service=build_query_service(observability_store),
            observability_store=observability_store,
            observability_service=ObservabilityQueryService(observability_store),
        )
    )
    response = client.post(
        "/query",
        json={"repo_name": "tiny-repo", "query": "Where is area computed?"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["request_id"]
    assert payload["repo_name"] == "tiny-repo"
    assert payload["answer"] == "Sample answer from test double."
    assert payload["cited_file_paths"] == ["package/math_utils.py"]
    assert payload["plan"]
    assert payload["metrics"]["completed"] is True
    assert payload["metrics"]["latency_ms"] >= 0
    assert payload["eval_results"]["groundedness"] == 1.0


def test_query_endpoint_accepts_repo_path() -> None:
    observability_store = InMemoryObservabilityStore()
    repo_path = str(Path("data/sample_repos/tiny_repo").resolve())
    client = TestClient(
        create_app(
            ingestion_service=build_test_service(Path(".")),
            query_service=build_query_service(observability_store),
            observability_store=observability_store,
            observability_service=ObservabilityQueryService(observability_store),
        )
    )
    response = client.post(
        "/query",
        json={"local_path": repo_path, "query": "Where is area computed?"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["repo_name"] == "tiny-repo"
    assert payload["answer"] == "Sample answer from test double."


def test_metrics_and_experiments_endpoints() -> None:
    observability_store = InMemoryObservabilityStore()
    client = TestClient(
        create_app(
            ingestion_service=build_test_service(Path(".")),
            query_service=build_query_service(observability_store),
            observability_store=observability_store,
            observability_service=ObservabilityQueryService(observability_store),
        )
    )

    query_response = client.post(
        "/query",
        json={"repo_name": "tiny-repo", "query": "Where is area computed?"},
    )
    request_id = query_response.json()["request_id"]

    client.post(
        "/query",
        json={"repo_name": "tiny-repo", "query": "Where is add implemented?"},
    )

    metrics_response = client.get(f"/metrics?request_ids={request_id}")
    experiments_response = client.get("/experiments")

    assert metrics_response.status_code == 200
    metrics_payload = metrics_response.json()
    assert metrics_payload["summary"]["total_queries"] == 2
    assert request_id in metrics_payload["request_details"]
    assert metrics_payload["request_details"][request_id][0]["node"] == "planner_node"

    assert experiments_response.status_code == 200
    experiments_payload = experiments_response.json()
    assert experiments_payload["benchmark_runs"] == []
    assert experiments_payload["recent_case_results"] == []
