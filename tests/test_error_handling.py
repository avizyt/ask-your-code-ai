from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.services.observability import ObservabilityQueryService
from app.services.parser import PythonAstChunker
from app.services.query import RepositoryQueryService
from app.services.symbols import RepositorySymbolLookup
from tests.test_api import build_test_service
from tests.test_doubles import (
    FakeVectorStore,
    InMemoryChunkCatalog,
    InMemoryManifestStore,
    InMemoryObservabilityStore,
)


class FailingChatCompletionClient:
    def complete(self, messages):  # type: ignore[no-untyped-def]
        import httpx

        raise httpx.ConnectError("connection failed")


def test_ingest_repo_returns_structured_not_found_error() -> None:
    observability_store = InMemoryObservabilityStore()
    client = TestClient(
        create_app(
            ingestion_service=build_test_service(Path(".")),
            observability_store=observability_store,
            observability_service=ObservabilityQueryService(observability_store),
        )
    )

    response = client.post(
        "/ingest-repo",
        json={"local_path": "./does-not-exist", "repo_name": "missing"},
    )

    assert response.status_code == 404
    payload = response.json()
    assert payload["error"] == "resource_not_found"
    assert "does not exist" in payload["message"]


def test_query_returns_structured_provider_error() -> None:
    observability_store = InMemoryObservabilityStore()
    parser = PythonAstChunker()
    repo_path = Path("data/sample_repos/tiny_repo").resolve()
    parsed = parser.parse_file(
        repo_name="tiny-repo",
        repo_path=repo_path,
        file_path=repo_path / "package" / "math_utils.py",
    )
    query_service = RepositoryQueryService(
        vector_store=FakeVectorStore(),
        completion_client=FailingChatCompletionClient(),  # type: ignore[arg-type]
        settings=Settings(vector_store_backend="noop"),
        symbol_lookup=RepositorySymbolLookup(InMemoryChunkCatalog(parsed.chunks)),
        manifest_store=InMemoryManifestStore(),
        observability_store=observability_store,
    )
    client = TestClient(
        create_app(
            ingestion_service=build_test_service(Path(".")),
            query_service=query_service,
            observability_store=observability_store,
            observability_service=ObservabilityQueryService(observability_store),
        )
    )

    response = client.post(
        "/query",
        json={"repo_name": "tiny-repo", "query": "Where is area computed?"},
    )

    assert response.status_code == 502
    payload = response.json()
    assert payload["error"] == "external_dependency_error"
    assert payload["details"]["provider"] == "local"


def test_query_returns_not_found_for_uningested_local_path() -> None:
    observability_store = InMemoryObservabilityStore()
    query_service = RepositoryQueryService(
        vector_store=FakeVectorStore(),
        completion_client=FailingChatCompletionClient(),  # type: ignore[arg-type]
        settings=Settings(vector_store_backend="noop"),
        symbol_lookup=RepositorySymbolLookup(InMemoryChunkCatalog([])),
        manifest_store=InMemoryManifestStore(),
        observability_store=observability_store,
    )
    client = TestClient(
        create_app(
            ingestion_service=build_test_service(Path(".")),
            query_service=query_service,
            observability_store=observability_store,
            observability_service=ObservabilityQueryService(observability_store),
        )
    )

    response = client.post(
        "/query",
        json={
            "local_path": str(Path("data/sample_repos/tiny_repo").resolve()),
            "query": "Where is area computed?",
        },
    )

    assert response.status_code == 404
    payload = response.json()
    assert payload["error"] == "resource_not_found"
    assert "has not been ingested" in payload["message"]
