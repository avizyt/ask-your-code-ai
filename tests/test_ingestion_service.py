from __future__ import annotations

from pathlib import Path

from app.services.ingestion import RepositoryIngestionService
from app.services.parser import PythonAstChunker
from app.services.scanner import RepositoryScanner
from tests.test_doubles import InMemoryManifestStore, NoOpVectorStore


def build_service(manifest_store: InMemoryManifestStore) -> RepositoryIngestionService:
    return RepositoryIngestionService(
        scanner=RepositoryScanner(
            ignored_directories={".git", ".venv", "__pycache__"},
            max_file_bytes=500_000,
        ),
        chunker=PythonAstChunker(),
        manifest_store=manifest_store,
        vector_store=NoOpVectorStore(),
        vector_store_backend="noop",
    )


def test_ingestion_persists_manifest_and_counts_chunks() -> None:
    repo_path = Path("data/sample_repos/tiny_repo").resolve()
    manifest_store = InMemoryManifestStore()

    summary = build_service(manifest_store).ingest_from_path(
        repo_path=repo_path,
        repo_name="demo-repo",
    )

    assert summary.python_files_scanned == 2
    assert summary.chunks_created == 6
    assert summary.manifest_path == "memory_summary.json"
    assert manifest_store.last_repo_name == "demo-repo"
    assert len(manifest_store.last_chunks) == 6
    assert manifest_store.last_parse_errors == []


def test_ingestion_reports_parse_errors() -> None:
    repo_path = Path("data/sample_repos/broken_repo").resolve()
    manifest_store = InMemoryManifestStore()

    summary = build_service(manifest_store).ingest_from_path(
        repo_path=repo_path,
        repo_name="broken-repo",
    )

    assert summary.python_files_scanned == 1
    assert summary.chunks_created == 0
    assert summary.files_with_parse_errors == 1
    assert manifest_store.last_parse_errors[0]["file_path"] == "package/broken.py"
