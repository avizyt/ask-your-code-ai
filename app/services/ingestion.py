from __future__ import annotations

import logging
from pathlib import Path

from app.core.exceptions import InvalidRepositoryError, ResourceNotFoundError
from app.core.config import Settings
from app.models.chunks import CodeChunk
from app.models.ingestion import IngestionRequest, IngestionSummary
from app.services.parser import PythonAstChunker
from app.services.scanner import RepositoryScanner
from app.storage.manifest import JsonManifestStore
from app.storage.vector_store import VectorStore, build_vector_store

logger = logging.getLogger(__name__)


class RepositoryIngestionService:
    def __init__(
        self,
        scanner: RepositoryScanner,
        chunker: PythonAstChunker,
        manifest_store: JsonManifestStore,
        vector_store: VectorStore,
        vector_store_backend: str,
    ) -> None:
        self.scanner = scanner
        self.chunker = chunker
        self.manifest_store = manifest_store
        self.vector_store = vector_store
        self.vector_store_backend = vector_store_backend

    def ingest(self, request: IngestionRequest) -> IngestionSummary:
        return self.ingest_from_path(
            repo_path=request.local_path,
            repo_name=request.repo_name,
            persist_vectors=request.persist_vectors,
        )

    def ingest_from_path(
        self,
        repo_path: str | Path,
        repo_name: str | None = None,
        persist_vectors: bool = True,
    ) -> IngestionSummary:
        resolved_repo_path = Path(repo_path).expanduser().resolve()
        if not resolved_repo_path.exists():
            raise ResourceNotFoundError(
                f"Repository path does not exist: {resolved_repo_path}",
                details={"repo_path": str(resolved_repo_path)},
            )
        if not resolved_repo_path.is_dir():
            raise InvalidRepositoryError(
                f"Repository path must be a directory: {resolved_repo_path}",
                details={"repo_path": str(resolved_repo_path)},
            )

        resolved_repo_name = self._normalize_repo_name(repo_name, resolved_repo_path)
        logger.info(
            "Starting repository ingestion",
            extra={
                "repo_name": resolved_repo_name,
                "repo_path": str(resolved_repo_path),
                "persist_vectors": persist_vectors,
            },
        )

        python_files = self.scanner.scan_python_files(resolved_repo_path)
        chunks: list[CodeChunk] = []
        parse_errors: list[dict[str, str]] = []

        for file_path in python_files:
            result = self.chunker.parse_file(
                repo_name=resolved_repo_name,
                repo_path=resolved_repo_path,
                file_path=file_path,
            )
            if result.error:
                parse_errors.append({"file_path": result.file_path, "error": result.error})
                continue
            chunks.extend(result.chunks)

        manifest_path = self.manifest_store.persist(
            repo_name=resolved_repo_name,
            repo_path=resolved_repo_path,
            chunks=chunks,
            parse_errors=parse_errors,
        )

        if persist_vectors:
            self.vector_store.upsert_chunks(repo_name=resolved_repo_name, chunks=chunks)

        logger.info(
            "Completed repository ingestion",
            extra={
                "repo_name": resolved_repo_name,
                "python_files_scanned": len(python_files),
                "chunks_created": len(chunks),
                "files_with_parse_errors": len(parse_errors),
                "manifest_path": str(manifest_path),
            },
        )

        return IngestionSummary(
            repo_name=resolved_repo_name,
            repo_path=str(resolved_repo_path),
            python_files_scanned=len(python_files),
            chunks_created=len(chunks),
            files_with_parse_errors=len(parse_errors),
            parse_errors=parse_errors,
            manifest_path=str(manifest_path),
            vector_store_backend=self.vector_store_backend,
        )

    def _normalize_repo_name(
        self,
        repo_name: str | None,
        repo_path: Path,
    ) -> str:
        if not repo_name:
            return repo_path.name
        if any(token in repo_name for token in ("\\", "/", ":")):
            candidate = Path(repo_name).expanduser()
            return candidate.name or repo_path.name
        return repo_name


def build_ingestion_service(settings: Settings) -> RepositoryIngestionService:
    scanner = RepositoryScanner(
        ignored_directories=set(settings.ignored_directories),
        max_file_bytes=settings.max_file_bytes,
    )
    chunker = PythonAstChunker()
    manifest_store = JsonManifestStore(settings.manifest_dir)
    vector_store = build_vector_store(settings)
    return RepositoryIngestionService(
        scanner=scanner,
        chunker=chunker,
        manifest_store=manifest_store,
        vector_store=vector_store,
        vector_store_backend=settings.vector_store_backend,
    )
