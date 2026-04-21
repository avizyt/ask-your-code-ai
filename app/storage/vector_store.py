from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Protocol

from app.core.config import Settings
from app.core.exceptions import ExternalDependencyError
from app.models.chunks import CodeChunk
from app.models.query import RetrievedChunk
from app.storage.embeddings import (
    DeterministicEmbeddingProvider,
    EmbeddingProvider,
    OpenAICompatibleEmbeddingProvider,
)


class VectorStore(Protocol):
    def upsert_chunks(self, repo_name: str, chunks: list[CodeChunk]) -> None:
        """Persist chunk documents into the configured vector store."""

    def query_chunks(
        self,
        repo_name: str,
        query_text: str,
        limit: int,
    ) -> list[RetrievedChunk]:
        """Return the most relevant chunks for a repository query."""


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


class ChromaVectorStore:
    def __init__(
        self,
        persist_directory: Path,
        embedding_provider: EmbeddingProvider | None = None,
        upsert_batch_size: int = 16,
    ) -> None:
        self.persist_directory = persist_directory
        self.embedding_provider = embedding_provider or DeterministicEmbeddingProvider()
        self.upsert_batch_size = max(1, upsert_batch_size)

    def upsert_chunks(self, repo_name: str, chunks: list[CodeChunk]) -> None:
        if not chunks:
            return

        self.persist_directory.mkdir(parents=True, exist_ok=True)
        client = self._create_client()
        collection_name = self._sanitize_collection_name(repo_name)
        try:
            client.delete_collection(name=collection_name)
        except Exception:
            pass
        collection = client.get_or_create_collection(name=collection_name)

        inserted_chunks = 0
        for batch in self._iter_batches(chunks):
            embeddings = self.embedding_provider.embed_documents(
                [chunk.content for chunk in batch]
            )
            if len(embeddings) != len(batch):
                raise ExternalDependencyError(
                    "The embedding provider returned an unexpected number of vectors.",
                    details={
                        "repo_name": repo_name,
                        "expected_vectors": str(len(batch)),
                        "received_vectors": str(len(embeddings)),
                    },
                )
            collection.upsert(
                ids=[chunk.id for chunk in batch],
                documents=[chunk.content for chunk in batch],
                metadatas=[chunk.metadata.to_vector_metadata() for chunk in batch],
                embeddings=embeddings,
            )
            inserted_chunks += len(batch)

        count_method = getattr(collection, "count", None)
        if callable(count_method):
            stored_chunks = int(count_method())
            if stored_chunks != inserted_chunks:
                raise ExternalDependencyError(
                    "The repository was not fully indexed into the vector store.",
                    details={
                        "repo_name": repo_name,
                        "expected_chunks": str(inserted_chunks),
                        "stored_chunks": str(stored_chunks),
                    },
                )

    def query_chunks(
        self,
        repo_name: str,
        query_text: str,
        limit: int,
    ) -> list[RetrievedChunk]:
        if limit <= 0:
            return []

        self.persist_directory.mkdir(parents=True, exist_ok=True)
        client = self._create_client()
        try:
            collection = client.get_collection(name=self._sanitize_collection_name(repo_name))
        except Exception:
            return []

        collection_count = max(int(collection.count()), 0)
        if collection_count == 0:
            return []

        response = collection.query(
            query_embeddings=[self.embedding_provider.embed_query(query_text)],
            n_results=min(limit, collection_count),
        )

        documents = response.get("documents", [[]])[0]
        metadatas = response.get("metadatas", [[]])[0]
        distances = response.get("distances", [[]])[0]

        results: list[RetrievedChunk] = []
        for document, metadata, distance in zip(documents, metadatas, distances, strict=False):
            if metadata is None:
                continue
            imports_raw = metadata.get("imports") or ""
            results.append(
                RetrievedChunk(
                    content=document,
                    metadata={
                        "repo_name": metadata.get("repo_name", repo_name),
                        "repo_path": str(metadata.get("repo_path", "")),
                        "file_path": str(metadata.get("file_path", "")),
                        "symbol_name": str(metadata.get("symbol_name", "")),
                        "qualified_name": str(metadata.get("qualified_name", "")),
                        "symbol_type": str(metadata.get("symbol_type", "file")),
                        "start_line": int(metadata.get("start_line", 1)),
                        "end_line": int(metadata.get("end_line", 1)),
                        "imports": [
                            item for item in str(imports_raw).split(",") if item
                        ],
                        "referenced_symbols": [
                            item
                            for item in str(
                                metadata.get("referenced_symbols", "")
                            ).split(",")
                            if item
                        ],
                        "parent_symbol": metadata.get("parent_symbol") or None,
                        "language": str(metadata.get("language", "python")),
                        "chunk_index": int(metadata.get("chunk_index", 0)),
                    },
                    distance=float(distance) if distance is not None else None,
                )
            )
        return results

    def _sanitize_collection_name(self, repo_name: str) -> str:
        sanitized = "".join(
            character if character.isalnum() or character in {"-", "_"} else "-"
            for character in repo_name.lower()
        )
        normalized = sanitized.strip("-_") or "repo"
        digest = hashlib.sha1(repo_name.encode("utf-8", errors="ignore")).hexdigest()[:12]
        prefix = normalized[:50].rstrip("-_") or "repo"
        return f"{prefix}-{digest}"

    def _create_client(self):  # type: ignore[no-untyped-def]
        import chromadb
        from chromadb.config import Settings as ChromaSettings
        import chromadb.telemetry.product.posthog as chroma_posthog

        # Chroma 0.6.x can emit noisy PostHog warnings with newer posthog clients
        # even when anonymized telemetry is disabled. Neutralize the broken call path.
        chroma_posthog.posthog.disabled = True
        chroma_posthog.posthog.capture = lambda *args, **kwargs: None

        return chromadb.PersistentClient(
            path=str(self.persist_directory),
            settings=ChromaSettings(anonymized_telemetry=False),
        )

    def _iter_batches(self, chunks: list[CodeChunk]) -> list[list[CodeChunk]]:
        return [
            chunks[index : index + self.upsert_batch_size]
            for index in range(0, len(chunks), self.upsert_batch_size)
        ]


def build_vector_store(settings: Settings) -> VectorStore:
    if settings.vector_store_backend == "noop":
        return NoOpVectorStore()
    return ChromaVectorStore(
        settings.chroma_persist_dir,
        embedding_provider=build_embedding_provider(settings),
        upsert_batch_size=settings.embedding_batch_size,
    )


def build_embedding_provider(settings: Settings) -> EmbeddingProvider:
    if settings.embedding_provider == "deterministic":
        return DeterministicEmbeddingProvider()

    return OpenAICompatibleEmbeddingProvider(
        base_url=settings.embedding_base_url,
        api_key=settings.embedding_api_key,
        model=settings.embedding_model,
        timeout_seconds=settings.embedding_timeout_seconds,
        batch_size=settings.embedding_batch_size,
        validate_model=settings.validate_remote_models,
    )
