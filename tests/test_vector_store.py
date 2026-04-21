from __future__ import annotations

import shutil
from pathlib import Path
from uuid import uuid4

from app.services.parser import PythonAstChunker
from app.storage.vector_store import ChromaVectorStore


class RecordingCollection:
    def __init__(self) -> None:
        self.upsert_calls: list[dict[str, object]] = []

    def upsert(self, **kwargs) -> None:  # type: ignore[no-untyped-def]
        self.upsert_calls.append(kwargs)


class RecordingClient:
    def __init__(self) -> None:
        self.deleted_collections: list[str] = []
        self.created_collections: list[str] = []
        self.collection = RecordingCollection()

    def delete_collection(self, name: str) -> None:
        self.deleted_collections.append(name)

    def get_or_create_collection(self, name: str) -> RecordingCollection:
        self.created_collections.append(name)
        return self.collection


def test_collection_name_uses_hash_suffix_to_avoid_collisions() -> None:
    store = ChromaVectorStore(persist_directory=Path("data/chroma"))
    first = store._sanitize_collection_name("repo-" + "a" * 80)
    second = store._sanitize_collection_name("repo-" + "a" * 79 + "b")

    assert first != second
    assert len(first) <= 63
    assert len(second) <= 63


def test_upsert_replaces_existing_collection_before_reindexing() -> None:
    parser = PythonAstChunker()
    temp_dir = Path("tests/.tmp") / f"vector-store-{uuid4().hex}"
    shutil.rmtree(temp_dir, ignore_errors=True)
    repo_path = temp_dir / "repo"
    package_dir = repo_path / "package"
    package_dir.mkdir(parents=True)
    source_file = package_dir / "math_utils.py"
    source_file.write_text("def add(left: int, right: int) -> int:\n    return left + right\n")
    parsed = parser.parse_file(
        repo_name="demo-repo",
        repo_path=repo_path,
        file_path=source_file,
    )
    client = RecordingClient()

    class StubEmbeddingProvider:
        def embed_documents(self, texts):  # type: ignore[no-untyped-def]
            return [[0.1, 0.2] for _ in texts]

        def embed_query(self, text):  # type: ignore[no-untyped-def]
            return [0.1, 0.2]

    store = ChromaVectorStore(
        persist_directory=temp_dir / "chroma",
        embedding_provider=StubEmbeddingProvider(),  # type: ignore[arg-type]
    )
    store._create_client = lambda: client  # type: ignore[method-assign]

    store.upsert_chunks("demo-repo", parsed.chunks)

    expected_name = store._sanitize_collection_name("demo-repo")
    assert client.deleted_collections == [expected_name]
    assert client.created_collections == [expected_name]
    assert len(client.collection.upsert_calls) == 1
    shutil.rmtree(temp_dir, ignore_errors=True)
