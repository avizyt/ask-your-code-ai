from __future__ import annotations

from pathlib import Path

from app.services.parser import PythonAstChunker
from app.services.symbols import RepositorySymbolLookup
from app.models.query import RetrievedChunk
from tests.test_doubles import InMemoryChunkCatalog


def test_symbol_lookup_resolves_cross_file_dependencies() -> None:
    repo_path = Path("data/sample_repos/cross_ref_repo").resolve()
    parser = PythonAstChunker()
    helper_chunks = parser.parse_file(
        repo_name="cross-ref-repo",
        repo_path=repo_path,
        file_path=repo_path / "package" / "helpers.py",
    ).chunks
    api_chunks = parser.parse_file(
        repo_name="cross-ref-repo",
        repo_path=repo_path,
        file_path=repo_path / "package" / "api.py",
    ).chunks

    lookup = RepositorySymbolLookup(InMemoryChunkCatalog(helper_chunks + api_chunks))
    retrieved_chunk = next(
        chunk for chunk in api_chunks if chunk.metadata.qualified_name == "handle_request"
    )

    result = lookup.trace_dependencies(
        repo_name="cross-ref-repo",
        retrieved_chunks=[
            RetrievedChunk(
                content=retrieved_chunk.content,
                metadata=retrieved_chunk.metadata,
                distance=0.01,
            )
        ],
    )

    assert "build_message" in retrieved_chunk.metadata.referenced_symbols
    assert result["resolved_symbol_count"] >= 1
    assert "package/helpers.py" in result["related_files"]
    assert "build_message" in result["related_symbol_names"]
