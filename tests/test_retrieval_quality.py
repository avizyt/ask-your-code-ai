from __future__ import annotations

from pathlib import Path

from app.models.query import RetrievedChunk
from app.services.parser import PythonAstChunker
from app.services.retrieval import RetrievalQualityEngine
from app.services.symbols import RepositorySymbolLookup
from tests.test_doubles import InMemoryChunkCatalog


def test_retrieval_quality_filters_noisy_direct_lookup_citations() -> None:
    repo_path = Path("data/sample_repos/tiny_repo").resolve()
    parser = PythonAstChunker()
    parsed = parser.parse_file(
        repo_name="tiny-repo",
        repo_path=repo_path,
        file_path=repo_path / "package" / "math_utils.py",
    )
    chunks = [
        RetrievedChunk(content=chunk.content, metadata=chunk.metadata, distance=0.1 + index)
        for index, chunk in enumerate(parsed.chunks)
    ]
    engine = RetrievalQualityEngine(
        symbol_lookup=RepositorySymbolLookup(InMemoryChunkCatalog(parsed.chunks)),
        max_citations=4,
        expansion_limit=4,
    )

    selection = engine.select_chunks(
        repo_name="tiny-repo",
        query="How is add implemented?",
        retrieved_chunks=chunks,
        top_k=4,
    )

    qualified_names = [citation.qualified_name for citation in selection.citations]
    assert "add" in qualified_names
    assert "multiply" not in qualified_names
    assert "package/math_utils.py" not in qualified_names


def test_retrieval_quality_expands_cross_file_symbol_dependencies() -> None:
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
    all_chunks = helper_chunks + api_chunks
    base_chunks = [
        RetrievedChunk(
            content=chunk.content,
            metadata=chunk.metadata,
            distance=0.05,
        )
        for chunk in api_chunks
        if chunk.metadata.qualified_name in {"handle_request", "package/api.py"}
    ]
    engine = RetrievalQualityEngine(
        symbol_lookup=RepositorySymbolLookup(InMemoryChunkCatalog(all_chunks)),
        max_citations=4,
        expansion_limit=4,
    )

    selection = engine.select_chunks(
        repo_name="cross-ref-repo",
        query="How does handle_request build its response?",
        retrieved_chunks=base_chunks,
        top_k=4,
    )

    final_symbols = [chunk.metadata.qualified_name for chunk in selection.chunks]
    citation_symbols = [citation.qualified_name for citation in selection.citations]
    assert "build_message" in final_symbols
    assert "build_message" in citation_symbols
