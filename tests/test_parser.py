from __future__ import annotations

from pathlib import Path

from app.services.parser import PythonAstChunker


def test_parser_creates_file_class_and_function_chunks() -> None:
    repo_path = Path("data/sample_repos/tiny_repo").resolve()
    file_path = repo_path / "package" / "math_utils.py"

    result = PythonAstChunker().parse_file(
        repo_name="tiny-repo",
        repo_path=repo_path,
        file_path=file_path,
    )

    assert result.error is None
    assert result.chunk_count == 5

    chunks_by_name = {chunk.metadata.qualified_name: chunk for chunk in result.chunks}
    assert "package/math_utils.py" in chunks_by_name
    assert "Circle" in chunks_by_name
    assert "Circle.area" in chunks_by_name
    assert "add" in chunks_by_name
    assert "multiply" in chunks_by_name
    assert "math" in chunks_by_name["add"].metadata.imports
    assert "dataclasses:dataclass" in chunks_by_name["Circle"].metadata.imports
    assert "math.pi" in chunks_by_name["Circle.area"].metadata.referenced_symbols
    assert chunks_by_name["add"].metadata.to_vector_metadata()["parent_symbol"] == ""
