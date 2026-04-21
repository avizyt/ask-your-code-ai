from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

SymbolType = Literal["file", "class", "function", "async_function"]


class ChunkMetadata(BaseModel):
    repo_name: str
    repo_path: str
    file_path: str
    symbol_name: str
    qualified_name: str
    symbol_type: SymbolType
    start_line: int
    end_line: int
    imports: list[str] = Field(default_factory=list)
    referenced_symbols: list[str] = Field(default_factory=list)
    parent_symbol: str | None = None
    language: str = "python"
    chunk_index: int

    def to_vector_metadata(self) -> dict[str, str | int]:
        return {
            "repo_name": self.repo_name,
            "repo_path": self.repo_path,
            "file_path": self.file_path,
            "symbol_name": self.symbol_name,
            "qualified_name": self.qualified_name,
            "symbol_type": self.symbol_type,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "imports": ",".join(self.imports),
            "referenced_symbols": ",".join(self.referenced_symbols),
            "parent_symbol": self.parent_symbol or "",
            "language": self.language,
            "chunk_index": self.chunk_index,
        }


class CodeChunk(BaseModel):
    id: str
    content: str
    metadata: ChunkMetadata


class ParsedFileResult(BaseModel):
    file_path: str
    chunk_count: int
    chunks: list[CodeChunk]
    error: str | None = None
