from __future__ import annotations

from collections import OrderedDict
from typing import Protocol

from app.models.chunks import CodeChunk
from app.models.query import RetrievedChunk


class ChunkCatalog(Protocol):
    def load_chunks(self, repo_name: str) -> list[CodeChunk]:
        """Load persisted chunks for a repository."""


class RepositorySymbolLookup:
    def __init__(self, chunk_catalog: ChunkCatalog) -> None:
        self.chunk_catalog = chunk_catalog
        self._chunk_cache: dict[str, list[CodeChunk]] = {}

    def lookup_symbol(self, repo_name: str, symbol: str) -> list[CodeChunk]:
        normalized = symbol.strip()
        if not normalized:
            return []

        chunks = self._load_chunks(repo_name)
        matched: list[CodeChunk] = []
        for chunk in chunks:
            if chunk.metadata.symbol_type == "file":
                continue
            qualified_name = chunk.metadata.qualified_name
            symbol_name = chunk.metadata.symbol_name
            if normalized == qualified_name or normalized == symbol_name:
                matched.append(chunk)
                continue
            if "." not in normalized and qualified_name.endswith(f".{normalized}"):
                matched.append(chunk)
        return matched

    def trace_dependencies(
        self,
        repo_name: str,
        retrieved_chunks: list[RetrievedChunk],
    ) -> dict[str, object]:
        resolved_by_key: "OrderedDict[tuple[str, str], dict[str, object]]" = OrderedDict()
        unresolved_symbols: list[str] = []

        for chunk in retrieved_chunks:
            for symbol in chunk.metadata.referenced_symbols:
                matches = self.lookup_symbol(repo_name, symbol)
                if not matches:
                    unresolved_symbols.append(symbol)
                    continue
                for match in matches:
                    key = (match.metadata.file_path, match.metadata.qualified_name)
                    resolved_by_key[key] = {
                        "query_symbol": symbol,
                        "file_path": match.metadata.file_path,
                        "qualified_name": match.metadata.qualified_name,
                        "symbol_name": match.metadata.symbol_name,
                        "symbol_type": match.metadata.symbol_type,
                        "start_line": match.metadata.start_line,
                        "end_line": match.metadata.end_line,
                    }

        resolved_symbols = list(resolved_by_key.values())
        related_files = list(
            OrderedDict.fromkeys(item["file_path"] for item in resolved_symbols)
        )
        related_symbol_names = list(
            OrderedDict.fromkeys(item["qualified_name"] for item in resolved_symbols)
        )
        return {
            "resolved_symbols": resolved_symbols,
            "resolved_symbol_count": len(resolved_symbols),
            "related_files": related_files,
            "related_symbol_names": related_symbol_names,
            "unresolved_symbols": list(OrderedDict.fromkeys(unresolved_symbols)),
        }

    def _load_chunks(self, repo_name: str) -> list[CodeChunk]:
        if repo_name not in self._chunk_cache:
            self._chunk_cache[repo_name] = self.chunk_catalog.load_chunks(repo_name)
        return self._chunk_cache[repo_name]
