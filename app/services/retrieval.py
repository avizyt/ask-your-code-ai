from __future__ import annotations

import re
from collections import OrderedDict
from dataclasses import dataclass

from app.models.chunks import CodeChunk
from app.models.query import Citation, RetrievedChunk
from app.services.symbols import RepositorySymbolLookup

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "before",
    "build",
    "by",
    "code",
    "defined",
    "does",
    "file",
    "for",
    "function",
    "how",
    "implemented",
    "in",
    "is",
    "it",
    "of",
    "or",
    "repo",
    "repository",
    "return",
    "the",
    "to",
    "ultimately",
    "what",
    "where",
}


@dataclass(slots=True)
class RetrievalSelection:
    chunks: list[RetrievedChunk]
    citations: list[Citation]
    debug: dict[str, object]


class RetrievalQualityEngine:
    def __init__(
        self,
        symbol_lookup: RepositorySymbolLookup,
        *,
        max_citations: int,
        expansion_limit: int,
    ) -> None:
        self.symbol_lookup = symbol_lookup
        self.max_citations = max_citations
        self.expansion_limit = expansion_limit

    def select_chunks(
        self,
        *,
        repo_name: str,
        query: str,
        retrieved_chunks: list[RetrievedChunk],
        top_k: int,
    ) -> RetrievalSelection:
        reranked = self._rerank_chunks(query=query, chunks=retrieved_chunks)
        expanded_chunks = self._expand_related_chunks(
            repo_name=repo_name,
            query=query,
            base_chunks=reranked[:top_k],
        )
        preferred_symbols = {
            chunk.metadata.symbol_name for chunk in expanded_chunks
        } | {
            chunk.metadata.qualified_name for chunk in expanded_chunks
        }
        combined = self._merge_chunks(reranked, expanded_chunks)
        final_chunks = self._rerank_chunks(
            query=query,
            chunks=combined,
            preferred_symbols=preferred_symbols,
        )[:top_k]
        citations = self._build_filtered_citations(
            query=query,
            chunks=final_chunks,
            preferred_symbols=preferred_symbols,
        )
        return RetrievalSelection(
            chunks=final_chunks,
            citations=citations,
            debug={
                "initial_retrieved_count": len(retrieved_chunks),
                "expanded_chunk_count": len(expanded_chunks),
                "final_chunk_count": len(final_chunks),
                "final_citation_count": len(citations),
                "expanded_symbols": list(
                    OrderedDict.fromkeys(
                        chunk.metadata.qualified_name for chunk in expanded_chunks
                    )
                ),
            },
        )

    def _rerank_chunks(
        self,
        *,
        query: str,
        chunks: list[RetrievedChunk],
        preferred_symbols: set[str] | None = None,
    ) -> list[RetrievedChunk]:
        query_terms = self._tokenize(query)
        preferred = preferred_symbols or set()

        def chunk_score(chunk: RetrievedChunk) -> tuple[float, str, int]:
            return (
                self._score_chunk(
                    query_terms=query_terms,
                    preferred_symbols=preferred,
                    chunk=chunk,
                ),
                chunk.metadata.qualified_name,
                -chunk.metadata.start_line,
            )

        return sorted(chunks, key=chunk_score, reverse=True)

    def _score_chunk(
        self,
        *,
        query_terms: set[str],
        preferred_symbols: set[str],
        chunk: RetrievedChunk,
    ) -> float:
        metadata = chunk.metadata
        symbol_terms = self._tokenize(
            " ".join(
                [
                    metadata.symbol_name,
                    metadata.qualified_name,
                    metadata.file_path,
                    " ".join(metadata.referenced_symbols),
                    " ".join(metadata.imports),
                ]
            )
        )
        content_terms = self._tokenize(chunk.content)

        symbol_overlap = len(query_terms & symbol_terms)
        content_overlap = len(query_terms & content_terms)
        score = (symbol_overlap * 3.0) + (content_overlap * 1.5)

        if metadata.symbol_type == "file":
            score -= 1.0
            if symbol_overlap == 0:
                score -= 1.5
        else:
            score += 1.0

        if metadata.symbol_type == "async_function" and (
            "async" in query_terms or "asynchronous" in query_terms
        ):
            score += 3.0

        qualified_lower = metadata.qualified_name.lower()
        symbol_lower = metadata.symbol_name.lower()
        query_text = " ".join(sorted(query_terms))
        if symbol_lower and symbol_lower in query_text:
            score += 2.5
        if qualified_lower and qualified_lower in query_text:
            score += 3.0

        if metadata.symbol_name in preferred_symbols or metadata.qualified_name in preferred_symbols:
            score += 4.0

        if chunk.distance is not None:
            score -= float(chunk.distance) * 0.2

        line_span = max(metadata.end_line - metadata.start_line, 1)
        score -= min(line_span / 200.0, 1.0)
        return score

    def _expand_related_chunks(
        self,
        *,
        repo_name: str,
        query: str,
        base_chunks: list[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        query_terms = self._tokenize(query)
        expanded: list[RetrievedChunk] = []
        seen_keys = {
            (chunk.metadata.file_path, chunk.metadata.qualified_name) for chunk in base_chunks
        }
        candidate_symbols: list[str] = []

        for chunk in base_chunks:
            candidate_symbols.extend(chunk.metadata.referenced_symbols)
            if chunk.metadata.parent_symbol:
                candidate_symbols.append(chunk.metadata.parent_symbol)

        for symbol in OrderedDict.fromkeys(candidate_symbols):
            if symbol.lower() in STOPWORDS:
                continue
            matches = self.symbol_lookup.lookup_symbol(repo_name, symbol)
            ranked_matches = sorted(
                matches,
                key=lambda item: self._score_code_chunk(
                    query_terms=query_terms,
                    symbol=symbol,
                    chunk=item,
                ),
                reverse=True,
            )
            for match in ranked_matches:
                key = (match.metadata.file_path, match.metadata.qualified_name)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                expanded.append(
                    RetrievedChunk(
                        content=match.content,
                        metadata=match.metadata,
                        distance=0.0,
                    )
                )
                if len(expanded) >= self.expansion_limit:
                    return expanded
        return expanded

    def _score_code_chunk(
        self,
        *,
        query_terms: set[str],
        symbol: str,
        chunk: CodeChunk,
    ) -> float:
        terms = self._tokenize(
            " ".join(
                [
                    chunk.metadata.symbol_name,
                    chunk.metadata.qualified_name,
                    chunk.content,
                ]
            )
        )
        score = len(query_terms & terms) * 2.0
        if chunk.metadata.symbol_name == symbol or chunk.metadata.qualified_name.endswith(
            f".{symbol}"
        ):
            score += 3.0
        if chunk.metadata.symbol_type != "file":
            score += 1.0
        return score

    def _merge_chunks(
        self,
        primary: list[RetrievedChunk],
        expanded: list[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        by_key: "OrderedDict[tuple[str, str], RetrievedChunk]" = OrderedDict()
        for chunk in [*primary, *expanded]:
            key = (chunk.metadata.file_path, chunk.metadata.qualified_name)
            by_key[key] = chunk
        return list(by_key.values())

    def _build_filtered_citations(
        self,
        *,
        query: str,
        chunks: list[RetrievedChunk],
        preferred_symbols: set[str],
    ) -> list[Citation]:
        query_terms = self._tokenize(query)
        scored_chunks = [
            (
                chunk,
                self._score_chunk(
                    query_terms=query_terms,
                    preferred_symbols=preferred_symbols,
                    chunk=chunk,
                ),
            )
            for chunk in chunks
        ]
        if not scored_chunks:
            return []
        top_score = scored_chunks[0][1]
        filtered_chunks: list[RetrievedChunk] = []
        specific_files = {
            chunk.metadata.file_path for chunk in chunks if chunk.metadata.symbol_type != "file"
        }

        for chunk, score in scored_chunks:
            metadata = chunk.metadata
            if metadata.symbol_type == "file" and metadata.file_path in specific_files:
                continue
            if metadata.symbol_type != "file":
                if (
                    score >= top_score - 3.5
                    or metadata.symbol_name in preferred_symbols
                    or metadata.qualified_name in preferred_symbols
                ):
                    filtered_chunks.append(chunk)
                continue

            # Keep a file citation only when it strongly overlaps the query and there is
            # no stronger symbol-level evidence for the same location.
            symbol_terms = self._tokenize(
                f"{metadata.file_path} {metadata.qualified_name} {metadata.symbol_name}"
            )
            if query_terms & symbol_terms and score >= top_score - 1.0:
                filtered_chunks.append(chunk)

        citations: list[Citation] = []
        seen: set[tuple[str, str, int, int]] = set()
        for chunk in filtered_chunks[: self.max_citations]:
            key = (
                chunk.metadata.file_path,
                chunk.metadata.qualified_name,
                chunk.metadata.start_line,
                chunk.metadata.end_line,
            )
            if key in seen:
                continue
            seen.add(key)
            citations.append(
                Citation(
                    file_path=chunk.metadata.file_path,
                    symbol_name=chunk.metadata.symbol_name,
                    qualified_name=chunk.metadata.qualified_name,
                    symbol_type=chunk.metadata.symbol_type,
                    start_line=chunk.metadata.start_line,
                    end_line=chunk.metadata.end_line,
                )
            )
        return citations

    def _tokenize(self, text: str) -> set[str]:
        tokens = {
            token
            for token in re.split(r"[^a-zA-Z0-9_]+", text.lower())
            if token and token not in STOPWORDS and len(token) > 1
        }
        return tokens
