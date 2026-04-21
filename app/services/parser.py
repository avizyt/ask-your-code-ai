from __future__ import annotations

import ast
import hashlib
from pathlib import Path

from app.models.chunks import ChunkMetadata, CodeChunk, ParsedFileResult


class PythonAstChunker:
    def parse_file(
        self,
        repo_name: str,
        repo_path: Path,
        file_path: Path,
    ) -> ParsedFileResult:
        relative_path = file_path.relative_to(repo_path).as_posix()
        source = file_path.read_text(encoding="utf-8")
        try:
            tree = ast.parse(source)
        except SyntaxError as exc:
            return ParsedFileResult(
                file_path=relative_path,
                chunk_count=0,
                chunks=[],
                error=f"SyntaxError: {exc.msg} at line {exc.lineno}",
            )

        imports = self._collect_imports(tree)
        chunks = self._build_chunks(
            repo_name=repo_name,
            repo_path=repo_path,
            relative_path=relative_path,
            source=source,
            tree=tree,
            imports=imports,
        )
        return ParsedFileResult(
            file_path=relative_path,
            chunk_count=len(chunks),
            chunks=chunks,
        )

    def _collect_imports(self, tree: ast.AST) -> list[str]:
        imports: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                imported_names = ", ".join(alias.name for alias in node.names)
                imports.append(f"{module}:{imported_names}")
        return sorted(set(imports))

    def _build_chunks(
        self,
        repo_name: str,
        repo_path: Path,
        relative_path: str,
        source: str,
        tree: ast.Module,
        imports: list[str],
    ) -> list[CodeChunk]:
        chunks: list[CodeChunk] = []
        lines = source.splitlines()
        total_lines = max(len(lines), 1)

        chunks.append(
            self._make_chunk(
                repo_name=repo_name,
                repo_path=repo_path,
                relative_path=relative_path,
                symbol_name=relative_path,
                qualified_name=relative_path,
                symbol_type="file",
                start_line=1,
                end_line=total_lines,
                imports=imports,
                referenced_symbols=self._collect_referenced_symbols(tree),
                parent_symbol=None,
                chunk_index=len(chunks),
                content=source,
            )
        )

        for node in tree.body:
            self._walk_symbol_nodes(
                node=node,
                repo_name=repo_name,
                repo_path=repo_path,
                relative_path=relative_path,
                source=source,
                imports=imports,
                chunks=chunks,
                parents=[],
            )

        return chunks

    def _walk_symbol_nodes(
        self,
        node: ast.AST,
        repo_name: str,
        repo_path: Path,
        relative_path: str,
        source: str,
        imports: list[str],
        chunks: list[CodeChunk],
        parents: list[str],
    ) -> None:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            qualified_name = ".".join([*parents, node.name]) if parents else node.name
            symbol_type = self._resolve_symbol_type(node)
            content = ast.get_source_segment(source, node) or ""
            chunks.append(
                self._make_chunk(
                    repo_name=repo_name,
                    repo_path=repo_path,
                    relative_path=relative_path,
                    symbol_name=node.name,
                    qualified_name=qualified_name,
                    symbol_type=symbol_type,
                    start_line=node.lineno,
                    end_line=node.end_lineno or node.lineno,
                    imports=imports,
                    referenced_symbols=self._collect_referenced_symbols(node),
                    parent_symbol=parents[-1] if parents else None,
                    chunk_index=len(chunks),
                    content=content,
                )
            )
            child_parents = [*parents, node.name]
            for child in getattr(node, "body", []):
                self._walk_symbol_nodes(
                    node=child,
                    repo_name=repo_name,
                    repo_path=repo_path,
                    relative_path=relative_path,
                    source=source,
                    imports=imports,
                    chunks=chunks,
                    parents=child_parents,
                )

    def _make_chunk(
        self,
        repo_name: str,
        repo_path: Path,
        relative_path: str,
        symbol_name: str,
        qualified_name: str,
        symbol_type: str,
        start_line: int,
        end_line: int,
        imports: list[str],
        referenced_symbols: list[str],
        parent_symbol: str | None,
        chunk_index: int,
        content: str,
    ) -> CodeChunk:
        chunk_id = self._build_chunk_id(relative_path, qualified_name, chunk_index)
        metadata = ChunkMetadata(
            repo_name=repo_name,
            repo_path=str(repo_path.resolve()),
            file_path=relative_path,
            symbol_name=symbol_name,
            qualified_name=qualified_name,
            symbol_type=symbol_type,
            start_line=start_line,
            end_line=end_line,
            imports=imports,
            referenced_symbols=referenced_symbols,
            parent_symbol=parent_symbol,
            chunk_index=chunk_index,
        )
        return CodeChunk(id=chunk_id, content=content, metadata=metadata)

    def _build_chunk_id(
        self,
        relative_path: str,
        qualified_name: str,
        chunk_index: int,
    ) -> str:
        digest = hashlib.sha1(
            f"{relative_path}:{qualified_name}:{chunk_index}".encode("utf-8")
        ).hexdigest()
        return digest

    def _resolve_symbol_type(self, node: ast.AST) -> str:
        if isinstance(node, ast.ClassDef):
            return "class"
        if isinstance(node, ast.AsyncFunctionDef):
            return "async_function"
        return "function"

    def _collect_referenced_symbols(self, node: ast.AST) -> list[str]:
        references: set[str] = set()
        for child in ast.walk(node):
            if isinstance(child, ast.Call):
                resolved = self._resolve_expression_name(child.func)
                if resolved:
                    references.add(resolved)
            elif isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load):
                references.add(child.id)
            elif isinstance(child, ast.ClassDef):
                for base in child.bases:
                    resolved = self._resolve_expression_name(base)
                    if resolved:
                        references.add(resolved)
            elif isinstance(child, ast.Attribute):
                resolved = self._resolve_expression_name(child)
                if resolved and "." in resolved:
                    references.add(resolved)
        return sorted(references)

    def _resolve_expression_name(self, node: ast.AST) -> str | None:
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            root = self._resolve_expression_name(node.value)
            return f"{root}.{node.attr}" if root else node.attr
        return None
