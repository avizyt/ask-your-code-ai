from __future__ import annotations

import json
from pathlib import Path

from app.models.chunks import CodeChunk


class JsonManifestStore:
    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir

    def persist(
        self,
        repo_name: str,
        repo_path: Path,
        chunks: list[CodeChunk],
        parse_errors: list[dict[str, str]],
    ) -> Path:
        target_dir = self.base_dir / repo_name
        target_dir.mkdir(parents=True, exist_ok=True)

        chunks_path = target_dir / "chunks.jsonl"
        with chunks_path.open("w", encoding="utf-8") as handle:
            for chunk in chunks:
                handle.write(chunk.model_dump_json())
                handle.write("\n")

        summary_path = target_dir / "summary.json"
        summary_payload = {
            "repo_name": repo_name,
            "repo_path": str(repo_path),
            "chunks_created": len(chunks),
            "files_with_parse_errors": len(parse_errors),
            "parse_errors": parse_errors,
        }
        summary_path.write_text(
            json.dumps(summary_payload, indent=2),
            encoding="utf-8",
        )
        self._persist_path_index(repo_path=repo_path, repo_name=repo_name)
        return summary_path

    def load_chunks(self, repo_name: str) -> list[CodeChunk]:
        chunks_path = self.base_dir / repo_name / "chunks.jsonl"
        if not chunks_path.exists():
            return []

        chunks: list[CodeChunk] = []
        with chunks_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                payload = line.strip()
                if not payload:
                    continue
                chunks.append(CodeChunk.model_validate_json(payload))
        return chunks

    def list_repositories(self) -> list[dict[str, object]]:
        if not self.base_dir.exists():
            return []

        summaries: list[dict[str, object]] = []
        for summary_path in self.base_dir.glob("*/summary.json"):
            try:
                payload = json.loads(summary_path.read_text(encoding="utf-8"))
            except Exception:
                continue

            repo_name = payload.get("repo_name")
            repo_path = payload.get("repo_path")
            if not repo_name or not repo_path:
                continue

            summaries.append(
                {
                    "repo_name": str(repo_name),
                    "repo_path": str(repo_path),
                    "chunks_created": int(payload.get("chunks_created", 0) or 0),
                    "files_with_parse_errors": int(
                        payload.get("files_with_parse_errors", 0) or 0
                    ),
                    "parse_errors": list(payload.get("parse_errors", [])),
                    "manifest_path": str(summary_path),
                }
            )

        summaries.sort(key=lambda item: str(item["repo_name"]).lower())
        return summaries

    def resolve_repo_name(
        self,
        repo_name: str | None = None,
        local_path: str | Path | None = None,
        *,
        allow_basename_fallback: bool = True,
    ) -> str | None:
        if repo_name:
            resolved_from_name = self._resolve_from_candidate(
                repo_name,
                allow_basename_fallback=allow_basename_fallback,
            )
            if resolved_from_name:
                return resolved_from_name

        if local_path:
            resolved_from_path = self.find_repo_name_by_path(local_path)
            if resolved_from_path:
                return resolved_from_path
            if allow_basename_fallback:
                return Path(local_path).expanduser().resolve().name

        return None

    def find_repo_name_by_path(self, local_path: str | Path) -> str | None:
        resolved_target = Path(local_path).expanduser().resolve()
        if not self.base_dir.exists():
            return None

        indexed_repo_name = self._load_path_index().get(str(resolved_target))
        if indexed_repo_name:
            return indexed_repo_name

        matches: list[tuple[int, str]] = []
        for summary_path in self.base_dir.glob("*/summary.json"):
            try:
                payload = json.loads(summary_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            repo_path = payload.get("repo_path")
            repo_name = payload.get("repo_name")
            if not repo_path or not repo_name:
                continue
            try:
                if Path(str(repo_path)).expanduser().resolve() == resolved_target:
                    matches.append((summary_path.stat().st_mtime_ns, str(repo_name)))
            except Exception:
                continue
        if not matches:
            return None
        matches.sort(key=lambda item: item[0], reverse=True)
        return matches[0][1]

    def _resolve_from_candidate(
        self,
        candidate: str,
        *,
        allow_basename_fallback: bool,
    ) -> str | None:
        direct_path = self.base_dir / candidate
        if direct_path.exists():
            return candidate

        if self._looks_like_path(candidate):
            resolved_from_path = self.find_repo_name_by_path(candidate)
            if resolved_from_path:
                return resolved_from_path
            if allow_basename_fallback:
                return Path(candidate).expanduser().resolve().name
            return None

        return candidate

    def _looks_like_path(self, value: str) -> bool:
        return any(token in value for token in ("\\", "/", ":"))

    def _path_index_file(self) -> Path:
        return self.base_dir / "_path_index.json"

    def _load_path_index(self) -> dict[str, str]:
        index_path = self._path_index_file()
        if not index_path.exists():
            return {}
        try:
            payload = json.loads(index_path.read_text(encoding="utf-8"))
        except Exception:
            return {}
        if not isinstance(payload, dict):
            return {}
        return {
            str(path): str(repo_name)
            for path, repo_name in payload.items()
            if isinstance(path, str) and isinstance(repo_name, str)
        }

    def _persist_path_index(self, repo_path: Path, repo_name: str) -> None:
        self.base_dir.mkdir(parents=True, exist_ok=True)
        payload = self._load_path_index()
        payload[str(repo_path.expanduser().resolve())] = repo_name
        self._path_index_file().write_text(
            json.dumps(payload, indent=2, sort_keys=True),
            encoding="utf-8",
        )
