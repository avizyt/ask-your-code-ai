from __future__ import annotations

import shutil
from pathlib import Path
from uuid import uuid4

from app.services.parser import PythonAstChunker
from app.storage.manifest import JsonManifestStore


def test_manifest_store_prefers_latest_repo_name_for_same_local_path() -> None:
    repo_path = Path("data/sample_repos/tiny_repo").resolve()
    parser = PythonAstChunker()
    parsed = parser.parse_file(
        repo_name="tiny-repo",
        repo_path=repo_path,
        file_path=repo_path / "package" / "math_utils.py",
    )
    temp_dir = Path("tests/.tmp") / f"manifest-store-{uuid4().hex}"
    shutil.rmtree(temp_dir, ignore_errors=True)
    temp_dir.mkdir(parents=True, exist_ok=True)
    manifest_store = JsonManifestStore(temp_dir)

    manifest_store.persist(
        repo_name="tiny-repo",
        repo_path=repo_path,
        chunks=parsed.chunks,
        parse_errors=[],
    )
    manifest_store.persist(
        repo_name="tiny_repo",
        repo_path=repo_path,
        chunks=parsed.chunks,
        parse_errors=[],
    )

    assert manifest_store.find_repo_name_by_path(repo_path) == "tiny_repo"
    repositories = manifest_store.list_repositories()
    assert [repo["repo_name"] for repo in repositories] == ["tiny-repo", "tiny_repo"]
    shutil.rmtree(temp_dir, ignore_errors=True)
