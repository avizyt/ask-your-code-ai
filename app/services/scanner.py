from __future__ import annotations

import os
from pathlib import Path


class RepositoryScanner:
    def __init__(self, ignored_directories: set[str], max_file_bytes: int) -> None:
        self.ignored_directories = ignored_directories
        self.max_file_bytes = max_file_bytes

    def scan_python_files(self, repo_path: Path) -> list[Path]:
        python_files: list[Path] = []
        for current_root, directory_names, file_names in os.walk(repo_path):
            directory_names[:] = [
                name for name in directory_names if name not in self.ignored_directories
            ]
            root_path = Path(current_root)
            for file_name in file_names:
                candidate = root_path / file_name
                if candidate.suffix != ".py":
                    continue
                if candidate.stat().st_size > self.max_file_bytes:
                    continue
                python_files.append(candidate)
        return sorted(python_files)
