from __future__ import annotations

from pathlib import Path
from typing import Any


def format_repo_option(repo: dict[str, Any]) -> str:
    repo_name = str(repo.get("repo_name", "unknown"))
    repo_path = str(repo.get("repo_path", ""))
    chunks_created = int(repo.get("chunks_created", 0) or 0)
    return f"{repo_name}  |  {chunks_created} chunks  |  {repo_path}"


def summarize_dependency_context(context: dict[str, Any]) -> list[str]:
    files = len(context.get("files", []))
    symbols = len(context.get("symbols", []))
    imports = len(context.get("imports", []))
    resolved = int(context.get("resolved_symbol_count", 0) or 0)
    unresolved = len(context.get("unresolved_symbols", []))
    return [
        f"{files} related files",
        f"{symbols} retrieved symbols",
        f"{imports} imports",
        f"{resolved} resolved references",
        f"{unresolved} unresolved references",
    ]


def extract_recent_request_ids(metrics_payload: dict[str, Any]) -> list[str]:
    summary = metrics_payload.get("summary", {})
    recent_queries = summary.get("recent_queries", [])
    return [
        str(row.get("request_id"))
        for row in recent_queries
        if row.get("request_id")
    ]


def safe_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def safe_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def compact_path(path: str, keep_parts: int = 3) -> str:
    if not path:
        return ""
    parts = Path(path).parts
    if len(parts) <= keep_parts:
        return path
    return str(Path("...").joinpath(*parts[-keep_parts:]))


def format_metric_value(value: Any, *, decimals: int = 1, suffix: str = "") -> str:
    number = safe_float(value)
    return f"{number:.{decimals}f}{suffix}"


def format_token_value(value: Any) -> str:
    tokens = safe_int(value)
    if tokens >= 1000:
        return f"{tokens / 1000:.1f}k"
    return str(tokens)
