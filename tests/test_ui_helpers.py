from __future__ import annotations

from app.ui.helpers import (
    compact_path,
    extract_recent_request_ids,
    format_metric_value,
    format_repo_option,
    format_token_value,
    summarize_dependency_context,
)


def test_format_repo_option_includes_name_chunks_and_path() -> None:
    label = format_repo_option(
        {
            "repo_name": "quant-llm",
            "repo_path": r"C:\Users\Avijit\Documents\Devs\quant-llm",
            "chunks_created": 148,
        }
    )

    assert "quant-llm" in label
    assert "148 chunks" in label
    assert r"C:\Users\Avijit\Documents\Devs\quant-llm" in label


def test_summarize_dependency_context_returns_high_level_counts() -> None:
    summary = summarize_dependency_context(
        {
            "files": ["a.py", "b.py"],
            "symbols": ["A", "B", "C"],
            "imports": ["math"],
            "resolved_symbol_count": 2,
            "unresolved_symbols": ["x"],
        }
    )

    assert summary == [
        "2 related files",
        "3 retrieved symbols",
        "1 imports",
        "2 resolved references",
        "1 unresolved references",
    ]


def test_extract_recent_request_ids_uses_recent_queries() -> None:
    request_ids = extract_recent_request_ids(
        {
            "summary": {
                "recent_queries": [
                    {"request_id": "req-1"},
                    {"request_id": "req-2"},
                ]
            }
        }
    )

    assert request_ids == ["req-1", "req-2"]


def test_compact_path_keeps_trailing_segments() -> None:
    result = compact_path(r"C:\Users\Avijit\Documents\Devs\quant-llm", keep_parts=2)

    assert "quant-llm" in result
    assert "Devs" in result
    assert "Users" not in result


def test_format_metric_value_and_token_value_render_compact_text() -> None:
    assert format_metric_value(12.345, decimals=2, suffix=" ms") == "12.35 ms"
    assert format_token_value(1450) == "1.4k"
