from __future__ import annotations

from app.core.config import get_settings, reload_settings


def test_reload_settings_refreshes_cached_values(monkeypatch) -> None:
    monkeypatch.setenv("CHAT_MODEL", "first-model")
    first = reload_settings()
    assert first.chat_model == "first-model"

    monkeypatch.setenv("CHAT_MODEL", "second-model")
    stale = get_settings()
    assert stale.chat_model == "first-model"

    refreshed = reload_settings()
    assert refreshed.chat_model == "second-model"
