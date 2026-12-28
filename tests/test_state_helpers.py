"""Unit tests for session state helper functions."""
from __future__ import annotations

import core.state as state_mod


class _AttrDict(dict):
    def __getattr__(self, key):
        return self[key]

    def __setattr__(self, key, value):
        self[key] = value


def test_state_helpers_with_mock_session_state(monkeypatch):
    fake_state = _AttrDict()
    monkeypatch.setattr(state_mod.st, "session_state", fake_state)

    state_mod.init_state()
    assert state_mod.has_any_data() is False

    state_mod.log_activity("Loaded sample PDF")
    assert len(fake_state["activity"]) == 1

    state_mod.clear_activity()
    assert fake_state["activity"] == []

    fake_state["summary"] = "Some summary"
    fake_state["theme_mode"] = "day"
    assert state_mod.has_any_data() is True

    state_mod.reset_all()
    assert state_mod.has_any_data() is False
    assert fake_state["theme_mode"] == "day"
