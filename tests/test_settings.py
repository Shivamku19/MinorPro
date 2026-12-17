from __future__ import annotations

from config.settings import Settings, _env_bool, _env_float, _env_int


def test_env_helpers_handle_blank_and_invalid_values(monkeypatch):
    monkeypatch.setenv("TEST_BOOL", "   ")
    assert _env_bool("TEST_BOOL", default=True) is True
    monkeypatch.setenv("TEST_BOOL", "yes")
    assert _env_bool("TEST_BOOL", default=False) is True

    monkeypatch.setenv("TEST_FLOAT", "nan")
    assert _env_float("TEST_FLOAT", 0.25) == 0.25
    monkeypatch.setenv("TEST_FLOAT", "0.75")
    assert _env_float("TEST_FLOAT", 0.25) == 0.75

    monkeypatch.setenv("TEST_INT", "not-an-int")
    assert _env_int("TEST_INT", 10) == 10


def test_settings_llm_available_and_embedding_provider(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "   ")
    s_offline = Settings(openai_api_key="sk-test", offline_mode=True)
    assert not s_offline.llm_available
    assert s_offline.mode_label.startswith("Local Mode")
    assert s_offline.embedding_provider == "auto"

    s_online = Settings(openai_api_key="sk-test", offline_mode=False)
    assert s_online.llm_available
    assert s_online.resolved_embedding_provider() == "openai"

    s_explicit = Settings(openai_api_key="sk-test", offline_mode=False, embedding_provider="tfidf")
    assert s_explicit.resolved_embedding_provider() == "tfidf"
