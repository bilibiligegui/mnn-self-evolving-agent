from __future__ import annotations

import os

from geothink_phase1 import generate as generate_mod
from geothink_phase1.config import (
    DEEPSEEK_API_KEY_ENV,
    DEEPSEEK_CHAT_URL,
    DEFAULT_GROK_MODEL,
    GROK_MODEL_ENV,
    LLM_PROVIDER_ENV,
    XAI_API_KEY_ENV,
    XAI_CHAT_URL,
)
from geothink_phase1.generate import generate, set_generate_override


class _FakeResponse:
    def __init__(self, status: int = 200, data: dict | None = None, model: str = "deepseek-chat"):
        self.status_code = status
        self._data = data or {
            "choices": [{"message": {"content": '{"动作":"追问"}'}}],
            "model": model,
        }

    def json(self) -> dict:
        return self._data


class _FakeClient:
    last: dict = {}

    def __init__(self, timeout=None):
        self.timeout = timeout

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def post(self, url, headers=None, json=None):
        type(self).last = {"url": url, "headers": dict(headers or {}), "json": json}
        model = (json or {}).get("model") or "unknown"
        return _FakeResponse(model=model)


def _clear_provider(monkeypatch) -> None:
    monkeypatch.delenv(LLM_PROVIDER_ENV, raising=False)
    monkeypatch.delenv(GROK_MODEL_ENV, raising=False)


def test_missing_api_key_returns_auth(monkeypatch):
    set_generate_override(None)
    _clear_provider(monkeypatch)
    monkeypatch.delenv(DEEPSEEK_API_KEY_ENV, raising=False)
    # 确保测试过程中不会误用外部环境里的密钥
    assert not os.environ.get(DEEPSEEK_API_KEY_ENV)
    result = generate("tutor", [{"role": "user", "content": "ping"}], "v1")
    assert result["ok"] is False
    assert result["error"] == "auth"
    assert result["model"] == "deepseek-chat"
    assert result["prompt_version"] == "v1"
    assert "elapsed_ms" in result


def test_unset_provider_still_calls_deepseek(monkeypatch):
    set_generate_override(None)
    _clear_provider(monkeypatch)
    monkeypatch.setenv(DEEPSEEK_API_KEY_ENV, "test-deepseek-key")
    monkeypatch.setenv(XAI_API_KEY_ENV, "test-xai-key")
    monkeypatch.setattr(generate_mod.httpx, "Client", _FakeClient)
    _FakeClient.last = {}
    result = generate("tutor", [{"role": "user", "content": "ping"}], "v1")
    assert result["ok"] is True
    assert _FakeClient.last["url"] == DEEPSEEK_CHAT_URL
    assert _FakeClient.last["headers"]["Authorization"] == "Bearer test-deepseek-key"
    assert _FakeClient.last["json"]["model"] == "deepseek-chat"
    assert result["model"] == "deepseek-chat"


def test_grok_provider_posts_to_xai_chat_completions(monkeypatch):
    set_generate_override(None)
    monkeypatch.setenv(LLM_PROVIDER_ENV, "grok")
    monkeypatch.delenv(GROK_MODEL_ENV, raising=False)
    monkeypatch.setenv(XAI_API_KEY_ENV, "test-xai-key")
    monkeypatch.setenv(DEEPSEEK_API_KEY_ENV, "test-deepseek-key")
    monkeypatch.setattr(generate_mod.httpx, "Client", _FakeClient)
    _FakeClient.last = {}
    for role in ("tutor", "solver", "verifier"):
        _FakeClient.last = {}
        result = generate(role, [{"role": "user", "content": "ping"}], "v1")
        assert result["ok"] is True
        assert _FakeClient.last["url"] == XAI_CHAT_URL
        assert _FakeClient.last["url"].startswith("https://api.x.ai/")
        assert "/chat/completions" in _FakeClient.last["url"]
        assert _FakeClient.last["headers"]["Authorization"] == "Bearer test-xai-key"
        assert _FakeClient.last["json"]["model"] == DEFAULT_GROK_MODEL
        assert DEFAULT_GROK_MODEL == "grok-4.7"
        assert result["model"] == "grok-4.7"


def test_grok_provider_is_case_insensitive(monkeypatch):
    set_generate_override(None)
    monkeypatch.setenv(LLM_PROVIDER_ENV, "GROK")
    monkeypatch.delenv(GROK_MODEL_ENV, raising=False)
    monkeypatch.setenv(XAI_API_KEY_ENV, "test-xai-key")
    monkeypatch.setattr(generate_mod.httpx, "Client", _FakeClient)
    _FakeClient.last = {}
    result = generate("solver", [{"role": "user", "content": "ping"}], "v1")
    assert result["ok"] is True
    assert _FakeClient.last["url"] == XAI_CHAT_URL
    assert _FakeClient.last["json"]["model"] == "grok-4.7"


def test_grok_model_env_overrides_default(monkeypatch):
    set_generate_override(None)
    monkeypatch.setenv(LLM_PROVIDER_ENV, "Grok")
    monkeypatch.setenv(GROK_MODEL_ENV, "grok-override-test")
    monkeypatch.setenv(XAI_API_KEY_ENV, "test-xai-key")
    monkeypatch.setattr(generate_mod.httpx, "Client", _FakeClient)
    _FakeClient.last = {}
    result = generate("verifier", [{"role": "user", "content": "ping"}], "v1")
    assert result["ok"] is True
    assert _FakeClient.last["url"] == XAI_CHAT_URL
    assert _FakeClient.last["json"]["model"] == "grok-override-test"
    assert result["model"] == "grok-override-test"


def test_grok_missing_xai_api_key_returns_auth(monkeypatch):
    set_generate_override(None)
    monkeypatch.setenv(LLM_PROVIDER_ENV, "grok")
    monkeypatch.delenv(GROK_MODEL_ENV, raising=False)
    monkeypatch.delenv(XAI_API_KEY_ENV, raising=False)
    monkeypatch.setenv(DEEPSEEK_API_KEY_ENV, "test-deepseek-key")
    result = generate("tutor", [{"role": "user", "content": "ping"}], "v1")
    assert result["ok"] is False
    assert result["error"] == "auth"
    assert result["content"] is None
    assert result["model"] == "grok-4.7"
    assert result["prompt_version"] == "v1"
