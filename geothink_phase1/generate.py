"""统一模型入口 generate(role, messages, prompt_version)。日常教学禁止调用 Ollama。"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from contextvars import ContextVar
from typing import Literal

import httpx

from .config import (
    DEEPSEEK_API_KEY_ENV,
    DEEPSEEK_CHAT_URL,
    DEFAULT_GROK_MODEL,
    GENERATE_TIMEOUT_S,
    GROK_MODEL_ENV,
    LLM_PROVIDER_ENV,
    ROLE_MODELS,
    XAI_API_KEY_ENV,
    XAI_CHAT_URL,
)
from .state import ChatMessage, GenerateResult

GenerateBackend = Callable[
    [Literal["tutor", "solver", "verifier"], list[ChatMessage], str],
    GenerateResult,
]

_generate_override: GenerateBackend | None = None
_provider_wire: ContextVar[dict | None] = ContextVar("geothink_provider_wire", default=None)


def bind_provider_wire(wire: dict | None):
    """已准入的云端调用把 start_provider 改过的字段交回真正发出的请求。"""
    return _provider_wire.set(wire)


def unbind_provider_wire(token) -> None:
    _provider_wire.reset(token)


def set_generate_override(fn: GenerateBackend | None) -> None:
    """测试用：替换实际 HTTP 调用。传入 None 则恢复默认（DeepSeek）。"""
    global _generate_override
    _generate_override = fn


def _role_model(role: str) -> str:
    cfg = ROLE_MODELS.get(role) or ROLE_MODELS["tutor"]
    return str(cfg.get("model") or "deepseek-chat")


def llm_provider() -> str:
    """临时路由开关。仅当 GEOTHINK_LLM_PROVIDER 约定为 grok（忽略大小写）时走 xAI；其余一律 DeepSeek。"""
    raw = os.environ.get(LLM_PROVIDER_ENV, "").strip().lower()
    if raw == "grok":
        return "grok"
    return "deepseek"


def _grok_model() -> str:
    override = os.environ.get(GROK_MODEL_ENV, "").strip()
    return override or DEFAULT_GROK_MODEL


def _resolved_model(role: str) -> str:
    if llm_provider() == "grok":
        return _grok_model()
    return _role_model(role)


def generate(
    role: Literal["tutor", "solver", "verifier"],
    messages: list[ChatMessage],
    prompt_version: str,
) -> GenerateResult:
    """按角色配置选择服务商和模型，发送聊天请求。日常教学路径禁止调用 Ollama。

    学生回合若已通过网站准入，云端调用会先走 start_provider（学生 token 上限和平台预留）。
    没有准入上下文时保持原样，供尚未进入会话的单元测试使用。
    """
    from geothink_phase1.turn_context import guard_cloud_generate

    return guard_cloud_generate(role, messages, prompt_version, _invoke_generate)


def _invoke_generate(
    role: Literal["tutor", "solver", "verifier"],
    messages: list[ChatMessage],
    prompt_version: str,
) -> GenerateResult:
    if _generate_override is not None:
        result = _generate_override(role, messages, prompt_version)
        # 保证测试后端也带回复现字段
        result.setdefault("prompt_version", prompt_version)
        result.setdefault("model", _role_model(role))
        result.setdefault("elapsed_ms", result.get("elapsed_ms") or 0)
        return result
    if llm_provider() == "grok":
        return _chat_completions(
            messages=messages,
            prompt_version=prompt_version,
            model=_grok_model(),
            url=XAI_CHAT_URL,
            api_key_env=XAI_API_KEY_ENV,
        )
    return _deepseek_chat(role, messages, prompt_version)


def _classify_http_error(status: int) -> Literal["auth", "unavailable", "timeout", "invalid_response"]:
    if status in (401, 403):
        return "auth"
    if status in (408, 504):
        return "timeout"
    if status == 400:
        return "invalid_response"
    return "unavailable"


def _chat_completions(
    *,
    messages: list[ChatMessage],
    prompt_version: str,
    model: str,
    url: str,
    api_key_env: str,
) -> GenerateResult:
    started = time.perf_counter()
    api_key = os.environ.get(api_key_env, "").strip()
    if not api_key:
        return {
            "ok": False,
            "content": None,
            "error": "auth",
            "model": model,
            "prompt_version": prompt_version,
            "elapsed_ms": int((time.perf_counter() - started) * 1000),
        }

    payload = {
        "model": model,
        "messages": [{"role": m["role"], "content": m["content"]} for m in messages],
        "temperature": 0.2,
        "response_format": {"type": "json_object"},
    }
    wire = _provider_wire.get()
    if wire:
        if wire.get("max_tokens") is not None:
            payload["max_tokens"] = wire["max_tokens"]
        if "enable_thinking" in wire:
            payload["enable_thinking"] = wire["enable_thinking"]
        if "thinking" in wire:
            payload["thinking"] = wire["thinking"]
        if "reasoning_effort" in wire:
            payload["reasoning_effort"] = wire["reasoning_effort"]
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    try:
        with httpx.Client(timeout=GENERATE_TIMEOUT_S) as client:
            response = client.post(url, headers=headers, json=payload)
    except httpx.TimeoutException:
        return {
            "ok": False,
            "content": None,
            "error": "timeout",
            "model": model,
            "prompt_version": prompt_version,
            "elapsed_ms": int((time.perf_counter() - started) * 1000),
        }
    except httpx.HTTPError:
        return {
            "ok": False,
            "content": None,
            "error": "unavailable",
            "model": model,
            "prompt_version": prompt_version,
            "elapsed_ms": int((time.perf_counter() - started) * 1000),
        }
    finally:
        # 避免密钥进入局部意外日志
        headers.pop("Authorization", None)

    elapsed_ms = int((time.perf_counter() - started) * 1000)
    if response.status_code >= 400:
        return {
            "ok": False,
            "content": None,
            "error": _classify_http_error(response.status_code),
            "model": model,
            "prompt_version": prompt_version,
            "elapsed_ms": elapsed_ms,
        }

    try:
        data = response.json()
        content = data["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError):
        return {
            "ok": False,
            "content": None,
            "error": "invalid_response",
            "model": model,
            "prompt_version": prompt_version,
            "elapsed_ms": elapsed_ms,
        }

    if not isinstance(content, str) or not content.strip():
        return {
            "ok": False,
            "content": None,
            "error": "invalid_response",
            "model": model,
            "prompt_version": prompt_version,
            "elapsed_ms": elapsed_ms,
        }

    used_model = data.get("model") or model
    return {
        "ok": True,
        "content": content,
        "error": None,
        "model": used_model,
        "prompt_version": prompt_version,
        "elapsed_ms": elapsed_ms,
    }


def _deepseek_chat(
    role: Literal["tutor", "solver", "verifier"],
    messages: list[ChatMessage],
    prompt_version: str,
) -> GenerateResult:
    return _chat_completions(
        messages=messages,
        prompt_version=prompt_version,
        model=_role_model(role),
        url=DEEPSEEK_CHAT_URL,
        api_key_env=DEEPSEEK_API_KEY_ENV,
    )
