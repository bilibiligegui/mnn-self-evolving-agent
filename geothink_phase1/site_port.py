"""把 Pocket 包进教学站已经在用的那一次模型 API 调用。

网站自己的身份、start_chat、功能名、start_provider、计价、用量和响应格式保持原样。
本模块只在这次调用真正发出之前看一眼：能本地回答就不再往下走；要云端时调用网站
原来的发送函数。那个函数内部仍由网站自己做 start_provider 和用量结算。

本模块不导入 geothink_phase1.admission，不打开 SQLite，也不写用量、不改功能名。
Pocket 使用网站这次调用本来就要用的平台密钥，不是 PersonalProvider，也不是
OllamaPilotProvider 的子类。

本地 decide 最多等 DECIDE_TIMEOUT_S（300 毫秒）。到点还没结束，或者判断抛错，
立刻调用网站原来的 send()，并返回 used_cloud=True。这不是关闭 Pocket 的开关。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


# 只限制本地 decide。工具执行和网站自己的发送不套这个时限。
DECIDE_TIMEOUT_S = 0.3


@dataclass
class WrappedCall:
    """网站把这个结果放回自己现有的响应里。response 是原发送函数的返回值，不改格式。"""

    used_cloud: bool
    text: str = ""
    response: Any = None


def wrap_model_call(
    student_message: str,
    send: Callable[[], Any],
    *,
    chat_lease: Any,
    platform_key: Any,
    history: list | None = None,
    decide_timeout_s: float = DECIDE_TIMEOUT_S,
) -> WrappedCall:
    """包住网站当前的模型 API 调用。

    chat_lease 是网站 start_chat 已经返回的那一份。没有这份租约，Pocket 不判断。
    send 是网站原来的发送函数，内部继续做 start_provider、price_for、用量和 HTTP。
    platform_key 是这次调用本来就要用的密钥。
    history 是视图里已经有的历史，原样传入即可。
    decide_timeout_s 只限制本地 decide，默认 300 毫秒。超时或判断失败时调用 send。
    """
    _require_site_lease(chat_lease)
    _assert_not_sqlite(getattr(chat_lease, "risk", None))
    _assert_platform_key(platform_key)
    chat_lease.check()
    local = _local_reply(student_message, history, decide_timeout_s)
    if local is not None:
        return WrappedCall(used_cloud=False, text=local)
    return WrappedCall(used_cloud=True, response=send())


def _require_site_lease(chat_lease: Any) -> None:
    kind = getattr(chat_lease, "kind", None)
    identity = getattr(chat_lease, "identity", None)
    if chat_lease is None or kind != "chat" or getattr(identity, "user_id", None) is None:
        raise RuntimeError("Pocket 只包在网站已经 start_chat 通过之后的那次模型调用里。")


def _assert_not_sqlite(risk: Any) -> None:
    store = getattr(risk, "store", None)
    parts = [f"{type(risk).__module__}.{type(risk).__qualname__}"]
    if store is not None:
        parts.append(f"{type(store).__module__}.{type(store).__qualname__}")
        engine = getattr(store, "engine", None)
        if engine is not None:
            parts.append(str(engine))
    text = " ".join(parts).lower()
    if "sqlite" in text or "geothink_phase1.admission" in text:
        raise RuntimeError("生产路径不能使用内存 SQLite 准入，也不能使用 geothink_phase1.admission。")


def _assert_platform_key(key: Any) -> None:
    from backend.ai.personal import PersonalProvider

    if isinstance(key, PersonalProvider):
        raise RuntimeError("Pocket 不能作为个人密钥提供方接入，也不能使用 OllamaPilotProvider 那种子类。")


def _local_reply(student_message: str, history: list | None, decide_timeout_s: float) -> str | None:
    from geothink_phase1.pocket.runtime import try_handle_user_message

    prior = {"visible_messages": _history_for_pocket(history), "thread_id": ""}
    handled = try_handle_user_message(
        student_message,
        prior_state=prior,
        allow_cloud_explanation=False,
        decide_timeout_s=decide_timeout_s,
    )
    if handled is None:
        return None
    return str(handled.get("reply_text") or "")


def _history_for_pocket(history: list | None) -> list[dict[str, str]]:
    """把网站已经保存的历史转成 Pocket 能读的样子，不要求网站改自己的字段。"""
    rows: list[dict[str, str]] = []
    for item in history or []:
        if not isinstance(item, dict):
            continue
        if "content" in item and item.get("role"):
            role = str(item.get("role"))
            if role in ("user", "student"):
                role = "student"
            elif role in ("assistant", "ai", "tutor"):
                role = "tutor"
            rows.append({"role": role, "content": str(item.get("content") or "")})
            continue
        text = item.get("text") or item.get("content") or ""
        kind = str(item.get("kind") or item.get("role") or "")
        role = "student" if kind in ("user", "student") else "tutor"
        if text:
            rows.append({"role": role, "content": str(text)})
    return rows
