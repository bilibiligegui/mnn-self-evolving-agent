"""把教学站现有的模型 API 发送包一层。

学生看到的回复始终是网站原来的 send() 的返回值。这一层不调用 Pocket 的
decide、不跑本地工具、不把追问文字当成回复，也不为 Pocket 等待。

网站自己的身份、start_chat、功能名、start_provider、计价、用量和响应格式保持原样。
本模块不导入 geothink_phase1.admission，不打开 SQLite。
密钥必须是这次调用本来就要用的平台密钥，不能是 PersonalProvider 或
OllamaPilotProvider 的子类。

不在这条发送路径上启动 Pocket。同进程里加载 MNN 会占 CPU 和内存，拖慢后面的学生回复。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class WrappedCall:
    """response 就是网站 send() 的返回值，格式不改。"""

    used_cloud: bool
    text: str = ""
    response: Any = None


def wrap_model_call(
    send: Callable[[], Any],
    *,
    chat_lease: Any,
    platform_key: Any,
) -> WrappedCall:
    """包住网站当前的模型 API 调用。

    chat_lease 是网站 start_chat 已经返回的那一份。没有这份租约，不调用 send。
    send 是网站原来的发送函数，内部继续做 start_provider、price_for、用量和 HTTP。
    platform_key 是这次调用本来就要用的密钥。
    返回值里的 response 就是 send() 的结果。Pocket 不参与这句回复。
    """
    _require_site_lease(chat_lease)
    _assert_not_sqlite(getattr(chat_lease, "risk", None))
    _assert_platform_key(platform_key)
    chat_lease.check()
    return WrappedCall(used_cloud=True, response=send())


def _require_site_lease(chat_lease: Any) -> None:
    kind = getattr(chat_lease, "kind", None)
    identity = getattr(chat_lease, "identity", None)
    if chat_lease is None or kind != "chat" or getattr(identity, "user_id", None) is None:
        raise RuntimeError("这一层只包在网站已经 start_chat 通过之后的那次模型调用里。")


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
