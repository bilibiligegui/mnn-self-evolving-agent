"""把 Pocket 接到教学站现成的 RiskControl 后面。

生产进程应调用 handle_student_message，并传入网站已经建好的
backend.ai.risk_control.RiskControl（它的 store 是 MySQL）。
本模块不导入 geothink_phase1.admission，不打开 SQLite，也不读取 GEOTHINK_PRICE_*。
计价只发生在网站 RiskControl.start_provider 内部，由 backend.ai.usage.price_for 完成。

学生每一条消息都先做 Identity + start_chat。被拒绝时返回网站原来的提示，
不调用 Pocket，也不执行本地工具。Pocket 选出 use_cloud 之后，先组好真正的
提示词，再调用 start_provider 和用量结算。call_tool 不再预留平台云端额度。

Pocket 使用平台身份，不是 PersonalProvider，也不是 OllamaPilotProvider 的子类。
"""

from __future__ import annotations

import ipaddress
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from geothink_phase1.turn_context import AdmissionError

# 与研究适配里发给 start_provider 的请求上限一致。学生实际上限由网站
# start_provider 收成 1800（思考 3500），这里不自己再砍一刀。
REQUESTED_MAX_TOKENS = 8192

# 快照里的 RiskControl 只对 feature == "plain" 施加 2500 字和普通对话每日额度。
# 前端的 teacher 开关、模型路由里的 teacher/plain 角色，都不是这个功能名。
# 快照没有聊天路由源码，看不到教师模式另传了哪个 feature。未确认前教师模式也用 plain。
SITE_DEFAULT_FEATURE = "plain"


@dataclass(frozen=True)
class PocketPlatformKey:
    """平台身份。不是 PersonalProvider，也不能改成它的子类。"""

    scope: str = "platform"


def chat_feature(
    *,
    teacher: bool = False,
    feature: str | None = None,
    teacher_feature: str | None = None,
) -> str:
    """选择 start_chat / start_provider 使用的功能名。

    显式传入 feature 时用它。教师模式只有在调用方给出 teacher_feature 时才改名，
    否则与网站默认一样，使用 plain。
    """
    if feature:
        return str(feature)
    if teacher and teacher_feature:
        return str(teacher_feature)
    return SITE_DEFAULT_FEATURE


def normalize_ip(value: str | None) -> str:
    try:
        address = ipaddress.ip_address(value or "")
    except ValueError:
        return ""
    return str(getattr(address, "ipv4_mapped", None) or address)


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
        raise RuntimeError(
            "生产路径不能使用内存 SQLite 准入，也不能使用 geothink_phase1.admission。"
            "请传入网站进程里已接上 MySQL 的 RiskControl。"
        )


def _load_live():
    try:
        from backend.ai import personal, risk_control
        from backend import errors
    except ImportError as exc:
        raise RuntimeError(
            "生产接入要导入网站的 backend.ai.risk_control，当前进程里没有这个包。"
            "不要改用 geothink_phase1.admission 的内存 SQLite。"
        ) from exc
    return personal, risk_control, errors


def _platform_key(personal: Any, supplied: Any) -> Any:
    key = PocketPlatformKey() if supplied is None else supplied
    if isinstance(key, personal.PersonalProvider):
        raise RuntimeError("Pocket 不能作为个人密钥提供方接入，也不能使用 OllamaPilotProvider 那种子类。")
    return key


class LiveGrant:
    """一次已经通过 start_chat 的学生回合。云端调用在提示词组好之后才 start_provider。"""

    def __init__(self, *, risk, identity, key, lease, feature: str, thinking: bool, degraded: bool):
        self.risk = risk
        self.identity = identity
        self.key = key
        self.lease = lease
        self.feature = feature
        self.thinking = thinking
        self.degraded = degraded

    def close(self) -> None:
        self.lease.close()

    def preview_cloud_budget(self) -> None:
        """不在进教学图之前用空提示词调用 start_provider。

        真正的额度、学生 token 上限和单价都在 run_cloud 里，对着已经组好的请求做。
        """
        return None

    def run_cloud(self, role: str, messages: list[dict], prompt_version: str, invoke):
        personal, _risk_control, errors = _load_live()
        if isinstance(self.key, personal.PersonalProvider):
            raise RuntimeError("Pocket 不能走个人密钥旁路")
        body, metadata = _assemble_request(
            role,
            messages,
            thinking=self.thinking,
            feature=self.feature,
            user_id=self.identity.user_id,
            created_at=self.risk.clock(),
        )
        from geothink_phase1.generate import bind_provider_wire, unbind_provider_wire

        provider_lease = None
        wire_token = None
        try:
            try:
                self.lease.check()
                with _actor_context(self.identity.user_id, self.identity.role, self.identity.ip):
                    provider_lease, wire = self.risk.start_provider(self.key, body, metadata)
            except errors.APIError as exc:
                raise AdmissionError(int(exc.status), str(exc.message)) from exc
            _open_usage(self.risk, provider_lease, metadata)
            wire_token = bind_provider_wire(wire)
            try:
                result = invoke(role, messages, prompt_version)
            except Exception:
                _finish_usage(
                    self.risk, provider_lease, metadata, status="http_error", known=False, cost=None, weighted=0
                )
                raise
            status = "ok" if result.get("ok") else "http_error"
            _finish_usage(
                self.risk, provider_lease, metadata, status=status, known=False, cost=None, weighted=0
            )
            return result
        finally:
            if wire_token is not None:
                unbind_provider_wire(wire_token)
            if provider_lease is not None:
                provider_lease.close()


def _assemble_request(role, messages, *, thinking: bool, feature: str, user_id, created_at: float):
    from geothink_phase1.config import ROLE_MODELS
    from geothink_phase1.generate import _grok_model, llm_provider

    provider = llm_provider()
    if provider == "grok":
        model = _grok_model()
    else:
        cfg = ROLE_MODELS.get(role) or ROLE_MODELS["tutor"]
        model = str(cfg.get("model") or "deepseek-chat")
    contents = [(item.get("role"), item.get("content") or "") for item in messages]
    system_chars = sum(len(text) for item_role, text in contents if item_role == "system")
    user_texts = [text for item_role, text in contents if item_role != "system"]
    context_chars = len(user_texts[-1]) if user_texts else 0
    history_chars = sum(len(text) for text in user_texts[:-1])
    body = {
        "model": model,
        "messages": [{"role": item.get("role"), "content": item.get("content")} for item in messages],
        "temperature": 0.2,
        "max_tokens": REQUESTED_MAX_TOKENS,
    }
    if thinking:
        body["enable_thinking"] = True
    metadata = {
        "id": uuid4().hex,
        "user_id": user_id,
        "feature": feature,
        "model": model,
        "provider": provider,
        "system_chars": system_chars,
        "history_chars": history_chars,
        "context_chars": context_chars,
        "images": 0,
        "created_at": created_at,
    }
    return body, metadata


def _actor_context(user_id: int, role: str, ip: str):
    """让网站 Identity.current(user_id) 读到登录角色和客户端 IP。

    start_provider 不接收 Identity 参数，它自己调用 Identity.current。
    聊天视图里通常已经有请求上下文；没有时补一个，把传入的 IP 放进 remote_addr。
    """
    from contextlib import contextmanager

    from flask import Flask, g, has_request_context

    from backend.ai.risk_control import background_ip

    @contextmanager
    def _cm():
        ctx = None
        if not has_request_context():
            app = Flask("geothink_pocket_site")
            ctx = app.test_request_context(environ_base={"REMOTE_ADDR": ip})
            ctx.push()
        previous = getattr(g, "portal_user", None)
        g.portal_user = {"id": user_id, "role": role}
        try:
            with background_ip(ip):
                yield
        finally:
            g.portal_user = previous
            if ctx is not None:
                ctx.pop()

    return _cm()


def _open_usage(risk, lease, metadata: dict) -> None:
    if getattr(lease, "kind", "") != "platform":
        return
    with risk.store.db() as db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            """INSERT INTO ai_usage_calls
            (id, user_id, key_scope, feature, created_at, estimated_micro_cny, usage_known,
             input_tokens, cache_hit_tokens, output_tokens, model, provider, status)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                metadata["id"],
                lease.identity.user_id,
                "platform",
                lease.feature,
                metadata["created_at"],
                None,
                0,
                None,
                None,
                None,
                metadata.get("model") or "",
                metadata.get("provider") or "",
                "open",
            ),
        )
        risk.opened(db, lease, metadata)
    risk.add_reservation(lease, metadata)


def _finish_usage(risk, lease, metadata: dict, *, status: str, known: bool, cost, weighted: int) -> None:
    if lease is None or getattr(lease, "kind", "") != "platform":
        return
    with risk.store.db() as db:
        db.execute("BEGIN IMMEDIATE")
        delta = risk.settled(db, lease, metadata, status, known, cost, weighted)
        db.execute(
            "UPDATE ai_usage_calls SET status=? WHERE id=?",
            (status, metadata["id"]),
        )
    risk.apply_settlement(lease, metadata, delta)


def handle_student_message(
    session,
    message: str,
    *,
    risk,
    user_id: int,
    role: str,
    client_ip: str,
    teacher: bool = False,
    feature: str | None = None,
    teacher_feature: str | None = None,
    thinking: bool | None = None,
    platform_key: Any = None,
    step: Any = None,
):
    """用网站的 RiskControl 准入一次学生消息，然后才让 Pocket 判断。

    risk 必须是网站进程里的 RiskControl。user_id、role、client_ip 来自已登录请求。
    返回的 state["api_error"] 在被拒绝时就是网站原来的那句提示。
    """
    _assert_not_sqlite(risk)
    if user_id is None or role is None or not str(role).strip():
        raise ValueError("生产接入必须传入已登录用户的 user_id 和 role，以及 client_ip。")
    personal, risk_control, errors = _load_live()
    key = _platform_key(personal, platform_key)
    chosen = chat_feature(teacher=teacher, feature=feature, teacher_feature=teacher_feature)
    ip = normalize_ip(client_ip)
    uid = int(user_id)
    session.admission_user_id = uid
    session.role = str(role)
    session.client_ip = ip
    session.admission_feature = chosen
    if thinking is not None:
        session.thinking = bool(thinking)
    identity = risk_control.Identity(uid, str(role), ip)
    try:
        lease, degraded = risk.start_chat(identity, key, chosen, message, step)
    except errors.APIError as exc:
        return session._admission_rejected(message, AdmissionError(int(exc.status), str(exc.message)))
    grant = LiveGrant(
        risk=risk,
        identity=identity,
        key=key,
        lease=lease,
        feature=chosen,
        thinking=bool(session.thinking),
        degraded=bool(degraded),
    )
    from geothink_phase1.graph import run_with_grant

    return run_with_grant(session, message, grant)
