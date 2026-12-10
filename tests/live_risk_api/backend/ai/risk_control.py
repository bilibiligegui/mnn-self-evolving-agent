"""网站 RiskControl 的测试替身。

方法名和参数与 /opt/geothink/backend/ai/risk_control.py 一致：
start_chat(identity, key, feature, answer, step=None)
start_provider(key, body, metadata)  —— 身份来自 Identity.current，没有 identity 参数
opened / add_reservation / settled / apply_settlement

这里没有 SQLite。单价来自 backend.ai.usage.price_for。
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import ipaddress
import math
import time

from flask import g, has_request_context

from backend.ai.personal import PersonalProvider
from backend.ai.usage import price_for
from backend.errors import APIError


BACKGROUND_IP = ContextVar("ai_risk_background_ip", default="")
LEASE_SECONDS = 120


def client_ip():
    if not has_request_context():
        return BACKGROUND_IP.get()
    try:
        address = ipaddress.ip_address(request_remote_addr())
    except ValueError:
        return ""
    return str(getattr(address, "ipv4_mapped", None) or address)


def request_remote_addr():
    from flask import request

    return request.remote_addr or ""


@contextmanager
def background_ip(ip):
    marker = BACKGROUND_IP.set(ip or "")
    try:
        yield
    finally:
        BACKGROUND_IP.reset(marker)


@dataclass(frozen=True)
class Identity:
    user_id: int | None
    role: str
    ip: str

    @classmethod
    def current(cls, user_id=None):
        actor = getattr(g, "portal_user", None) if has_request_context() else None
        uid = user_id if user_id is not None else (actor or {}).get("id")
        role = actor["role"] if actor and actor["id"] == uid else "student"
        return cls(uid, role, client_ip())


class Lease:
    def __init__(self, risk, identity, kind, expires, feature="", cost=0, weighted=0):
        self.risk = risk
        self.identity = identity
        self.kind = kind
        self.expires = expires
        self.feature = feature
        self.cost = int(cost)
        self.weighted = int(weighted)

    def close(self):
        self.risk.leases.pop(self, None)

    def check(self):
        if self.risk.clock() >= self.expires:
            raise APIError(504, "本次 AI 回复超时，请稍后重试。已接收的内容保留。")


class SiteConnection:
    def __init__(self, store):
        self.store = store

    def execute(self, sql, params=()):
        self.store.statements.append((" ".join(str(sql).split()), params))
        return self


class SiteStore:
    """假装是网站的 MySQL 存储。不使用 sqlite3。"""

    engine = "mysql"

    def __init__(self):
        self.statements: list[tuple] = []

    @contextmanager
    def db(self):
        yield SiteConnection(self)


class RiskControl:
    def __init__(self, store, clock=None):
        self.store = store
        self.clock = clock or time.time
        self.leases = {}
        self.events: list[str] = []
        self.chat_calls: list[dict] = []
        self.provider_calls: list[dict] = []
        self.chat_error = None
        self.provider_error = None
        self.opened_calls: list = []
        self.reservations = 0
        self.settled_calls: list[dict] = []
        self.applied: list = []
        self.normal_tokens = 1800
        self.thinking_tokens = 3500

    def start_chat(self, identity, key, feature, answer, step=None):
        self.events.append("start_chat")
        self.chat_calls.append(
            {
                "identity": identity,
                "key": key,
                "feature": feature,
                "answer": answer,
                "step": step,
                "personal": isinstance(key, PersonalProvider),
            }
        )
        if self.chat_error is not None:
            raise self.chat_error
        now = self.clock()
        lease = Lease(self, identity, "chat", now + LEASE_SECONDS, feature)
        self.leases[lease] = None
        return lease, False

    def start_provider(self, key, body, metadata):
        identity = Identity.current(metadata["user_id"])
        feature = metadata["feature"]
        now = self.clock()
        self.events.append("start_provider")
        record = {
            "identity": identity,
            "key": key,
            "body": body,
            "metadata": dict(metadata),
            "feature": feature,
        }
        self.provider_calls.append(record)
        if self.provider_error is not None:
            raise self.provider_error
        if isinstance(key, PersonalProvider):
            lease = Lease(self, identity, "provider", now + LEASE_SECONDS)
            self.leases[lease] = None
            record["wire"] = body
            record["lease"] = lease
            return lease, body
        wire = body.copy()
        thinking = (
            wire.get("enable_thinking") is True
            or (wire.get("thinking") or {}).get("type") == "enabled"
            or bool(wire.get("reasoning_effort"))
        )
        output = wire.get("max_tokens", 1800)
        if identity.role == "student" and feature != "diagnosis":
            output = min(output, self.thinking_tokens if thinking else self.normal_tokens)
            wire["max_tokens"] = output
        incoming = (
            sum(metadata[name] for name in ("system_chars", "history_chars", "context_chars"))
            + metadata["images"] * 4096
        )
        rate = price_for(self.store, metadata["model"], metadata["provider"], now)
        estimate = (
            math.ceil(incoming * max(rate["miss"], rate.get("create", 0)) + output * rate["output"]) if rate else 0,
            incoming + 4 * output,
        )
        lease = Lease(self, identity, "platform", now + LEASE_SECONDS, feature, estimate[0], estimate[1])
        self.leases[lease] = None
        record["wire"] = wire
        record["lease"] = lease
        record["rate"] = rate
        return lease, wire

    def opened(self, db, lease, metadata):
        self.opened_calls.append(metadata.get("id"))
        if lease.kind == "platform":
            db.execute(
                "INSERT INTO ai_risk_calls VALUES (?,?,?,?,?)",
                (metadata["id"], lease.identity.ip, metadata["created_at"], lease.cost, lease.weighted),
            )

    def add_reservation(self, lease, metadata):
        if lease.kind == "platform":
            self.reservations += 1

    def settled(self, db, lease, metadata, status, known, cost, weighted):
        self.settled_calls.append(
            {"status": status, "known": known, "cost": cost, "weighted": weighted, "id": metadata.get("id")}
        )
        if lease.kind != "platform":
            return None
        db.execute(
            "UPDATE ai_risk_calls SET fallback_cost=?,fallback_weight=? WHERE call_id=?",
            (lease.cost, lease.weighted, metadata["id"]),
        )
        return (0, 0)

    def apply_settlement(self, lease, metadata, delta):
        self.applied.append(delta)
