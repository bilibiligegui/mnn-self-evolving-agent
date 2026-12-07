"""网站准入的本地适配。

对照教学站 RiskControl：每条学生消息先做 Identity + start_chat，
平台云端调用再走 start_provider 和用量结算。这里用内存 SQLite 复现同一套
限额、文案和旁路规则，方便单测。它不是 Flask 应用，也不连接生产库。

Pocket 始终走平台密钥。PersonalProvider 及其子类（例如 OllamaPilotProvider）
会跳过平台额度、冻结和学生 token 上限，Pocket 不得使用这条路径。
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import logging
import math
import os
import re
import sqlite3
import time
import unicodedata
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime
from threading import RLock
from typing import Any, Callable
from uuid import uuid4
from zoneinfo import ZoneInfo

LOG = logging.getLogger(__name__)

LOCAL_TIME = ZoneInfo("Asia/Shanghai")
LEASE_SECONDS = 120
TTL = 10
STRIKE_WINDOW_SEC = 600
REQUESTED_MAX_TOKENS = 8192

COOLDOWN = "上一条回复正在生成中，请稍候完成后再发送。"
PLATFORM = "平台今日公共 AI 额度已用完，画板与作答保存不受影响。北京时间明天 00:00 恢复，也可在设置中使用个人 API Key。"
PERSONAL = "画板与作答保存不受影响，也可在设置中使用个人 API Key。"
REPEAT = re.compile(r"(.{1,8}?)\1{29,}")
SHORT_ACTIONS = frozenset(("继续", "下一步", "会了", "不会", "明白", "再提示", "更多提示", "好的"))

_grant: ContextVar[ChatGrant | None] = ContextVar("geothink_admission_grant", default=None)
_risk: RiskControl | None = None
_clock: Callable[[], float] = time.time


class AdmissionError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def setting(name: str, default: int | float) -> int | float:
    try:
        result = type(default)(os.environ.get("GEOTHINK_" + name, default))
        return result if math.isfinite(result) and result >= 0 else default
    except (ValueError, OverflowError):
        return default


def normalize_ip(value: str | None) -> str:
    try:
        address = ipaddress.ip_address(value or "")
    except ValueError:
        return ""
    return str(getattr(address, "ipv4_mapped", None) or address)


def stable_user_id(text: str) -> int:
    number = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big") & ((1 << 62) - 1)
    return number or 1


def identity_for_session(session: Any) -> Identity:
    """网站接入应传入账号 user_id。未传时按线程隔离，避免本地多会话互相冻结。"""
    explicit = getattr(session, "admission_user_id", None)
    if explicit is None:
        student = str(getattr(session, "student_id", "default"))
        thread = str(getattr(session, "thread_id", "") or "")
        user_id: int | None = stable_user_id(f"{student}:{thread}")
    else:
        user_id = int(explicit)
    role = str(getattr(session, "role", "student") or "student")
    return Identity(user_id, role, normalize_ip(getattr(session, "client_ip", "") or ""))


@dataclass(frozen=True)
class PersonalProvider:
    """与教学站个人密钥相同的标记。isinstance 为真时跳过平台额度、冻结和学生 token 上限。"""

    base_url: str
    model: str
    key: str = field(default="", repr=False)


@dataclass(frozen=True)
class PlatformKey:
    """Pocket 使用的平台身份。不是 PersonalProvider，也不能改成它的子类。"""

    scope: str = "platform"


POCKET_KEY = PlatformKey()


def pocket_platform_key() -> PlatformKey:
    return POCKET_KEY


def _is_platform(key: Any) -> bool:
    return not isinstance(key, PersonalProvider)


@dataclass(frozen=True)
class Identity:
    user_id: int | None
    role: str
    ip: str


@dataclass(eq=False)
class Lease:
    risk: RiskControl
    identity: Identity
    kind: str
    expires: float
    feature: str = ""
    cost: int = 0
    weighted: int = 0

    def close(self) -> None:
        with self.risk.lock:
            self.risk.leases.pop(self, None)

    def check(self) -> None:
        if self.risk.clock() >= self.expires:
            raise AdmissionError(504, "本次 AI 回复超时，请稍后重试。已接收的内容保留。")


class SqliteStore:
    def __init__(self) -> None:
        self._conn = sqlite3.connect(":memory:", check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._lock = RLock()
        self._create()

    def _create(self) -> None:
        script = """
        CREATE TABLE ai_usage_calls (
            id VARCHAR(32) PRIMARY KEY,
            user_id BIGINT,
            key_scope VARCHAR(16) NOT NULL,
            feature VARCHAR(32),
            created_at DOUBLE NOT NULL,
            estimated_micro_cny BIGINT,
            usage_known INTEGER NOT NULL DEFAULT 0,
            input_tokens BIGINT,
            cache_hit_tokens BIGINT,
            output_tokens BIGINT,
            model VARCHAR(120),
            provider VARCHAR(32),
            status VARCHAR(32)
        );
        CREATE TABLE ai_risk_calls (
            call_id VARCHAR(32) PRIMARY KEY,
            ip VARCHAR(45) NOT NULL,
            created_at DOUBLE NOT NULL,
            fallback_cost BIGINT NOT NULL,
            fallback_weight BIGINT NOT NULL
        );
        CREATE TABLE ai_risk_freezes (
            user_id BIGINT PRIMARY KEY,
            until_at DOUBLE NOT NULL
        );
        CREATE TABLE ai_risk_registrations (
            user_id BIGINT PRIMARY KEY,
            ip VARCHAR(45) NOT NULL,
            created_at DOUBLE NOT NULL
        );
        CREATE TABLE audit (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            actor BIGINT,
            user_id BIGINT,
            action VARCHAR(64) NOT NULL,
            detail TEXT,
            created_at DOUBLE NOT NULL
        );
        CREATE INDEX IF NOT EXISTS ai_risk_calls_ip_time ON ai_risk_calls(ip, created_at);
        CREATE INDEX IF NOT EXISTS ai_risk_registrations_ip_time ON ai_risk_registrations(ip, created_at);
        """
        self._conn.executescript(script)

    @contextmanager
    def db(self):
        with self._lock:
            try:
                yield self._conn
                if self._conn.in_transaction:
                    self._conn.commit()
            except Exception:
                if self._conn.in_transaction:
                    self._conn.rollback()
                raise

    def close(self) -> None:
        self._conn.close()


def price_for(_store: SqliteStore, _model: str, _provider: str, _now: float) -> dict[str, float] | None:
    """未知单价时返回 None。快照只按加权 token 预留；人民币单价留给生产价目表。"""
    miss = os.environ.get("GEOTHINK_PRICE_MISS_MICRO")
    output = os.environ.get("GEOTHINK_PRICE_OUTPUT_MICRO")
    if miss is None and output is None:
        return None
    try:
        rate = {"miss": float(miss or 0), "output": float(output or 0)}
    except ValueError:
        return None
    if not all(math.isfinite(value) and value >= 0 for value in rate.values()):
        return None
    return rate


class RiskControl:
    def __init__(self, store: SqliteStore, clock: Callable[[], float] = time.time):
        self.store = store
        self.clock = clock
        self.lock = RLock()
        self.leases: dict[Lease, None] = {}
        self.cache: dict[tuple, tuple] = {}
        self.activity: dict[Any, dict] = {}
        self.freezes: dict[Any, tuple[float, float]] = {}
        self.warning_day = None
        self.swept = 0.0
        self.cloud_journal: list[dict[str, Any]] = []
        self.platform_reservations = 0
        self.min_interval = setting("AI_MIN_INTERVAL_SEC", 1.5)
        self.plain_max_chars = setting("AI_PLAIN_MAX_CHARS", 2500)
        self.diagnosis_seconds = setting("DIAGNOSIS_COOLDOWN_SEC", 180)
        self.staff_multiplier = setting("AI_STAFF_QUOTA_MULTIPLIER", 5)
        self.burst = setting("AI_USER_BURST_5_MIN", 24)
        self.strike_limit = max(1, setting("AI_FREEZE_STRIKES", 10))
        self.freeze_seconds = setting("AI_FREEZE_SEC", 1800)
        self.registrations = setting("AI_IP_REGISTRATIONS_PER_DAY", 10)
        self.thinking_tokens = max(1, setting("AI_STUDENT_THINKING_MAX_TOKENS", 3500))
        self.normal_tokens = max(1, setting("AI_STUDENT_MAX_TOKENS", 1800))
        self.limits = {
            "hour": (setting("USER_HOURLY_MICRO_CNY", 500_000), setting("USER_HOURLY_WEIGHTED_TOKENS", 130_000)),
            "day": (setting("USER_DAILY_MICRO_CNY", 2_000_000), setting("USER_DAILY_WEIGHTED_TOKENS", 500_000)),
            "plain": (setting("PLAIN_DAILY_MICRO_CNY", 500_000), setting("PLAIN_DAILY_WEIGHTED_TOKENS", 120_000)),
            "ip": (setting("AI_IP_DAILY_MICRO_CNY", 20_000_000), setting("AI_IP_DAILY_WEIGHTED_TOKENS", 5_000_000)),
            "site": (setting("PLATFORM_DAILY_MICRO_CNY", 50_000_000), setting("PLATFORM_DAILY_WEIGHTED_TOKENS", 12_000_000)),
        }

    def _activity(self, uid: Any, now: float) -> dict:
        if now - self.swept >= 60:
            self.swept = now
            retention = max(1800, self.diagnosis_seconds, self.min_interval)
            self.activity = {key: value for key, value in self.activity.items() if value["seen"] > now - retention}
            self.cache = {key: value for key, value in self.cache.items() if value[0] > now}
            self.freezes = {key: value for key, value in self.freezes.items() if value[0] > now}
        value = self.activity.setdefault(
            uid,
            {
                "seen": now,
                "chat": None,
                "diagnosis": None,
                "messages": deque(maxlen=5),
                "attempts": deque(maxlen=128),
                "strikes": deque(maxlen=self.strike_limit),
            },
        )
        value["seen"] = now
        return value

    def _live_leases(self, now: float) -> dict[Lease, None]:
        for item in tuple(self.leases):
            if now >= item.expires:
                self.leases.pop(item, None)
        return self.leases

    def _audit(self, identity: Identity, action: str, **detail: Any) -> None:
        with self.store.db() as db:
            db.execute(
                "INSERT INTO audit (actor, user_id, action, detail, created_at) VALUES (?,?,?,?,?)",
                (
                    identity.user_id or 0,
                    identity.user_id,
                    action,
                    json.dumps({"ip": identity.ip, **detail}, ensure_ascii=False),
                    self.clock(),
                ),
            )

    def _strike(self, identity: Identity, now: float, reason: str, spending: dict | None = None) -> None:
        if identity.user_id is None or not self.freeze_seconds:
            return
        activity = self._activity(identity.user_id, now)
        strikes = activity["strikes"]
        while strikes and strikes[0] <= now - STRIKE_WINDOW_SEC:
            strikes.popleft()
        strikes.append(now)
        if len(strikes) < self.strike_limit or self._freeze(identity.user_id, now) > now:
            return
        until = now + self.freeze_seconds
        if spending is None:
            cost, weight = self._sum("hour", identity.user_id, now)
            spending = {"micro_cny": cost, "weighted_tokens": weight}
        with self.store.db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT until_at FROM ai_risk_freezes WHERE user_id=?", (identity.user_id,)).fetchone()
            if row and row[0] > now:
                return
            db.execute("DELETE FROM ai_risk_freezes WHERE user_id=?", (identity.user_id,))
            db.execute("INSERT INTO ai_risk_freezes VALUES (?,?)", (identity.user_id, until))
            db.execute(
                "INSERT INTO audit (actor, user_id, action, detail, created_at) VALUES (?,?,?,?,?)",
                (
                    identity.user_id,
                    identity.user_id,
                    "ai_risk_freeze",
                    json.dumps(
                        {
                            "ip": identity.ip,
                            "reason": reason,
                            "until": until,
                            "strikes": len(strikes),
                            "recent_usage": spending or {},
                        },
                        ensure_ascii=False,
                    ),
                    now,
                ),
            )
        self.freezes[identity.user_id] = (now + TTL, until)
        strikes.clear()

    def _freeze(self, uid: int | None, now: float) -> float:
        if uid is None:
            return 0
        self._refresh((), now, uid)
        return self.freezes[uid][1]

    def impose_freeze(self, uid: int, until: float) -> None:
        now = self.clock()
        with self.lock, self.store.db() as db:
            db.execute("DELETE FROM ai_risk_freezes WHERE user_id=?", (uid,))
            db.execute("INSERT INTO ai_risk_freezes VALUES (?,?)", (uid, until))
        self.freezes[uid] = (now + TTL, until)

    def seed_platform_usage(
        self,
        *,
        user_id: int,
        micro_cny: int = 0,
        weighted: int = 0,
        feature: str = "plain",
        ip: str = "",
        created_at: float | None = None,
    ) -> str:
        now = self.clock() if created_at is None else created_at
        call_id = uuid4().hex
        output = int(weighted) // 4
        incoming = int(weighted) % 4
        with self.lock, self.store.db() as db:
            db.execute(
                """INSERT INTO ai_usage_calls
                (id, user_id, key_scope, feature, created_at, estimated_micro_cny, usage_known,
                 input_tokens, cache_hit_tokens, output_tokens)
                VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (call_id, user_id, "platform", feature, now, int(micro_cny), 1, incoming, 0, output),
            )
            db.execute(
                "INSERT INTO ai_risk_calls (call_id, ip, created_at, fallback_cost, fallback_weight) VALUES (?,?,?,?,?)",
                (call_id, ip, now, 0, 0),
            )
        self.cache.clear()
        return call_id

    def record_registration(self, uid: int, ip: str) -> None:
        ip = normalize_ip(ip)
        if ip:
            with self.lock, self.store.db() as db:
                db.execute(
                    "INSERT OR REPLACE INTO ai_risk_registrations VALUES (?,?,?)",
                    (uid, ip, self.clock()),
                )

    def check_registration(self, ip: str) -> None:
        ip = normalize_ip(ip)
        if ip and self.registrations:
            with self.lock, self.store.db() as db:
                count = db.execute(
                    "SELECT COUNT(*) FROM ai_risk_registrations WHERE ip=? AND created_at>?",
                    (ip, self.clock() - 86400),
                ).fetchone()[0]
            if count >= self.registrations:
                raise AdmissionError(429, "该网络过去 24 小时的新账号注册次数已达上限，请稍后再试。已有账号可正常登录。")

    def _window(self, scope: str, now: float) -> float:
        if scope == "hour":
            return now - 3600
        today = datetime.fromtimestamp(now, LOCAL_TIME)
        return today.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()

    def _sum(self, scope: str, value: Any, now: float) -> tuple[int, int]:
        key = (scope, value)
        self._refresh((key,), now)
        return self.cache[key][2:]

    @staticmethod
    def _usage_query(scope: str, value: Any, start: float) -> tuple[str, list]:
        where = ["a.key_scope='platform'", "a.created_at>=?"]
        args: list[Any] = [scope, start]
        if scope in ("hour", "day", "plain"):
            where.append("a.user_id=?")
            args.append(value)
        if scope == "plain":
            where.append("a.feature='plain'")
        if scope == "ip":
            where.extend(("r.ip=?", "r.created_at>=?"))
            args.extend((value, start))
        statement = (
            "SELECT ? AS quota_scope, "
            "COALESCE(SUM(COALESCE(a.estimated_micro_cny,r.fallback_cost,0)),0), "
            "COALESCE(SUM(CASE WHEN a.usage_known=1 THEN "
            "COALESCE(a.input_tokens,0)-COALESCE(a.cache_hit_tokens,0)+COALESCE(a.output_tokens,0)*4 "
            "ELSE COALESCE(r.fallback_weight,0) END),0) "
            "FROM ai_usage_calls a LEFT JOIN ai_risk_calls r ON a.id=r.call_id "
            "WHERE " + " AND ".join(where)
        )
        return statement, args

    def _refresh(self, windows, now: float, uid: int | None = None) -> None:
        statements: list[str] = []
        params: list[Any] = []
        stale: dict[str, tuple] = {}
        for key in windows:
            scope, value = key
            start = self._window(scope, now)
            cached = self.cache.get(key)
            if cached and cached[0] > now and (scope == "hour" or cached[1] == start):
                continue
            statement, args = self._usage_query(scope, value, start)
            statements.append(statement)
            params.extend(args)
            stale[scope] = (key, start)
        if uid is not None and self.freezes.get(uid, (0, 0))[0] <= now:
            statements.append(
                "SELECT 'freeze', COALESCE((SELECT until_at FROM ai_risk_freezes WHERE user_id=?),0), 0"
            )
            params.append(uid)
        if not statements:
            return
        with self.store.db() as db:
            rows = db.execute(" UNION ALL ".join(statements), params).fetchall()
        for scope, first, second in rows:
            if scope == "freeze":
                self.freezes[uid] = (now + TTL, float(first))
            else:
                key, start = stale[scope]
                self.cache[key] = (now + TTL, start, int(first), int(second))

    def _adjust(self, lease: Lease, cost: int, weight: int, created_at: float) -> None:
        keys = [
            ("site", None),
            ("ip", lease.identity.ip),
            ("hour", lease.identity.user_id),
            ("day", lease.identity.user_id),
        ]
        if lease.feature == "plain":
            keys.append(("plain", lease.identity.user_id))
        for key in keys:
            entry = self.cache.get(key)
            if entry and created_at >= entry[1]:
                expires, start, cached_cost, cached_weight = entry
                self.cache[key] = (expires, start, cached_cost + cost, cached_weight + weight)

    def _check(
        self,
        identity: Identity,
        feature: str,
        now: float,
        estimate: tuple[int, int] = (0, 0),
        *,
        record_strike: bool = True,
    ) -> bool:
        uid = identity.user_id
        windows: list[tuple] = [("site", None)]
        if identity.ip:
            windows.append(("ip", identity.ip))
        if uid is not None:
            windows.extend((("hour", uid), ("day", uid)))
            if feature == "plain":
                windows.append(("plain", uid))
        self._refresh(windows, now, uid)
        frozen = self.freezes.get(uid, (0, 0))[1]
        if frozen > now:
            until = datetime.fromtimestamp(frozen, LOCAL_TIME).strftime("%H:%M")
            raise AdmissionError(429, f"平台 AI 暂停至北京时间 {until}。" + PERSONAL)
        constrained = False
        for scope, value in windows:
            multiplier = (
                self.staff_multiplier
                if scope in ("hour", "day", "plain") and identity.role in ("teacher", "admin")
                else 1
            )
            if not multiplier:
                continue
            usage = self.cache[(scope, value)][2:]
            limits = tuple(limit * multiplier for limit in self.limits[scope])
            portion = max((current / limit for current, limit in zip(usage, limits) if limit), default=0)
            if scope == "site" and portion >= 0.8:
                self._warn_site(identity, now, usage, portion)
                if feature == "suggestions":
                    raise AdmissionError(429, "平台已暂停推荐追问。")
            if any(
                limit and (current >= limit or current + pending > limit)
                for current, pending, limit in zip(usage, estimate, limits)
            ):
                if record_strike and scope in ("hour", "day", "plain"):
                    self._strike(identity, now, scope, {"micro_cny": usage[0], "weighted_tokens": usage[1]})
                messages = {
                    "site": PLATFORM,
                    "ip": "此网络今日的公共 AI 用量已达上限。北京时间明天 00:00 恢复。" + PERSONAL,
                    "hour": "过去一小时的公共 AI 用量已达上限，请稍后再试。" + PERSONAL,
                    "day": "今日公共 AI 用量已达上限。北京时间明天 00:00 恢复。" + PERSONAL,
                    "plain": "今日普通对话免费额度已用完。可开启 AI 老师继续几何实验，或使用个人 API Key。",
                }
                raise AdmissionError(503 if scope == "site" else 429, messages[scope])
            constrained |= scope == "hour" and portion >= 0.75
        if uid is not None and self.burst:
            attempts = self._activity(uid, now)["attempts"]
            while attempts and attempts[0] <= now - 300:
                attempts.popleft()
            constrained |= len(attempts) >= self.burst
        if feature == "suggestions" and constrained:
            raise AdmissionError(429, "推荐追问暂时关闭，可继续使用 AI 老师。")
        return constrained

    def _warn_site(self, identity: Identity, now: float, usage: tuple[int, int], portion: float) -> None:
        day = self._window("site", now)
        if self.warning_day == day:
            return
        with self.store.db() as db:
            exists = db.execute(
                "SELECT 1 FROM audit WHERE action='ai_risk_platform_warning' AND created_at>=? LIMIT 1",
                (day,),
            ).fetchone()
        if not exists:
            self._audit(
                identity,
                "ai_risk_platform_warning",
                micro_cny=usage[0],
                weighted_tokens=usage[1],
                fraction=round(portion, 3),
            )
            LOG.warning("Platform AI daily budget above warning threshold: %.1f%%", portion * 100)
        self.warning_day = day

    def start_chat(self, identity: Identity, key: Any, feature: str, answer: str, step: Any = None):
        compact = "".join(
            char
            for char in unicodedata.normalize("NFKC", answer).casefold()
            if not char.isspace() and not unicodedata.category(char).startswith("P")
        )
        platform = _is_platform(key)
        with self.lock:
            now = self.clock()
            active = self._live_leases(now)
            current = self._activity(identity.user_id, now)
            if any(lease.kind == "chat" and lease.identity.user_id == identity.user_id for lease in active):
                if platform:
                    self._strike(identity, now, "parallel_chat")
                raise AdmissionError(429, COOLDOWN)
            if feature == "plain" and self.plain_max_chars and len(answer) > self.plain_max_chars:
                raise AdmissionError(400, f"普通对话每条最多 {self.plain_max_chars} 字，请精简后发送。")
            if REPEAT.search(answer) or REPEAT.search(compact) or answer.count("\ufffd") >= 10:
                if platform:
                    self._strike(identity, now, "repeat_pattern")
                raise AdmissionError(429, "消息包含大量重复字符，请精简后再发送。")
            previous = current["chat"]
            if previous is not None and now - previous < self.min_interval:
                if platform:
                    self._strike(identity, now, "chat_interval")
                raise AdmissionError(429, f"两次发送需间隔 {self.min_interval:g} 秒，请稍后再发送。")
            if compact and compact not in SHORT_ACTIONS:
                digest = hashlib.sha256(compact.encode()).digest()
                messages = current["messages"]
                if len(messages) >= 2 and all(
                    when > now - 30 and signature == digest and context == step
                    for when, signature, context in tuple(messages)[-2:]
                ):
                    if platform:
                        self._strike(identity, now, "duplicate_message")
                    raise AdmissionError(429, "请勿重复发送相同内容，先结合上一步提示思考一下。")
            else:
                digest = None
            degraded = self._check(identity, feature, now) if platform else False
            current["chat"] = now
            current["messages"].append((now, digest, step))
            if platform:
                current["attempts"].append(now)
            lease = Lease(self, identity, "chat", now + LEASE_SECONDS, feature)
            active[lease] = None
            return lease, degraded

    def manual_diagnosis(self, identity: Identity) -> None:
        with self.lock:
            now = self.clock()
            state = self._activity(identity.user_id, now)
            previous = state["diagnosis"]
            if previous is not None and now - previous < self.diagnosis_seconds:
                raise AdmissionError(429, f"学习画像更新间隔为 {self.diagnosis_seconds} 秒，请稍后重试。")
            state["diagnosis"] = now

    def start_provider(self, key: Any, body: dict, metadata: dict, identity: Identity | None = None):
        if identity is None:
            identity = Identity(metadata.get("user_id"), "student", "")
        feature = metadata["feature"]
        platform = _is_platform(key)
        with self.lock:
            now = self.clock()
            active = self._live_leases(now)
            if identity.user_id is not None and sum(
                item.kind != "chat" and item.identity.user_id == identity.user_id for item in active
            ) >= 2:
                if platform:
                    self._strike(identity, now, "parallel_provider")
                raise AdmissionError(429, COOLDOWN)
            if not platform:
                lease = Lease(self, identity, "provider", now + LEASE_SECONDS)
                active[lease] = None
                return lease, body
            degraded = self._check(identity, feature, now)
            wire = body.copy()
            thinking = (
                wire.get("enable_thinking") is True
                or (wire.get("thinking") or {}).get("type") == "enabled"
                or bool(wire.get("reasoning_effort"))
            )
            if degraded and thinking:
                if "enable_thinking" in wire:
                    wire["enable_thinking"] = False
                if "thinking" in wire:
                    wire["thinking"] = {"type": "disabled"}
                wire.pop("reasoning_effort", None)
                thinking = False
            output = wire.get("max_tokens", 1800)
            if identity.role == "student" and feature != "diagnosis":
                output = min(output, self.thinking_tokens if thinking else self.normal_tokens)
                wire["max_tokens"] = output
            incoming = sum(metadata[name] for name in ("system_chars", "history_chars", "context_chars")) + metadata["images"] * 4096
            rate = price_for(self.store, metadata["model"], metadata["provider"], now)
            estimate = (
                math.ceil(incoming * max(rate["miss"], rate.get("create", 0)) + output * rate["output"]) if rate else 0,
                incoming + 4 * output,
            )
            self._check(identity, feature, now, estimate, record_strike=False)
            lease = Lease(self, identity, "platform", now + LEASE_SECONDS, feature, int(estimate[0]), int(estimate[1]))
            active[lease] = None
            return lease, wire

    def opened(self, db, lease: Lease, metadata: dict) -> None:
        if lease.kind == "platform":
            db.execute(
                "INSERT INTO ai_risk_calls VALUES (?,?,?,?,?)",
                (metadata["id"], lease.identity.ip, metadata["created_at"], lease.cost, lease.weighted),
            )

    def add_reservation(self, lease: Lease, metadata: dict) -> None:
        if lease.kind == "platform":
            self.platform_reservations += 1
            self._adjust(lease, lease.cost, lease.weighted, metadata["created_at"])

    def open_and_reserve(self, lease: Lease, metadata: dict) -> None:
        if lease.kind != "platform":
            return
        with self.lock, self.store.db() as db:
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
            self.opened(db, lease, metadata)
        self.add_reservation(lease, metadata)

    def settled(self, db, lease: Lease, metadata: dict, status: str, known: bool, cost, weighted: int):
        if lease.kind != "platform":
            return None
        failed = status == "http_error"
        fallback_cost = 0 if cost is not None or failed else lease.cost
        fallback_weight = 0 if known or failed else lease.weighted
        db.execute(
            "UPDATE ai_risk_calls SET fallback_cost=?, fallback_weight=? WHERE call_id=?",
            (fallback_cost, fallback_weight, metadata["id"]),
        )
        return ((cost or 0) + fallback_cost - lease.cost, (weighted if known else fallback_weight) - lease.weighted)

    def apply_settlement(self, lease: Lease, metadata: dict, delta) -> None:
        if delta is not None:
            self._adjust(lease, *delta, metadata["created_at"])

    def finish_platform_call(
        self,
        lease: Lease,
        metadata: dict,
        *,
        status: str,
        known: bool,
        cost,
        weighted: int,
    ):
        with self.lock, self.store.db() as db:
            db.execute("BEGIN IMMEDIATE")
            delta = self.settled(db, lease, metadata, status, known, cost, weighted)
            if known and cost is not None:
                db.execute(
                    """UPDATE ai_usage_calls
                    SET estimated_micro_cny=?, usage_known=1, input_tokens=?, output_tokens=?, status=?
                    WHERE id=?""",
                    (cost, metadata.get("input_tokens"), metadata.get("output_tokens"), status, metadata["id"]),
                )
            elif status == "http_error":
                db.execute("UPDATE ai_usage_calls SET status=? WHERE id=?", (status, metadata["id"]))
        self.apply_settlement(lease, metadata, delta)
        return delta


@dataclass
class ChatGrant:
    risk: RiskControl
    identity: Identity
    key: Any
    lease: Lease
    feature: str
    thinking: bool = False
    degraded: bool = False

    def close(self) -> None:
        self.lease.close()

    def run_cloud(self, role: str, messages: list[dict], prompt_version: str, invoke):
        if isinstance(self.key, PersonalProvider):
            raise RuntimeError("Pocket 不能走个人密钥旁路")
        from geothink_phase1.config import ROLE_MODELS
        from geothink_phase1.generate import bind_provider_wire, llm_provider, unbind_provider_wire

        provider = llm_provider()
        if provider == "grok":
            from geothink_phase1.generate import _grok_model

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
        if self.thinking:
            body["enable_thinking"] = True
        metadata = {
            "id": uuid4().hex,
            "user_id": self.identity.user_id,
            "feature": self.feature,
            "model": model,
            "provider": provider,
            "system_chars": system_chars,
            "history_chars": history_chars,
            "context_chars": context_chars,
            "images": 0,
            "created_at": self.risk.clock(),
        }
        provider_lease = None
        wire_token = None
        try:
            self.lease.check()
            provider_lease, wire = self.risk.start_provider(self.key, body, metadata, identity=self.identity)
            self.risk.open_and_reserve(provider_lease, metadata)
            wire_token = bind_provider_wire(wire)
            try:
                result = invoke(role, messages, prompt_version)
            except Exception:
                self.risk.finish_platform_call(
                    provider_lease, metadata, status="http_error", known=False, cost=None, weighted=0
                )
                raise
            status = "ok" if result.get("ok") else "http_error"
            self.risk.finish_platform_call(
                provider_lease, metadata, status=status, known=False, cost=None, weighted=0
            )
            self.risk.cloud_journal.append(
                {
                    "max_tokens": wire.get("max_tokens"),
                    "enable_thinking": wire.get("enable_thinking", False) is True,
                    "reserved_cost": provider_lease.cost,
                    "reserved_weighted": provider_lease.weighted,
                    "personal": isinstance(self.key, PersonalProvider),
                    "key_type": type(self.key).__name__,
                    "provider": provider,
                    "model": model,
                    "status": status,
                    "prompt_version": prompt_version,
                }
            )
            return result
        finally:
            if wire_token is not None:
                unbind_provider_wire(wire_token)
            if provider_lease is not None:
                provider_lease.close()

    def preview_cloud_budget(self) -> None:
        """在进入教学图之前，用学生 token 上限做一次不落账的额度检查。"""
        if isinstance(self.key, PersonalProvider):
            raise RuntimeError("Pocket 不能走个人密钥旁路")
        body = {"max_tokens": REQUESTED_MAX_TOKENS}
        if self.thinking:
            body["enable_thinking"] = True
        metadata = {
            "user_id": self.identity.user_id,
            "feature": self.feature,
            "model": "pending",
            "provider": "pending",
            "system_chars": 0,
            "history_chars": 0,
            "context_chars": 0,
            "images": 0,
        }
        lease, _wire = self.risk.start_provider(self.key, body, metadata, identity=self.identity)
        lease.close()


def begin_student_turn(session: Any, message: str) -> ChatGrant:
    identity = identity_for_session(session)
    key = pocket_platform_key()
    if isinstance(key, PersonalProvider):
        raise RuntimeError("Pocket 不能作为个人密钥提供方接入")
    feature = str(getattr(session, "admission_feature", "plain") or "plain")
    risk = get_risk()
    lease, degraded = risk.start_chat(identity, key, feature, message)
    return ChatGrant(
        risk=risk,
        identity=identity,
        key=key,
        lease=lease,
        feature=feature,
        thinking=bool(getattr(session, "thinking", False)),
        degraded=bool(degraded),
    )


def activate_grant(grant: ChatGrant):
    return _grant.set(grant)


def deactivate_grant(token) -> None:
    _grant.reset(token)


def current_grant() -> ChatGrant | None:
    return _grant.get()


def guard_cloud_generate(role: str, messages: list[dict], prompt_version: str, invoke):
    grant = _grant.get()
    if grant is None:
        return invoke(role, messages, prompt_version)
    return grant.run_cloud(role, messages, prompt_version, invoke)


def get_risk() -> RiskControl:
    global _risk
    if _risk is None:
        _risk = RiskControl(SqliteStore(), clock=_clock)
    return _risk


def reset_admission(clock: Callable[[], float] | None = None) -> None:
    global _risk, _clock
    if _risk is not None:
        try:
            _risk.store.close()
        except Exception:
            pass
        _risk = None
    _clock = time.time if clock is None else clock
