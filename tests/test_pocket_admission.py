"""Pocket 必须先过网站式准入。被拒绝时不调用 Pocket，也不调用本地工具。"""

from __future__ import annotations

from datetime import datetime

import pytest

from geothink_phase1.admission import (
    LEASE_SECONDS,
    LOCAL_TIME,
    PERSONAL,
    PLATFORM,
    REQUESTED_MAX_TOKENS,
    STRIKE_WINDOW_SEC,
    AdmissionError,
    Identity,
    PersonalProvider,
    PlatformKey,
    RiskControl,
    SqliteStore,
    activate_grant,
    begin_student_turn,
    deactivate_grant,
    get_risk,
    identity_for_session,
    pocket_platform_key,
    reset_admission,
)
from geothink_phase1.config import DEEPSEEK_API_KEY_ENV, LLM_PROVIDER_ENV
from geothink_phase1.generate import generate, set_generate_override
from geothink_phase1.graph import TutorSession
from geothink_phase1.pocket.decide import set_pocket_override
from geothink_phase1.pocket.tools import execute_tool

HOUR = "过去一小时的公共 AI 用量已达上限，请稍后再试。" + PERSONAL
DAY = "今日公共 AI 用量已达上限。北京时间明天 00:00 恢复。" + PERSONAL
IP_MSG = "此网络今日的公共 AI 用量已达上限。北京时间明天 00:00 恢复。" + PERSONAL
PLAIN = "今日普通对话免费额度已用完。可开启 AI 老师继续几何实验，或使用个人 API Key。"
DUPLICATE = "请勿重复发送相同内容，先结合上一步提示思考一下。"
REPEAT = "消息包含大量重复字符，请精简后再发送。"
LENGTH = "普通对话每条最多 2500 字，请精简后发送。"
INTERVAL = "两次发送需间隔 1.5 秒，请稍后再发送。"
COOLDOWN = "上一条回复正在生成中，请稍候完成后再发送。"

_LOOSE_ENV = (
    "GEOTHINK_AI_MIN_INTERVAL_SEC",
    "GEOTHINK_USER_HOURLY_MICRO_CNY",
    "GEOTHINK_USER_HOURLY_WEIGHTED_TOKENS",
    "GEOTHINK_USER_DAILY_MICRO_CNY",
    "GEOTHINK_USER_DAILY_WEIGHTED_TOKENS",
    "GEOTHINK_PLAIN_DAILY_MICRO_CNY",
    "GEOTHINK_PLAIN_DAILY_WEIGHTED_TOKENS",
    "GEOTHINK_AI_IP_DAILY_MICRO_CNY",
    "GEOTHINK_AI_IP_DAILY_WEIGHTED_TOKENS",
    "GEOTHINK_PLATFORM_DAILY_MICRO_CNY",
    "GEOTHINK_PLATFORM_DAILY_WEIGHTED_TOKENS",
)


class ManualClock:
    def __init__(self, now: float):
        self.now = float(now)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += float(seconds)


class _OllamaPilotProvider(PersonalProvider):
    """模拟教学站把试点模型做成 PersonalProvider 子类。Pocket 不得走这条旁路。"""


def _varied(count: int) -> str:
    parts: list[str] = []
    index = 0
    while sum(len(part) for part in parts) < count:
        index += 1
        parts.append(f"第{index}步看高")
    return "".join(parts)[:count]


def _session(tmp_path, **kwargs) -> TutorSession:
    kwargs.setdefault("verify_enabled", False)
    kwargs.setdefault("log_path", tmp_path / "admission.jsonl")
    return TutorSession(**kwargs)


def _arm(monkeypatch, decision: str = "call_tool"):
    calls = {"decide": 0, "tool": 0}

    def decide(_user, _ctx):
        calls["decide"] += 1
        if decision == "use_cloud":
            return '{"decision":"use_cloud","reason":"teach"}'
        return (
            '{"decision":"call_tool","tool":"evaluate_expression",'
            '"arguments":{"expression":"1+1"},"present_directly":true}'
        )

    def tool(spec, bound, confirmed=False):
        calls["tool"] += 1
        return execute_tool(spec, bound, confirmed=confirmed)

    set_pocket_override(decide)
    monkeypatch.setattr("geothink_phase1.pocket.runtime.execute_tool", tool)
    return calls


def _ask(_role, _messages, version):
    return {
        "ok": True,
        "content": '{"动作":"追问","题目":"未确定","给学生的说明":"请继续。"}',
        "model": "sim",
        "prompt_version": version,
        "elapsed_ms": 1,
    }


def test_snapshot_defaults(monkeypatch):
    for name in _LOOSE_ENV:
        monkeypatch.delenv(name, raising=False)
    risk = RiskControl(SqliteStore())
    try:
        assert risk.min_interval == 1.5
        assert f"{risk.min_interval:g}" == "1.5"
        assert risk.plain_max_chars == 2500
        assert risk.diagnosis_seconds == 180
        assert risk.staff_multiplier == 5
        assert risk.burst == 24
        assert risk.strike_limit == 10
        assert risk.freeze_seconds == 1800
        assert risk.registrations == 10
        assert risk.thinking_tokens == 3500
        assert risk.normal_tokens == 1800
        assert risk.limits["hour"] == (500_000, 130_000)
        assert risk.limits["day"] == (2_000_000, 500_000)
        assert risk.limits["plain"] == (500_000, 120_000)
        assert risk.limits["ip"] == (20_000_000, 5_000_000)
        assert risk.limits["site"] == (50_000_000, 12_000_000)
        assert LEASE_SECONDS == 120
        assert STRIKE_WINDOW_SEC == 600
    finally:
        risk.store.close()


def test_negative_setting_falls_back_to_snapshot_default(monkeypatch):
    monkeypatch.setenv("GEOTHINK_AI_MIN_INTERVAL_SEC", "-3")
    monkeypatch.setenv("GEOTHINK_AI_STUDENT_MAX_TOKENS", "nope")
    risk = RiskControl(SqliteStore())
    try:
        assert risk.min_interval == 1.5
        assert risk.normal_tokens == 1800
    finally:
        risk.store.close()


def test_length_boundary_matches_plain_message():
    risk = get_risk()
    identity = Identity(99, "student", "")
    lease, _ = risk.start_chat(identity, pocket_platform_key(), "plain", _varied(2500))
    lease.close()
    with pytest.raises(AdmissionError) as caught:
        risk.start_chat(identity, pocket_platform_key(), "plain", _varied(2501))
    assert caught.value.status == 400
    assert caught.value.message == LENGTH


def test_blocked_length_never_calls_pocket_or_tools(monkeypatch, tmp_path):
    calls = _arm(monkeypatch)
    session = _session(tmp_path, user_id=8)
    state = session.run_turn("测" * 2501)
    assert state["api_error"] == LENGTH
    assert state["admission_status"] == 400
    assert state["reply_text"] == ""
    assert calls == {"decide": 0, "tool": 0}


def test_repeat_pattern_never_calls_pocket_or_tools(monkeypatch, tmp_path):
    calls = _arm(monkeypatch)
    session = _session(tmp_path, user_id=8)
    state = session.run_turn("哈" * 30)
    assert state["api_error"] == REPEAT
    assert calls == {"decide": 0, "tool": 0}


def test_interval_blocks_the_second_send(monkeypatch, tmp_path):
    monkeypatch.setenv("GEOTHINK_AI_MIN_INTERVAL_SEC", "1.5")
    clock = ManualClock(1_767_000_000)
    reset_admission(clock=clock)
    calls = _arm(monkeypatch)
    set_generate_override(lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("cloud")))
    session = _session(tmp_path, user_id=3)
    first = session.run_turn("请计算 1+1")
    assert "2" in (first.get("reply_text") or "")
    assert calls["decide"] == 1
    state = session.run_turn("马上再发一条不同的话")
    assert state["api_error"] == INTERVAL
    assert calls == {"decide": 1, "tool": 1}


def test_duplicate_message_blocks_the_third_copy(monkeypatch, tmp_path):
    calls = _arm(monkeypatch, "use_cloud")
    set_generate_override(_ask)
    session = _session(tmp_path, user_id=4)
    text = "请看看这道几何题该怎么想。"
    session.run_turn(text)
    session.run_turn(text)
    assert calls["decide"] == 2
    state = session.run_turn(text)
    assert state["api_error"] == DUPLICATE
    assert calls["decide"] == 2
    assert calls["tool"] == 0


def test_concurrency_blocks_a_second_chat(monkeypatch, tmp_path):
    calls = _arm(monkeypatch)
    session = _session(tmp_path, user_id=5)
    risk = get_risk()
    lease, _ = risk.start_chat(
        identity_for_session(session),
        pocket_platform_key(),
        "plain",
        "先占住这条会话",
    )
    try:
        state = session.run_turn("学生又发来一条")
    finally:
        lease.close()
    assert state["api_error"] == COOLDOWN
    assert calls == {"decide": 0, "tool": 0}


def test_ten_strikes_freeze_with_website_message(monkeypatch, tmp_path):
    monkeypatch.setenv("GEOTHINK_AI_MIN_INTERVAL_SEC", "1.5")
    clock = ManualClock(1_767_000_000)
    reset_admission(clock=clock)
    calls = _arm(monkeypatch)
    session = _session(tmp_path, user_id=6)
    assert "2" in (session.run_turn("请计算 1+1").get("reply_text") or "")
    for index in range(10):
        state = session.run_turn(f"补发{index}")
        assert state["api_error"] == INTERVAL
    assert calls["decide"] == 1
    clock.advance(2)
    state = session.run_turn("间隔已经够了")
    stamp = datetime.fromtimestamp(clock.now + 1800 - 2, LOCAL_TIME).strftime("%H:%M")
    assert state["api_error"] == f"平台 AI 暂停至北京时间 {stamp}。" + PERSONAL
    assert calls["decide"] == 1
    assert calls["tool"] == 1


@pytest.mark.parametrize(
    ("env_name", "seed", "ip", "message", "status"),
    [
        ("GEOTHINK_USER_HOURLY_WEIGHTED_TOKENS", {"weighted": 100}, "", HOUR, 429),
        ("GEOTHINK_USER_DAILY_MICRO_CNY", {"micro_cny": 100}, "", DAY, 429),
        ("GEOTHINK_PLAIN_DAILY_WEIGHTED_TOKENS", {"weighted": 100}, "", PLAIN, 429),
        (
            "GEOTHINK_AI_IP_DAILY_WEIGHTED_TOKENS",
            {"weighted": 100, "ip": "203.0.113.9"},
            "203.0.113.9",
            IP_MSG,
            429,
        ),
        ("GEOTHINK_PLATFORM_DAILY_WEIGHTED_TOKENS", {"weighted": 100}, "", PLATFORM, 503),
    ],
)
def test_quota_rejection_never_calls_pocket(monkeypatch, tmp_path, env_name, seed, ip, message, status):
    monkeypatch.setenv(env_name, "100")
    reset_admission()
    calls = _arm(monkeypatch)
    session = _session(tmp_path, user_id=42, client_ip=ip)
    get_risk().seed_platform_usage(user_id=42, feature="plain", **seed)
    state = session.run_turn("请只告诉我下一步该看什么。")
    assert state["api_error"] == message
    assert state["admission_status"] == status
    assert calls == {"decide": 0, "tool": 0}


def test_use_cloud_is_rejected_by_provider_budget_before_the_model(monkeypatch, tmp_path):
    monkeypatch.setenv("GEOTHINK_USER_HOURLY_WEIGHTED_TOKENS", "1000")
    reset_admission()
    calls = _arm(monkeypatch, "use_cloud")
    cloud = {"n": 0}

    def generate_override(*_args, **_kwargs):
        cloud["n"] += 1
        return _ask(*_args)

    set_generate_override(generate_override)
    session = _session(tmp_path, user_id=12)
    state = session.run_turn("为什么乘两个比例？先给我一点提示。")
    assert cloud["n"] == 0
    assert calls["decide"] == 1
    assert calls["tool"] == 0
    assert state["api_error"] == HOUR
    assert session._started is False
    assert get_risk().cloud_journal == []
    assert get_risk().platform_reservations == 0


def test_use_cloud_reserves_and_settles_with_student_cap(monkeypatch, tmp_path):
    calls = _arm(monkeypatch, "use_cloud")
    cloud = {"n": 0}

    def generate_override(*_args, **_kwargs):
        cloud["n"] += 1
        return _ask(*_args)

    set_generate_override(generate_override)
    session = _session(tmp_path, user_id=11, thinking=False)
    state = session.run_turn("为什么乘两个比例？先给我一点提示。")
    assert state.get("api_error") in (None, "")
    assert cloud["n"] >= 1
    assert calls["tool"] == 0
    risk = get_risk()
    assert risk.platform_reservations == cloud["n"]
    assert risk.cloud_journal
    assert all(item["personal"] is False for item in risk.cloud_journal)
    assert all(item["key_type"] == "PlatformKey" for item in risk.cloud_journal)
    assert all(item["max_tokens"] == 1800 for item in risk.cloud_journal)
    assert all(item["reserved_weighted"] >= 1800 * 4 for item in risk.cloud_journal)
    assert all(item["provider"] in {"deepseek", "grok"} for item in risk.cloud_journal)
    with risk.store.db() as db:
        row = db.execute("SELECT fallback_weight FROM ai_risk_calls").fetchone()
    assert row[0] > 0


def test_thinking_cap_is_3500(monkeypatch, tmp_path):
    _arm(monkeypatch, "use_cloud")
    set_generate_override(_ask)
    session = _session(tmp_path, user_id=13, thinking=True)
    session.run_turn("为什么乘两个比例？先给我一点提示。")
    assert get_risk().cloud_journal
    assert all(item["max_tokens"] == 3500 for item in get_risk().cloud_journal)
    assert all(item["enable_thinking"] is True for item in get_risk().cloud_journal)


def test_call_tool_does_not_reserve_platform_spend(monkeypatch, tmp_path):
    monkeypatch.setenv("GEOTHINK_USER_HOURLY_WEIGHTED_TOKENS", "1000")
    reset_admission()
    set_pocket_override(
        lambda *_args: (
            '{"decision":"call_tool","tool":"evaluate_expression",'
            '"arguments":{"expression":"8+9"},"present_directly":true}'
        )
    )
    set_generate_override(lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("cloud")))
    session = _session(tmp_path, user_id=5)
    state = session.run_turn("请计算 8+9")
    assert "17" in (state.get("reply_text") or "")
    assert state.get("api_error") in (None, "")
    risk = get_risk()
    assert risk.cloud_journal == []
    assert risk.platform_reservations == 0
    with risk.store.db() as db:
        assert db.execute("SELECT COUNT(*) FROM ai_usage_calls").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM ai_risk_calls").fetchone()[0] == 0


def test_personal_provider_bypass_is_not_used_for_pocket(monkeypatch, tmp_path):
    calls = _arm(monkeypatch)
    session = _session(tmp_path, user_id=21)
    risk = get_risk()
    identity = identity_for_session(session)
    until = risk.clock() + 1800
    risk.impose_freeze(identity.user_id, until)
    pilot = _OllamaPilotProvider("http://127.0.0.1:11435/v1", "geomath-v1", "")
    assert isinstance(pilot, PersonalProvider)
    assert issubclass(_OllamaPilotProvider, PersonalProvider)
    assert not isinstance(pocket_platform_key(), PersonalProvider)
    assert not issubclass(PlatformKey, PersonalProvider)
    lease, _ = risk.start_chat(identity, pilot, "plain", "试点旁路发一句")
    lease.close()
    state = session.run_turn("请计算 1+1")
    stamp = datetime.fromtimestamp(until, LOCAL_TIME).strftime("%H:%M")
    assert state["api_error"] == f"平台 AI 暂停至北京时间 {stamp}。" + PERSONAL
    assert calls == {"decide": 0, "tool": 0}


def test_student_caps_and_personal_key_do_not_share_a_path(monkeypatch):
    monkeypatch.setenv("GEOTHINK_PRICE_MISS_MICRO", "1")
    monkeypatch.setenv("GEOTHINK_PRICE_OUTPUT_MICRO", "2")
    risk = RiskControl(SqliteStore(), clock=lambda: 1_700_000_000.0)
    try:
        student = Identity(1, "student", "")
        metadata = {
            "user_id": 1,
            "feature": "plain",
            "model": "deepseek-chat",
            "provider": "deepseek",
            "system_chars": 10,
            "history_chars": 0,
            "context_chars": 4,
            "images": 0,
        }
        lease, wire = risk.start_provider(
            pocket_platform_key(), {"max_tokens": 8000}, metadata, identity=student
        )
        assert wire["max_tokens"] == 1800
        assert lease.kind == "platform"
        assert lease.cost == 3614
        assert lease.weighted == 7214
        lease.close()
        lease, wire = risk.start_provider(
            pocket_platform_key(),
            {"max_tokens": 9000, "enable_thinking": True},
            metadata,
            identity=student,
        )
        assert wire["max_tokens"] == 3500
        assert wire["enable_thinking"] is True
        lease.close()
        teacher = Identity(1, "teacher", "")
        lease, wire = risk.start_provider(
            pocket_platform_key(), {"max_tokens": REQUESTED_MAX_TOKENS}, metadata, identity=teacher
        )
        assert wire["max_tokens"] == REQUESTED_MAX_TOKENS
        lease.close()
        personal = PersonalProvider("https://example.com", "m", "local-test-only")
        lease, wire = risk.start_provider(
            personal,
            {"max_tokens": 8000, "enable_thinking": True},
            metadata,
            identity=student,
        )
        assert wire["max_tokens"] == 8000
        assert wire["enable_thinking"] is True
        assert lease.kind == "provider"
        assert lease.cost == 0
        lease.close()
    finally:
        risk.store.close()


def test_staff_multiplier_lets_a_teacher_past_the_student_ceiling(monkeypatch):
    monkeypatch.setenv("GEOTHINK_USER_HOURLY_WEIGHTED_TOKENS", "1000")
    risk = RiskControl(SqliteStore(), clock=lambda: 1_700_000_000.0)
    try:
        risk.seed_platform_usage(user_id=1, weighted=1000)
        risk.seed_platform_usage(user_id=2, weighted=1000)
        with pytest.raises(AdmissionError) as caught:
            risk.start_chat(Identity(1, "student", ""), pocket_platform_key(), "plain", "学生超额")
        assert caught.value.message == HOUR
        lease, _ = risk.start_chat(Identity(2, "teacher", ""), pocket_platform_key(), "plain", "老师还有额度")
        lease.close()
        assert risk.staff_multiplier == 5
    finally:
        risk.store.close()


@pytest.mark.parametrize(("thinking", "cap", "enabled"), [(False, 1800, None), (True, 3500, True)])
def test_capped_tokens_are_what_the_cloud_payload_would_send(monkeypatch, tmp_path, thinking, cap, enabled):
    monkeypatch.delenv(LLM_PROVIDER_ENV, raising=False)
    monkeypatch.setenv(DEEPSEEK_API_KEY_ENV, "unit-test-placeholder")
    captured: dict = {}

    class _Client:
        def __init__(self, timeout=None):
            del timeout

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, headers=None, json=None):
            del url, headers
            captured["max_tokens"] = None if json is None else json.get("max_tokens")
            captured["enable_thinking"] = None if json is None else json.get("enable_thinking")
            return _Response()

    class _Response:
        status_code = 200

        def json(self):
            return {"choices": [{"message": {"content": '{"动作":"追问"}'}}], "model": "deepseek-chat"}

    monkeypatch.setattr("geothink_phase1.generate.httpx.Client", _Client)
    session = _session(tmp_path, user_id=15, thinking=thinking)
    grant = begin_student_turn(session, "你好")
    token = activate_grant(grant)
    try:
        result = generate("tutor", [{"role": "user", "content": "你好"}], "v1")
    finally:
        deactivate_grant(token)
        grant.close()
    assert result["ok"] is True
    assert captured == {"max_tokens": cap, "enable_thinking": enabled}


def test_chat_lease_timeout_message():
    clock = ManualClock(1_000_000)
    risk = RiskControl(SqliteStore(), clock=clock)
    try:
        lease, _ = risk.start_chat(Identity(1, "student", ""), pocket_platform_key(), "plain", "你好")
        clock.advance(LEASE_SECONDS)
        with pytest.raises(AdmissionError) as caught:
            lease.check()
        assert caught.value.status == 504
        assert caught.value.message == "本次 AI 回复超时，请稍后重试。已接收的内容保留。"
        lease.close()
    finally:
        risk.store.close()


def test_registration_and_diagnosis_use_snapshot_intervals():
    clock = ManualClock(1_700_000_000)
    risk = RiskControl(SqliteStore(), clock=clock)
    try:
        for uid in range(10):
            risk.record_registration(uid, "203.0.113.4")
        risk.check_registration("198.51.100.8")
        with pytest.raises(AdmissionError) as caught:
            risk.check_registration("203.0.113.4")
        assert caught.value.message == "该网络过去 24 小时的新账号注册次数已达上限，请稍后再试。已有账号可正常登录。"
        identity = Identity(7, "student", "")
        risk.manual_diagnosis(identity)
        with pytest.raises(AdmissionError) as caught:
            risk.manual_diagnosis(identity)
        assert caught.value.message == "学习画像更新间隔为 180 秒，请稍后重试。"
        clock.advance(180)
        risk.manual_diagnosis(identity)
    finally:
        risk.store.close()


def test_platform_warning_does_not_block_plain_chat(monkeypatch):
    monkeypatch.delenv("GEOTHINK_PLATFORM_DAILY_WEIGHTED_TOKENS", raising=False)
    monkeypatch.delenv("GEOTHINK_PLATFORM_DAILY_MICRO_CNY", raising=False)
    risk = RiskControl(SqliteStore(), clock=lambda: 1_700_000_000.0)
    try:
        risk.seed_platform_usage(user_id=1, weighted=10_000_000)
        lease, _ = risk.start_chat(Identity(1, "student", ""), pocket_platform_key(), "plain", "还没到顶")
        lease.close()
        with risk.store.db() as db:
            row = db.execute(
                "SELECT 1 FROM audit WHERE action='ai_risk_platform_warning'"
            ).fetchone()
        assert row is not None
    finally:
        risk.store.close()
