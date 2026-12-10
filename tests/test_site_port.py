"""生产端口只包住网站现有的模型 API 调用，不改写网站自己的准入和用量。"""

from __future__ import annotations

import ast
import math
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

from geothink_phase1.pocket.decide import set_pocket_override
from geothink_phase1.site_port import DECIDE_TIMEOUT_S, wrap_model_call

ROOT = Path(__file__).resolve().parents[1]
LIVE_ROOT = Path(__file__).resolve().parent / "live_risk_api"
HOUR = "过去一小时的公共 AI 用量已达上限，请稍后再试。画板与作答保存不受影响，也可在设置中使用个人 API Key。"
TIMEOUT = "本次 AI 回复超时，请稍后重试。已接收的内容保留。"


@pytest.fixture
def live_api():
    sys.path.insert(0, str(LIVE_ROOT))
    yield
    while str(LIVE_ROOT) in sys.path:
        sys.path.remove(str(LIVE_ROOT))
    for name in list(sys.modules):
        if name == "flask" or name == "backend" or name.startswith("backend."):
            module = sys.modules.get(name)
            file = str(getattr(module, "__file__", "") or "")
            if "live_risk_api" in file:
                del sys.modules[name]


def _risk():
    from backend.ai.risk_control import RiskControl, SiteStore

    return RiskControl(SiteStore())


def test_site_port_source_only_wraps_the_existing_call():
    source = (ROOT / "geothink_phase1" / "site_port.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: list[str] = []
    calls: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
        elif isinstance(node, ast.Attribute):
            calls.append(node.attr)
    assert "sqlite3" not in imported
    assert "flask" not in imported
    assert "geothink_phase1.admission" not in imported
    assert "geothink_phase1.graph" not in imported
    assert not any(name.endswith("admission") for name in imported)
    assert "os.environ" not in source
    assert "SqliteStore" not in source
    assert "start_chat" not in calls
    assert "start_provider" not in calls
    assert "ai_usage_calls" not in source
    assert "teacher_feature" not in source
    assert "handle_student_message" not in source


def test_importing_site_port_does_not_load_sqlite():
    script = """
import sys
import geothink_phase1.site_port
assert "geothink_phase1.admission" not in sys.modules
assert "sqlite3" not in sys.modules
print("isolated")
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env={"PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1"},
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "isolated" in result.stdout


def test_sqlite_lease_is_refused_before_pocket(tmp_path):
    del tmp_path
    from geothink_phase1.admission import Identity, RiskControl, SqliteStore, pocket_platform_key

    calls = {"decide": 0}
    set_pocket_override(lambda *_args: calls.__setitem__("decide", calls["decide"] + 1) or '{"decision":"use_cloud"}')
    risk = RiskControl(SqliteStore())
    try:
        lease, _ = risk.start_chat(Identity(3, "student", "203.0.113.8"), pocket_platform_key(), "plain", "请计算 1+1")
        with pytest.raises(RuntimeError, match="SQLite"):
            wrap_model_call("请计算 1+1", lambda: (_ for _ in ()).throw(AssertionError("send")), chat_lease=lease, platform_key=object())
    finally:
        risk.store.close()
    assert calls["decide"] == 0


def test_missing_lease_does_not_run_pocket():
    calls = {"decide": 0}
    set_pocket_override(lambda *_args: calls.__setitem__("decide", calls["decide"] + 1))
    with pytest.raises(RuntimeError, match="start_chat"):
        wrap_model_call("你好", lambda: (_ for _ in ()).throw(AssertionError("send")), chat_lease=None, platform_key=object())
    assert calls["decide"] == 0


def test_site_rejection_stays_on_the_site_and_skips_pocket(live_api, monkeypatch):
    from backend.ai.risk_control import Identity
    from backend.errors import APIError

    risk = _risk()
    risk.chat_error = APIError(429, HOUR)
    calls = {"decide": 0, "send": 0}
    set_pocket_override(lambda *_args: calls.__setitem__("decide", calls["decide"] + 1))
    monkeypatch.setattr(sqlite3, "connect", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("sqlite")))

    def site_view(message):
        try:
            risk.start_chat(Identity(9, "student", "203.0.113.9"), object(), "plain", message)
        except APIError as exc:
            return {"error": exc.message, "status": exc.status}

        def send():
            calls["send"] += 1
            return {"should": "not run"}

        return wrap_model_call(message, send, chat_lease=None, platform_key=object())

    result = site_view("为什么乘两个比例？先给我一点提示。")
    assert result == {"error": HOUR, "status": 429}
    assert calls == {"decide": 0, "send": 0}
    assert risk.events == ["start_chat"]
    assert risk.provider_calls == []


def test_personal_provider_is_refused(live_api):
    from backend.ai.personal import PersonalProvider
    from backend.ai.risk_control import Identity

    class OllamaPilotProvider(PersonalProvider):
        pass

    risk = _risk()
    identity = Identity(1, "student", "203.0.113.4")
    lease, _ = risk.start_chat(identity, object(), "plain", "你好")
    calls = {"decide": 0, "send": 0}
    set_pocket_override(lambda *_args: calls.__setitem__("decide", calls["decide"] + 1))
    pilot = OllamaPilotProvider("http://127.0.0.1:11435/v1", "geomath-v1", "")
    with pytest.raises(RuntimeError, match="OllamaPilotProvider"):
        wrap_model_call(
            "你好",
            lambda: calls.__setitem__("send", calls["send"] + 1),
            chat_lease=lease,
            platform_key=pilot,
        )
    assert calls == {"decide": 0, "send": 0}


def test_call_tool_uses_the_site_lease_and_does_not_spend(live_api, monkeypatch):
    from backend.ai.risk_control import Identity

    monkeypatch.setattr(sqlite3, "connect", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("sqlite")))
    risk = _risk()
    identity = Identity(42, "teacher", "2001:db8::1")
    feature = "site-teacher-feature"
    message = "请计算 8+9"
    key = object()
    lease, _ = risk.start_chat(identity, key, feature, message, 3)
    sends = {"n": 0}

    def send():
        sends["n"] += 1
        raise AssertionError("本地工具不应进入网站的模型 API")

    set_pocket_override(
        lambda *_args: (
            '{"decision":"call_tool","tool":"evaluate_expression",'
            '"arguments":{"expression":"8+9"},"present_directly":true}'
        )
    )
    outcome = wrap_model_call(
        message,
        send,
        chat_lease=lease,
        platform_key=key,
        history=[{"kind": "user", "text": "上一句"}, {"kind": "ai", "text": "好的。"}],
    )
    assert outcome.used_cloud is False
    assert "17" in outcome.text
    assert sends["n"] == 0
    assert risk.provider_calls == []
    assert risk.reservations == 0
    assert risk.chat_calls[0]["feature"] == feature
    assert risk.chat_calls[0]["identity"].user_id == 42
    assert risk.chat_calls[0]["identity"].role == "teacher"
    assert risk.chat_calls[0]["identity"].ip == "2001:db8::1"
    assert len(risk.chat_calls) == 1


def test_use_cloud_calls_the_sites_existing_send_with_the_real_request(live_api, monkeypatch):
    from backend.ai import usage
    from backend.ai.risk_control import Identity

    monkeypatch.setenv("GEOTHINK_PRICE_MISS_MICRO", "999")
    monkeypatch.setenv("GEOTHINK_PRICE_OUTPUT_MICRO", "999")
    monkeypatch.setattr(sqlite3, "connect", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("sqlite")))
    usage.CALLS.clear()
    risk = _risk()
    text = "为什么乘两个比例？先给我一点提示。"
    identity = Identity(11, "student", "203.0.113.10")
    feature = "plain"
    key = object()
    lease, _ = risk.start_chat(identity, key, feature, text)
    request = {
        "model": "qwen-on-the-site",
        "messages": [{"role": "user", "content": "网站已经组好的提示\n" + text}],
        "max_tokens": 8192,
    }
    metadata = {
        "id": "site-call",
        "user_id": identity.user_id,
        "feature": feature,
        "model": request["model"],
        "provider": "dashscope",
        "system_chars": 0,
        "history_chars": 0,
        "context_chars": len(request["messages"][-1]["content"]),
        "images": 0,
        "created_at": risk.clock(),
    }

    def send():
        risk.events.append("send")
        from flask import Flask, g

        app = Flask("site-already-in-request")
        ctx = app.test_request_context(environ_base={"REMOTE_ADDR": identity.ip})
        ctx.push()
        try:
            g.portal_user = {"id": identity.user_id, "role": identity.role}
            provider_lease, wire = risk.start_provider(key, request, metadata)
            with risk.store.db() as db:
                risk.opened(db, provider_lease, metadata)
            risk.add_reservation(provider_lease, metadata)
            risk.settled(db, provider_lease, metadata, "ok", False, None, 0)
            risk.apply_settlement(provider_lease, metadata, (0, 0))
            provider_lease.close()
            return {"wire": wire, "format": "sse"}
        finally:
            ctx.pop()

    def decide(_user, _ctx):
        risk.events.append("decide")
        return '{"decision":"use_cloud","reason":"teach"}'

    set_pocket_override(decide)
    outcome = wrap_model_call(text, send, chat_lease=lease, platform_key=key)
    assert outcome.used_cloud is True
    assert outcome.response["format"] == "sse"
    assert risk.events.index("start_chat") < risk.events.index("decide")
    assert risk.events.index("decide") < risk.events.index("send") < risk.events.index("start_provider")
    call = risk.provider_calls[0]
    assert call["body"] is request
    assert text in request["messages"][-1]["content"]
    assert call["wire"]["max_tokens"] == 1800
    assert call["metadata"]["feature"] == feature
    assert call["metadata"]["model"] == "qwen-on-the-site"
    assert call["identity"].role == "student"
    assert call["identity"].ip == "203.0.113.10"
    assert usage.CALLS[0]["rate"] == {"miss": 3.0, "output": 5.0, "create": 0.0}
    incoming = metadata["context_chars"]
    assert call["lease"].cost == math.ceil(incoming * 3 + 1800 * 5)
    assert risk.reservations == 1
    assert risk.opened_calls == ["site-call"]
    assert len(risk.settled_calls) == 1


def test_thinking_cap_comes_from_the_sites_start_provider(live_api):
    from backend.ai.risk_control import Identity

    risk = _risk()
    identity = Identity(13, "student", "198.51.100.7")
    lease, _ = risk.start_chat(identity, object(), "plain", "为什么乘两个比例？")
    request = {"model": "site-model", "messages": [{"role": "user", "content": "为什么乘两个比例？"}], "max_tokens": 8192, "enable_thinking": True}
    metadata = {
        "id": "think",
        "user_id": 13,
        "feature": "plain",
        "model": "site-model",
        "provider": "dashscope",
        "system_chars": 4,
        "history_chars": 0,
        "context_chars": 8,
        "images": 0,
        "created_at": 1,
    }

    def send():
        from flask import Flask, g

        app = Flask("site")
        ctx = app.test_request_context(environ_base={"REMOTE_ADDR": identity.ip})
        ctx.push()
        try:
            g.portal_user = {"id": 13, "role": "student"}
            _lease, wire = risk.start_provider(object(), request, metadata)
            return wire
        finally:
            ctx.pop()

    set_pocket_override(lambda *_args: '{"decision":"use_cloud"}')
    outcome = wrap_model_call("为什么乘两个比例？", send, chat_lease=lease, platform_key=object())
    assert outcome.response["max_tokens"] == 3500
    assert outcome.response["enable_thinking"] is True


def test_teacher_role_is_whatever_the_site_already_put_on_the_request(live_api):
    from backend.ai.risk_control import Identity

    risk = _risk()
    identity = Identity(14, "teacher", "198.51.100.8")
    lease, _ = risk.start_chat(identity, object(), "plain", "为什么乘两个比例？")
    request = {"model": "site-model", "messages": [{"role": "user", "content": "为什么乘两个比例？"}], "max_tokens": 8192}

    def send():
        from flask import Flask, g

        app = Flask("site")
        ctx = app.test_request_context(environ_base={"REMOTE_ADDR": identity.ip})
        ctx.push()
        try:
            g.portal_user = {"id": 14, "role": "teacher"}
            metadata = {
                "id": "teacher",
                "user_id": 14,
                "feature": "plain",
                "model": "site-model",
                "provider": "dashscope",
                "system_chars": 1,
                "history_chars": 0,
                "context_chars": 2,
                "images": 0,
                "created_at": 1,
            }
            _lease, wire = risk.start_provider(object(), request, metadata)
            return wire
        finally:
            ctx.pop()

    set_pocket_override(lambda *_args: '{"decision":"use_cloud"}')
    outcome = wrap_model_call("为什么乘两个比例？", send, chat_lease=lease, platform_key=object())
    assert outcome.response["max_tokens"] == 8192
    assert risk.provider_calls[0]["identity"].role == "teacher"


def test_expired_site_lease_raises_the_site_message_before_pocket(live_api):
    from backend.ai.risk_control import LEASE_SECONDS, Identity, RiskControl, SiteStore
    from backend.errors import APIError

    class Clock:
        def __init__(self):
            self.now = 1_000_000.0

        def __call__(self):
            return self.now

    clock = Clock()
    risk = RiskControl(SiteStore(), clock=clock)
    lease, _ = risk.start_chat(Identity(1, "student", ""), object(), "plain", "你好")
    clock.now += LEASE_SECONDS
    calls = {"decide": 0}
    set_pocket_override(lambda *_args: calls.__setitem__("decide", calls["decide"] + 1))
    with pytest.raises(APIError) as caught:
        wrap_model_call("你好", lambda: (_ for _ in ()).throw(AssertionError("send")), chat_lease=lease, platform_key=object())
    assert caught.value.status == 504
    assert caught.value.message == TIMEOUT
    assert calls["decide"] == 0


def test_clarify_is_chinese_and_does_not_call_the_model(live_api):
    from backend.ai.risk_control import Identity

    risk = _risk()
    lease, _ = risk.start_chat(Identity(4, "student", "203.0.113.4"), object(), "plain", "这题怎么想")
    set_pocket_override(lambda *_args: '{"decision":"clarify","question":"请补充要计算的式子。"}')
    outcome = wrap_model_call(
        "这题怎么想",
        lambda: (_ for _ in ()).throw(AssertionError("send")),
        chat_lease=lease,
        platform_key=object(),
    )
    assert outcome.used_cloud is False
    assert outcome.text == "请补充要计算的式子。"
    assert risk.provider_calls == []


def _lease(user_id: int = 8):
    from backend.ai.risk_control import Identity

    risk = _risk()
    identity = Identity(user_id, "student", "203.0.113.8")
    lease, _ = risk.start_chat(identity, object(), "plain", "这题怎么想")
    return risk, lease


def test_decide_timeout_defaults_to_300ms():
    assert DECIDE_TIMEOUT_S == 0.3
    assert 0.2 <= DECIDE_TIMEOUT_S <= 0.5


def test_slow_decide_times_out_and_still_calls_send(live_api):
    _risk_obj, lease = _lease()
    calls = {"n": 0}

    def hang(_user, _ctx):
        time.sleep(0.8)
        return '{"decision":"clarify","question":"晚了"}'

    set_pocket_override(hang)

    def send():
        calls["n"] += 1
        return {"from": "site", "format": "sse"}

    started = time.perf_counter()
    outcome = wrap_model_call("这题怎么想", send, chat_lease=lease, platform_key=object(), decide_timeout_s=0.05)
    elapsed = time.perf_counter() - started
    assert calls["n"] == 1
    assert outcome.used_cloud is True
    assert outcome.response == {"from": "site", "format": "sse"}
    assert outcome.text == ""
    assert elapsed < 0.4


def test_fast_local_reply_skips_send(live_api):
    _risk_obj, lease = _lease()
    calls = {"n": 0}

    def send():
        calls["n"] += 1
        return {"from": "site"}

    set_pocket_override(lambda *_args: '{"decision":"clarify","question":"请补充要计算的式子。"}')
    clarify = wrap_model_call(
        "这题怎么想",
        send,
        chat_lease=lease,
        platform_key=object(),
        decide_timeout_s=DECIDE_TIMEOUT_S,
    )
    assert clarify.used_cloud is False
    assert clarify.text == "请补充要计算的式子。"
    assert calls["n"] == 0

    tool_risk, tool_lease = _lease(9)
    set_pocket_override(
        lambda *_args: (
            '{"decision":"call_tool","tool":"evaluate_expression",'
            '"arguments":{"expression":"8+9"},"present_directly":true}'
        )
    )
    tool = wrap_model_call(
        "请计算 8+9",
        send,
        chat_lease=tool_lease,
        platform_key=object(),
        decide_timeout_s=DECIDE_TIMEOUT_S,
    )
    assert tool.used_cloud is False
    assert "17" in tool.text
    assert calls["n"] == 0
    assert tool_risk.provider_calls == []


def test_decide_exception_falls_through_to_send(live_api, monkeypatch):
    _risk_obj, lease = _lease()
    calls = {"n": 0}

    def boom(*_args, **_kwargs):
        raise RuntimeError("decide failed")

    monkeypatch.setattr("geothink_phase1.pocket.runtime.decide", boom)

    def send():
        calls["n"] += 1
        return {"from": "site"}

    outcome = wrap_model_call("这题怎么想", send, chat_lease=lease, platform_key=object())
    assert calls["n"] == 1
    assert outcome.used_cloud is True
    assert outcome.response == {"from": "site"}
