"""生产端口必须调用网站 RiskControl 的方法，而不是内存 SQLite 适配。"""

from __future__ import annotations

import ast
import math
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from geothink_phase1.generate import set_generate_override
from geothink_phase1.graph import TutorSession
from geothink_phase1.pocket.decide import set_pocket_override
from geothink_phase1.site_port import (
    REQUESTED_MAX_TOKENS,
    SITE_DEFAULT_FEATURE,
    PocketPlatformKey,
    chat_feature,
    handle_student_message,
)

ROOT = Path(__file__).resolve().parents[1]
LIVE_ROOT = Path(__file__).resolve().parent / "live_risk_api"
HOUR = "过去一小时的公共 AI 用量已达上限，请稍后再试。画板与作答保存不受影响，也可在设置中使用个人 API Key。"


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


def _session(tmp_path) -> TutorSession:
    return TutorSession(verify_enabled=False, log_path=tmp_path / "site.jsonl")


def _ask(_role, _messages, version):
    return {
        "ok": True,
        "content": '{"动作":"追问","题目":"未确定","给学生的说明":"请继续。"}',
        "model": "sim",
        "prompt_version": version,
        "elapsed_ms": 1,
    }


def _risk():
    from backend.ai.risk_control import RiskControl, SiteStore

    return RiskControl(SiteStore())


def test_site_port_source_does_not_import_the_sqlite_adapter():
    source = (ROOT / "geothink_phase1" / "site_port.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    assert "sqlite3" not in imported
    assert "geothink_phase1.admission" not in imported
    assert not any(name.endswith("admission") for name in imported)
    assert "os.environ" not in source
    assert "SqliteStore" not in source


def test_importing_site_port_does_not_load_sqlite(tmp_path):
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


def test_feature_defaults_to_plain_until_teacher_name_is_passed():
    assert SITE_DEFAULT_FEATURE == "plain"
    assert chat_feature(teacher=False) == "plain"
    assert chat_feature(teacher=True) == "plain"
    assert chat_feature(teacher=True, teacher_feature="teacher") == "teacher"
    assert chat_feature(feature="diagnosis", teacher=True, teacher_feature="teacher") == "diagnosis"


def test_sqlite_risk_is_refused_before_pocket(monkeypatch, tmp_path):
    from geothink_phase1.admission import RiskControl, SqliteStore

    calls = {"decide": 0}
    set_pocket_override(lambda *_args: calls.__setitem__("decide", calls["decide"] + 1))
    risk = RiskControl(SqliteStore())
    try:
        with pytest.raises(RuntimeError, match="SQLite"):
            handle_student_message(
                _session(tmp_path),
                "请计算 1+1",
                risk=risk,
                user_id=3,
                role="student",
                client_ip="203.0.113.8",
            )
    finally:
        risk.store.close()
    assert calls["decide"] == 0


def test_rejection_returns_the_website_message_and_skips_pocket(live_api, monkeypatch, tmp_path):
    from backend.errors import APIError

    risk = _risk()
    risk.chat_error = APIError(429, HOUR)
    calls = {"decide": 0, "tool": 0}

    def decide(_user, _ctx):
        calls["decide"] += 1
        risk.events.append("decide")
        return '{"decision":"use_cloud","reason":"teach"}'

    set_pocket_override(decide)
    monkeypatch.setattr(sqlite3, "connect", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("sqlite")))
    state = handle_student_message(
        _session(tmp_path),
        "为什么乘两个比例？先给我一点提示。",
        risk=risk,
        user_id=9,
        role="student",
        client_ip="203.0.113.9",
    )
    assert state["api_error"] == HOUR
    assert state["admission_status"] == 429
    assert state["reply_text"] == ""
    assert calls == {"decide": 0, "tool": 0}
    assert risk.events == ["start_chat"]
    assert risk.provider_calls == []
    assert risk.reservations == 0


def test_logged_in_identity_is_passed_into_start_chat(live_api, tmp_path):
    from geothink_phase1.site_port import PocketPlatformKey as Key

    risk = _risk()
    set_pocket_override(
        lambda *_args: (
            '{"decision":"call_tool","tool":"evaluate_expression",'
            '"arguments":{"expression":"8+9"},"present_directly":true}'
        )
    )
    state = handle_student_message(
        _session(tmp_path),
        "请计算 8+9",
        risk=risk,
        user_id=42,
        role="teacher",
        client_ip="2001:db8::1",
        teacher=True,
        teacher_feature="teacher",
        step=3,
        platform_key=Key(),
    )
    assert "17" in (state.get("reply_text") or "")
    chat = risk.chat_calls[0]
    assert chat["identity"].user_id == 42
    assert chat["identity"].role == "teacher"
    assert chat["identity"].ip == "2001:db8::1"
    assert chat["feature"] == "teacher"
    assert chat["answer"] == "请计算 8+9"
    assert chat["step"] == 3
    assert chat["personal"] is False
    assert type(chat["key"]).__name__ == "PocketPlatformKey"
    assert risk.provider_calls == []
    assert risk.reservations == 0
    assert risk.opened_calls == []
    assert risk.settled_calls == []
    assert not any("ai_usage_calls" in sql for sql, _params in risk.store.statements)


def test_personal_provider_subclass_is_rejected(live_api, tmp_path):
    from backend.ai.personal import PersonalProvider

    class OllamaPilotProvider(PersonalProvider):
        pass

    risk = _risk()
    with pytest.raises(RuntimeError, match="OllamaPilotProvider"):
        handle_student_message(
            _session(tmp_path),
            "你好",
            risk=risk,
            user_id=1,
            role="student",
            client_ip="203.0.113.4",
            platform_key=OllamaPilotProvider("http://127.0.0.1:11435/v1", "geomath-v1", ""),
        )
    assert risk.chat_calls == []
    assert not isinstance(PocketPlatformKey(), PersonalProvider)
    assert not issubclass(PocketPlatformKey, PersonalProvider)


def test_use_cloud_calls_live_start_provider_after_the_real_prompt(live_api, monkeypatch, tmp_path):
    monkeypatch.setenv("GEOTHINK_PRICE_MISS_MICRO", "999")
    monkeypatch.setenv("GEOTHINK_PRICE_OUTPUT_MICRO", "999")
    monkeypatch.setattr(sqlite3, "connect", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("sqlite")))
    from backend.ai import usage

    usage.CALLS.clear()
    risk = _risk()
    text = "为什么乘两个比例？先给我一点提示。"
    generated = {"n": 0}

    def decide(_user, _ctx):
        risk.events.append("decide")
        return '{"decision":"use_cloud","reason":"teach"}'

    def generate_override(role, messages, version):
        from geothink_phase1.generate import _provider_wire

        generated["n"] += 1
        risk.events.append("generate")
        wire = _provider_wire.get()
        risk.events.append(("wire", None if wire is None else wire.get("max_tokens")))
        assert wire is not None
        assert text in messages[-1]["content"]
        return _ask(role, messages, version)

    set_pocket_override(decide)
    set_generate_override(generate_override)
    state = handle_student_message(
        _session(tmp_path),
        text,
        risk=risk,
        user_id=11,
        role="student",
        client_ip="203.0.113.10",
        thinking=False,
    )
    assert state.get("api_error") in (None, "")
    assert generated["n"] >= 1
    assert risk.events.index("start_chat") < risk.events.index("decide") < risk.events.index("start_provider")
    assert risk.events.index("start_provider") < risk.events.index("generate")
    assert len(risk.provider_calls) == generated["n"]
    call = risk.provider_calls[0]
    assert call["body"]["max_tokens"] == REQUESTED_MAX_TOKENS
    assert call["body"]["model"] != "pending"
    assert call["metadata"]["model"] != "pending"
    assert call["metadata"]["system_chars"] + call["metadata"]["context_chars"] > 0
    assert text in call["body"]["messages"][-1]["content"]
    assert call["wire"]["max_tokens"] == 1800
    assert "enable_thinking" not in call["wire"]
    assert call["lease"].kind == "platform"
    assert call["identity"].user_id == 11
    assert call["identity"].role == "student"
    assert call["identity"].ip == "203.0.113.10"
    assert call["feature"] == "plain"
    assert usage.CALLS
    assert usage.CALLS[0]["rate"]["miss"] == 3
    assert usage.CALLS[0]["rate"]["output"] == 5
    incoming = (
        call["metadata"]["system_chars"] + call["metadata"]["history_chars"] + call["metadata"]["context_chars"]
    )
    assert call["lease"].cost == math.ceil(incoming * 3 + 1800 * 5)
    assert risk.reservations == generated["n"]
    assert len(risk.opened_calls) == generated["n"]
    assert len(risk.settled_calls) == generated["n"]
    assert len(risk.applied) == generated["n"]
    sql = " ".join(item[0] for item in risk.store.statements)
    assert "ai_usage_calls" in sql
    assert "ai_risk_calls" in sql
    assert "sqlite" not in sql.lower()


def test_thinking_cap_and_teacher_role_come_from_live_start_provider(live_api, tmp_path):
    risk = _risk()
    set_pocket_override(lambda *_args: '{"decision":"use_cloud","reason":"teach"}')
    set_generate_override(_ask)
    text = "为什么乘两个比例？先给我一点提示。"
    handle_student_message(
        _session(tmp_path),
        text,
        risk=risk,
        user_id=13,
        role="student",
        client_ip="198.51.100.7",
        thinking=True,
    )
    assert risk.provider_calls[0]["wire"]["max_tokens"] == 3500
    assert risk.provider_calls[0]["wire"]["enable_thinking"] is True
    assert risk.provider_calls[0]["identity"].role == "student"

    teacher = _risk()
    handle_student_message(
        _session(tmp_path),
        text,
        risk=teacher,
        user_id=14,
        role="teacher",
        client_ip="198.51.100.8",
        thinking=False,
    )
    assert teacher.provider_calls[0]["body"]["max_tokens"] == REQUESTED_MAX_TOKENS
    assert teacher.provider_calls[0]["wire"]["max_tokens"] == REQUESTED_MAX_TOKENS
    assert teacher.provider_calls[0]["identity"].role == "teacher"
    assert teacher.provider_calls[0]["identity"].ip == "198.51.100.8"


def test_provider_rejection_does_not_call_the_model(live_api, tmp_path):
    from backend.errors import APIError

    risk = _risk()
    risk.provider_error = APIError(429, HOUR)
    generated = {"n": 0}
    set_pocket_override(lambda *_args: '{"decision":"use_cloud","reason":"teach"}')

    def generate_override(*_args, **_kwargs):
        generated["n"] += 1
        return _ask(*_args)

    set_generate_override(generate_override)
    state = handle_student_message(
        _session(tmp_path),
        "为什么乘两个比例？先给我一点提示。",
        risk=risk,
        user_id=15,
        role="student",
        client_ip="203.0.113.15",
    )
    assert generated["n"] == 0
    assert state["api_error"] == HOUR
    assert risk.reservations == 0
    assert risk.events.count("start_provider") == 1
