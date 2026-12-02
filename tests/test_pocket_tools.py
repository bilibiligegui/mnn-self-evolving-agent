from __future__ import annotations

from geothink_phase1.generate import set_generate_override
from geothink_phase1.graph import TutorSession
from geothink_phase1.pocket.decide import set_pocket_override
from geothink_phase1.pocket.runtime import try_handle_user_message
from geothink_phase1.pocket.settings import real_weights_loaded
from geothink_phase1.pocket.tools import find_tool


def _tool_backend(user_text, context):
    text = user_text or ""
    if text.strip() in {"帮我算一下", "计算"}:
        return '{"decision":"clarify","question":"请给出要计算的表达式。","missing":["expression"]}'
    if "INVALID" in text:
        return "这不是 JSON"
    if "175*6/35" in text or "175 × 6／35" in text:
        return '{"decision":"call_tool","tool":"evaluate_expression","arguments":{"expression":"175*6/35"},"present_directly":true}'
    if "未知工具" in text:
        return '{"decision":"call_tool","tool":"no_such_tool","arguments":{}}'
    return '{"decision":"use_cloud","reason":"not_a_calc"}'


def test_fake_backend_does_not_mark_real_weights_loaded():
    set_pocket_override(_tool_backend)
    assert real_weights_loaded() is False


def test_calc_tools_are_registered():
    assert find_tool("evaluate_expression") is not None
    assert find_tool("run_calculations") is not None
    assert find_tool("calc_tool") is not None


def test_local_tool_call_returns_result_without_cloud():
    set_pocket_override(_tool_backend)
    cloud = {"n": 0}

    def _cloud(role, messages, ver):
        cloud["n"] += 1
        return {"ok": True, "content": "{}", "error": None, "model": "x", "prompt_version": ver, "elapsed_ms": 1}

    set_generate_override(_cloud)
    state = try_handle_user_message("请计算 175*6/35")
    assert state is not None
    assert "30" in (state.get("reply_text") or "")
    assert state.get("selected_action") is None
    assert cloud["n"] == 0


def test_clarify_when_expression_missing():
    set_pocket_override(_tool_backend)
    state = try_handle_user_message("帮我算一下")
    assert state is not None
    assert "表达式" in (state.get("reply_text") or "")
    assert state.get("selected_action") is None


def test_invalid_pocket_output_falls_back_to_cloud_path():
    set_pocket_override(_tool_backend)
    state = try_handle_user_message("INVALID 请计算 1+1")
    assert state is None


def test_unknown_tool_falls_back_to_cloud_path():
    set_pocket_override(_tool_backend)
    state = try_handle_user_message("请用未知工具")
    assert state is None


def test_session_short_circuit_does_not_call_select_action(tmp_path):
    set_pocket_override(_tool_backend)
    set_generate_override(
        lambda role, messages, ver: (_ for _ in ()).throw(RuntimeError("cloud should not run"))
    )
    session = TutorSession(verify_enabled=False, thread_id="pocket-calc", log_path=tmp_path / "runs.jsonl")
    state = session.run_turn("请计算 175*6/35")
    assert "30" in (state.get("reply_text") or "")
    assert state.get("selected_action") is None
    # 下一轮教学请求应能带着可见历史进入图；此处只确认短路径写入了学生和老师消息
    visible = state.get("visible_messages") or []
    assert any(m.get("role") == "student" and "175" in (m.get("content") or "") for m in visible)
    assert any(m.get("role") == "tutor" and "30" in (m.get("content") or "") for m in visible)


def test_use_cloud_does_not_override_select_action(tmp_path):
    """Pocket 决定 use_cloud 时，仍走教学图的 select_action，不由 Pocket 选教学动作。"""
    set_pocket_override(_tool_backend)
    calls = []

    def _scripted(role, messages, ver):
        calls.append(ver)
        if ver == "v1" or "select_action" in ver or True:
            return {
                "ok": True,
                "content": '{"动作":"追问","题目":"未确定","给学生的说明":"请把完整题目再说一遍。"}',
                "error": None,
                "model": "sim",
                "prompt_version": ver,
                "elapsed_ms": 1,
            }

    set_generate_override(_scripted)
    session = TutorSession(verify_enabled=False, thread_id="pocket-teach", log_path=tmp_path / "runs.jsonl")
    state = session.run_turn("为什么乘两个比例？先给我一点提示。")
    assert state.get("selected_action") == "追问" or "题目" in (state.get("reply_text") or "")
    assert calls, "use_cloud 时应进入云端 generate / select_action 路径"


def test_parse_decision_repairs_truncated_json():
    from geothink_phase1.pocket.decide import parse_decision

    raw = '{"decision":"call_tool","tool":"evaluate_expression","arguments":{"expression":"175*6/35"}'
    decision = parse_decision(raw)
    assert decision.parse_ok is True
    assert decision.kind == "call_tool"
    assert decision.tool == "evaluate_expression"
    assert decision.arguments.get("expression") == "175*6/35"


def test_legal_use_cloud_with_arithmetic_returns_none():
    """合法 use_cloud 即使用户话里带四则式，也必须退回教学图，不得改成本地计算。"""
    set_pocket_override(lambda user, ctx: '{"decision":"use_cloud"}')
    state = try_handle_user_message("INVALID_POCKET 计算 1+1")
    assert state is None


def test_call_tool_missing_expression_can_be_filled():
    set_pocket_override(
        lambda user, ctx: '{"decision":"call_tool","tool":"evaluate_expression","arguments":{}}'
    )
    state = try_handle_user_message("请计算 175*6/35")
    assert state is not None
    assert "30" in (state.get("reply_text") or "")
    assert state.get("selected_action") is None
