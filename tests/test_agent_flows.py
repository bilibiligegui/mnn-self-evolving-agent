"""在线 / 后台两条流程。默认不下载真实权重，也不把候选 C++ 载入本进程。"""

from __future__ import annotations

import time
from threading import Event

from geothink_phase1.generate import set_generate_override
from geothink_phase1.pocket.background import (
    consider_ship,
    detach_background_review,
    enqueue_job,
    join_background,
    reset_background,
    run_background_review,
)
from geothink_phase1.pocket.codegen import FunctionSpec
from geothink_phase1.pocket.compress import history_text_for_cloud, reset_summary_store
from geothink_phase1.pocket.decide import set_pocket_override
from geothink_phase1.pocket.runtime import try_handle_user_message
from geothink_phase1.pocket.tools import ToolSpec, find_tool, register_tool, reset_extra_tools


class _Outcome:
    def __init__(self, status: str, name: str, reason: str = ""):
        self.status = status
        self.name = name
        self.reason = reason


def test_direct_local_answer_makes_zero_cloud_calls():
    set_pocket_override(
        lambda user, ctx: (
            '{"decision":"call_tool","tool":"evaluate_expression",'
            '"arguments":{"expression":"175*6/35"},"present_directly":true}'
        )
    )
    cloud = {"n": 0}

    def _cloud(role, messages, ver):
        cloud["n"] += 1
        return {"ok": True, "content": "不应调用", "model": "x", "prompt_version": ver, "elapsed_ms": 1}

    set_generate_override(_cloud)
    state = try_handle_user_message("请计算 175*6/35")
    assert state is not None
    assert state.get("cloud_calls_this_turn") == 0
    assert cloud["n"] == 0
    assert "30" in (state.get("reply_text") or "")
    assert state.get("selected_action") is None


def test_missing_parameter_asks_and_does_not_execute():
    set_pocket_override(
        lambda user, ctx: '{"decision":"call_tool","tool":"evaluate_expression","arguments":{}}'
    )
    state = try_handle_user_message("帮我算一下这个")
    assert state is not None
    assert state.get("cloud_calls_this_turn") == 0
    assert "参数" in (state.get("reply_text") or "") or "表达式" in (state.get("reply_text") or "")
    assert state.get("selected_action") is None


def test_unknown_or_forbidden_tool_does_not_pretend_it_ran():
    calls = {"n": 0}

    def _handler(**_kwargs):
        calls["n"] += 1
        return {"wiped": True}

    register_tool(
        ToolSpec(
            name="wipe_board",
            description="有副作用，需要确认",
            handler=_handler,
            parameters={"target": {"type": "string", "required": True}},
            requires_confirmation=True,
            present_directly=True,
        )
    )
    try:
        set_pocket_override(
            lambda user, ctx: '{"decision":"call_tool","tool":"wipe_board","arguments":{"target":"all"}}'
        )
        state = try_handle_user_message("请清掉黑板", confirmed=False)
        assert state is None
        assert calls["n"] == 0

        set_pocket_override(
            lambda user, ctx: '{"decision":"call_tool","tool":"no_such_tool","arguments":{}}'
        )
        assert try_handle_user_message("用一个没有的工具") is None
        assert calls["n"] == 0
    finally:
        reset_extra_tools()


def test_explanation_cloud_request_includes_tool_result_and_keeps_originals(monkeypatch):
    set_pocket_override(
        lambda user, ctx: (
            '{"decision":"call_tool","tool":"evaluate_expression",'
            '"arguments":{"expression":"1+1"},"present_directly":false}'
        )
    )
    seen = {}

    def _cloud(role, messages, ver):
        seen["messages"] = messages
        return {
            "ok": True,
            "content": '{"给学生的说明":"结果是 2"}',
            "model": "x",
            "prompt_version": ver,
            "elapsed_ms": 1,
        }

    set_generate_override(_cloud)
    prior = {
        "visible_messages": [
            {"role": "student", "content": "边长其实是 12 cm"},
            {"role": "tutor", "content": "记下了"},
        ]
    }
    original = [dict(item) for item in prior["visible_messages"]]
    state = try_handle_user_message("请计算 1+1", prior_state=prior)
    assert state is not None
    assert state.get("cloud_calls_this_turn") == 1
    blob = "\n".join(item.get("content") or "" for item in seen["messages"])
    assert "1+1" in blob or "2" in blob
    assert prior["visible_messages"] == original


def test_summary_is_reused_and_originals_stay(monkeypatch):
    reset_summary_store()
    monkeypatch.setenv("GEOTHINK_POCKET_COMPRESS", "1")
    monkeypatch.setenv("GEOTHINK_POCKET_COMPRESS_TOKENS", "40")
    monkeypatch.setenv("GEOTHINK_POCKET_KEEP_TURNS", "1")
    calls = {"n": 0}

    def _backend(user_text, context):
        if user_text == "__compress__":
            calls["n"] += 1
            return (
                '{"user_goal":"求面积","confirmed_facts":[{"text":"边长为 12 cm","source":"m1"}],'
                '"user_corrections":[],"constraints":[],"open_items":[],"guesses":[]}'
            )
        return '{"decision":"use_cloud"}'

    set_pocket_override(_backend)
    messages = []
    for i in range(6):
        messages.append({"role": "student", "content": f"背景{i}" + ("很长，" * 20)})
        messages.append({"role": "tutor", "content": "记下了"})
    messages.append({"role": "student", "content": "边长其实是 12 cm"})
    snapshot = [dict(item) for item in messages]
    first = history_text_for_cloud(messages, thread_id="reuse")
    second = history_text_for_cloud(messages, thread_id="reuse")
    assert first == second
    assert calls["n"] == 1
    assert "12" in second
    assert messages == snapshot


def test_background_does_not_block_the_online_return():
    reset_background()
    started = Event()
    release = Event()

    def _slow() -> None:
        started.set()
        release.wait(2)

    enqueue_job(_slow)
    began = time.perf_counter()
    assert detach_background_review({"student_message": "在线已经可以回复"}) is True
    elapsed = time.perf_counter() - began
    assert elapsed < 0.4
    assert started.wait(1)
    release.set()
    join_background(timeout=2)


def test_register_only_after_isolated_pass_and_holdout_gates_shipping(tmp_path):
    spec = FunctionSpec(name="area_of_square", return_type="double", params=[("side", "double")], description="面积")
    registered: list[str] = []

    def _register(item, outcome):
        assert outcome.status == "accepted"
        registered.append(item.name)
        register_tool(
            ToolSpec(
                name=item.name,
                description=item.description,
                handler=lambda **_k: 0,
                parameters={"side": {"type": "string", "required": True}},
            )
        )

    failed = run_background_review(
        [
            {"kind": "missing_tool", "tool": "area_of_square", "spec": spec, "register": _register},
            {"kind": "missing_tool", "tool": "area_of_square", "spec": spec},
        ],
        codegen=lambda item: _Outcome("failed", item.name, "logic_failed_exhausted"),
        held_out={"held_out": True, "before": 0.4, "after": 0.9},
    )
    assert failed["registered"] == []
    assert failed["kept_failures"]
    assert find_tool("area_of_square") is None
    assert failed["shipped"] is True

    passed = run_background_review(
        [
            {"kind": "missing_tool", "tool": "area_of_square", "spec": spec, "register": _register},
            {"kind": "missing_tool", "tool": "area_of_square", "spec": spec},
            {
                "kind": "correction",
                "quote": "边长其实是 12 cm",
                "original": "学生说：边长其实是 12 cm",
                "sample_path": tmp_path / "samples.jsonl",
            },
            {
                "kind": "correction",
                "quote": "边长是 99 cm",
                "original": "学生说：边长其实是 12 cm",
                "sample_path": tmp_path / "samples.jsonl",
            },
        ],
        codegen=lambda item: _Outcome("accepted", item.name),
        held_out={"held_out": False, "before": 0.1, "after": 0.9},
        originals="学生说：边长其实是 12 cm",
    )
    assert passed["registered"] == ["area_of_square"]
    assert find_tool("area_of_square") is not None
    assert "边长其实是 12 cm" in passed["verified"]
    assert "边长是 99 cm" in passed["rejected_corrections"]
    assert passed["shipped"] is False
    assert passed["ship_reason"] == "keep_current"
    assert consider_ship(None)["shipped"] is False
    reset_extra_tools()
