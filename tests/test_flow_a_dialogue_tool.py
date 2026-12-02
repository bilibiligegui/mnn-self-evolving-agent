"""Flow A 从 TutorSession.run_turn 进入。

本文件：Pocket 决策和云端修补是假的；g++ 和沙箱是真的。
不直接调用 generate_function 来证明断点已接上。
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

from geothink_phase1.generate import set_generate_override
from geothink_phase1.graph import TutorSession
from geothink_phase1.pocket.background import join_background
from geothink_phase1.pocket.codegen import generate_function as real_generate_function
from geothink_phase1.pocket.decide import set_pocket_override
from geothink_phase1.pocket.demand import load_family
from geothink_phase1.pocket.events import SAMPLE_ADDED, TOOL_REPAIRED, events_named
from geothink_phase1.pocket.tools import find_tool, reset_extra_tools


_FIXED = (
    "#include <cmath>\n"
    "double hypotenuse(double a, double b){ return std::sqrt(a * a + b * b); }\n"
)
_WRONG = "double hypotenuse(double a, double b){ return a + b; }\n"


def _teaching_or_repair(role, messages, ver, counter):
    blob = "\n".join((item.get("content") or "") for item in messages)
    counter["cloud"] += 1
    if "当前代码" in blob or "逻辑错误" in blob or "编译失败" in blob:
        return {
            "ok": True,
            "content": '{"code":' + __import__("json").dumps(_FIXED) + "}",
            "error": None,
            "model": "mock-cloud",
            "prompt_version": ver,
            "elapsed_ms": 1,
        }
    return {
        "ok": True,
        "content": '{"动作":"追问","题目":"未确定","给学生的说明":"这题我们先走原来的讲解。"}',
        "error": None,
        "model": "mock-cloud",
        "prompt_version": ver,
        "elapsed_ms": 1,
    }


def _install_codegen_counter(monkeypatch):
    import geothink_phase1.pocket.codegen as codegen

    calls = {"n": 0}

    def _wrapped(spec, **kwargs):
        calls["n"] += 1
        return real_generate_function(spec, **kwargs)

    monkeypatch.setattr(codegen, "generate_function", _wrapped)
    return calls


def _pocket_use_cloud_until_tool(user, ctx):
    if user == "__codegen__":
        if (ctx or {}).get("repair_note"):
            return '{"code":' + __import__("json").dumps(_FIXED) + "}"
        return '{"code":' + __import__("json").dumps(_WRONG) + "}"
    if find_tool("hypotenuse") is not None:
        import re

        nums = re.findall(r"\d+(?:\.\d+)?", user or "")
        first = nums[0] if nums else "3"
        second = nums[1] if len(nums) > 1 else "4"
        return (
            '{"decision":"call_tool","tool":"hypotenuse","arguments":{"a":'
            + first
            + ',"b":'
            + second
            + '},"present_directly":true}'
        )
    return '{"decision":"use_cloud","reason":"no_hypotenuse_tool"}'


def _pocket_unknown_tool(user, ctx):
    if user == "__codegen__":
        return _pocket_use_cloud_until_tool(user, ctx)
    if find_tool("hypotenuse") is not None:
        return _pocket_use_cloud_until_tool(user, ctx)
    import re

    nums = re.findall(r"\d+(?:\.\d+)?", user or "")
    first = nums[0] if len(nums) > 0 else "3"
    second = nums[1] if len(nums) > 1 else "4"
    return (
        '{"decision":"call_tool","tool":"hypotenuse","arguments":{"a":'
        + first
        + ',"b":'
        + second
        + '}}'
    )


def test_repeated_cloud_demand_builds_one_tool_and_survives_restart(tmp_path, monkeypatch):
    calls = _install_codegen_counter(monkeypatch)
    cloud = {"cloud": 0}
    set_pocket_override(_pocket_use_cloud_until_tool)
    set_generate_override(lambda role, messages, ver: _teaching_or_repair(role, messages, ver, cloud))
    session = TutorSession(verify_enabled=False, thread_id="flow-a", log_path=tmp_path / "runs.jsonl")

    started = time.perf_counter()
    first = session.run_turn("直角三角形的两条直角边分别是 3 和 4，斜边是多少？")
    assert time.perf_counter() - started < 5
    assert first.get("selected_action") == "追问"
    join_background(5)
    assert find_tool("hypotenuse") is None
    assert calls["n"] == 0

    second = session.run_turn("已知直角边 5 与 12，请算出斜边长度。")
    assert second.get("selected_action") == "追问"
    join_background(60)
    assert calls["n"] == 1
    assert find_tool("hypotenuse") is not None
    family = load_family("hypotenuse")
    assert family is not None
    assert family["count"] >= 2
    assert family["status"] == "accepted"
    assert "计算工具" in family["why_existing_insufficient"]
    assert events_named(TOOL_REPAIRED)
    assert events_named(SAMPLE_ADDED)
    sample_events = events_named(SAMPLE_ADDED)
    assert any(item.get("kind") == "function_fix" for item in sample_events)

    before = cloud["cloud"]
    third = session.run_turn("直角边 6 和 8，斜边是多少？")
    assert third.get("cloud_calls_this_turn") == 0
    assert cloud["cloud"] == before
    reply = third.get("reply_text") or ""
    assert "10" in reply
    assert "14" not in reply
    assert calls["n"] == 1

    reset_extra_tools()
    assert find_tool("hypotenuse") is None
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    script = textwrap.dedent(
        """
        from geothink_phase1.pocket.settings import set_pocket_test_isolation
        set_pocket_test_isolation(True)
        from geothink_phase1.generate import set_generate_override
        from geothink_phase1.graph import TutorSession
        from geothink_phase1.pocket.decide import set_pocket_override
        from geothink_phase1.pocket.tools import find_tool

        set_pocket_override(lambda user, ctx: (
            '{"decision":"call_tool","tool":"hypotenuse","arguments":{"a":9,"b":12},"present_directly":true}'
        ))
        set_generate_override(lambda role, messages, ver: {
            "ok": True, "content": "{}", "error": None, "model": "x",
            "prompt_version": ver, "elapsed_ms": 1,
        })
        session = TutorSession(verify_enabled=False, thread_id="restart", log_path="/tmp/flow-a-restart.jsonl")
        state = session.run_turn("直角边 9 和 12 的斜边长度")
        tool = find_tool("hypotenuse")
        print("REPLY", state.get("reply_text"))
        print("CLOUD", state.get("cloud_calls_this_turn"))
        print("HANDLER", None if tool is None else tool.handler(a=3, b=4))
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(Path(__file__).resolve().parents[1]),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "REPLY" in proc.stdout and "15" in proc.stdout
    assert "CLOUD 0" in proc.stdout
    assert "HANDLER 5" in proc.stdout
    assert calls["n"] == 1


def test_explicit_unknown_tool_is_the_other_entry_and_generates_once(tmp_path, monkeypatch):
    calls = _install_codegen_counter(monkeypatch)
    set_pocket_override(_pocket_unknown_tool)
    set_generate_override(
        lambda role, messages, ver: _teaching_or_repair(role, messages, ver, {"cloud": 0})
    )
    session = TutorSession(verify_enabled=False, thread_id="flow-a-tool", log_path=tmp_path / "runs.jsonl")
    session.run_turn("帮我算直角边 3 和 4 的斜边")
    join_background(5)
    session.run_turn("再算一次直角边 8 和 15 的斜边")
    join_background(60)
    assert calls["n"] == 1
    state = session.run_turn("直角边 6 和 8 的斜边")
    assert state.get("cloud_calls_this_turn") == 0
    assert "10" in (state.get("reply_text") or "")
    assert calls["n"] == 1


def test_teaching_and_ambiguous_demands_stay_on_the_cloud_path(tmp_path, monkeypatch):
    calls = _install_codegen_counter(monkeypatch)
    set_pocket_override(lambda user, ctx: '{"decision":"use_cloud","reason":"teaching"}')
    set_generate_override(
        lambda role, messages, ver: {
            "ok": True,
            "content": '{"动作":"追问","题目":"未确定","给学生的说明":"我们按证明来讲。"}',
            "error": None,
            "model": "mock-cloud",
            "prompt_version": ver,
            "elapsed_ms": 1,
        }
    )
    session = TutorSession(verify_enabled=False, thread_id="teach", log_path=tmp_path / "runs.jsonl")
    first = session.run_turn("请证明勾股定理，并说明为什么斜边最长。")
    second = session.run_turn("再讲一遍这个证明的思路，不要替我算出一个数。")
    join_background(5)
    assert first.get("selected_action") == "追问"
    assert second.get("selected_action") == "追问"
    assert find_tool("hypotenuse") is None
    assert calls["n"] == 0

    session.run_turn("直角边 3 和 4，斜边应该是 7。")
    session.run_turn("直角边 6 和 8，斜边应该是 20。")
    join_background(5)
    family = load_family("hypotenuse")
    assert family is not None
    assert family["status"] == "ambiguous"
    assert "oracle" in family["reason"]
    assert find_tool("hypotenuse") is None
    assert calls["n"] == 0


def test_generation_waits_when_isolation_is_unavailable(tmp_path, monkeypatch):
    import geothink_phase1.pocket.sandbox as sandbox

    monkeypatch.setattr(sandbox, "isolation_available", lambda: False)

    def _boom(*_args, **_kwargs):
        raise AssertionError("candidate code must not be generated without isolation")

    monkeypatch.setattr("geothink_phase1.pocket.codegen.generate_function", _boom)
    set_pocket_override(lambda user, ctx: '{"decision":"use_cloud","reason":"missing"}')
    set_generate_override(
        lambda role, messages, ver: {
            "ok": True,
            "content": '{"动作":"追问","题目":"未确定","给学生的说明":"先讲。"}',
            "error": None,
            "model": "mock-cloud",
            "prompt_version": ver,
            "elapsed_ms": 1,
        }
    )
    session = TutorSession(verify_enabled=False, thread_id="iso", log_path=tmp_path / "runs.jsonl")
    session.run_turn("直角边 3 和 4，斜边是多少？")
    join_background(5)
    session.run_turn("直角边 5 和 12，斜边有多长？")
    join_background(5)
    family = load_family("hypotenuse")
    assert family is not None
    assert family["status"] == "pending_isolation"
    assert find_tool("hypotenuse") is None


def test_concurrent_demand_generates_only_once(monkeypatch):
    import threading

    from geothink_phase1.pocket.codegen import CodegenResult
    from geothink_phase1.pocket.demand import record_missing_tool, run_production_for_key

    calls = {"n": 0}

    def _once(spec, **_kwargs):
        calls["n"] += 1
        time.sleep(0.3)
        return CodegenResult(status="failed", name=spec.name, reason="stopped_for_test")

    monkeypatch.setattr("geothink_phase1.pocket.codegen.generate_function", _once)
    record_missing_tool("hypotenuse", "直角边 3 和 4，斜边是多少？", arguments={"a": 3, "b": 4})
    record_missing_tool("hypotenuse", "直角边 5 和 12，斜边有多长？", arguments={"a": 5, "b": 12})
    threads = [
        threading.Thread(target=run_production_for_key, args=("hypotenuse",)),
        threading.Thread(target=run_production_for_key, args=("hypotenuse",)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    assert calls["n"] == 1
