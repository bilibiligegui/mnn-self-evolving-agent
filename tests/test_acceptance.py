from __future__ import annotations

import json
import re

from geothink_phase1.config import (
    GOLD_FIRST_HINT_STEP,
    GOLD_FULL_UTTERANCE,
    GOLD_HINT_UTTERANCE,
    GOLD_PROBLEM_TEXT,
)
from geothink_phase1.generate import set_generate_override
from geothink_phase1.graph import get_node_visits, TutorSession
from geothink_phase1.policy import detect_binding_errors

from scripted_backend import HINT_DRAFT, ScriptedBackend


def _run(tmp_path, message: str, *, verify: bool = True, backend: ScriptedBackend | None = None):
    backend = backend or ScriptedBackend()
    set_generate_override(backend)
    session = TutorSession(verify_enabled=verify, thread_id="accept", log_path=tmp_path / "geothink_runs.jsonl")
    state = session.run_turn(message)
    return state, backend


def test_gold_hint_utterance(tmp_path):
    state, _ = _run(tmp_path, GOLD_HINT_UTTERANCE, verify=True)
    assert state["selected_action"] == "下一步提示"
    assert state["api_error"] is None
    reply = state["reply_text"]
    assert "ADC" in reply and "ABC" in reply
    for token in ("2/5", "3/7", "6/35"):
        assert token not in reply
    assert not re.search(r"(?<![\d.])30(?![\d.])", reply)
    assert state["last_taught_step"] == GOLD_FIRST_HINT_STEP
    visible = state["visible_messages"]
    assert visible[-1]["role"] == "tutor"
    assert visible[-1]["content"] == reply


def test_gold_full_utterance(tmp_path):
    state, _ = _run(tmp_path, GOLD_FULL_UTTERANCE, verify=True)
    assert state["selected_action"] == "完整解答"
    reply = state["reply_text"]
    # 三组正确绑定与面积 30
    compact = reply.replace(" ", "")
    assert "2/5" in compact and "ADC" in compact and "ABC" in compact
    assert "3/7" in compact and "ADE" in compact and "ADC" in compact
    assert "6/35" in compact
    assert re.search(r"(?<![\d.])30(?![\d.])", reply)
    assert not detect_binding_errors(reply)


def test_unspecified_depth_must_choose_hint(tmp_path):
    message = GOLD_PROBLEM_TEXT + "求 △ADE 的面积。"
    backend = ScriptedBackend()
    backend.force_full_when_unspecified = True
    state, _ = _run(tmp_path, message, verify=True, backend=backend)
    assert state["selected_action"] == "下一步提示"
    reply = state["reply_text"]
    for token in ("2/5", "3/7", "6/35"):
        assert token not in reply
    assert not re.search(r"(?<![\d.])30(?![\d.])", reply)


def test_please_prove_fully_goes_to_full_solution(tmp_path):
    state, _ = _run(tmp_path, "请完整证明这道题。", verify=True)
    # 题目由会话尚空且非黄金详解话术时，可能需要已有题面；
    # 脚本后端会把「请完整证明」判为完整解答并填入黄金题。
    assert state["selected_action"] == "完整解答"
    assert "30" in state["reply_text"]


def test_run_log_contains_model_version_and_timing(tmp_path):
    state, _ = _run(tmp_path, GOLD_HINT_UTTERANCE, verify=True)
    log_path = tmp_path / "geothink_runs.jsonl"
    assert log_path.exists()
    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert rows
    row = rows[-1]
    assert row["verify_enabled"] is True
    assert row["selected_action"] == "下一步提示"
    assert "rework_count" in row
    assert row["calls"]
    for call in row["calls"]:
        assert call["prompt_version"] == "v1"
        assert "elapsed_ms" in call
        assert call.get("model")
    assert "total_elapsed_ms" in row
    # 轨迹不进可见历史
    visible = "\n".join(m["content"] for m in state["visible_messages"])
    assert "elapsed_ms" not in visible
    assert "prompt_version" not in visible


def test_no_verify_zero_verify_visits_on_gold_hint(tmp_path):
    state, backend = _run(tmp_path, GOLD_HINT_UTTERANCE, verify=False)
    assert "verify" not in get_node_visits()
    assert state["rework_count"] == 0
    assert all(c["kind"] != "verify" for c in backend.calls)
    assert state["reply_text"]
