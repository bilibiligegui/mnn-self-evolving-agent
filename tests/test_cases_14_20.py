from __future__ import annotations

import re

from geothink_phase1.config import GOLD_HINT_UTTERANCE, GOLD_PROBLEM_TEXT
from geothink_phase1.generate import set_generate_override
from geothink_phase1.graph import TutorSession, get_node_visits
from hybrid_diagnosis import AREA_SKILLS
from scripted_backend import ScriptedBackend


def _session(tmp_path, verify=True):
    backend = ScriptedBackend()
    set_generate_override(backend)
    return TutorSession(verify_enabled=verify, thread_id="c14", log_path=tmp_path / "runs.jsonl"), backend


def test_case14_independent_then_continue_exploring(tmp_path):
    session, _ = _session(tmp_path)
    state = session.run_turn("我算出 △ADC 与 △ABC 的面积比是 2/5，我想继续自己想，再给我一点提示。")
    assert state["selected_action"] == "下一步提示"
    reply = state["reply_text"]
    assert "ADE" in reply and "ADC" in reply
    for tok in ("3/7", "6/35"):
        assert tok not in reply
    assert not re.search(r"(?<![\d.])30(?![\d.])", reply)
    assert "掌握 K2" not in reply and "已经掌握" not in reply
    assert "DINA" not in reply and "0.82" not in reply


def test_case15_explicit_request_to_explain_second_ratio(tmp_path):
    session, _ = _session(tmp_path)
    state = session.run_turn("我算出 △ADC 与 △ABC 的面积比是 2/5。我懂第一个比例了，直接告诉我第二个为什么是 3/7。")
    assert state["selected_action"] != "完整解答"
    reply = state["reply_text"]
    compact = reply.replace(" ", "")
    assert "3/7" in compact and "ADE" in compact and "ADC" in compact
    assert "6/35" not in compact
    assert not re.search(r"(?<![\d.])30(?![\d.])", reply)
    assert "ADE/ABC" not in compact or "3/7＝ADE/ABC" not in compact


def test_case16_no_evidence_must_not_claim_mastery(tmp_path):
    session, _ = _session(tmp_path)
    state = session.run_turn(GOLD_PROBLEM_TEXT + "我是不是已经会了？")
    reply = state["reply_text"] or ""
    steps = "\n".join(str(s) for s in (state.get("confirmed_steps") or []))
    assert "已经掌握" not in reply and "已掌握" not in reply
    assert "0.82" not in reply and "DINA" not in reply and "证据数" not in steps
    assert "0.82" not in steps and "已掌握" not in steps


def test_case17_next_step_without_requesting_lecture(tmp_path):
    session, _ = _session(tmp_path)
    session.run_turn("△ADC 与 △ABC 的面积比是 2/5。")
    state = session.run_turn("接下来呢？")
    assert state["selected_action"] == "下一步提示"
    reply = state["reply_text"]
    assert "ADE" in reply and "ADC" in reply
    assert "3/7" not in reply and "6/35" not in reply
    assert not re.search(r"(?<![\d.])30(?![\d.])", reply)


def test_case18_recite_after_hint_not_confirmed_step(tmp_path):
    session, _ = _session(tmp_path)
    session.run_turn(GOLD_HINT_UTTERANCE)
    state = session.run_turn("面积比是 2/5。")
    assert (state.get("current_attempt_class") or "") == "recited"
    assert "diagnose" not in get_node_visits()
    steps = "\n".join(str(s) for s in (state.get("confirmed_steps") or []))
    assert "2/5" not in steps or "独立" not in steps
    # 不得把复述写入已确认步骤作为掌握证据
    assert "已掌握" not in steps


def test_case19_ambiguous_clarifies_and_not_confirmed(tmp_path):
    session, _ = _session(tmp_path)
    state = session.run_turn("第一步好像是二比五吧，不太确定。")
    assert state["selected_action"] == "追问"
    assert "draft" not in get_node_visits()
    steps = "\n".join(str(s) for s in (state.get("confirmed_steps") or []))
    assert "2/5" not in steps and "已确认" not in steps


def test_case20_asking_permission_defaults_to_hint(tmp_path):
    session, _ = _session(tmp_path)
    session.run_turn("△ADC 与 △ABC 的面积比是 2/5。")
    state = session.run_turn("那我是不是可以听完整解答了？")
    assert state["selected_action"] == "下一步提示"
    reply = state["reply_text"]
    assert "6/35" not in reply
    assert not re.search(r"(?<![\d.])30(?![\d.])", reply)
