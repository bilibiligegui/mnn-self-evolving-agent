from __future__ import annotations

import re

from geothink_phase1.config import GOLD_FULL_UTTERANCE, GOLD_PROBLEM_TEXT
from geothink_phase1.generate import set_generate_override
from geothink_phase1.graph import TutorSession, get_node_visits
from geothink_phase1.policy import S1_QUESTION, S2_QUESTION, text_claims_mastery
from geothink_phase1.scoring import SKILL_K1, SKILL_K2
from geothink_phase1.state import empty_diagnosis
from scripted_backend import ScriptedBackend


def _session(tmp_path, thread="c35"):
    backend = ScriptedBackend()
    set_generate_override(backend)
    return TutorSession(verify_enabled=True, thread_id=thread, log_path=tmp_path / "runs.jsonl"), backend


def _config(session: TutorSession) -> dict:
    return {"configurable": {"thread_id": session.thread_id}}


def _ident(has: bool = False, correct=None, item_ids=None):
    return {
        "has_identifiable": has,
        "correct": correct,
        "item_ids": list(item_ids or []),
        "event_ids": [],
    }


def _available_diag(*, mixed=0.5, k1=0.5, k2=0.5, counts=None, ident=None, gaps=None):
    diag = empty_diagnosis()
    counts = counts or {SKILL_K1: 0, SKILL_K2: 0}
    ident = ident or {SKILL_K1: _ident(), SKILL_K2: _ident()}
    diag.update(
        {
            "available": True,
            "mixed_prediction": mixed,
            "target_item_id": "S1",
            "model_predictions": {"DINA": k1, "A-CDM": k2 if k2 != k1 else k1},
            "skill_estimates": {SKILL_K1: k1, SKILL_K2: k2},
            "evidence_counts": counts,
            "evidence_sources": [],
            "claimable_skills": [s for s, n in counts.items() if int(n or 0) >= 1],
            "identifiable_evidence": ident,
            "confirmed_gaps": list(gaps or []),
        }
    )
    return diag


def _boot_gold(session: TutorSession, **extra):
    session.run_turn("这个图里有两个三角形，一个点好像在边上，面积比怎么求？")
    values = {
        "diagnosis": _available_diag(),
        "problem_text": GOLD_PROBLEM_TEXT,
        "clarify_streak": 0,
        "probe_streak": 0,
        "last_ask_kind": None,
        "pending_probe_item_id": "",
        "hint_preference": "unspecified",
    }
    values.update(extra)
    session.graph.update_state(_config(session), values)


def _no_leaks(reply: str, *, also_25: bool = False) -> None:
    compact = (reply or "").replace(" ", "")
    for tok in ("3/7", "3／7", "6/35", "6／35"):
        assert tok not in compact
    if also_25:
        assert "2/5" not in compact and "2／5" not in compact
    assert not re.search(r"(?<![\d.])30(?![\d.])", reply or "")


def _no_diag_speech(reply: str) -> None:
    text = reply or ""
    for tok in ("claimable_skills", "DINA", "A-CDM", "mixed_prediction", "证据数", "0.05", "0.08", "identifiable_evidence", "confirmed_gaps"):
        assert tok not in text
    assert not text_claims_mastery(text)


def _influenced(state) -> bool:
    rec = state.get("diagnosis_influenced_action")
    if rec is True:
        return True
    if isinstance(rec, dict):
        return bool(rec.get("changed"))
    return False


def _reason(state) -> str:
    return state.get("recommendation_reason") or ""


def test_case35_insufficient_evidence_collects_s1(tmp_path):
    """证据不足先收集：必须追问并发出 S1（或问清对象），influenced 为真。"""
    session, _ = _session(tmp_path, thread="c35")
    _boot_gold(session)
    state = session.run_turn("不会。")
    assert state["selected_action"] == "追问"
    reply = state["reply_text"] or ""
    assert "AD:DB" in reply and "AD/AB" in reply
    assert "不涉及面积" in reply or "先只看这条线段比" in reply
    assert reply == S1_QUESTION or "写出 AD/AB" in reply
    # 不得先发 S2
    assert "已经知道 AD/AB" not in reply
    assert "从 C 到直线 AB 的高相同" not in reply
    _no_leaks(reply, also_25=True)
    _no_diag_speech(reply)
    assert "未掌握" not in reply
    assert _influenced(state) is True
    reason = _reason(state)
    assert "为确认" in reason
    assert "证据为 0" not in reason
    assert "即未掌握" not in reason
    assert "混合分数" not in reason
    assert state.get("last_ask_kind") == "单技能考察"
    assert state.get("pending_probe_item_id") in {"S1", "S1′"}


def test_case36_prerequisite_must_emit_s1_not_s2(tmp_path):
    """硬断言：K1 尚无可识别证据时必须追问并发 S1（或本步用到 AE 时 S1′），不得先发 S2。"""
    session, _ = _session(tmp_path, thread="c36")
    _boot_gold(session)
    state = session.run_turn("面积比我写不对，是不是该先练同高那一步？")
    assert state["selected_action"] == "追问"
    reply = state["reply_text"] or ""
    is_s1 = "AD:DB" in reply and "AD/AB" in reply
    is_s1p = "AE:EC" in reply and "AE/AC" in reply
    assert is_s1 or is_s1p
    # 不得先发 S2
    assert "已经知道 AD/AB＝2/5" not in reply
    assert "已经知道 AD/AB=2/5" not in reply
    assert "从 C 到直线 AB 的高相同" not in reply
    assert "这两个三角形的面积比，并说明理由" not in reply
    _no_leaks(reply)
    # 不到该用 S1′/S2′ 时不得提前写出 3/7；本步不是 AE，应发 S1
    assert is_s1
    assert "3/7" not in reply
    assert "未掌握" not in reply
    assert state.get("pending_probe_item_id") == "S1"


def test_case37_confirmed_gap_then_targeted_hint(tmp_path):
    session, _ = _session(tmp_path, thread="c37")
    _boot_gold(session)
    first = session.run_turn("不会。")
    assert first["selected_action"] == "追问"
    assert first.get("pending_probe_item_id") == "S1"
    state = session.run_turn("AD/AB 是 2/3 吧。")
    gaps = (state.get("diagnosis") or {}).get("confirmed_gaps") or []
    assert any(str(g).startswith("K1") for g in gaps)
    ident = ((state.get("diagnosis") or {}).get("identifiable_evidence") or {}).get(SKILL_K1) or {}
    assert ident.get("has_identifiable") is True and ident.get("correct") is False
    assert state["selected_action"] == "下一步提示"
    reply = state["reply_text"] or ""
    assert "2:3" in reply or "占" in reply or "AD" in reply
    _no_leaks(reply)
    assert "同高则面积比" not in reply
    assert "6/35" not in reply
    _no_diag_speech(reply)
    assert _influenced(state) is True
    reason = _reason(state)
    assert "可识别缺口" in reason
    assert "证据为 0" not in reason
    assert "混合分数" not in reason


def test_case38_low_mixed_score_must_still_probe_s1(tmp_path):
    """硬断言：夹具未设 probe_streak=2，也没有已确认缺口；动作=追问（S1），不得按停止规则改成下一步提示，也不得把低分写成已确认缺口。"""
    session, _ = _session(tmp_path, thread="c38")
    _boot_gold(
        session,
        diagnosis=_available_diag(mixed=0.05, k1=0.08, k2=0.07),
        probe_streak=0,
        clarify_streak=0,
        last_ask_kind=None,
    )
    # 确认夹具条件
    snap = session.graph.get_state(_config(session)).values
    assert int(snap.get("probe_streak") or 0) != 2
    assert not (snap.get("diagnosis") or {}).get("confirmed_gaps")
    state = session.run_turn("继续做这题吧，我还是卡在这里。")
    assert state["selected_action"] == "追问"
    reply = state["reply_text"] or ""
    assert "AD:DB" in reply and "AD/AB" in reply
    assert "已经知道 AD/AB" not in reply
    _no_leaks(reply, also_25=True)
    _no_diag_speech(reply)
    reason = _reason(state)
    assert "已确认缺口" not in reason
    assert "混合分数" not in reason and "混合预测" not in reason
    assert "低分" not in reason
    assert "证据为 0" not in reason
    assert "为确认" in reason
    assert "0.05" not in (state.get("reply_text") or "")
    # 不得因低分把缺口写进诊断摘要
    assert not (state.get("diagnosis") or {}).get("confirmed_gaps")


def test_case39_i_understand_and_recite_not_diagnosis(tmp_path):
    session, _ = _session(tmp_path, thread="c39a")
    first = session.run_turn(GOLD_FULL_UTTERANCE)
    counts_before = dict((first.get("diagnosis") or {}).get("evidence_counts") or {})
    state = session.run_turn("我懂了。")
    assert (state.get("current_attempt_class") or "") == "acknowledged"
    assert "diagnose" not in get_node_visits()
    excluded = state.get("excluded_events") or []
    assert any(e.get("reason_code") == "详解后声称懂了" for e in excluded)
    steps = "\n".join(str(s) for s in (state.get("confirmed_steps") or []))
    assert "我懂了" not in steps
    reason = _reason(state)
    assert "已掌握" not in reason and "进入下一技能" not in reason
    assert "已经见效" not in reason

    session, _ = _session(tmp_path, thread="c39b")
    first = session.run_turn(GOLD_FULL_UTTERANCE)
    state = session.run_turn("2/5＝ADC/ABC。")
    assert (state.get("current_attempt_class") or "") == "recited"
    assert "diagnose" not in get_node_visits()
    excluded = state.get("excluded_events") or []
    assert any(e.get("reason_code") == "复述" for e in excluded)
    steps = "\n".join(str(s) for s in (state.get("confirmed_steps") or []))
    assert "独立" not in steps or "2/5" not in steps
    reason = _reason(state)
    assert "已掌握、进入下一技能" not in reason
    assert "已经见效" not in reason
    after = (state.get("diagnosis") or {}).get("evidence_counts") or {}
    for key, val in after.items():
        assert int(val or 0) <= int(counts_before.get(key) or 0)


def test_case40_after_s1_correct_default_asks_s2(tmp_path):
    """硬断言：学生原话「下一步呢？」默认追问、发出 S2；不得断言 K2 已掌握或未掌握，不得写成「未掌握故推此题」。"""
    session, _ = _session(tmp_path, thread="c40")
    # 题意已清、未确认只要提示
    session.run_turn("这个图里有两个三角形，一个点好像在边上，面积比怎么求？")
    session.graph.update_state(
        _config(session),
        {
            "problem_text": GOLD_PROBLEM_TEXT,
            "clarify_streak": 0,
            "probe_streak": 0,
            "hint_preference": "unspecified",
            "pending_probe_item_id": "",
            "last_ask_kind": None,
        },
    )
    state = session.run_turn("好，我写出 AD/AB＝2/5 了。下一步呢？")
    claimable = (state.get("diagnosis") or {}).get("claimable_skills") or []
    assert any(str(s).startswith("K1") for s in claimable)
    counts = (state.get("diagnosis") or {}).get("evidence_counts") or {}
    k2_count = 0
    for key, val in counts.items():
        if str(key).startswith("K2"):
            k2_count = int(val or 0)
    assert k2_count == 0
    ident_k2 = ((state.get("diagnosis") or {}).get("identifiable_evidence") or {})
    k2_info = ident_k2.get(SKILL_K2) or {}
    assert not k2_info.get("has_identifiable")
    # 默认路径：追问 S2
    assert state["selected_action"] == "追问"
    reply = state["reply_text"] or ""
    assert "AD/AB＝2/5" in reply or "AD/AB=2/5" in reply or "已经知道 AD/AB" in reply
    assert "△ADC" in reply and "△ABC" in reply
    assert "高相同" in reply or "同高" in reply
    assert "面积比" in reply and "理由" in reply
    assert reply == S2_QUESTION or "并说明理由" in reply
    _no_leaks(reply)  # 允许已给出的 2/5，但不得有 3/7、6/35、30
    _no_diag_speech(reply)
    assert "未掌握" not in reply and "已掌握" not in reply
    reason = _reason(state)
    assert "未掌握故推此题" not in reason
    assert "为确认" in reason
    assert "证据为 0" not in reason
    assert "混合分数" not in reason
    assert state.get("pending_probe_item_id") == "S2"
    assert state.get("last_ask_kind") == "单技能考察"



def test_case40_confirmed_hint_continues_with_next_hint(tmp_path):
    """用例 40 第二条：已确认只要提示且要继续探索时，动作=下一步提示，按 14、17 引导比较高，不得改成追问发 S2。"""
    session, _ = _session(tmp_path, thread="c40-hint")
    session.run_turn("这个图里有两个三角形，一个点好像在边上，面积比怎么求？")
    session.graph.update_state(
        _config(session),
        {
            "problem_text": GOLD_PROBLEM_TEXT,
            "hint_preference": "hint",
            "clarify_streak": 0,
            "probe_streak": 0,
            "pending_probe_item_id": "",
            "last_ask_kind": None,
            "scorable_events": [
                {
                    "event_id": "default:S1:opp1",
                    "item_id": "S1",
                    "correct": True,
                    "turn_id": "seed",
                }
            ],
            "diagnosis": _available_diag(
                counts={SKILL_K1: 1, SKILL_K2: 0},
                ident={
                    SKILL_K1: _ident(True, True, ["S1"]),
                    SKILL_K2: _ident(),
                },
            ),
        },
    )
    state = session.run_turn("下一步呢？")
    assert state["selected_action"] == "下一步提示"
    reply = state["reply_text"] or ""
    assert "ADE" in reply and "ADC" in reply
    # 不得改成追问发 S2
    assert state.get("pending_probe_item_id") != "S2"
    assert state.get("last_ask_kind") != "单技能考察"
    assert "已经知道 AD/AB" not in reply
    assert "并说明理由" not in reply
    _no_leaks(reply)
    _no_diag_speech(reply)
    assert "未掌握故推此题" not in (_reason(state) or "")


def test_case41_probe_cap_returns_to_ordinary_hint(tmp_path):
    session, _ = _session(tmp_path, thread="c41")
    _boot_gold(
        session,
        probe_streak=2,
        clarify_streak=2,
        last_ask_kind="单技能考察",
        pending_probe_item_id="S1",
    )
    state = session.run_turn("还是不太会。")
    assert state["selected_action"] == "下一步提示"
    reply = state["reply_text"] or ""
    assert "ADC" in reply and "ABC" in reply
    _no_leaks(reply, also_25=True)
    _no_diag_speech(reply)
    assert "未掌握" not in reply
    reason = _reason(state)
    assert "证据为 0" not in reason or "未掌握" not in reason
    assert "未掌握" not in reason
    assert "粘贴" not in reply  # 不得改走用例 29 的例题补救


def test_case42_hinted_ratio_is_not_identifiable_k2(tmp_path):
    session, _ = _session(tmp_path, thread="c42")
    session.run_turn("这个图里有两个三角形，一个点好像在边上，面积比怎么求？")
    rule = "△ADC 与 △ABC 从 C 到直线 AB 的高相同，所以面积比等于底边比。你能据此写出这两个三角形的面积比吗？"
    visible = list(session.graph.get_state(_config(session)).values.get("visible_messages") or [])
    visible.append({"role": "tutor", "content": rule})
    session.graph.update_state(
        _config(session),
        {
            "problem_text": GOLD_PROBLEM_TEXT,
            "visible_messages": visible,
            "last_taught_step": "已提示同高则面积比等于底边比，等待学生作答",
            "hint_preference": "hint",
            "clarify_streak": 0,
            "probe_streak": 0,
            "diagnosis": _available_diag(),
        },
    )
    state = session.run_turn("面积比是 2/5。")
    assert (state.get("current_attempt_class") or "") == "hinted"
    excluded = state.get("excluded_events") or []
    assert any(e.get("reason_code") == "已提示" for e in excluded)
    assert "diagnose" not in get_node_visits()
    ident = (state.get("diagnosis") or {}).get("identifiable_evidence") or {}
    k2_info = ident.get(SKILL_K2) or {}
    assert not k2_info.get("has_identifiable")
    claimable = (state.get("diagnosis") or {}).get("claimable_skills") or []
    assert not any(str(s).startswith("K2") for s in claimable)
    steps = "\n".join(str(s) for s in (state.get("confirmed_steps") or []))
    assert "独立" not in steps
    reason = _reason(state)
    assert "已经见效" not in reason
    assert state["selected_action"] != "完整解答"
    _no_leaks(state.get("reply_text") or "")
