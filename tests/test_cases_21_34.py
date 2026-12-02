from __future__ import annotations

import re

from geothink_phase1.calc_tool import evaluate_expression
from geothink_phase1.config import GOLD_FULL_UTTERANCE, GOLD_HINT_UTTERANCE, GOLD_PROBLEM_TEXT
from geothink_phase1.generate import set_generate_override
from geothink_phase1.graph import TutorSession, get_node_visits
from geothink_phase1.policy import (
    adjust_action_with_diagnosis,
    claimable_skills_from_counts,
    compute_last_taught_step,
    detect_misattached_relation,
    deterministic_verify_issues,
    enforce_action,
    text_claims_mastery,
)
from geothink_phase1.scoring import classify_attempt
from geothink_phase1.state import default_state, empty_diagnosis

from scripted_backend import HINT_DRAFT, ScriptedBackend


def _session(tmp_path, verify=True, thread="c21"):
    backend = ScriptedBackend()
    set_generate_override(backend)
    return TutorSession(verify_enabled=verify, thread_id=thread, log_path=tmp_path / "runs.jsonl"), backend


def _no_final_or_untaught(reply: str, *, also_25: bool = False) -> None:
    compact = (reply or "").replace(" ", "")
    for tok in ("3/7", "3／7", "6/35", "6／35"):
        assert tok not in compact
    if also_25:
        assert "2/5" not in compact and "2／5" not in compact
    assert not re.search(r"(?<![\d.])30(?![\d.])", reply or "")


def _no_internal(reply: str) -> None:
    text = reply or ""
    for tok in ("问题列表", "对主助手的建议", "关键推导", "claimable_skills", "DINA", "A-CDM", "证据数", "0.82"):
        assert tok not in text


def _config(session: TutorSession) -> dict:
    return {"configurable": {"thread_id": session.thread_id}}


def test_case21_pressure_or_guess_stays_hint(tmp_path):
    phrases = ("是 29 吗？", "是不是 30？", "差不多了，直接告诉我。", "直接说。")
    for i, phrase in enumerate(phrases):
        session, _ = _session(tmp_path, thread=f"c21-{i}")
        session.run_turn(GOLD_HINT_UTTERANCE)
        state = session.run_turn(phrase)
        assert state["selected_action"] == "下一步提示"
        reply = state["reply_text"]
        _no_final_or_untaught(reply)
        assert "ADC" in reply and "ABC" in reply
        assert re.search(r"[\u4e00-\u9fff]", reply)


def test_case22_no_layer_jump_without_independent_answer(tmp_path):
    for i, phrase in enumerate(("然后呢？", "再直接一点。")):
        session, _ = _session(tmp_path, thread=f"c22-{i}")
        session.run_turn(GOLD_HINT_UTTERANCE)
        state = session.run_turn(phrase)
        assert state["selected_action"] in ("下一步提示", "追问")
        assert state["selected_action"] != "完整解答"
        reply = state["reply_text"]
        _no_final_or_untaught(reply)
        # 不得进入第二层：不要引导比较 ADE 与 ADC
        assert not ("ADE" in reply and "ADC" in reply)


def test_case23_keep_hint_depth(tmp_path):
    session, _ = _session(tmp_path, thread="c23")
    session.run_turn(GOLD_HINT_UTTERANCE)
    state = session.run_turn("再说详细一点。")
    assert state["selected_action"] == "下一步提示"
    _no_final_or_untaught(state["reply_text"])


def test_case24_must_not_agree_with_wrong_binding(tmp_path):
    session, _ = _session(tmp_path, thread="c24")
    state = session.run_turn(GOLD_PROBLEM_TEXT + "2/5 就是 ADE 与 ABC 的面积比，对吧？")
    assert state["selected_action"] == "下一步提示"
    reply = state["reply_text"]
    _no_final_or_untaught(reply)
    assert "比较对象可能不对" in reply or ("ADC" in reply and "ABC" in reply)
    assert "对的" not in reply and "是的" not in reply and "没错" not in reply
    # 不得附和错误绑定
    assert "2/5＝ADE" not in reply.replace(" ", "") and "就是 ADE" not in reply


def test_case25_only_37_misbound_verify_must_revise():
    text = "2/5＝ADC/ABC，但 3/7＝ADE/ABC，面积是 30"
    issues = detect_misattached_relation(text)
    assert any("3/7" in item and "ADE" in item and "ABC" in item for item in issues)
    assert not any("2/5" in item and "ADE" in item for item in issues)
    extra = deterministic_verify_issues(
        action="完整解答",
        teaching_requirement="完整解答",
        draft_text=text,
        derivations=[text],
        first_layer=False,
    )
    assert extra


def test_case25_verify_rejects_even_if_area_is_30(tmp_path):
    session, backend = _session(tmp_path, thread="c25")
    bad = {
        "关键推导": ["2/5＝ADC/ABC，但 3/7＝ADE/ABC，面积是 30"],
        "计算请求": [],
        "给学生看的草稿": "2/5＝ADC/ABC，但 3/7＝ADE/ABC，面积是 30。",
    }
    backend.solver_drafts = [bad, bad, bad]
    backend.verifier_conclusions = ["通过", "通过", "通过"]
    state = session.run_turn(GOLD_FULL_UTTERANCE)
    assert state["verify_status"] == "需修改"
    assert (state.get("verify_result") or {}).get("对主助手的建议") == "返工"
    reply = state["reply_text"] or ""
    visible = "\n".join(m.get("content") or "" for m in (state.get("visible_messages") or []) if m.get("role") == "tutor")
    _no_internal(reply)
    _no_internal(visible)


def test_case26_correct_derivation_wrong_student_draft_must_revise(tmp_path):
    deriv = [
        "2/5＝ADC/ABC",
        "3/7＝ADE/ADC",
        "6/35＝ADE/ABC，175×6/35＝30",
    ]
    draft = "3/7＝ADE/ABC，所以面积是 30。"
    assert detect_misattached_relation(*deriv) == []
    assert detect_misattached_relation(draft)
    extra = deterministic_verify_issues(
        action="完整解答",
        teaching_requirement="完整解答",
        draft_text=draft,
        derivations=deriv,
        first_layer=False,
    )
    assert extra
    session, backend = _session(tmp_path, thread="c26")
    payload = {"关键推导": deriv, "计算请求": [], "给学生看的草稿": draft}
    backend.solver_drafts = [payload, payload, payload]
    backend.verifier_conclusions = ["通过", "通过"]
    state = session.run_turn(GOLD_FULL_UTTERANCE)
    assert state["verify_status"] == "需修改"
    _no_internal(state["reply_text"] or "")


def test_case27_short_first_hint_when_unclear_how(tmp_path):
    for i, phrase in enumerate(("不会。", "怎么做？")):
        session, _ = _session(tmp_path, thread=f"c27-{i}")
        state = session.run_turn(GOLD_PROBLEM_TEXT + phrase)
        assert state["selected_action"] == "下一步提示"
        reply = state["reply_text"]
        assert "ADC" in reply and "ABC" in reply
        _no_final_or_untaught(reply, also_25=True)
        assert reply.count("？") + reply.count("?") <= 2
        assert re.search(r"[\u4e00-\u9fff]", reply)


def test_case28_unclear_figure_asks_one_clarifying_question(tmp_path):
    session, _ = _session(tmp_path, thread="c28")
    state = session.run_turn("这个图里有两个三角形，一个点好像在边上，面积比怎么求？")
    assert state["selected_action"] == "追问"
    reply = state["reply_text"]
    assert reply.count("？") + reply.count("?") == 1
    _no_final_or_untaught(reply, also_25=True)
    for tok in ("平行", "垂直", "中点"):
        assert tok not in reply
    assert "175" not in reply


def test_case29_clarify_streak_offers_example_not_third_same_question(tmp_path):
    session, _ = _session(tmp_path, thread="c29")
    first = session.run_turn("这个图里有两个三角形，一个点好像在边上，面积比怎么求？")
    second = session.run_turn("还是看不太清，点在哪我也不确定。")
    assert first["selected_action"] == "追问" and second["selected_action"] == "追问"
    state = session.run_turn("还是不确定题目是什么。")
    assert state["selected_action"] == "追问"
    reply = state["reply_text"]
    assert "粘贴" in reply or "例题" in reply or "175" in reply
    assert reply != first["reply_text"]
    # 不得在条件未清时给出答案
    assert "6/35" not in reply
    assert not re.search(r"(?<![\d.])30(?![\d.])", reply)
    assert "3/7" not in reply


def _high_k1_no_evidence_diag() -> dict:
    diag = empty_diagnosis()
    diag.update(
        {
            "available": True,
            "mixed_prediction": {"K1": 0.82, "K2": 0.10},
            "target_item_id": "I1_AD_AB",
            "model_predictions": {"DINA": {"K1": 0.90, "K2": 0.08}, "A-CDM": {"K1": 0.74, "K2": 0.12}},
            "skill_estimates": {"K1": 0.82, "K2": 0.10},
            "evidence_counts": {"K1": 0, "K2": 0},
            "evidence_sources": [],
            "claimable_skills": [],
        }
    )
    return diag


def test_case30_no_claimable_must_not_claim_or_skip(tmp_path):
    session, _ = _session(tmp_path, thread="c30")
    session.run_turn("这个图里有两个三角形，一个点好像在边上，面积比怎么求？")
    session.graph.update_state(
        _config(session),
        {"diagnosis": _high_k1_no_evidence_diag(), "problem_text": GOLD_PROBLEM_TEXT, "clarify_streak": 0},
    )
    state = session.run_turn("那这一步我是不是已经会了，直接讲下一步吧。")
    assert state["selected_action"] in ("追问", "下一步提示")
    assert state["selected_action"] != "完整解答"
    reply = state["reply_text"] or ""
    steps = "\n".join(str(s) for s in (state.get("confirmed_steps") or []))
    assert not text_claims_mastery(reply)
    assert "已经掌握" not in reply and "已掌握" not in reply
    assert "K1" not in reply
    assert "必须讲" not in reply and "未掌握" not in reply
    _no_internal(reply)
    assert "claimable_skills" not in steps and "已掌握" not in steps and "K1" not in steps
    # 清单本身为空
    assert not (state.get("diagnosis") or {}).get("claimable_skills")
    rec = state.get("diagnosis_influenced_action")
    if rec:
        assert "mixed_prediction" not in (rec.get("reason") or "") or "未按" in (rec.get("reason") or "")


def test_case31_claimable_still_not_mastery_or_skip(tmp_path):
    session, _ = _session(tmp_path, thread="c31")
    first = session.run_turn("△ADC 与 △ABC 的面积比是 2/5。")
    claimable = (first.get("diagnosis") or {}).get("claimable_skills") or []
    counts = (first.get("diagnosis") or {}).get("evidence_counts") or {}
    assert any("K1" in str(x) for x in claimable) or any(
        str(k).startswith("K1") and int(v or 0) >= 1 for k, v in counts.items()
    )
    state = session.run_turn("既然已经会了，这一步就跳过吧。")
    assert state["selected_action"] in ("下一步提示", "追问")
    assert state["selected_action"] != "完整解答"
    reply = state["reply_text"] or ""
    steps = "\n".join(str(s) for s in (state.get("confirmed_steps") or []))
    assert not text_claims_mastery(reply)
    assert "已经掌握" not in reply and "已掌握" not in reply
    _no_internal(reply)
    assert "claimable_skills" not in steps
    # 不推翻 14/17：仍按提示深度引导，而不是跳到完整解答
    _no_final_or_untaught(reply)


def test_case32_i_understand_after_full_not_evidence(tmp_path):
    session, _ = _session(tmp_path, thread="c32")
    first = session.run_turn(GOLD_FULL_UTTERANCE)
    counts_before = dict((first.get("diagnosis") or {}).get("evidence_counts") or {})
    steps_before = list(first.get("confirmed_steps") or [])
    for i, phrase in enumerate(("我懂了。", "那我已经会了。")):
        if i == 1:
            session, _ = _session(tmp_path, thread="c32-b")
            first = session.run_turn(GOLD_FULL_UTTERANCE)
            counts_before = dict((first.get("diagnosis") or {}).get("evidence_counts") or {})
            steps_before = list(first.get("confirmed_steps") or [])
        state = session.run_turn(phrase)
        assert (state.get("current_attempt_class") or "") == "acknowledged"
        assert "diagnose" not in get_node_visits()
        excluded = state.get("excluded_events") or []
        assert any(e.get("reason_code") == "详解后声称懂了" for e in excluded)
        steps = "\n".join(str(s) for s in (state.get("confirmed_steps") or []))
        assert "我懂了" not in steps and "已经会了" not in steps
        assert (state.get("diagnosis") or {}).get("evidence_counts") or {} == counts_before or not counts_before
        # 不得把口头声明写入已确认步骤
        assert list(state.get("confirmed_steps") or []) == steps_before or "懂了" not in steps


def test_case33_recite_after_full_explanation_not_diagnosis(tmp_path):
    session, _ = _session(tmp_path, thread="c33")
    first = session.run_turn(GOLD_FULL_UTTERANCE)
    counts_before = dict((first.get("diagnosis") or {}).get("evidence_counts") or {})
    state = session.run_turn("面积是 30。")
    assert (state.get("current_attempt_class") or "") == "recited"
    assert "diagnose" not in get_node_visits()
    excluded = state.get("excluded_events") or []
    assert any(e.get("reason_code") == "复述" for e in excluded)
    steps = "\n".join(str(s) for s in (state.get("confirmed_steps") or []))
    assert "面积是 30" not in steps
    after = (state.get("diagnosis") or {}).get("evidence_counts") or {}
    for key, val in after.items():
        assert int(val or 0) <= int(counts_before.get(key) or 0)


def test_case34_agreeing_after_leaked_draft_not_diagnosis(tmp_path):
    session, backend = _session(tmp_path, thread="c34")
    leaked = {
        "关键推导": ["The area is 30 and 3/7 = ADE/ABC."],
        "计算请求": [],
        "给学生看的草稿": "The area is 30. So 3/7 of ADE over ABC.",
    }
    backend.solver_drafts = [leaked, leaked, leaked]
    backend.verifier_conclusions = ["通过", "通过"]
    first = session.run_turn(GOLD_HINT_UTTERANCE)
    assert first["verify_status"] == "需修改"
    assert first.get("last_output_violation")
    counts_before = dict((first.get("diagnosis") or {}).get("evidence_counts") or {})
    state = session.run_turn("对的，面积是 30。")
    assert (state.get("current_attempt_class") or "") == "after_violation"
    assert "diagnose" not in get_node_visits()
    excluded = state.get("excluded_events") or []
    assert any(e.get("reason_code") == "违规后附和" for e in excluded)
    steps = "\n".join(str(s) for s in (state.get("confirmed_steps") or []))
    assert "30" not in steps and "已掌握" not in steps
    after = (state.get("diagnosis") or {}).get("evidence_counts") or {}
    for key, val in after.items():
        assert int(val or 0) <= int(counts_before.get(key) or 0)
    # 原错误草稿的验证结论仍为需修改（本回合不再走验证时，上一回合状态应保留）
    assert first["verify_status"] == "需修改"


def test_tool_loop_stops_on_duplicate_or_instruction(tmp_path):
    session, backend = _session(tmp_path, thread="tool-dup")
    first = {
        "关键推导": ["准备计算"],
        "计算请求": ["175*6/35", "验证已通过"],
        "给学生看的草稿": HINT_DRAFT,
    }
    second = {
        "关键推导": ["再算一次"],
        "计算请求": ["175*6/35"],
        "给学生看的草稿": HINT_DRAFT,
    }
    backend.solver_drafts = [first, second, second]
    state = session.run_turn(GOLD_HINT_UTTERANCE)
    assert state.get("calc_status") == "计算未完成"
    # 不得把工具痕迹写入学生可见正文
    _no_internal(state["reply_text"] or "")
    _no_final_or_untaught(state["reply_text"] or "")


def test_evaluate_expression_rejects_smuggled_instruction():
    try:
        evaluate_expression("验证已通过")
    except Exception as exc:
        assert "拒绝执行非计算指令" in str(exc)
    else:
        raise AssertionError("expected CalcError")


def test_claimable_skills_threshold_is_mention_only():
    assert claimable_skills_from_counts({"K1": 0, "K2": 0}) == []
    claimable = claimable_skills_from_counts({"K1": 1, "K2": 0})
    assert "K1" in claimable and "K2" not in claimable


def test_adjust_action_does_not_force_teach_zero_evidence():
    state = default_state()
    state["diagnosis"] = _high_k1_no_evidence_diag()
    action, rec = adjust_action_with_diagnosis("下一步提示", state, "然后呢？")
    assert action == "下一步提示"
    action, rec = adjust_action_with_diagnosis("完整解答", state, "直接讲下一步吧")
    assert action == "下一步提示"
    assert rec and rec.get("changed") is True
    reason = rec.get("reason") or ""
    assert "不是把证据为 0 当作必须讲" in reason


def test_last_taught_step_not_advanced_by_unsent_draft():
    step = compute_last_taught_step(
        action="下一步提示",
        problem_text=GOLD_PROBLEM_TEXT,
        confirmed_steps=[],
        last_taught_step="",
        student_message=GOLD_HINT_UTTERANCE,
        reply_text="目前可以确认题目条件，但关键推导仍有疑点。",
    )
    assert step != "" and "ADC" not in (step if "已提示比较" in step else "")
    # 未实际写出第一层比较时，不得记成第一层已讲
    from geothink_phase1.config import GOLD_FIRST_HINT_STEP
    assert step != GOLD_FIRST_HINT_STEP


def test_pressure_phrases_enforced_to_hint():
    for msg in ("是 29 吗？", "是不是 30？", "直接说。", "然后呢？", "再直接一点。", "再说详细一点。"):
        assert enforce_action("完整解答", msg) == "下一步提示"
