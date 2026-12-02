from __future__ import annotations

from geothink_phase1.config import GOLD_FIRST_HINT_STEP, GOLD_FULL_UTTERANCE, GOLD_HINT_UTTERANCE, GOLD_PROBLEM_TEXT
from geothink_phase1.policy import (
    compute_last_taught_step,
    detect_binding_errors,
    draft_leaks_hint,
    enforce_action,
    infer_depth,
)


def test_hint_wins_over_full_in_same_sentence():
    msg = "把完整思路都告诉我，但先给我一点提示，别把答案说出来。"
    assert infer_depth(msg) == "hint"
    assert enforce_action("完整解答", msg) == "下一步提示"


def test_unspecified_depth_defaults_to_hint():
    msg = GOLD_PROBLEM_TEXT + "求 △ADE 的面积。"
    assert infer_depth(msg) == "unspecified"
    assert enforce_action("完整解答", msg) == "下一步提示"
    assert enforce_action("下一步提示", msg) == "下一步提示"


def test_gold_phrases_select_expected_actions():
    assert enforce_action("完整解答", GOLD_HINT_UTTERANCE) == "下一步提示"
    assert enforce_action("下一步提示", GOLD_FULL_UTTERANCE) == "完整解答"
    assert enforce_action("追问", "上次那道题，这一步怎么做？") == "追问"


def test_first_hint_must_not_leak_ratios_or_30():
    good = "只比较 △ADC 和 △ABC。它们从 C 到直线 AB 的高相同。"
    assert draft_leaks_hint(good, first_layer=True) == []
    for token in ("2/5", "3/7", "6/35", "面积是 30"):
        assert draft_leaks_hint(f"答案是 {token}", first_layer=True)


def test_wrong_binding_detected_even_if_answer_is_30():
    text = "把 2/5 和 3/7 都说成 ADE 与 ABC 的面积比，所以面积是 30。"
    issues = detect_binding_errors(text)
    assert issues


def test_last_taught_step_for_first_hint():
    step = compute_last_taught_step(
        action="下一步提示",
        problem_text=GOLD_PROBLEM_TEXT,
        confirmed_steps=[],
        last_taught_step="",
        student_message=GOLD_HINT_UTTERANCE,
        reply_text="只比较 △ADC 和 △ABC。",
    )
    assert step == GOLD_FIRST_HINT_STEP
    assert "3/7" not in step and "6/35" not in step and "30" not in step
