from __future__ import annotations

from geothink_phase1.config import GOLD_HINT_UTTERANCE
from geothink_phase1.generate import set_generate_override
from geothink_phase1.graph import TutorSession

from scripted_backend import HINT_DRAFT, ScriptedBackend


def test_visible_history_only_student_and_final_tutor(tmp_path):
    backend = ScriptedBackend()
    backend.verifier_conclusions = ["需修改", "通过"]
    set_generate_override(backend)
    session = TutorSession(verify_enabled=True, log_path=tmp_path / "runs.jsonl")
    state = session.run_turn(GOLD_HINT_UTTERANCE)
    visible = state["visible_messages"]
    assert [m["role"] for m in visible] == ["student", "tutor"]
    assert visible[0]["content"] == GOLD_HINT_UTTERANCE
    body = visible[1]["content"]
    assert body == state["reply_text"]
    forbidden = ("问题列表", "对主助手的建议", "关键推导", "verification", "需修改", "可以发送")
    for token in forbidden:
        assert token not in body
    # 未发送的推导不应进入可见历史
    joined = "\n".join(f"{m['role']}:{m['content']}" for m in visible)
    assert "本轮不得进入学生草稿" not in joined
    assert "175×6/35" not in joined


def test_api_error_does_not_append_tutor_turn(tmp_path):
    backend = ScriptedBackend()
    backend.fail_kinds.add("draft")
    set_generate_override(backend)
    session = TutorSession(verify_enabled=True, log_path=tmp_path / "runs.jsonl")
    state = session.run_turn(GOLD_HINT_UTTERANCE)
    assert state["api_error"]
    assert [m["role"] for m in state["visible_messages"]] == ["student"]
