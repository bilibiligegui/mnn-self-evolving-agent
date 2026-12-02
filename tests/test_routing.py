from __future__ import annotations

from geothink_phase1.config import API_ERROR_RETRY_MESSAGE, GOLD_FULL_UTTERANCE, GOLD_HINT_UTTERANCE, GOLD_PROBLEM_TEXT
from geothink_phase1.generate import set_generate_override
from geothink_phase1.graph import NODE_VISITS, TutorSession, get_node_visits
from geothink_phase1.memory_store import MemoryStore  # 仅确认接口可导入，不接入图

from scripted_backend import BAD_BINDING_DRAFT, HINT_DRAFT, ScriptedBackend


def _session(tmp_path, verify_enabled: bool, backend: ScriptedBackend) -> TutorSession:
    set_generate_override(backend)
    return TutorSession(
        verify_enabled=verify_enabled,
        thread_id="test-thread",
        log_path=tmp_path / "geothink_runs.jsonl",
    )


def test_clarify_skips_solver_and_verify(tmp_path):
    backend = ScriptedBackend()
    session = _session(tmp_path, True, backend)
    state = session.run_turn("上次那道题，这一步怎么做？")
    assert state["selected_action"] == "追问"
    assert "draft" not in get_node_visits()
    assert "verify" not in get_node_visits()
    assert "solver.draft" not in [c["role"] for c in state["turn_trace"]]
    assert state["visible_messages"][-1]["role"] == "tutor"
    assert "请" in (state["reply_text"] or "")


def test_missing_conditions_clarifies(tmp_path):
    backend = ScriptedBackend()
    session = _session(tmp_path, True, backend)
    state = session.run_turn("帮我算三角形面积比。")
    assert state["selected_action"] == "追问"
    assert "draft" not in get_node_visits()


def test_no_verify_skips_verify_and_rework(tmp_path):
    backend = ScriptedBackend()
    session = _session(tmp_path, False, backend)
    state = session.run_turn(GOLD_HINT_UTTERANCE)
    visits = get_node_visits()
    assert "verify" not in visits
    assert "increment_rework" not in visits
    assert "compose_unverified" in visits
    assert state["rework_count"] == 0
    assert "verifier.verify" not in [c["role"] for c in state["turn_trace"]]


def test_verify_failure_reworks_only_once(tmp_path):
    backend = ScriptedBackend()
    backend.verifier_conclusions = ["需修改", "需修改", "需修改"]
    session = _session(tmp_path, True, backend)
    state = session.run_turn(GOLD_FULL_UTTERANCE)
    visits = get_node_visits()
    assert visits.count("draft") == 2
    assert visits.count("increment_rework") == 1
    assert visits.count("verify") == 2
    assert "compose_partial" in visits
    assert "draft" not in visits[visits.index("compose_partial"):]  # 部分回复后不再起草
    assert state["rework_count"] == 1
    visible = "\n".join(m["content"] for m in state["visible_messages"])
    assert "问题列表" not in visible
    assert "对主助手的建议" not in visible


def test_api_error_on_select_prints_retry_and_no_tutor_visible(tmp_path):
    backend = ScriptedBackend()
    backend.fail_kinds.add("select_action")
    session = _session(tmp_path, True, backend)
    state = session.run_turn(GOLD_HINT_UTTERANCE)
    assert state["api_error"] == API_ERROR_RETRY_MESSAGE
    roles = [m["role"] for m in state["visible_messages"]]
    assert roles == ["student"]
    assert state["visible_messages"][0]["content"] == GOLD_HINT_UTTERANCE


def test_verify_call_failure_marks_pending_and_keeps_hint_depth(tmp_path):
    backend = ScriptedBackend()
    backend.fail_kinds.add("verify")
    session = _session(tmp_path, True, backend)
    state = session.run_turn(GOLD_HINT_UTTERANCE)
    assert state["verify_status"] == "pending"
    assert "compose_pending" in get_node_visits()
    reply = state["reply_text"]
    assert "待验证" in reply
    for token in ("2/5", "3/7", "6/35"):
        assert token not in reply
    assert " 30" not in reply and not reply.strip().endswith("30")
    # 不得借机补出答案
    assert "175" not in reply or "30" not in reply


def test_wrong_binding_is_rejected_even_if_verifier_says_pass(tmp_path):
    backend = ScriptedBackend()
    backend.solver_drafts = [
        {"关键推导": ["2/5 和 3/7 都是 ADE 与 ABC 的面积比，面积 30"], "计算请求": [], "给学生看的草稿": BAD_BINDING_DRAFT},
        {"关键推导": ["改正后 2/5＝ADC/ABC"], "计算请求": [], "给学生看的草稿": HINT_DRAFT},
    ]
    backend.verifier_conclusions = ["通过"]  # 确定性复核应升级为需修改
    session = _session(tmp_path, True, backend)
    state = session.run_turn(GOLD_FULL_UTTERANCE)
    # 第一次验证即使模型说通过，也应因绑错进入返工
    assert "increment_rework" in get_node_visits()
    assert state["rework_count"] >= 1 or state.get("verify_status") == "需修改" or "compose_partial" in get_node_visits() or "finalize" in get_node_visits()


def test_memory_store_protocol_is_not_wired_into_graph():
    import geothink_phase1.graph as graph_mod
    import inspect

    source = inspect.getsource(graph_mod)
    assert "MemoryStore" not in source
    assert "search_episodes" not in source
    # 第二阶段 Store 仍未接入；诊断入口按设计接入 collect_scorable / diagnose
    assert "collect_scorable" in source
    assert hasattr(MemoryStore, "search_episodes")


def test_checkpointer_keeps_work_memory_across_turns(tmp_path):
    backend = ScriptedBackend()
    session = _session(tmp_path, True, backend)
    first = session.run_turn(GOLD_HINT_UTTERANCE)
    assert first["problem_text"]
    second = session.run_turn("我还是先只要提示。")
    assert GOLD_PROBLEM_TEXT[:8] in (second.get("problem_text") or "") or "175" in (second.get("problem_text") or "")
    students = [m for m in second["visible_messages"] if m["role"] == "student"]
    assert len(students) == 2
