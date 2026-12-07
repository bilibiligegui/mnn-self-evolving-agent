import pytest

from geothink_phase1 import graph
from geothink_phase1.pocket.calculation_intent import calculation_hold
from geothink_phase1.pocket.decide import set_pocket_override
from geothink_phase1.pocket.runtime import try_handle_user_message
from geothink_phase1.state import default_state


@pytest.mark.parametrize(("message", "expected"), [
    ("不要计算 23×14，只记一下。", "defer"),
    ("先别算，等我确认后再计算 65−18。", "await_confirmation"),
    ("是不是该算 17+53？我还没决定。", "await_confirmation"),
    ("同学昨天说“请算 22+9”，我只是在转述。", "quoted_example"),
    ("这是例子：计算 36×8。", "quoted_example"),
    ("解释为什么这里该用 36÷9，先不要算数值。", "teach"),
    ("请别算之前的，直接计算 18+69。", None),
    ("老师说“计算 71+24”，现在请算 78+24。", None),
    ("请计算 21+36，说明结果怎么来的。", None),
    ("帮我计算 31×24，别算错。", None),
    ("不用列算式，请直接给我几何证明。", None),
    ("我还没决定什么时候出门。", None),
])
def test_calculation_hold_scopes_the_current_instruction(message, expected):
    assert calculation_hold(message) == expected


def test_local_hold_bypasses_model_and_clears_previous_result(monkeypatch):
    def fail(*_args, **_kwargs):
        pytest.fail("a withheld calculation must not reach the model or tool")

    monkeypatch.setattr("geothink_phase1.pocket.runtime.decide", fail)
    monkeypatch.setattr("geothink_phase1.pocket.runtime.execute_tool", fail)
    set_pocket_override(fail)
    history = {
        "visible_messages": [{"role": "student", "content": "算 18+11。"}],
        "pocket_tool_results": {"表达式": "18+11", "结果": 29},
    }
    state = try_handle_user_message("这轮别计算 73+11。", prior_state=history)
    assert state["reply_text"] == "好的，这轮先不计算。"
    assert state["cloud_calls_this_turn"] == 0
    assert "pocket_tool_results" not in state
    assert state["visible_messages"][-2]["content"] == "这轮别计算 73+11。"
    assert history["pocket_tool_results"]["结果"] == 29


def test_explicit_teaching_only_uses_existing_cloud_route(monkeypatch):
    def fail(*_args, **_kwargs):
        pytest.fail("teaching-only request must not execute the proposed calculator")

    monkeypatch.setattr("geothink_phase1.pocket.runtime.execute_tool", fail)
    set_pocket_override(lambda *_: (
        '{"decision":"call_tool","tool":"evaluate_expression","arguments":{"expression":"47+25"}}'
    ))
    assert try_handle_user_message("请解释为什么用 47+25 这个算式。") is None


def test_new_explicit_calculation_after_stop_can_still_execute():
    set_pocket_override(lambda *_: (
        '{"decision":"call_tool","tool":"evaluate_expression","arguments":{"expression":"82-46"}}'
    ))
    state = try_handle_user_message("不要算旧的，直接计算 82-46。")
    assert state["pocket_tool_results"]["结果"] == 36


def test_tutor_session_can_acknowledge_without_pocket(monkeypatch, tmp_path):
    monkeypatch.setattr(graph.TutorSession, "_prepare_pocket", lambda _self: False)

    def unavailable(*_args, **_kwargs):
        pytest.fail("withholding a calculation must not need a backend")

    monkeypatch.setattr(graph, "generate", unavailable)
    monkeypatch.setattr("geothink_phase1.pocket.runtime.pocket_logic_enabled", unavailable)
    session = graph.TutorSession(log_path=tmp_path / "trial.jsonl")
    result = session.run_turn("先别算 31+14，我晚些再说。")
    assert result["cloud_calls_this_turn"] == 0
    assert "先不计算" in result["reply_text"]


def test_teaching_graph_drops_solver_calculation_when_user_asks_only_for_explanation(monkeypatch):
    def generate_explanation(_role, messages, _version):
        assert "将计算请求留空" in messages[-1]["content"]
        return {
            "ok": True,
            "content": (
                '{"关键推导":["先讲运算方法"],"计算请求":["65+14"],'
                '"给学生看的草稿":"先看个位，再看十位。"}'
            ),
        }

    def fail(*_args, **_kwargs):
        pytest.fail("solver-proposed calculation must not execute")

    monkeypatch.setattr(graph, "generate", generate_explanation)
    monkeypatch.setattr(graph, "run_calculations", fail)
    result = graph.draft(default_state(student_message="解释怎样算 65+14，先别算出结果。"))
    assert result["solver_draft"]["计算请求"] == []
