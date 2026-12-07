import pytest

from geothink_phase1 import graph
from geothink_phase1.generate import set_generate_override
from geothink_phase1.pocket.decide import set_pocket_override
from geothink_phase1.pocket.runtime import try_handle_user_message
from geothink_phase1.state import default_state


DECLARATIONS = "木卡写着 46+19；竹卡写着 115-37。"
PREVIOUS_CHOICE = "我确认用木卡。"


def visible(*messages):
    return {"visible_messages": [
        {"role": "student", "content": message} if isinstance(message, str) else message
        for message in messages
    ]}


@pytest.mark.parametrize("pause", ["刚才的算式先搁着。", "我撤回之前的选择。", "先不要算，等我确认。"])
def test_a_vague_request_does_not_release_a_prior_pause(pause):
    def fail(*_args, **_kwargs):
        pytest.fail("unconfirmed calculation must stay on the local clarification path")

    set_pocket_override(fail)
    history = visible(DECLARATIONS, PREVIOUS_CHOICE, pause, "好，我知道了。")
    response = try_handle_user_message("算一下吧。", prior_state=history)
    assert "请明确" in response["reply_text"]
    assert "pocket_tool_results" not in response


def test_explicit_resume_reuses_the_last_confirmed_formula_after_a_soft_pause():
    set_pocket_override(lambda *_: '{"decision":"use_cloud"}')
    response = try_handle_user_message(
        "现在可以算了。", prior_state=visible(DECLARATIONS, PREVIOUS_CHOICE, "暂时别算这条。"),
    )
    assert response["pocket_tool_results"]["表达式"] == "46+19"


def test_a_cancelled_choice_requires_new_confirmation_even_after_resume():
    set_pocket_override(lambda *_: '{"decision":"use_cloud"}')
    response = try_handle_user_message(
        "继续算刚才那条。", prior_state=visible(DECLARATIONS, PREVIOUS_CHOICE, "刚才的决定作废。"),
    )
    assert "请明确" in response["reply_text"]
    assert "pocket_tool_results" not in response


def test_an_explicit_new_expression_takes_precedence_after_a_pause():
    set_pocket_override(lambda *_: '{"decision":"use_cloud"}')
    response = try_handle_user_message(
        "换个算式，请计算 83-14。", prior_state=visible(DECLARATIONS, PREVIOUS_CHOICE, "先别算。"),
    )
    assert response["pocket_tool_results"]["表达式"] == "83-14"


def test_tutor_cannot_release_a_student_pause():
    set_pocket_override(lambda *_: '{"decision":"use_cloud"}')
    history = visible(
        DECLARATIONS, PREVIOUS_CHOICE, "先别算。", {"role": "tutor", "content": "现在可以算了。"},
    )
    response = try_handle_user_message("请计算。", prior_state=history)
    assert "请明确" in response["reply_text"]


def test_session_confirms_new_choice_without_executing_and_uses_it_on_next_request(tmp_path):
    set_pocket_override(lambda *_: '{"decision":"use_cloud"}')
    set_generate_override(lambda *_: {
        "ok": True, "content": '{"动作":"追问","题目":"未确定","给学生的说明":"请继续。"}',
    })
    session = graph.TutorSession(verify_enabled=False, log_path=tmp_path / "turns.jsonl")
    for turn in (DECLARATIONS, PREVIOUS_CHOICE):
        session.run_turn(turn)
    assert "撤回" in session.run_turn("我撤回之前的选择。")["reply_text"]
    assert "确认" in session.run_turn("我改用竹卡。")["reply_text"]
    reply = session.run_turn("算一下。")
    assert "115-37 = 78" in reply["reply_text"]


def test_graph_respects_a_historical_pause_when_the_solver_proposes_arithmetic(monkeypatch):
    def fail(*_args, **_kwargs):
        pytest.fail("cloud solver must not trigger the local calculator during a pause")

    monkeypatch.setattr(graph, "run_calculations", fail)
    monkeypatch.setattr(graph, "generate", lambda *_: {
        "ok": True,
        "content": '{"关键推导":["可先解释"],"计算请求":["46+19"],"给学生看的草稿":"先看算式结构。"}',
    })
    message = "给我一点几何提示。"
    state = default_state(student_message=message)
    state.update(visible(DECLARATIONS, PREVIOUS_CHOICE, "先别算这条。", message))
    assert graph.draft(state)["solver_draft"]["计算请求"] == []
