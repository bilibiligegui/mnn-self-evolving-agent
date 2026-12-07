import pytest

from geothink_phase1.pocket.current_expression import explicit_single_expression
from geothink_phase1.pocket.decide import set_pocket_override
from geothink_phase1.pocket.runtime import try_handle_user_message


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("换个算式，请计算：８４÷７。", "84/7"),
        ("麻烦算一下 (42−12)÷(-5)，只要结果。", "(42-12)/(-5)"),
        ("请计算 2.5×4.8。", "2.5*4.8"),
        ("请计算其中的 12+5 还是 13+6？", None),
        ("不要算 12+5。", None),
        ("请计算 12+5 和 13+6。", None),
        ("请计算 12+5，解释为什么这样列式。", None),
        ("请计算 4(3)+1。", None),
        ("请计算 7+8//2。", None),
    ],
)
def test_explicit_single_expression(message, expected):
    assert explicit_single_expression(message) == expected


@pytest.mark.parametrize(("tool", "arg"), [("evaluate_expression", "expr"), ("calc_tool", "计算")])
def test_current_expression_replaces_stale_calculation_argument(tool, arg):
    import json

    set_pocket_override(lambda *_: json.dumps(
        {"decision": "call_tool", "tool": tool, "arguments": {arg: "19+3"}},
    ))
    history = {"visible_messages": [{"role": "student", "content": "先算 19+3。"}]}
    state = try_handle_user_message("换道题，请计算 87−14。", prior_state=history)
    assert state["pocket_tool_results"] == {"表达式": "87-14", "结果": 73, "ok": True}


def test_batch_tool_still_executes_the_full_request():
    set_pocket_override(lambda *_: (
        '{"decision":"call_tool","tool":"calc_tool","arguments":{"items":["9+6","15-2"]}}'
    ))
    state = try_handle_user_message("请分别计算 9+6、15-2。")
    assert [item["结果"] for item in state["pocket_tool_results"]["results"]] == [15, 13]


def test_cloud_routing_remains_in_control():
    set_pocket_override(lambda *_: '{"decision":"use_cloud"}')
    assert try_handle_user_message("换个算式，请计算 16*3。") is None
