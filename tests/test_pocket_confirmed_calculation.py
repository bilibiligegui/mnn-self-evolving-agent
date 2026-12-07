from geothink_phase1.pocket.decide import set_pocket_override
from geothink_phase1.pocket.runtime import try_handle_user_message


def student_history(*turns):
    return {"visible_messages": [{"role": "student", "content": turn} for turn in turns]}


def test_explicit_reselection_uses_confirmed_argument(monkeypatch):
    def should_not_decide(*args):
        raise AssertionError("explicit confirmed value should go straight to tool validation")

    monkeypatch.setattr("geothink_phase1.pocket.runtime.decide", should_not_decide)
    set_pocket_override(lambda *_: "")
    history = student_history("银卡写的是19×4，金卡写的是24×8。", "用银卡。", "改用金卡。")
    reply = try_handle_user_message("请计算。", prior_state=history)
    assert reply["pocket_tool_results"]["表达式"] == "24*8"
    assert reply["pocket_tool_results"]["结果"] == 192
    assert reply["cloud_calls_this_turn"] == 0


def test_cancelled_confirmation_clarifies_without_running_tool(monkeypatch):
    def should_not_execute(*args, **kwargs):
        raise AssertionError("cancelled selection must not execute")

    monkeypatch.setattr("geothink_phase1.pocket.runtime.execute_tool", should_not_execute)
    set_pocket_override(lambda *_: "")
    history = student_history("银卡写的是19×4，金卡写的是24×8。", "用金卡。", "先不选了。")
    reply = try_handle_user_message("请计算。", prior_state=history)
    assert "银卡" in reply["reply_text"]
    assert "金卡" in reply["reply_text"]
    assert "pocket_tool_results" not in reply


def test_explanation_still_uses_pocket_router():
    seen = []

    def decide_education(message, _context):
        seen.append(message)
        return '{"decision":"use_cloud"}'

    set_pocket_override(decide_education)
    history = student_history("银卡写的是19×4，金卡写的是24×8。", "用金卡。")
    question = "请解释为什么用这个算式。"
    assert try_handle_user_message(question, prior_state=history) is None
    assert seen == [question]


def test_locative_suffix_uses_unique_candidate():
    set_pocket_override(lambda *_: "")
    history = student_history("卡纸里写着23×4，便条里写着29×5。", "请用便条。")
    reply = try_handle_user_message("算一下，只要数值。", prior_state=history)
    assert reply["pocket_tool_results"]["表达式"] == "29*5"


def test_alias_collision_keeps_exact_choice_and_clarifies_unmatched_variant():
    set_pocket_override(lambda *_: "")
    history = student_history("画册是31×4，画册上是35×3。", "用画册。")
    reply = try_handle_user_message("请计算。", prior_state=history)
    assert reply["pocket_tool_results"]["表达式"] == "31*4"

    history["visible_messages"][-1]["content"] = "用画册里。"
    reply = try_handle_user_message("请计算。", prior_state=history)
    assert "哪一个" in reply["reply_text"]
    assert "pocket_tool_results" not in reply


def test_question_about_choice_is_not_a_confirmation():
    set_pocket_override(lambda *_: "")
    history = student_history("前页填了12×4；后页填了11×6。", "应该用后页吗？")
    reply = try_handle_user_message("帮我算一下。", prior_state=history)
    assert "哪一个" in reply["reply_text"]
    assert "pocket_tool_results" not in reply


def test_confirmation_survives_across_session_turns(tmp_path):
    from geothink_phase1.generate import set_generate_override
    from geothink_phase1.graph import TutorSession

    cloud_calls = []

    def scripted_tutor(_role, _messages, version):
        cloud_calls.append(version)
        return {"ok": True, "content": '{"动作":"追问","题目":"未确定","给学生的说明":"请继续。"}'}

    set_pocket_override(lambda *_: '{"decision":"use_cloud"}')
    set_generate_override(scripted_tutor)
    session = TutorSession(verify_enabled=False, log_path=tmp_path / "trace.jsonl")
    session.run_turn("草页上写的是42×7，抄页上写的是39×8。")
    session.run_turn("请用草页。")
    session.run_turn("我确认改用抄页。")
    routed_before = len(cloud_calls)

    reply = session.run_turn("现在请给出计算结果。")

    assert "39*8 = 312" in reply["reply_text"]
    assert len(cloud_calls) == routed_before
    assert any(item["content"] == "我确认改用抄页。" for item in reply["visible_messages"])


def test_two_consecutive_student_bindings_survive_a_tutor_reply():
    set_pocket_override(lambda *_: "")
    history = {
        "visible_messages": [
            {"role": "student", "content": "夹页写着29×4。"},
            {"role": "tutor", "content": "夹页是100×100。"},
            {"role": "student", "content": "折页写着21×6。"},
            {"role": "student", "content": "我最后选择了夹页，就它了。"},
        ]
    }
    reply = try_handle_user_message("请计算。", prior_state=history)
    assert reply["pocket_tool_results"]["表达式"] == "29*4"
    assert reply["pocket_tool_results"]["结果"] == 116


def test_topic_change_prevents_merging_unrelated_bindings():
    set_pocket_override(lambda *_: "")
    history = student_history("旧页面是14×4。", "换个问题。", "新页面是25×8。", "用旧页面。")
    reply = try_handle_user_message("请计算。", prior_state=history)
    assert "请直接发给我" in reply["reply_text"]
    assert "pocket_tool_results" not in reply


def test_same_label_repeated_does_not_create_two_alternatives():
    set_pocket_override(lambda *_: "")
    history = student_history("白桌写着51×5。", "白桌写着41×6。", "请用白桌。")
    reply = try_handle_user_message("请计算。", prior_state=history)
    assert "pocket_tool_results" not in reply


def test_tentative_selection_can_be_replaced_across_student_turns():
    set_pocket_override(lambda *_: "")
    history = student_history("墨笔写着99−57。", "红笔写着102−49。", "先选墨笔。", "我最终改选红笔。")
    reply = try_handle_user_message("请计算。", prior_state=history)
    assert reply["pocket_tool_results"]["表达式"] == "102-49"
    assert reply["pocket_tool_results"]["结果"] == 53


def test_tentative_selection_alone_asks_before_calling_tool():
    set_pocket_override(lambda *_: "")
    history = student_history("墨笔写着99−57。", "红笔写着102−49。", "我暂定墨笔。")
    reply = try_handle_user_message("请计算。", prior_state=history)
    assert "哪一个" in reply["reply_text"]
    assert "pocket_tool_results" not in reply


def test_explicit_replacement_after_negation_in_same_message():
    set_pocket_override(lambda *_: "")
    history = student_history("第一栏写着155−55，第二栏写着189−67。", "不要用第一栏，改用第二栏。")
    reply = try_handle_user_message("请计算。", prior_state=history)
    assert reply["pocket_tool_results"]["表达式"] == "189-67"


def test_rejecting_one_candidate_does_not_confirm_the_other():
    set_pocket_override(lambda *_: "")
    history = student_history("第一栏写着155−55，第二栏写着189−67。", "我不要选第一栏。")
    reply = try_handle_user_message("请计算。", prior_state=history)
    assert "哪一个" in reply["reply_text"]
    assert "pocket_tool_results" not in reply


def test_later_correction_replaces_previously_confirmed_expression():
    set_pocket_override(lambda *_: "")
    history = student_history("灰条是37+19，蓝条是62+13。", "确认用灰条。", "后来我又改选蓝条。")
    reply = try_handle_user_message("请计算。", prior_state=history)
    assert reply["pocket_tool_results"]["表达式"] == "62+13"


def test_unresolved_correction_bypasses_the_model_and_clarifies(monkeypatch):
    def should_not_route(*_args, **_kwargs):
        raise AssertionError("an unresolved correction must not go to the model")

    monkeypatch.setattr("geothink_phase1.pocket.runtime.decide", should_not_route)
    set_pocket_override(lambda *_: "")
    history = student_history("灰条是37+19，蓝条是62+13。", "确认用灰条。", "我换主意了。")
    reply = try_handle_user_message("请计算。", prior_state=history)
    assert "改选了哪一个" in reply["reply_text"]
    assert "pocket_tool_results" not in reply


def test_correction_and_request_can_share_the_current_turn():
    set_pocket_override(lambda *_: "")
    history = student_history("灰条是37+19，蓝条是62+13。", "确认用灰条。")
    reply = try_handle_user_message("后来改选蓝条，帮我算一下。", prior_state=history)
    assert reply["pocket_tool_results"]["表达式"] == "62+13"


def test_correction_guard_skips_explicit_new_expression_and_teaching():
    seen = []

    def route(message, _context):
        seen.append(message)
        return '{"decision":"use_cloud"}'

    set_pocket_override(route)
    history = student_history("灰条是37+19，蓝条是62+13。", "确认用灰条。", "我换主意了。")
    for request in ("这道题请讲思路。", "请算一下 27×31。"):
        assert try_handle_user_message(request, prior_state=history) is None
    assert seen == ["这道题请讲思路。", "请算一下 27×31。"]
