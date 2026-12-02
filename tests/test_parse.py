from __future__ import annotations

import json

import pytest

from geothink_phase1.parse import (
    ParseError,
    parse_compose_output,
    parse_solver_output,
    parse_tutor_output,
    parse_verifier_output,
)


def test_parse_tutor_json_chinese_fields():
    raw = json.dumps(
        {
            "动作": "下一步提示",
            "教学要求": "只给提示",
            "题目": "△ABC 面积 175",
            "已确认条件": ["D 在 AB 上"],
            "已确认步骤": [],
            "学生卡住的位置": "面积比",
            "给学生的说明": "",
        },
        ensure_ascii=False,
    )
    parsed = parse_tutor_output(raw)
    assert parsed["动作"] == "下一步提示"
    assert parsed["教学要求"] == "只给提示"
    assert parsed["题目"] == "△ABC 面积 175"
    assert parsed["已确认条件"] == ["D 在 AB 上"]
    assert parsed["学生卡住的位置"] == "面积比"
    assert "action" not in parsed


def test_parse_tutor_labeled_text_fallback():
    raw = """动作: 追问
教学要求: 先问清题目
题目: 未确定
已确认条件:
无
已确认步骤:
无
学生卡住的位置:
给学生的说明: 请把完整题目再说一遍。
"""
    parsed = parse_tutor_output(raw)
    assert parsed["动作"] == "追问"
    assert "请把完整题目再说一遍" in parsed["给学生的说明"]


def test_parse_solver_and_empty_calc_request():
    raw = """{
      "关键推导": ["2/5＝ADC/ABC，本轮不进入草稿"],
      "计算请求": "无",
      "给学生看的草稿": "只比较 △ADC 和 △ABC。"
    }"""
    parsed = parse_solver_output(raw)
    assert parsed["计算请求"] == []
    assert parsed["给学生看的草稿"].startswith("只比较")
    assert "关键推导" in parsed


def test_parse_solver_fenced_json():
    raw = """```json
{"关键推导": ["a"], "计算请求": ["175*6/35"], "给学生看的草稿": "正文"}
```"""
    parsed = parse_solver_output(raw)
    assert parsed["计算请求"] == ["175*6/35"]


def test_parse_verifier_conclusions():
    raw = json.dumps(
        {"结论": "需修改", "问题列表": [{"位置": "第1步", "问题": "绑错", "修改理由": "2/5 不是 ADE/ABC"}], "对主助手的建议": "返工"},
        ensure_ascii=False,
    )
    parsed = parse_verifier_output(raw)
    assert parsed["结论"] == "需修改"
    assert parsed["对主助手的建议"] == "返工"
    assert parsed["问题列表"][0]["问题"] == "绑错"


def test_parse_verifier_rejects_unknown_conclusion():
    with pytest.raises(ParseError):
        parse_verifier_output('{"结论": "大概对了", "问题列表": [], "对主助手的建议": ""}')


def test_parse_compose_output_json_and_plain():
    assert parse_compose_output('{"给学生的说明": "先比较底边。"}') == "先比较底边。"
    assert parse_compose_output("先比较底边。") == "先比较底边。"
