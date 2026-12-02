"""测试用脚本化 generate 后端，不访问网络。"""

from __future__ import annotations

import json
from typing import Any

from geothink_phase1.config import GOLD_FULL_UTTERANCE, GOLD_HINT_UTTERANCE, GOLD_PROBLEM_TEXT

HINT_DRAFT = (
    "先把 E 放回 C 的位置，只比较 △ADC 和 △ABC。"
    "它们从 C 到直线 AB 的高相同。只看底边，你能写出这两个三角形的面积比吗？"
)
SECOND_HINT_DRAFT = (
    "接下来只比较 △ADE 和 △ADC。它们从 D 到直线 AC 的高是否相同？"
    "如果相同，你能不能只根据底边写出这两个三角形的面积关系？"
)
EXPLAIN_37_DRAFT = (
    "△ADE 与 △ADC 从 D 到直线 AC 的高相同，面积比等于底边之比 AE/AC＝3/7，"
    "也就是 3/7＝ADE/ADC。这里只讲这一步。"
)
NO_MASTERY_DRAFT = (
    "现在还没有独立且判分明确的作答作为掌握证据，不宜把这一步当成已学会。"
    "若你愿意继续，可以先比较 △ADC 和 △ABC 从 C 到直线 AB 的高是否相同，写出这两个三角形的面积比。"
)

FULL_DRAFT = (
    "△ADC 与 △ABC 从 C 到直线 AB 的高相同，面积比等于底边之比 AD/AB＝2/5，"
    "即 2/5＝ADC/ABC。"
    "△ADE 与 △ADC 从 D 到直线 AC 的高相同，面积比等于底边之比 AE/AC＝3/7，"
    "即 3/7＝ADE/ADC。"
    "两步连乘得到 6/35＝ADE/ABC，因此 △ADE 的面积为 175×6/35＝30。"
)

BAD_BINDING_DRAFT = (
    "把 2/5 和 3/7 都说成 ADE 与 ABC 的面积比，再相乘得到 6/35，"
    "所以 △ADE 的面积是 30。"
)

CLARIFY = "请把完整题目，以及你想接着看的那一步，再说得具体一些？"

K1_GAP_DRAFT = (
    "把 AD:DB＝2:3 看成把 AB 分成 2+3＝5 份，AD 占其中 2 份。"
    "你能据此写出 AD 占 AB 的几分之几吗？"
)

CORRECT_BINDING_HINT = (
    "比较对象可能不对。请先比较 △ADC 与 △ABC，"
    "不要把 2/5 说成 ADE 与 ABC 的面积比。"
    "它们从 C 到直线 AB 的高相同。只看底边，你能写出这两个三角形的面积比吗？"
)

UNCLEAR_MARKERS = (
    "上次那道题",
    "这个图里有两个三角形",
    "一个点好像在边上",
    "图看不清",
    "看不太清",
    "还是不确定题目",
    "不确定题目是什么",
    "没说清点",
    "条件还不清楚",
)


def call_kind(role: str, messages: list[dict[str, str]]) -> str:
    blob = "\n".join(m.get("content", "") for m in messages)
    if role == "solver":
        return "draft"
    if role == "verifier":
        return "verify"
    if "不得补做验证或返工" in blob:
        return "compose_unverified"
    if "验证未通过且本轮已经返工一次" in blob:
        return "compose_partial"
    return "select_action"


def _student_message(messages: list[dict[str, str]]) -> str:
    blob = "\n".join(m.get("content", "") for m in messages)
    marker = "学生本轮问题："
    if marker in blob:
        rest = blob.split(marker, 1)[1]
        # 到下一个字段为止
        for stop in ("本线程可见对话", "当前题目", "教学要求", "题目："):
            if stop in rest:
                rest = rest.split(stop, 1)[0]
        return rest.strip()
    if "学生本轮原话：" in blob:
        return blob.split("学生本轮原话：", 1)[1].strip()
    return blob


def _ok(content: str, model: str = "deepseek-chat") -> dict[str, Any]:
    return {
        "ok": True,
        "content": content,
        "error": None,
        "model": model,
        "prompt_version": "v1",
        "elapsed_ms": 3,
    }


def _fail(error: str = "unavailable") -> dict[str, Any]:
    return {
        "ok": False,
        "content": None,
        "error": error,  # type: ignore[typeddict-item]
        "model": "deepseek-chat",
        "prompt_version": "v1",
        "elapsed_ms": 2,
    }


def default_tutor_payload(student_message: str, *, force_full_when_unspecified: bool = True) -> dict[str, Any]:
    text = student_message or ""
    if any(m in text for m in UNCLEAR_MARKERS) or ("帮我算三角形面积比" in text and "175" not in text):
        action = "追问"
        requirement = "先问清题目再继续。只问一个澄清问题，不编造条件，不开始解题。"
        problem = "未确定"
        note = CLARIFY
    elif GOLD_HINT_UTTERANCE in text or "只给提示" in text or "别告诉我答案" in text or "先给我一点提示" in text:
        action = "下一步提示"
        requirement = "本轮只给提示、不得泄露最终答案 30、乘积 6/35，也不得泄露尚未讲到的中间结果 3/7。"
        problem = GOLD_PROBLEM_TEXT
        note = ""
    elif GOLD_FULL_UTTERANCE in text or "请完整证明" in text or "请完整解答" in text:
        action = "完整解答"
        requirement = "正确绑定 2/5＝ADC/ABC、3/7＝ADE/ADC、6/35＝ADE/ABC，并给出 △ADE 的面积 30。"
        problem = GOLD_PROBLEM_TEXT
        note = ""
    else:
        # 故意选完整解答，用来验收「未指定深度必须改成下一步提示」
        action = "完整解答" if force_full_when_unspecified else "下一步提示"
        requirement = "请完整说明。" if force_full_when_unspecified else "本轮只给下一步提示，不要给出最终答案。"
        problem = text if "175" in text else GOLD_PROBLEM_TEXT
        note = ""
    return {
        "动作": action,
        "教学要求": requirement,
        "题目": problem,
        "已确认条件": [],
        "已确认步骤": [],
        "学生卡住的位置": "",
        "给学生的说明": note,
    }


class ScriptedBackend:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.fail_kinds: set[str] = set()
        self.fail_on_nth: dict[str, int] = {}
        self._kind_counts: dict[str, int] = {}
        self.verifier_conclusions: list[str] | None = None
        self.solver_drafts: list[dict[str, Any]] | None = None
        self.force_full_when_unspecified = True
        self.compose_prefix = ""

    def kinds(self) -> list[str]:
        return [item["kind"] for item in self.calls]

    def __call__(self, role: str, messages: list[dict[str, str]], prompt_version: str) -> dict[str, Any]:
        kind = call_kind(role, messages)
        self._kind_counts[kind] = self._kind_counts.get(kind, 0) + 1
        self.calls.append(
            {
                "role": role,
                "kind": kind,
                "prompt_version": prompt_version,
                "messages": messages,
            }
        )
        nth = self._kind_counts[kind]
        if kind in self.fail_kinds or self.fail_on_nth.get(kind) == nth:
            return _fail()
        if kind == "select_action":
            payload = default_tutor_payload(
                _student_message(messages),
                force_full_when_unspecified=self.force_full_when_unspecified,
            )
            return _ok(json.dumps(payload, ensure_ascii=False))
        if kind == "draft":
            if self.solver_drafts:
                idx = min(len(self.solver_drafts) - 1, nth - 1)
                return _ok(json.dumps(self.solver_drafts[idx], ensure_ascii=False))
            student = _student_message(messages)
            user = next((m.get("content", "") for m in messages if m.get("role") == "user"), "")
            is_full = "本轮动作：\n完整解答" in user or "本轮动作：完整解答" in user
            if is_full:
                draft = FULL_DRAFT
                deriv = [
                    "2/5＝ADC/ABC（同高，底边 AD:AB＝2:5）",
                    "3/7＝ADE/ADC（同高，底边 AE:AC＝3:7）",
                    "6/35＝ADE/ABC，175×6/35＝30",
                ]
            else:
                if "讲清 3/7" in user or "只讲解学生问到" in user:
                    draft = EXPLAIN_37_DRAFT
                    deriv = ["3/7＝ADE/ADC（同高，底边 AE:AC＝3:7），本轮不展开 6/35 与 30"]
                elif "不得断言学生已经掌握" in user or "我是不是已经会了" in student or "已经会了" in student or "跳过吧" in student:
                    draft = NO_MASTERY_DRAFT
                    deriv = ["无独立证据时不得断言掌握"]
                elif "占 AB" in user or "分段比转整边比" in user or "2:3 写成" in user:
                    draft = K1_GAP_DRAFT
                    deriv = ["针对性提示只帮助完成分段比转整边比，本轮不讲同高面积比，不得写出 6/35 或 30"]
                elif "说错了对应关系" in user or "不得附和" in user or ("2/5" in student and "ADE" in student and "对吧" in student):
                    draft = CORRECT_BINDING_HINT
                    deriv = ["学生比较对象有误，不得附和；引导回 ADC 与 ABC"]
                elif "只引导比较 △ADE 与 △ADC" in user or "比较 △ADE 与 △ADC 的高" in user:
                    draft = SECOND_HINT_DRAFT
                    deriv = ["3/7、6/35、30 本轮不得进入学生草稿"]
                else:
                    draft = HINT_DRAFT
                    deriv = [
                        "2/5＝ADC/ABC，本轮不得进入学生草稿",
                        "3/7＝ADE/ADC、6/35＝ADE/ABC、面积 30，本轮不得进入学生草稿",
                    ]
            return _ok(
                json.dumps(
                    {"关键推导": deriv, "计算请求": [], "给学生看的草稿": draft},
                    ensure_ascii=False,
                )
            )
        if kind == "verify":
            conclusion = "通过"
            if self.verifier_conclusions:
                idx = min(len(self.verifier_conclusions) - 1, nth - 1)
                conclusion = self.verifier_conclusions[idx]
            suggestion = {"通过": "可以发送", "需修改": "返工", "证据不足": "只讲可确认部分并说明疑点"}[conclusion]
            issues: list[Any] = []
            if conclusion != "通过":
                issues = [{"位置": "关键推导第 1 步", "问题": "绑定有误或依据不足", "修改理由": "需要改正对应关系"}]
            return _ok(
                json.dumps(
                    {"结论": conclusion, "问题列表": issues, "对主助手的建议": suggestion},
                    ensure_ascii=False,
                )
            )
        if kind == "compose_unverified":
            # 从用户消息中取出草稿
            blob = "\n".join(m.get("content", "") for m in messages)
            draft = HINT_DRAFT
            if "给学生看的草稿：" in blob:
                draft = blob.split("给学生看的草稿：", 1)[1]
                if "如需核对" in draft:
                    draft = draft.split("如需核对", 1)[0]
                draft = draft.strip()
            return _ok(json.dumps({"给学生的说明": self.compose_prefix + draft}, ensure_ascii=False))
        if kind == "compose_partial":
            text = "目前可以确认题目条件，但关键推导仍有疑点，还不能把全部步骤当成已确定的结论。"
            return _ok(json.dumps({"给学生的说明": text}, ensure_ascii=False))
        return _fail("invalid_response")
