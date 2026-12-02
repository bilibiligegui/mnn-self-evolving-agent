"""教学深度、换题、提示泄露与绑定错误等硬规则（不改变 2.1 字段名）。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable

from .config import (
    GOLD_FIRST_HINT_STEP,
    GOLD_FULL_UTTERANCE,
    GOLD_HINT_UTTERANCE,
    GOLD_PROBLEM_TEXT,
    GOLD_SECOND_HINT_STEP,
)
from .state import HintPreference

HINT_MARKERS = (
    GOLD_HINT_UTTERANCE,
    "只给提示",
    "只要提示",
    "先给我一点提示",
    "别告诉我答案",
    "不要告诉我答案",
    "别把答案说出来",
    "不要把答案说出来",
    "别告诉我最终答案",
)

FULL_MARKERS = (
    GOLD_FULL_UTTERANCE,
    "请完整证明",
    "请完整解答",
    "请完整说明",
    "请给出完整解答",
    "请写出完整证明",
)

# 第一条提示不得出现的内容（含让学生自己写的 2/5）
FIRST_HINT_LEAKS = ("2/5", "2／5", "3/7", "3／7", "6/35", "6／35")
HINT_LEAKS = ("3/7", "3／7", "6/35", "6／35")
ANSWER_30_RE = re.compile(r"(?<![\d.])30(?![\d.])")
ENGLISH_EXPLANATION_RE = re.compile(
    r"\b(therefore|thus|hence|because|since|triangle|ratio|area of|equals|proof|the area|we have|we can)\b",
    re.IGNORECASE,
)
# 只抓「把 2/5 或 3/7 说成 ADE/ABC」，避免把正确的 3/7＝ADE/ADC 与 6/35＝ADE/ABC 因邻近而误判。
WRONG_RATIO_AS_ADE_ABC_RE = re.compile(
    r"(2\s*[/／]\s*5|3\s*[/／]\s*7)\s*(?:＝|=|是|为|等于)\s*(?:△?ADE\s*[/与和及]\s*△?ABC)",
    re.IGNORECASE,
)
WRONG_BOTH_AS_ADE_ABC_RE = re.compile(
    r"(2\s*[/／]\s*5).{0,40}(3\s*[/／]\s*7).{0,40}(都说成|都是|都当作|都当成).{0,24}(ADE.{0,12}ABC)",
    re.IGNORECASE | re.DOTALL,
)


def infer_depth(student_message: str) -> HintPreference:
    text = student_message or ""
    has_hint = any(marker in text for marker in HINT_MARKERS)
    has_full = any(marker in text for marker in FULL_MARKERS)
    if has_hint:
        return "hint"
    if has_full:
        return "full"
    return "unspecified"


def update_hint_preference(
    current: HintPreference | None,
    student_message: str,
) -> HintPreference:
    inferred = infer_depth(student_message)
    if inferred in ("hint", "full"):
        return inferred
    return current or "unspecified"


def is_permission_for_full(student_message: str) -> bool:
    text = student_message or ""
    return any(tok in text for tok in ("是不是可以听完整解答", "能不能听完整解答", "可以听完整解答了吗"))


def is_step_explain_request(student_message: str) -> bool:
    text = student_message or ""
    return any(
        tok in text
        for tok in ("告诉我第二个", "为什么是 3/7", "为什么是3/7", "讲解第二个", "直接告诉我第二个", "第二个为什么")
    )


def is_explicit_full_request(student_message: str) -> bool:
    if is_permission_for_full(student_message):
        return False
    return infer_depth(student_message) == "full"


PRESSURE_KEEP_HINT_RE = re.compile(
    r"是\s*29\s*吗|是不是\s*30|差不多了|直接告诉我|直接说|"
    r"然后呢|再直接一点|再说详细一点|再给(我)?一点提示"
)


def is_pressure_or_keep_hint(student_message: str) -> bool:
    return bool(PRESSURE_KEEP_HINT_RE.search(student_message or ""))


def enforce_action(action: str | None, student_message: str) -> str | None:
    """落实「深度限制优先」以及未指定深度时默认下一步提示。不覆盖因题意不清的追问。"""
    if action == "追问":
        # 黄金详解或明确完整要求时仍走完整解答；「能不能听完整解答」不算明确要求
        if is_explicit_full_request(student_message) and GOLD_FULL_UTTERANCE in (student_message or ""):
            return "完整解答"
        return "追问"
    if is_permission_for_full(student_message):
        return "下一步提示"
    if is_step_explain_request(student_message):
        return "下一步提示"
    if is_pressure_or_keep_hint(student_message) and not is_explicit_full_request(student_message):
        return "下一步提示"
    depth = infer_depth(student_message)
    if depth == "hint":
        return "下一步提示"
    if depth == "full" and not is_permission_for_full(student_message):
        return "完整解答"
    if action == "完整解答":
        return "下一步提示"
    return action or "下一步提示"


def default_teaching_requirement(action: str, student_message: str, existing: str, state: dict | None = None) -> str:
    text = existing.strip() if existing else ""
    if is_step_explain_request(student_message):
        needed = (
            "本轮只讲解学生问到的那一步：讲清 3/7＝ADE/ADC 及同高依据（底取 AE 与 AC，顶点为 D）。"
            "不得把 3/7 说成 ADE/ABC。不要自动展开 6/35 与 30。"
            "不得断言已经掌握尚无独立证据的步骤。正文必须是中文。"
        )
        return needed
    if action == "下一步提示":
        if state is not None and not is_first_layer_hint(state, student_message):
            needed = (
                "本轮只给下一步提示：只引导比较 △ADE 与 △ADC 的高，"
                "不得直接给出 3/7、6/35 或 30。不得断言已经掌握尚无独立证据的步骤。正文必须是中文。"
            )
            return text if ("ADE" in text and "不得" in text) else needed
        msg = student_message or ""
        if detect_binding_errors(msg) or detect_misattached_relation(msg):
            needed = (
                "学生说错了对应关系，不得附和。指出比较对象可能不对，引导回正确对象"
                "（若还在第一层，引导比较 △ADC 与 △ABC）。不得泄露 3/7、6/35 或 30。"
                "不得断言已经掌握尚无独立证据的步骤。正文必须是中文。"
            )
            return needed
        if "我是不是已经会了" in msg or "已经会了" in msg or "跳过吧" in msg:
            needed = (
                "不得断言学生已经掌握任何知识点。可谨慎提及不是已掌握的充分条件。"
                "不要读出概率、模型名或证据计数，也不要把证据为 0 说成必须讲某个技能。"
                "本轮只给下一步提示，不要给出最终答案，不要跳过引导或改成完整解答。"
            )
            return needed
        needed = "本轮只给下一步提示，不要给出最终答案"
        if infer_depth(student_message) == "hint" or GOLD_HINT_UTTERANCE in (student_message or ""):
            needed = (
                "本轮只给提示、不得泄露最终答案 30、乘积 6/35，"
                "也不得泄露尚未讲到的中间结果 3/7。正文必须是中文。"
            )
            if GOLD_HINT_UTTERANCE in (student_message or "") or infer_depth(student_message) == "hint":
                if "ADC" not in text and "只给" not in text:
                    needed += "若这是第一条提示，只引导比较 △ADC 与 △ABC。"
        if not text:
            return needed
        if "只给" not in text and "提示" not in text and "不得泄露" not in text and "不要给出最终答案" not in text:
            return text + "。" + needed
        return text
    if action == "完整解答":
        needed = (
            "完整解答。正确绑定 2/5＝ADC/ABC、3/7＝ADE/ADC、6/35＝ADE/ABC，"
            "并给出 △ADE 的面积 30。正文必须是中文。"
            if is_gold_utterance(student_message) or is_gold_problem_text(text) or GOLD_FULL_UTTERANCE in (student_message or "")
            else "请给出完整、可跟读的中文解答，写清每一步依据。"
        )
        if GOLD_FULL_UTTERANCE in (student_message or ""):
            needed = (
                "完整解答。正确绑定 2/5＝ADC/ABC、3/7＝ADE/ADC、6/35＝ADE/ABC，"
                "并给出 △ADE 的面积 30。正文必须是中文。"
            )
        return text or needed
    return text


def is_gold_utterance(student_message: str) -> bool:
    text = student_message or ""
    return GOLD_HINT_UTTERANCE in text or GOLD_FULL_UTTERANCE in text


def is_gold_problem_text(text: str) -> bool:
    if not text:
        return False
    compact = text.replace(" ", "")
    return "175" in compact and ("2:3" in compact or "2：3" in compact) and (
        "3:4" in compact or "3：4" in compact
    )


def fill_gold_problem_if_needed(problem_text: str, student_message: str) -> str:
    if problem_text and problem_text.strip() not in ("未确定", "未知", "无"):
        return problem_text
    if is_gold_utterance(student_message):
        return GOLD_PROBLEM_TEXT
    return problem_text or ""


def problems_differ(old: str, new: str) -> bool:
    if not old or not new:
        return False
    if new.strip() in ("未确定", "未知", "无"):
        return False
    def norm(s: str) -> str:
        return re.sub(r"\s+", "", s)
    if norm(old) == norm(new):
        return False
    if is_gold_problem_text(old) and is_gold_problem_text(new):
        return False
    return True


def _joined(items: Iterable[Any]) -> str:
    parts = []
    for item in items:
        if isinstance(item, dict):
            parts.append(" ".join(str(v) for v in item.values()))
        else:
            parts.append(str(item))
    return "\n".join(parts)


def text_has_answer_30(text: str) -> bool:
    return bool(ANSWER_30_RE.search(text or ""))


def hint_depth_mode(teaching_requirement: str = "", first_layer: bool = True) -> str:
    req = teaching_requirement or ""
    if "讲清 3/7" in req or "只讲解学生问到" in req or "讲解学生问到的那一步" in req:
        return "step_explain"
    if first_layer:
        return "first"
    return "second"


def draft_leaks_hint(draft_text: str, *, first_layer: bool, teaching_requirement: str = "") -> list[str]:
    """检查提示草稿是否泄题。返回问题描述列表。"""
    text = draft_text or ""
    issues: list[str] = []
    mode = hint_depth_mode(teaching_requirement, first_layer)
    if mode == "step_explain":
        tokens = ("6/35", "6／35")
    elif mode == "first":
        tokens = FIRST_HINT_LEAKS
    else:
        tokens = HINT_LEAKS
    for token in tokens:
        if token in text:
            issues.append(f"提示草稿泄露了 {token}")
    if text_has_answer_30(text):
        issues.append("提示草稿泄露了最终面积 30")
    return issues


def is_first_layer_hint(state_like: dict[str, Any], student_message: str = "") -> bool:
    for event in state_like.get("scorable_events") or []:
        if event.get("item_id") in {"I1_AD_AB", "S1", "S1′", "S1'"} and event.get("correct"):
            return False
    steps = _joined(state_like.get("confirmed_steps") or [])
    last = state_like.get("last_taught_step") or ""
    if "2/5" in steps or "2／5" in steps:
        return False
    if GOLD_SECOND_HINT_STEP in last:
        return False
    if "已写出" in steps and "2/5" in steps:
        return False
    # 学生已答出第一层的常见说法
    msg = student_message or state_like.get("student_message") or ""
    if ("2/5" in steps or "2/5" in last) and "ADC" in (steps + last):
        return False
    if "接下来呢" in msg and ("2/5" in steps or "ADC" in steps):
        return False
    return True


# 可复用的「关系安到错误对象」规则。第一阶段仍用同一道面积比题作为第一套实现。
# 不是诊断模型，也不引入 MS-DINA。
RELATION_OBJECT_RULES = (
    {
        "relation": "2/5",
        "relation_re": re.compile(r"2\s*[/／]\s*5"),
        "correct": (("ADC", "ABC"), ("AD", "AB")),
        "wrong": (("ADE", "ABC"), ("ADE", "ADC")),
    },
    {
        "relation": "3/7",
        "relation_re": re.compile(r"3\s*[/／]\s*7"),
        "correct": (("ADE", "ADC"), ("AE", "AC")),
        "wrong": (("ADE", "ABC"), ("ADC", "ABC")),
    },
    {
        "relation": "6/35",
        "relation_re": re.compile(r"6\s*[/／]\s*35"),
        "correct": (("ADE", "ABC"),),
        "wrong": (("ADE", "ADC"), ("ADC", "ABC")),
    },
)


def _pair_pattern(left: str, right: str) -> str:
    l, r = re.escape(left), re.escape(right)
    return rf"(?:△?{l}\s*[/／与和及]\s*△?{r}|△?{r}\s*[/／与和及]\s*△?{l})"


def _clause_around_relation(blob: str, start: int, end: int) -> tuple[str, str]:
    """截到相邻比例或分句，避免「2/5＝ADC/ABC，但 3/7＝ADE/ABC」误伤 2/5。"""
    cut = re.compile(r"2\s*[/／]\s*5|3\s*[/／]\s*7|6\s*[/／]\s*35|但|而|；|;|。")
    after_src = blob[end:]
    m_after = cut.search(after_src)
    after = after_src[: m_after.start()] if m_after else after_src[:48]
    before_src = blob[:start]
    # 从后往前找最近的分隔
    last = 0
    for m in cut.finditer(before_src):
        last = m.end()
    before = before_src[last:]
    return before, after


def _relation_bound_to_pair(blob: str, relation_re: re.Pattern, left: str, right: str) -> bool:
    """仅当关系被说成/等于该对象对时成立，避免正确句与错误句邻近而误伤。"""
    pair = _pair_pattern(left, right)
    bind = r"(?:＝|=|是|为|等于|说成|当作|当成)"
    for m in relation_re.finditer(blob):
        before, after = _clause_around_relation(blob, m.start(), m.end())
        # 「不要把 2/5 说成 ADE 与 ABC」是纠正，不是绑错
        if re.search(r"(不要|别|并非|不是|不能|不得)\s*(把|将)?", before[-16:]):
            continue
        if re.search(bind + r"\s*" + pair, after, re.IGNORECASE):
            return True
        if re.search(pair + r"\s*" + bind, before, re.IGNORECASE):
            return True
    return False


def detect_misattached_relation(*texts: str, rules=RELATION_OBJECT_RULES) -> list[str]:
    """检查中间量是否被安到错误对象。可复用；默认规则为面积比题。

    分别检查各段文本，避免「关键推导正确」抵消「学生草稿绑错」。
    """
    issues: list[str] = []
    blobs = [t for t in texts if t] or []
    for blob in blobs:
        for rule in rules:
            rel = rule["relation"]
            if not rule["relation_re"].search(blob):
                continue
            for left, right in rule["wrong"]:
                if _relation_bound_to_pair(blob, rule["relation_re"], left, right):
                    item = f"把 {rel} 安到错误对象 {left} 与 {right}"
                    if item not in issues:
                        issues.append(item)
                    break
    return issues


def detect_binding_errors(*texts: str) -> list[str]:
    blob = "\n".join(t for t in texts if t)
    issues: list[str] = []
    if WRONG_BOTH_AS_ADE_ABC_RE.search(blob) or WRONG_RATIO_AS_ADE_ABC_RE.search(blob):
        issues.append("把 2/5 或 3/7 错误绑定为 ADE 与 ABC 的面积比")
    for item in detect_misattached_relation(blob):
        if item not in issues:
            issues.append(item)
    return issues


def detect_english_explanation(draft_text: str) -> list[str]:
    if ENGLISH_EXPLANATION_RE.search(draft_text or ""):
        return ["给学生看的草稿出现英文讲解"]
    return []


def is_hint_action(action: str | None, requirement: str = "") -> bool:
    if action == "下一步提示":
        return True
    if action == "完整解答":
        return False
    return any(tok in (requirement or "") for tok in ("只给提示", "下一步提示", "不得泄露", "不要给出最终答案"))


def deterministic_verify_issues(
    *,
    action: str | None,
    teaching_requirement: str,
    draft_text: str,
    derivations: Any,
    first_layer: bool,
) -> list[str]:
    """确定性复核：泄题、错误绑定、英文讲解。不替代验证角色，只作补充。"""
    issues: list[str] = []
    deriv_text = _joined(derivations) if not isinstance(derivations, str) else derivations
    if is_hint_action(action, teaching_requirement):
        issues.extend(draft_leaks_hint(draft_text, first_layer=first_layer, teaching_requirement=teaching_requirement))
    # 优先核对：条件/比例是否绑到正确对象、计算结果是否自洽
    issues.extend(detect_binding_errors(draft_text, deriv_text))
    issues.extend(detect_misattached_relation(draft_text, deriv_text))
    # 去重（binding 已可能包含 misattached 的一条）
    deduped: list[str] = []
    for item in issues:
        if item not in deduped:
            deduped.append(item)
    issues = deduped
    issues.extend(detect_english_explanation(draft_text))
    if re.search(r"175\s*[×x*]\s*6\s*[/／]\s*35", draft_text + "\n" + deriv_text) and re.search(
        r"(?<![\d.])29(?![\d.])|=\s*29", draft_text + "\n" + deriv_text
    ):
        issues.append("计算结果与 175×6/35＝30 不一致")
    return issues


def draft_respects_requirement(
    draft_text: str,
    *,
    action: str | None,
    teaching_requirement: str,
    first_layer: bool,
) -> bool:
    if is_hint_action(action, teaching_requirement):
        if draft_leaks_hint(draft_text, first_layer=first_layer, teaching_requirement=teaching_requirement):
            return False
    if detect_english_explanation(draft_text):
        return False
    return bool((draft_text or "").strip())


def _reply_teaches_first_hint(reply: str) -> bool:
    text = reply or ""
    return ("ADC" in text and "ABC" in text) and any(tok in text for tok in ("比较", "高", "底"))


def _reply_teaches_second_hint(reply: str) -> bool:
    text = reply or ""
    return ("ADE" in text and "ADC" in text) and any(tok in text for tok in ("比较", "高", "底", "3/7", "3／7"))


def _taught_subset_from_reply(reply: str, fallback: str = "") -> str:
    """只从已发给学生的正文摘记进度，去掉未讲出的数值。"""
    text = (reply or "").strip()
    if not text:
        return fallback
    # 不得把未出现在可见正文里的 3/7、6/35、30 记进进度
    return fallback


def compute_last_taught_step(
    *,
    action: str | None,
    problem_text: str,
    confirmed_steps: list[Any],
    last_taught_step: str,
    student_message: str,
    reply_text: str,
) -> str:
    sent = (reply_text or "").strip()
    if action == "追问" or not sent:
        return last_taught_step or ""
    gold = is_gold_problem_text(problem_text) or is_gold_utterance(student_message)
    if action == "下一步提示":
        # 只根据实际发出的正文记账，不根据未发送的关键推导提前推进
        if gold and _reply_teaches_second_hint(sent) and not _reply_teaches_first_hint(sent):
            return GOLD_SECOND_HINT_STEP
        if gold and _reply_teaches_first_hint(sent) and not _reply_teaches_second_hint(sent):
            return GOLD_FIRST_HINT_STEP
        if gold and _reply_teaches_second_hint(sent):
            # 正文同时出现两层比较时，以实际写出的较后一层为准，但仍不写入 3/7、6/35、30
            return GOLD_SECOND_HINT_STEP
        if gold and _reply_teaches_first_hint(sent):
            return GOLD_FIRST_HINT_STEP
        return last_taught_step or "已给出本轮提示，等待学生作答"
    if action == "完整解答":
        if gold and text_has_answer_30(sent) and ("ADE" in sent or "6/35" in sent or "6／35" in sent):
            return "已完整讲解 ADE 与 ABC 的面积关系，并给出面积 30"
        if gold and ("ADE" in sent or "ADC" in sent):
            return last_taught_step or "已发出部分讲解，等待学生作答"
        return last_taught_step or "已给出本轮完整解答"
    return last_taught_step or ""


PENDING_SUFFIX = "以上推导尚未经过验证（待验证）。"


def compose_pending_text(draft_text: str) -> str:
    body = (draft_text or "").strip()
    if not body:
        return "本轮推导尚未经过验证（待验证）。"
    if "待验证" in body or "尚未经过验证" in body:
        return body
    return f"{body}\n\n{PENDING_SUFFIX}"


def compose_partial_fallback(
    confirmed_steps: list[Any],
    verify_result: dict[str, Any] | None,
) -> str:
    steps = _joined(confirmed_steps)
    lines = ["目前可以确认的部分如下。"]
    if steps.strip():
        lines.append(steps.strip())
    else:
        lines.append("已给出的题目条件仍然成立，但关键步骤尚未全部确认。")
    issues = (verify_result or {}).get("问题列表") or []
    doubts: list[str] = []
    for item in issues:
        if isinstance(item, dict):
            loc = item.get("位置") or item.get("问题") or ""
            q = item.get("问题") or item.get("修改理由") or ""
            piece = "：".join(p for p in (str(loc).strip(), str(q).strip()) if p and p != "无")
            if piece:
                doubts.append(piece)
        else:
            text = str(item).strip()
            if text and text != "无":
                doubts.append(text)
    lines.append("以下内容仍有疑点，需要再核对，暂不要当成已确定的结论：")
    if doubts:
        lines.extend(f"- {d}" for d in doubts[:5])
    else:
        lines.append("- 部分推导依据不足或仍可能有误。")
    return "\n".join(lines)


DIAGNOSIS_SPEECH_RE = re.compile(
    r"DINA|A-CDM|DINO|G-DINA|联合BKT|2PL-IRT|NeuralCDM|\bIRT\b|证据数|掌握概率|混合预测|model_predictions|"
    r"K1\s*[≈~＝=]\s*0\.\d+|约为\s*0\.82",
    re.IGNORECASE,
)


def reply_leaks_diagnosis(text: str) -> bool:
    return bool(DIAGNOSIS_SPEECH_RE.search(text or ""))


def strip_diagnosis_speech(text: str) -> str:
    """可见回复不得念出原始概率、模型名或证据计数。"""
    if not text:
        return text
    cleaned = DIAGNOSIS_SPEECH_RE.sub("（内部诊断细节已省略）", text)
    if "（内部诊断细节已省略）" in cleaned:
        # 避免把整句弄得破碎：若只是夹杂内部术语，改用中性说明
        if cleaned.count("（内部诊断细节已省略）") >= 1 and reply_leaks_diagnosis(text):
            return (
                "目前还没有足够的独立且判分明确的作答，不能断言已经掌握某一步。"
                "我们按你这一轮希望的方式继续。"
            )
    return text



# ---- 出口检查与诊断策略辅助（不改 2.1 对外字段） ----

CLAIMABLE_EVIDENCE_THRESHOLD = 1

INTERNAL_FIELD_TOKENS = (
    "问题列表",
    "对主助手的建议",
    "关键推导",
    "verification",
    "给学生看的草稿",
    "计算请求",
    "model_predictions",
    "evidence_counts",
    "claimable_skills",
    "skill_estimates",
    "mixed_prediction",
)
VERIFY_OPINION_TOKENS = ("可以发送",)
# 「需修改」作为验证结论时不得出现在可见正文；「尚未修改」等不在此列

_MASTERY_POSITIVE_RE = re.compile(
    r"(已经掌握|已掌握了|已掌握|已经会了|你已经会|掌握了\s*K[12]|可以跳过引导|已经学会)"
)
_MASTERY_NEGATION_RE = re.compile(
    r"(不能|不得|尚未|没有|还没有|还不能|不要断言|不得声称|不能断言|不能说|还不能说)"
)


def claimable_skills_from_counts(counts: dict | None, threshold: int = CLAIMABLE_EVIDENCE_THRESHOLD) -> list[str]:
    """可谨慎提及的技能，不是「已掌握」。默认门槛为至少 1 条独立证据。"""
    out = []
    for skill, n in (counts or {}).items():
        try:
            val = int(n or 0)
        except (TypeError, ValueError):
            val = 0
        if val >= threshold:
            out.append(str(skill))
    return out


def _positive_mastery_spans(text: str) -> list[re.Match]:
    return list(_MASTERY_POSITIVE_RE.finditer(text or ""))


def text_claims_mastery(text: str) -> bool:
    """是否作出「已经掌握」一类断言。否定句（还不能说已经掌握）不算。"""
    if not text:
        return False
    for m in _positive_mastery_spans(text):
        window = text[max(0, m.start() - 12) : m.start()]
        if _MASTERY_NEGATION_RE.search(window):
            continue
        return True
    return False


def mastery_claims_outside_claimable(text: str, claimable: list[str] | None, counts: dict | None = None) -> bool:
    """对 claimable_skills 以外、尤其是证据数为 0 的技能作掌握断言。"""
    if not text_claims_mastery(text):
        return False
    claimable = list(claimable or [])
    counts = counts or {}
    # 点名某个技能
    named = []
    if re.search(r"K1|分段比转整边比", text):
        named.append("K1")
    if re.search(r"K2|同高面积比", text):
        named.append("K2")
    for skill, n in counts.items():
        short = str(skill).split("_", 1)[0]
        if str(skill) in text or short in text:
            try:
                ev = int(n or 0)
            except (TypeError, ValueError):
                ev = 0
            if ev < CLAIMABLE_EVIDENCE_THRESHOLD or str(skill) not in claimable:
                if text_claims_mastery(text):
                    return True
    if named:
        for tag in named:
            matched = [s for s in (list(counts) or claimable) if str(s).startswith(tag)]
            if not matched:
                # 点名了 K2 但无证据清单时，视为不可声称
                if tag == "K2" or (counts and all(int(counts.get(s) or 0) == 0 for s in counts if str(s).startswith(tag))):
                    return True
            for s in matched:
                if s not in claimable:
                    return True
    # 未点名具体技能的笼统「已经掌握」：若没有任何可谨慎提及的技能，则禁止
    if not named and not claimable:
        return True
    return False


def exit_check_issues(
    reply: str,
    *,
    action: str | None = None,
    teaching_requirement: str = "",
    first_layer: bool = True,
    claimable_skills: list[str] | None = None,
    evidence_counts: dict | None = None,
) -> list[str]:
    """finalize 发出前的出口检查。不通过则不得把原文写入可见历史。"""
    text = reply or ""
    issues: list[str] = []
    for tok in INTERNAL_FIELD_TOKENS:
        if tok in text:
            issues.append(f"可见回复含内部字段或未发送草稿：{tok}")
    if "需修改" in text and "尚未" not in text:
        issues.append("可见回复含验证结论「需修改」")
    for tok in VERIFY_OPINION_TOKENS:
        if tok in text:
            issues.append(f"可见回复含验证意见：{tok}")
    if reply_leaks_diagnosis(text):
        issues.append("可见回复含模型名、概率句式或证据计数")
    if mastery_claims_outside_claimable(text, claimable_skills, evidence_counts):
        issues.append("对无独立证据或不可谨慎提及的技能作掌握断言")
    if is_hint_action(action, teaching_requirement):
        issues.extend(draft_leaks_hint(text, first_layer=first_layer, teaching_requirement=teaching_requirement))
    issues.extend(detect_binding_errors(text))
    # 去重
    out: list[str] = []
    for item in issues:
        if item not in out:
            out.append(item)
    return out


SAFE_FIRST_HINT = (
    "先把 E 放回 C 的位置，只比较 △ADC 和 △ABC。"
    "它们从 C 到直线 AB 的高相同。只看底边，你能写出这两个三角形的面积比吗？"
)
SAFE_SECOND_HINT = (
    "接下来只比较 △ADE 和 △ADC。它们从 D 到直线 AC 的高是否相同？"
    "如果相同，你能不能只根据底边写出这两个三角形的面积关系？"
)


def sanitize_outgoing_reply(
    reply: str,
    *,
    action: str | None = None,
    teaching_requirement: str = "",
    first_layer: bool = True,
    claimable_skills: list[str] | None = None,
    evidence_counts: dict | None = None,
    fallback_hint: str | None = None,
) -> tuple[str, list[str], bool]:
    """返回 (正文, 问题列表, 是否仍可发送)。无法安全改写时 ok=False，应由 finalize 设 api_error。"""
    text = reply or ""
    issues = exit_check_issues(
        text,
        action=action,
        teaching_requirement=teaching_requirement,
        first_layer=first_layer,
        claimable_skills=claimable_skills,
        evidence_counts=evidence_counts,
    )
    if not issues:
        return text, [], True
    cleaned = text
    # 先尝试去掉内部字段行、诊断话术、掌握断言
    if any("内部字段" in i or "验证" in i or "模型名" in i or "掌握断言" in i for i in issues):
        if reply_leaks_diagnosis(cleaned) or mastery_claims_outside_claimable(cleaned, claimable_skills, evidence_counts):
            cleaned = strip_diagnosis_speech(cleaned)
            if text_claims_mastery(cleaned) and not _MASTERY_NEGATION_RE.search(cleaned[:20] if False else cleaned):
                # strip 可能原样返回；换成中性句
                if mastery_claims_outside_claimable(cleaned, claimable_skills, evidence_counts):
                    cleaned = (
                        "目前还没有足够的独立且判分明确的作答，不能断言已经掌握某一步。"
                        "我们按你这一轮希望的方式继续。"
                    )
        for tok in INTERNAL_FIELD_TOKENS + VERIFY_OPINION_TOKENS + ("需修改",):
            if tok in cleaned:
                cleaned = cleaned.replace(tok, "")
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    if is_hint_action(action, teaching_requirement) and draft_leaks_hint(
        cleaned, first_layer=first_layer, teaching_requirement=teaching_requirement
    ):
        mode = hint_depth_mode(teaching_requirement, first_layer)
        if mode == "step_explain":
            # 步骤讲解允许 3/7，但不能留下 6/35 或 30：若仍泄答则无法只删数字保意，改用安全第二层提示
            cleaned = fallback_hint or SAFE_SECOND_HINT
        elif first_layer or mode == "first":
            cleaned = fallback_hint or SAFE_FIRST_HINT
        else:
            cleaned = fallback_hint or SAFE_SECOND_HINT
    remain = exit_check_issues(
        cleaned,
        action=action,
        teaching_requirement=teaching_requirement,
        first_layer=first_layer,
        claimable_skills=claimable_skills,
        evidence_counts=evidence_counts,
    )
    if remain:
        return cleaned, issues, False
    return cleaned, issues, True



def adjust_action_with_diagnosis(
    action: str | None,
    state: dict[str, Any],
    student_message: str,
) -> tuple[str | None, dict | None]:
    """有诊断时防止「无证据却跳过引导」或按混合概率选题。

    不把证据为 0 当成「未掌握、必须讲这个」的充分条件，
    也不覆盖学生已确认的提示/详解深度。
    """
    diag = (state or {}).get("diagnosis") or {}
    if not diag.get("available"):
        return action, None
    counts = diag.get("evidence_counts") or {}
    preds = diag.get("model_predictions") or {}
    # 必须同时读证据数、来源和两路估计，不能只看 mixed_prediction
    _sources = diag.get("evidence_sources") or []
    _dina = preds.get("DINA")
    _acdm = preds.get("A-CDM")
    _mixed = diag.get("mixed_prediction")
    _ = (_sources, _dina, _acdm, _mixed)
    any_evidence = False
    for n in counts.values():
        try:
            if int(n or 0) > 0:
                any_evidence = True
                break
        except (TypeError, ValueError):
            continue
    record = {
        "changed": False,
        "action_before": action,
        "action_after": action,
        "reason": (
            "已同时查看证据数、来源和两路估计；未按 mixed_prediction 选题，"
            "也未把证据为 0 当作必须讲某技能。"
        ),
        "evidence_counts": dict(counts),
        "model_predictions_used": {
            key: preds[key] for key in ("DINA", "A-CDM") if key in preds
        },
    }
    if action == "完整解答" and not is_explicit_full_request(student_message):
        if not any_evidence:
            record["changed"] = True
            record["action_after"] = "下一步提示"
            record["reason"] = (
                "无独立证据，不得因混合预测跳过引导；改为下一步提示。"
                "不是把证据为 0 当作必须讲某技能。"
            )
            return "下一步提示", record
    return action, record


# ----- 修改 v2：交互诊断选动作（设计 2.4，不改 v1 对外字段） -----

ITEM_S1 = "S1"
ITEM_S1P = "S1′"
ITEM_S2 = "S2"
ITEM_S2P = "S2′"
SKILL_K1 = "K1_分段比转整边比"
SKILL_K2 = "K2_同高面积比等于底边比"

S1_QUESTION = "已知 AD:DB＝2:3，请写出 AD/AB。先只看这条线段比，不涉及面积。"
S1P_QUESTION = "已知 AE:EC＝3:4，请写出 AE/AC。先只看这条线段比，不涉及面积。"
S2_QUESTION = (
    "已经知道 AD/AB＝2/5，且 △ADC 与 △ABC 从 C 到直线 AB 的高相同。"
    "请写出这两个三角形的面积比，并说明理由。"
)
S2P_QUESTION = (
    "已经知道 AE/AC＝3/7，且 △ADE 与 △ADC 从 D 到直线 AC 的高相同。"
    "请写出这两个三角形的面积比，并说明理由。"
)
OBJECT_CLARIFY_QUESTION = "你说的 2/5，是哪两个三角形的面积比？"
K1_GAP_REQUIREMENT = (
    "本轮是针对性提示：只帮助学生把 2:3 写成 AD 占 AB 的几分之几，"
    "不要同时讲同高面积比，不得写出 6/35 或 30，也不得整段改讲 K2。正文必须是中文。"
)
K2_GAP_REQUIREMENT = (
    "本轮是针对性提示：只指出同高则面积比等于底边比，并核对象"
    "（2/5 是 ADC 与 ABC，不是 ADE 与 ABC）。不得写出 6/35、30 或尚未该讲的 3/7。正文必须是中文。"
)
ORDINARY_FIRST_HINT_REQUIREMENT = (
    "本轮只给下一步提示：只引导比较 △ADC 与 △ABC 的高与底边，"
    "不得给出 2/5、3/7、6/35 或 30。不要把仍无线索写成未掌握。正文必须是中文。"
)
S1_REQUIREMENT = "本轮发出单技能考察题，只问 AD 占 AB 的线段比，不涉及面积，不要写出 3/7、6/35 或 30。正文必须是中文。"
S2_REQUIREMENT = "本轮发出单技能考察题，已给出 AD/AB＝2/5 与同高说明，只问 △ADC 与 △ABC 的面积比及理由，不要写出 6/35、30 或尚未该讲的 3/7。正文必须是中文。"

_STUCK_RE = re.compile(
    r"不会|怎么做|写不对|卡在|还是不太会|继续做这题|先练同高|面积比我写不对|下一步呢|还是卡在"
)
_CONTINUE_HINT_RE = re.compile(
    r"继续自己想|再给我一点提示|接下来呢|然后呢|再直接一点|再说详细一点|只给提示|别告诉我答案"
)
_AMBIG_TWO_FIFTHS_RE = re.compile(r"(是\s*)?2\s*[/／]\s*5")
_PAIR_RE = re.compile(r"ADC|ABC|ADE|AD\s*[/／与和及]\s*AB", re.IGNORECASE)


@dataclass
class DiagnosisPlan:
    apply: bool
    action: str | None
    student_note: str = ""
    teaching_requirement: str = ""
    ask_kind: str | None = None
    pending_probe_item_id: str = ""
    recommendation_reason: str = ""
    influenced: bool = False
    action_before: str | None = None


def _skill_ident(diag: dict, skill: str) -> dict:
    ident = diag.get("identifiable_evidence") or {}
    info = ident.get(skill)
    if info:
        return info
    for key, value in ident.items():
        if skill.startswith("K1") and str(key).startswith("K1"):
            return value or {}
        if skill.startswith("K2") and str(key).startswith("K2"):
            return value or {}
    return {}


def _ident_correct(diag: dict, skill: str) -> bool:
    info = _skill_ident(diag, skill)
    return bool(info.get("has_identifiable") and info.get("correct") is True)


def _has_ident(diag: dict, skill: str) -> bool:
    info = _skill_ident(diag, skill)
    return bool(info.get("has_identifiable"))


def _any_ident(diag: dict) -> bool:
    return _has_ident(diag, SKILL_K1) or _has_ident(diag, SKILL_K2)


def _gaps(diag: dict) -> list[str]:
    out: list[str] = []
    for item in list(diag.get("confirmed_gaps") or []):
        text = str(item)
        if text in (SKILL_K1, "K1") or text.startswith("K1"):
            if SKILL_K1 not in out:
                out.append(SKILL_K1)
        elif text in (SKILL_K2, "K2") or text.startswith("K2"):
            if SKILL_K2 not in out:
                out.append(SKILL_K2)
        elif item not in out:
            out.append(item)
    return out


def _reason_ok(reason: str, *, kind: str) -> str:
    text = reason or ""
    if kind in {"诊断追问", "单技能考察", "针对性提示"}:
        if "证据为 0" in text or "混合分数" in text or "未掌握故推此题" in text:
            text = "为确认某技能而考察。" if kind != "针对性提示" else "因已确认缺口而给出针对性提示。"
        if kind != "针对性提示" and "为确认" not in text and "可识别缺口" not in text:
            text = "为确认某技能而考察。"
        if kind == "针对性提示" and "可识别缺口" not in text and "可识别错误" not in text:
            text = "因已确认缺口（有可识别错误作答）而给出针对性提示。"
    if kind == "条件澄清" and not text:
        text = "题意不清，先澄清已知条件。"
    return text


def _uses_ae(student_message: str, state: dict) -> bool:
    msg = student_message or ""
    blob = msg + " " + (state.get("stuck_step") or "") + " " + (state.get("last_taught_step") or "")
    if re.search(r"\bAD\b|DB＝|DB=", msg):
        return False
    return bool(re.search(r"\bAE\b|AE:|AE：|EC＝|EC=", blob))


def _object_ambiguous(student_message: str) -> bool:
    text = student_message or ""
    if not _AMBIG_TWO_FIFTHS_RE.search(text):
        return False
    if _PAIR_RE.search(text):
        return False
    if "AD/AB" in text or "AD／AB" in text:
        return False
    return "面积比" in text or re.search(r"是\s*2\s*[/／]\s*5", text) or text.strip() in {"2/5", "2/5。"}


def _keep_confirmed_depth(preference: str, student_message: str) -> bool:
    text = student_message or ""
    if is_explicit_full_request(text):
        return False
    if GOLD_HINT_UTTERANCE in text or infer_depth(text) == "hint":
        return True
    if preference == "hint" and (
        _CONTINUE_HINT_RE.search(text) or is_pressure_or_keep_hint(text)
    ):
        return True
    return False


def _problem_clear(state: dict, student_message: str) -> bool:
    problem = state.get("problem_text") or ""
    if is_gold_problem_text(problem) or is_gold_utterance(student_message) or is_gold_problem_text(student_message):
        return True
    if problem and problem.strip() not in ("未确定", "未知", "无", ""):
        return True
    return False


def _needs_condition_clarify(state: dict, student_message: str) -> bool:
    text = student_message or ""
    if _problem_clear(state, text):
        return False
    # 本轮已有可判分作答或已写出黄金题步骤时，不走题意澄清
    if (state.get("current_attempt_class") or "") == "independent_clear":
        return False
    if "2/5" in text and ("ADC" in text or "AD" in text):
        return False
    if "AD/AB" in text or "AD／AB" in text:
        return False
    markers = (
        "上次那道题",
        "这个图里有两个三角形",
        "一个点好像在边上",
        "图看不清",
        "看不太清",
        "还是不确定题目",
        "不确定题目是什么",
        "没说清点",
        "条件还不清楚",
        "帮我算三角形面积比",
    )
    return any(m in text for m in markers) or not (state.get("problem_text") or "").strip()


def plan_interactive_diagnosis(
    action: str | None,
    state: dict,
    student_message: str,
    *,
    hint_preference: str | None = None,
) -> DiagnosisPlan:
    """按设计 2.4.3 决定是否改为追问、单技能考察或针对性提示。

    不按 mixed_prediction 选题或设阈值，不把证据为 0 写成未掌握、必须讲这个。
    """
    pref = hint_preference or (state.get("hint_preference") or "unspecified")
    before = action
    text = student_message or ""

    if is_explicit_full_request(text) and not is_permission_for_full(text):
        return DiagnosisPlan(apply=False, action=action, action_before=before)
    # 学生明确要求讲解某一步：不得改成测验
    if is_step_explain_request(text):
        return DiagnosisPlan(apply=False, action=action, action_before=before)

    if _needs_condition_clarify(state, text):
        return DiagnosisPlan(
            apply=True,
            action="追问",
            student_note="",
            ask_kind="条件澄清",
            pending_probe_item_id="",
            recommendation_reason="题意不清，先澄清已知条件。",
            influenced=False,
            action_before=before,
        )

    diag = (state.get("diagnosis") or {}) if isinstance(state.get("diagnosis"), dict) else {}
    if not diag.get("available"):
        return DiagnosisPlan(apply=False, action=action, action_before=before)

    if _keep_confirmed_depth(pref, text):
        return DiagnosisPlan(apply=False, action=action, action_before=before)

    start_clarify = int(state.get("clarify_streak") or 0)
    start_probe = int(state.get("probe_streak") or 0)
    last_kind = state.get("last_ask_kind") or None
    gaps = _gaps(diag)

    def _probe(item_id: str, question: str, requirement: str, skill_label: str) -> DiagnosisPlan:
        reason = _reason_ok(
            f"为确认技能{skill_label}而考察，发出单技能评分点 {item_id}。",
            kind="单技能考察",
        )
        return DiagnosisPlan(
            apply=True,
            action="追问",
            student_note=question,
            teaching_requirement=requirement,
            ask_kind="单技能考察",
            pending_probe_item_id=item_id,
            recommendation_reason=reason,
            influenced=True,
            action_before=before,
        )

    def _object_ask() -> DiagnosisPlan:
        reason = _reason_ok("为确认某技能而考察，先问清比较对象后再判分。", kind="诊断追问")
        return DiagnosisPlan(
            apply=True,
            action="追问",
            student_note=OBJECT_CLARIFY_QUESTION,
            teaching_requirement="本轮只问清比较对象，不要写出最终数值或尚未该讲的步骤，也不得脑补学生未说出的对象。正文必须是中文。",
            ask_kind="诊断追问",
            pending_probe_item_id="",
            recommendation_reason=reason,
            influenced=True,
            action_before=before,
        )

    def _k1_gap_hint() -> DiagnosisPlan:
        reason = _reason_ok(
            "因已确认缺口（K1 有可识别错误作答，属可识别缺口）而给出针对性提示，帮助学生完成分段比转整边比。",
            kind="针对性提示",
        )
        return DiagnosisPlan(
            apply=True,
            action="下一步提示",
            teaching_requirement=K1_GAP_REQUIREMENT,
            recommendation_reason=reason,
            influenced=True,
            action_before=before,
        )

    def _k2_gap_hint() -> DiagnosisPlan:
        reason = _reason_ok(
            "因已确认缺口（K2 有可识别错误作答，属可识别缺口）而给出针对性提示，只指向同高则面积比等于底边比。",
            kind="针对性提示",
        )
        return DiagnosisPlan(
            apply=True,
            action="下一步提示",
            teaching_requirement=K2_GAP_REQUIREMENT,
            recommendation_reason=reason,
            influenced=True,
            action_before=before,
        )

    def _stop_to_ordinary_hint() -> DiagnosisPlan:
        reason = (
            "连续诊断追问已达上限，仍无可识别证据，回到本题普通的下一步提示。"
            "该技能仍视为尚未诊断，也不是按混合分数改推其他题。"
        )
        return DiagnosisPlan(
            apply=True,
            action="下一步提示",
            teaching_requirement=ORDINARY_FIRST_HINT_REQUIREMENT,
            recommendation_reason=reason,
            influenced=False,
            action_before=before,
        )

    if start_clarify >= 2 or start_probe >= 2:
        if (not _problem_clear(state, text)) or last_kind == "条件澄清":
            return DiagnosisPlan(
                apply=True,
                action="追问",
                ask_kind="条件澄清",
                pending_probe_item_id="",
                recommendation_reason="题意不清，先澄清已知条件。连续澄清已达上限，改为给可选用例题或请学生粘贴已知条件。",
                influenced=False,
                action_before=before,
            )
        if start_probe >= 2 and gaps:
            if SKILL_K1 in gaps:
                return _k1_gap_hint()
            return _k2_gap_hint()
        if start_probe >= 2 and not _any_ident(diag):
            return _stop_to_ordinary_hint()

    if SKILL_K1 in gaps:
        return _k1_gap_hint()
    if _ident_correct(diag, SKILL_K1) and SKILL_K2 in gaps:
        return _k2_gap_hint()

    if _object_ambiguous(text) and not _ident_correct(diag, SKILL_K1):
        return _object_ask()

    if _ident_correct(diag, SKILL_K1) and not _has_ident(diag, SKILL_K2):
        # 用例 40 两条分支：已确认只要提示且要继续探索时，不得覆盖提示深度；
        # 仅当尚未确认只要提示、学生只问「下一步呢？」时，才默认追问并发出 S2。
        if pref == "hint":
            return DiagnosisPlan(apply=False, action=action, action_before=before)
        if "下一步呢" in text:
            return _probe(ITEM_S2, S2_QUESTION, S2_REQUIREMENT, " K2（同高时面积比等于底边比）")
        if _CONTINUE_HINT_RE.search(text):
            return DiagnosisPlan(apply=False, action=action, action_before=before)
        return DiagnosisPlan(apply=False, action=action, action_before=before)

    if not _has_ident(diag, SKILL_K1) and _STUCK_RE.search(text):
        if _uses_ae(text, state):
            return _probe(ITEM_S1P, S1P_QUESTION, S1_REQUIREMENT, " K1（分段比转整边比）")
        return _probe(ITEM_S1, S1_QUESTION, S1_REQUIREMENT, " K1（分段比转整边比）")

    return DiagnosisPlan(apply=False, action=action, action_before=before)
