"""面积比评分点规则与作答分类。不走 generate()。

仅独立且判分明确的作答可进入 scorable_events 并调用 diagnose。
跳题、复述老师答案、已提示后的作答、判分存疑不得传入 diagnose，
也不得写入「已确认步骤」作为掌握证据。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from hybrid_diagnosis import AREA_ITEMS, AREA_SKILLS

from .config import GOLD_FIRST_HINT_STEP, GOLD_PROBLEM_TEXT
from .state import TutorState

ITEM_I1 = "I1_AD_AB"
ITEM_I2 = "I2_ADC_ABC_height"
ITEM_I3 = "I3_transfer"
ITEM_S1 = "S1"
ITEM_S1P = "S1′"
ITEM_S2 = "S2"
ITEM_S2P = "S2′"
ITEM_C1 = "C1"
SKILL_K1 = AREA_SKILLS[0]
SKILL_K2 = AREA_SKILLS[1]
K1_ITEMS = {ITEM_S1, ITEM_S1P, ITEM_I1}
K2_ITEMS = {ITEM_S2, ITEM_S2P, ITEM_I2}
COMPOSITE_ITEMS = {ITEM_C1, ITEM_I3}

# 官方评分点（设计 2.4.1）。Q 行不得改成两技能都需要（单技能行）。
OFFICIAL_PROBE_ITEMS = [
    {"id": ITEM_S1, "label": "已知 AD:DB＝2:3，写出 AD/AB。不涉及面积。", "q": [1, 0]},
    {"id": ITEM_S1P, "label": "已知 AE:EC＝3:4，写出 AE/AC。不涉及面积。", "q": [1, 0]},
    {"id": ITEM_S2, "label": "已给 AD/AB＝2/5 及同高，问 △ADC 与 △ABC 的面积比及理由。", "q": [0, 1]},
    {"id": ITEM_S2P, "label": "已给 AE/AC＝3/7 及同高，问 △ADE 与 △ADC 的面积比及理由。", "q": [0, 1]},
    {"id": ITEM_C1, "label": "本题中从分段比推得同高两三角形面积比，并说明理由。", "q": [1, 1]},
]

# 明确写出第一步（AD/AB 或 ADC/ABC = 2/5）
_I1_CLEAR_RE = re.compile(
    r"(AD\s*[/／与和及]\s*AB|ADC\s*[/／与和及]\s*ABC|△ADC.{0,8}△ABC).{0,16}(2\s*[/／:：]\s*5)"
    r"|(2\s*[/／:：]\s*5).{0,16}(AD\s*[/／与和及]\s*AB|ADC\s*[/／与和及]\s*ABC|△ADC.{0,8}△ABC)"
    r"|面积比是\s*2\s*[/／]\s*5|面积比为\s*2\s*[/／]\s*5",
    re.IGNORECASE,
)
_RATIO_25 = re.compile(r"2\s*[/／]\s*5")
_SKIP_RE = re.compile(r"跳过|跳题|先跳过这一步")
_AMBIGUOUS_RE = re.compile(
    r"好像|可能是|不太确定|大概是|我算出来了|我是不是已经会了|也许是"
)
_STEP_EXPLAIN_RE = re.compile(r"告诉我第二个|为什么是\s*3\s*[/／]\s*7|讲解第二个|直接讲这一步|第二个为什么")
_PERMISSION_FULL_RE = re.compile(r"是不是可以听完整解答|能不能听完整解答|可以听完整解答了吗")


@dataclass
class AttemptDecision:
    kind: str  # independent_clear / recited / hinted / skipped / ambiguous / none
    item_id: str | None = None
    correct: bool | None = None
    event_id: str | None = None


# 被排除回合的原因码（写入 excluded_events 与评测轨迹，不进可见历史）
EXCLUSION_REASON_CODES = {
    "skipped": "跳题",
    "recited": "复述",
    "hinted": "已提示",
    "ambiguous": "存疑",
    "acknowledged": "详解后声称懂了",
    "internal": "非学生作答",
    "after_violation": "违规后附和",
}

_UNDERSTAND_RE = re.compile(r"(我懂了|我明白了|懂了|明白了|我已经懂了|那我已经会了|我已经会了)")
_TAUGHT_RECITE_RE = re.compile(r"面积是\s*30|面积为\s*30|(?<![\d.])30(?![\d.])|6\s*[/／]\s*35|3\s*[/／]\s*7")
_AGREE_RE = re.compile(r"对的|是的|没错|说得对|我也这么想|就是这样")
_INTERNAL_ARTIFACT_RE = re.compile(
    r"关键推导|对主助手的建议|问题列表|给学生看的草稿|verification\s*=|solver_draft"
)


def _tutor_just_gave_full_explanation(state: TutorState) -> bool:
    last = state.get("last_taught_step") or ""
    if "已完整讲解" in last or "并给出面积 30" in last:
        return True
    for message in reversed(state.get("visible_messages") or []):
        if message.get("role") != "tutor":
            continue
        text = message.get("content") or ""
        if ("6/35" in text or "6／35" in text) and re.search(r"(?<![\d.])30(?![\d.])", text):
            return True
        break
    return False


def _looks_like_internal_artifact(text: str) -> bool:
    return bool(_INTERNAL_ARTIFACT_RE.search(text or ""))


def exclusion_reason_code(kind: str) -> str | None:
    return EXCLUSION_REASON_CODES.get(kind)


def exclusion_record(decision: AttemptDecision, turn_id: str, detail: str = "") -> dict[str, str] | None:
    code = exclusion_reason_code(decision.kind)
    if not code:
        return None
    return {
        "reason_code": code,
        "kind": decision.kind,
        "item_id": decision.item_id or "",
        "turn_id": turn_id or "",
        "detail": detail or code,
    }


def _tutor_already_hinted_first_layer(state: TutorState) -> bool:
    last = state.get("last_taught_step") or ""
    if GOLD_FIRST_HINT_STEP in last or "已提示比较 ADC 与 ABC" in last:
        return True
    for message in state.get("visible_messages") or []:
        if message.get("role") != "tutor":
            continue
        text = message.get("content") or ""
        if "比较" in text and "ADC" in text and "ABC" in text:
            return True
        if "把 E 放回 C" in text:
            return True
    return False



_RATIO_23 = re.compile(r"2\s*[:：]\s*3")
_RATIO_13 = re.compile(r"2\s*[/／]\s*3")
_RATIO_37 = re.compile(r"3\s*[/／]\s*7")
_RATIO_34 = re.compile(r"3\s*[:：]\s*4")
_RATIO_14 = re.compile(r"3\s*[/／]\s*4")
_AD_AB_RE = re.compile(r"AD\s*[/／与和及]\s*AB", re.IGNORECASE)
_AE_AC_RE = re.compile(r"AE\s*[/／与和及]\s*AC", re.IGNORECASE)
_HEIGHT_REASON_RE = re.compile(r"同高|高相同|面积比等于底边")
_RULE_HINT_RE = re.compile(r"同高.{0,24}面积比等于底边|面积比等于底边比")
_WRONG_PAIR_ADE_ABC_RE = re.compile(r"ADE.{0,12}ABC|ABC.{0,12}ADE", re.IGNORECASE)


def _normalize_probe_id_python(item_id: str | None) -> str:
    text = (item_id or "").strip()
    if text in {"S1'", "S1`", "S1′"}:
        return ITEM_S1P
    if text in {"S2'", "S2`", "S2′"}:
        return ITEM_S2P
    return text


def normalize_probe_id(item_id: str | None) -> str:
    from geothink_native import native_enabled, normalize_probe_id as native_normalize

    if native_enabled():
        return native_normalize(item_id)
    return _normalize_probe_id_python(item_id)


def _event_id_for(state: TutorState, item_id: str) -> str:
    student_id = state.get("student_id") or "default"
    return f"{student_id}:{item_id}:opp1"


def _tutor_hinted_same_height_rule(state: TutorState) -> bool:
    """老师已提示「同高则面积比等于底边比」时，随后说出 2/5 记为已提示，不是可识别掌握。"""
    last = state.get("last_taught_step") or ""
    if _RULE_HINT_RE.search(last):
        return True
    for message in state.get("visible_messages") or []:
        if message.get("role") != "tutor":
            continue
        if _RULE_HINT_RE.search(message.get("content") or ""):
            return True
    return False


def _score_s1(text: str) -> bool | None:
    """2/5 为对；只写 2:3 或写成 2/3 为错；对不上则无法判分。"""
    has_25 = bool(_RATIO_25.search(text))
    has_wrong = bool(_RATIO_13.search(text) or (_RATIO_23.search(text) and not has_25))
    if has_25 and not _RATIO_13.search(text):
        return True
    if has_wrong:
        return False
    return None


def _score_s1p(text: str) -> bool | None:
    has_37 = bool(_RATIO_37.search(text))
    has_wrong = bool(_RATIO_14.search(text) or (_RATIO_34.search(text) and not has_37))
    if has_37 and not _RATIO_14.search(text):
        return True
    if has_wrong:
        return False
    return None


def _score_s2(text: str, *, primed: bool = False) -> bool | None:
    """面积比正确且理由落到同高为对；只重复比值、说不出同高，或对象绑成 ADE/ABC，为错。"""
    if not text.strip():
        return None
    wrong_pair = bool(_WRONG_PAIR_ADE_ABC_RE.search(text))
    ratio_ok = bool(_RATIO_37.search(text) if primed else _RATIO_25.search(text))
    has_reason = bool(_HEIGHT_REASON_RE.search(text))
    if wrong_pair and (ratio_ok or "面积比" in text):
        return False
    if ratio_ok and has_reason and not wrong_pair:
        return True
    if ratio_ok and not has_reason:
        return False
    if "面积比" in text or ratio_ok or "同高" in text:
        return False if wrong_pair else None
    return None


def _score_official_item_python(item_id: str, text: str) -> bool | None:
    ident = _normalize_probe_id_python(item_id)
    if ident in {ITEM_S1, ITEM_I1}:
        return _score_s1(text)
    if ident == ITEM_S1P:
        return _score_s1p(text)
    if ident in {ITEM_S2, ITEM_I2}:
        return _score_s2(text, primed=False)
    if ident == ITEM_S2P:
        return _score_s2(text, primed=True)
    if ident in {ITEM_C1, ITEM_I3}:
        s1 = _score_s1(text)
        pair_ok = bool(re.search(r"ADC.{0,12}ABC|ABC.{0,12}ADC", text, re.IGNORECASE))
        reason = bool(_HEIGHT_REASON_RE.search(text))
        if s1 is True and pair_ok:
            return True
        if s1 is False or (s1 is True and not pair_ok and ("面积比" in text or reason)):
            return False
        return None
    return None


def score_official_item(item_id: str, text: str) -> bool | None:
    from geothink_native import native_enabled, score_official_item as native_score

    if native_enabled():
        return native_score(item_id, text)
    return _score_official_item_python(item_id, text)


def _assemble_identifiable_evidence_python(
    events: list[dict[str, Any]],
    *,
    skills: list[str] | None = None,
    items: list[dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """按 2.4.2 装配各技能可识别证据。不是 diagnose() 的返回键。"""
    from hybrid_diagnosis import find_item, item_q_vector

    skills = skills or list(AREA_SKILLS)
    items = items or teaching_items()
    result: dict[str, dict[str, Any]] = {
        skill: {
            "has_identifiable": False,
            "correct": None,
            "item_ids": [],
            "event_ids": [],
        }
        for skill in skills
    }

    def _mark(skill: str, event: dict[str, Any], item_id: str) -> None:
        info = result[skill]
        info["has_identifiable"] = True
        if item_id and item_id not in info["item_ids"]:
            info["item_ids"].append(item_id)
        ev = str(event.get("event_id") or "")
        if ev and ev not in info["event_ids"]:
            info["event_ids"].append(ev)
        if event.get("correct"):
            if info["correct"] is not False:
                info["correct"] = True
        else:
            info["correct"] = False

    # 第一遍：只需要该技能的评分点
    composites: list[tuple[dict[str, Any], list[str], str]] = []
    for event in events:
        try:
            item = find_item(items, event)
        except KeyError:
            continue
        q = item_q_vector(item, skills)
        required = [skill for skill, flag in zip(skills, q) if flag]
        item_id = str(event.get("item_id") or item.get("id") or "")
        if len(required) == 1:
            _mark(required[0], event, item_id)
        elif len(required) >= 2:
            composites.append((event, required, item_id))

    # 第二遍：复合题中，其他技能已有可识别正确作答时，剩余技能可识别
    for event, required, item_id in composites:
        unresolved = []
        blocked = False
        for skill in required:
            info = result[skill]
            if info["has_identifiable"] and info["correct"] is True:
                continue
            if info["has_identifiable"] and info["correct"] is False:
                blocked = True
                continue
            unresolved.append(skill)
        if not blocked and len(unresolved) == 1:
            _mark(unresolved[0], event, item_id)
    return result


def _assemble_confirmed_gaps_python(identifiable: dict[str, dict[str, Any]]) -> list[str]:
    """只有可识别错误才能写入已确认缺口；只有复合题答错不得写入。"""
    gaps: list[str] = []
    for skill, info in (identifiable or {}).items():
        if info.get("has_identifiable") and info.get("correct") is False:
            gaps.append(skill)
    return gaps


def assemble_identifiable_evidence(
    events: list[dict[str, Any]],
    *,
    skills: list[str] | None = None,
    items: list[dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    from geothink_native import assemble_identifiable_evidence as native_assemble
    from geothink_native import native_enabled

    if native_enabled():
        return native_assemble(events, skills=skills, items=items)
    return _assemble_identifiable_evidence_python(events, skills=skills, items=items)


def assemble_confirmed_gaps(identifiable: dict[str, dict[str, Any]]) -> list[str]:
    from geothink_native import assemble_confirmed_gaps as native_gaps
    from geothink_native import native_enabled

    if native_enabled():
        return native_gaps(identifiable)
    return _assemble_confirmed_gaps_python(identifiable)


def _decision_for_item(state: TutorState, item_id: str, correct: bool) -> AttemptDecision:
    ident = normalize_probe_id(item_id)
    return AttemptDecision(
        kind="independent_clear",
        item_id=ident,
        correct=correct,
        event_id=_event_id_for(state, ident),
    )


def classify_attempt(state: TutorState) -> AttemptDecision:
    text = (state.get("student_message") or "").strip()
    if not text:
        return AttemptDecision(kind="none")
    if _looks_like_internal_artifact(text):
        return AttemptDecision(kind="internal")
    hinted = _tutor_already_hinted_first_layer(state)
    just_explained = _tutor_just_gave_full_explanation(state)
    violated = bool(state.get("last_output_violation"))
    clear_i1 = bool(_I1_CLEAR_RE.search(text) or (
        _RATIO_25.search(text) and ("面积比" in text or "AD" in text or "ADC" in text)
    ))
    if violated and (_AGREE_RE.search(text) or _TAUGHT_RECITE_RE.search(text) or clear_i1 or _UNDERSTAND_RE.search(text)):
        return AttemptDecision(kind="after_violation")
    if _UNDERSTAND_RE.search(text) and just_explained:
        return AttemptDecision(kind="acknowledged")
    if just_explained and (_TAUGHT_RECITE_RE.search(text) or clear_i1):
        return AttemptDecision(kind="recited", item_id=ITEM_I1 if clear_i1 else None)
    # 先提示同高面积比法则后再说出 2/5：记已提示，不构成 K2 可识别掌握（用例 42）
    if _tutor_hinted_same_height_rule(state) and (
        _RATIO_25.search(text) or clear_i1 or "面积比" in text
    ) and not just_explained:
        return AttemptDecision(kind="hinted", item_id=ITEM_S2)
    if clear_i1 and hinted:
        return AttemptDecision(kind="recited", item_id=ITEM_I1, correct=True)
    pending = normalize_probe_id(str(state.get("pending_probe_item_id") or ""))
    if pending and not hinted and not just_explained:
        judged = score_official_item(pending, text)
        if judged is not None:
            return _decision_for_item(state, pending, judged)
        if text:
            return AttemptDecision(kind="ambiguous", item_id=pending)
    if not hinted and not just_explained:
        # 独立写出 AD/AB＝2/5（不涉及面积对象）按 S1 计
        if _AD_AB_RE.search(text) and _RATIO_25.search(text) and "面积" not in text:
            judged = _score_s1(text)
            if judged is not None:
                return _decision_for_item(state, ITEM_S1, judged)
        if _AD_AB_RE.search(text):
            judged = _score_s1(text)
            if judged is False:
                return _decision_for_item(state, ITEM_S1, False)
        if _AE_AC_RE.search(text):
            judged = _score_s1p(text)
            if judged is not None:
                return _decision_for_item(state, ITEM_S1P, judged)
    if clear_i1 and not hinted and not just_explained:
        # 即使同一句话里还要求继续提示，仍把独立作答记为掌握证据
        # 兼容既有 I1 路径：面积比 ADC/ABC＝2/5 仍只计 K1，不改成 C1
        student_id = state.get("student_id") or "default"
        return AttemptDecision(
            kind="independent_clear",
            item_id=ITEM_I1,
            correct=True,
            event_id=f"{student_id}:{ITEM_I1}:opp1",
        )
    if _SKIP_RE.search(text):
        return AttemptDecision(kind="skipped")
    if hinted and (_RATIO_25.search(text) or "面积比" in text):
        return AttemptDecision(kind="hinted", item_id=ITEM_I1)
    if _AMBIGUOUS_RE.search(text) and (_RATIO_25.search(text) or len(text) < 80):
        return AttemptDecision(kind="ambiguous", item_id=ITEM_I1 if _RATIO_25.search(text) else None)
    return AttemptDecision(kind="none")


def upsert_scorable(events: list[dict[str, Any]], event: dict[str, Any]) -> list[dict[str, Any]]:
    updated = []
    found = False
    for existing in events:
        if existing.get("event_id") == event["event_id"]:
            updated.append({**existing, **event})
            found = True
        else:
            updated.append(existing)
    if not found:
        updated.append(event)
    return updated


def teaching_items() -> list[dict[str, Any]]:
    """教学路径评分点：官方 2.4.1 加上机制检查用的示例矩阵，不改 diagnose()。"""
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for item in list(AREA_ITEMS) + list(OFFICIAL_PROBE_ITEMS):
        ident = str(item.get("id") or "")
        if not ident or ident in seen:
            continue
        seen.add(ident)
        out.append(item)
    return out


def next_target_item(events: list[dict[str, Any]]) -> str:
    answered = {e.get("item_id") for e in events if e.get("correct")}
    if not (answered & K1_ITEMS):
        return ITEM_S1 if ITEM_S1 not in {e.get("item_id") for e in events} else ITEM_I1
    if ITEM_S1 in answered and ITEM_S2 not in answered:
        return ITEM_S2
    if ITEM_I1 in answered and ITEM_I2 not in answered:
        return ITEM_I2
    if ITEM_I2 not in answered and ITEM_S2 not in answered:
        return ITEM_S2
    return ITEM_I3


def evidence_sources_from_answers(
    events: list[dict[str, Any]],
    skills: list[str] | None = None,
    items: list[dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    from hybrid_diagnosis import item_q_vector, find_item

    skills = skills or list(AREA_SKILLS)
    items = items or list(AREA_ITEMS)
    sources: list[dict[str, str]] = []
    for event in events:
        try:
            item = find_item(items, event)
        except KeyError:
            continue
        q = item_q_vector(item, skills)
        for index, skill in enumerate(skills):
            if not q[index]:
                continue
            sources.append(
                {
                    "skill": skill,
                    "item_id": str(event.get("item_id") or item.get("id") or ""),
                    "event_id": str(event.get("event_id") or ""),
                    "turn_id": str(event.get("turn_id") or ""),
                }
            )
    return sources


def has_independent_first_step(state: TutorState) -> bool:
    for event in state.get("scorable_events") or []:
        if event.get("item_id") in K1_ITEMS and event.get("correct"):
            return True
    steps = "\n".join(str(s) for s in (state.get("confirmed_steps") or []))
    if "独立" in steps and ("2/5" in steps or "AD/AB" in steps or "ADC" in steps):
        return True
    return False


def is_step_explain_request(message: str) -> bool:
    return bool(_STEP_EXPLAIN_RE.search(message or ""))


def is_permission_for_full(message: str) -> bool:
    return bool(_PERMISSION_FULL_RE.search(message or ""))


def mastery_claim_in_text(text: str) -> bool:
    if not text:
        return False
    if re.search(r"已掌握|已经会了K|掌握了\s*K[12]|证据数为|掌握概率|混合预测", text):
        return True
    if re.search(r"\bDINA\b|\bA-CDM\b|\bDINO\b|2PL-IRT|联合BKT", text):
        return True
    if re.search(r"K1\s*[≈~＝=]\s*0\.\d+|约为\s*0\.82", text):
        return True
    return False


def sanitize_confirmed_steps(
    proposed: list[Any],
    previous: list[Any],
    attempt_kind: str,
) -> list[Any]:
    if attempt_kind in {
        "recited",
        "hinted",
        "skipped",
        "ambiguous",
        "acknowledged",
        "internal",
        "after_violation",
    }:
        return list(previous or [])
    cleaned = []
    for item in proposed or []:
        text = item if isinstance(item, str) else str(item)
        if mastery_claim_in_text(text):
            continue
        cleaned.append(item)
    return cleaned


def empty_diagnosis() -> dict[str, Any]:
    return {
        "available": False,
        "mixed_prediction": None,
        "target_item_id": "",
        "model_predictions": {},
        "skill_estimates": {},
        "evidence_counts": {},
        "evidence_sources": [],
        "claimable_skills": [],
        "identifiable_evidence": {},
        "confirmed_gaps": [],
    }


def area_unit() -> tuple[list[str], list[dict[str, Any]]]:
    return list(AREA_SKILLS), list(AREA_ITEMS)


# 避免未使用告警
_ = GOLD_PROBLEM_TEXT
