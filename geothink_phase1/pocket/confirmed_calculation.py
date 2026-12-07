"""Recover an explicitly selected calculation from the recent dialogue."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from geothink_phase1.calc_tool import normalize_expression

from .calculation_intent import calculation_hold
from .current_expression import explicit_single_expression
from .decide import PocketDecision


_ARITHMETIC = r"[+-]?\d+(?:\.\d+)?(?:\s*[+\-*/×÷]\s*[+-]?\d+(?:\.\d+)?){1,12}"
_ASSIGNMENT = re.compile(
    r"(?P<label>[\w「」『』“”《》〈〉\s]{1,18}?)\s*"
    r"(?:上的表达式是|上的算式是|上的那条是|那笔是|那页写着|的算式是|的表达式是|"
    r"那一栏列了|那栏列了|那一格填了|那格填了|那套则写|那套写着|那套记为|"
    r"写的是|记录的是|用的是|填的是|对应|记的是|上记着|写着|记着|记为|列了|填了|是|=|:)\s*"
    rf"(?P<expression>{_ARITHMETIC})"
)
_CLAUSE = re.compile(r"[,;、。!\n]+")
_PREFIX = re.compile(r"^(?:把这两个先记一下|先记一下|分别是|两种方案是|两个备选是):")
_NAME_SUFFIX = re.compile(r"(?:那栏的式子|的算式|上的那条|上的|里的那条|的那条|的那页|那页|那笔|那栏|那份|那个|里的|的)$")
_SEQUENCE = r"(?:后来(?:又)?|随后|之后|刚刚|刚才)"
_CONFIRM = re.compile(
    rf"^(?:我要|我|{_SEQUENCE}|又|决定|确认|确定|最终|最后|本次|这次|这回|还是|那就|就|请)*"
    r"(?P<verb>以|采用|使用|认准|改成|换成|改用|改选|选用|选择|挑选|定为|定用|定|按|用|选|挑|填|执行|算)了?\s*(?P<label>.+?)"
    r"(?:为准|来|计算|算)?(?:吧)?$"
)
_NON_CONFIRM = re.compile(
    r"先不选|都行|都可以|不用|不选|别用|别选|没决定|还没想好|没定|取消|待定"
    r"|先不|可不可以|能不能|要不要|^(?:我)?不要(?:用|选)"
)
_TENTATIVE = re.compile(r"^(?:我)?(?:先选|暂选|暂定|暂时选|暂且选|暂且用|试着选)")
_CHANGE_VERBS = {"改成", "换成", "改用", "改选"}
_CORRECTION_CUE = re.compile(
    rf"^(?:我|{_SEQUENCE}|又|现在|这次|等等|先等等)*"
    r"(?:改选|改用|想改(?:选|用)|换成|换一个|换另一个|换别的|换掉|换主意|改主意|"
    r"重新选|重选|不沿用|不用刚才|不要原来|前面那个作废|刚才那个作废)"
)
_SIMPLE_REQUEST = re.compile(
    r"^(?:我想|现在|那么|那|请|就|麻烦|帮我|能帮我|能|可以|替我)*"
    r"(?:"
    r"(?:计算|算一下|算一算|算出|算|求值|求一下|求|给出计算|给我算个)"
    r"(?:结果|的结果|我刚定的那条|这条式子|这个式子|选定的式子|选中的式子|选中的算式)?"
    r"(?:[，,](?:把结果告诉我|给个数字|只要数值))?"
    r"|把(?:刚才选的(?:算式|式子)?|选中(?:的算式)?|这个算式的值|选定的式子)"
    r"(?:算一下|算出来)"
    r"|给出计算结果"
    r"|告诉我算出来是多少"
    r"|把结果算给我(?:看看)?"
    r"|要个数值就行"
    r"|求一下选中算式的值"
    r")(?:吧|吗)?[。!?]?$"
)
_INLINE_REQUEST = re.compile(r"^(?P<selection>.+)[,;。]\s*(?P<request>[^,;。]+[。!?]?)$")
_REVOKE = re.compile(
    r"^(?:我|把|先|请|现在|只是|就)*"
    r"(?:撤回|收回|取消)(?:此前的|之前的|刚才的|旧的?|原来的?|上次的|先前的|这次的)?"
    r"(?:确认|选择|决定|选项|那份|那条)"
    r"|^(?:之前|原来|刚才|上次|先前)(?:选的|的选择|的确认|的决定|那份算式|那个)"
    r"(?:先|暂时|都|已经)?(?:作废|不算数|不作数|撤回|取消|无效)"
)
_RESUME = re.compile(
    r"^(?:好[的了]?[，,]\s*|现在|这会儿|这次|请|可以|麻烦|帮我)*"
    r"(?:可以(?:继续)?(?:计算|求值|算)(?:了|吧|一下)?|(?:继续|恢复)(?:计算|求值|算)(?:一下)?"
    r"(?:刚才(?:确认)?的?(?:那(?:一)?(?:条|份|个))?(?:算式)?)?|按原来确认的(?:那条)?(?:算式)?算)"
    r"(?:吧|了)?[。.!?]?$"
)
_REFERENTIAL_REQUEST = re.compile(
    r"^(?:现在|请|麻烦|帮我|这回|就|给我|把)*"
    r"(?:刚才(?:确认)?的|之前(?:选)?的|那个|上一条|上次的)"
    r"(?:那(?:一)?(?:条|份|个))?(?:式子|算式)?(?:算一下|算出来|求值|算出结果)[。.!?]?$"
)
_NEW_TOPIC = re.compile(r"^(?:我)?(?:换(?:一)?道题|另(?:问|看)一(?:道题|个问题)|这是(?:一)?道新题)")


@dataclass
class _CalculationState:
    choices: dict[str, str] = field(default_factory=dict)
    expression: str | None = None
    pending: Literal["defer", "await_confirmation"] | None = None
    saw_pause: bool = False


def _student_text(message: str) -> str:
    return unicodedata.normalize("NFKC", message).replace("−", "-").strip()


def _name(label: str) -> str:
    label = re.sub(r"\s+", "", label).strip("「」『』“”《》〈〉")
    label = re.sub(r"^(?:我把|代号|标着|标)", "", label).strip("「」『』“”《》〈〉")
    return _NAME_SUFFIX.sub("", label).strip("「」『』“”《》〈〉")


def _bindings(turn: str) -> dict[str, str]:
    choices = {}
    for part in _CLAUSE.split(turn):
        match = _ASSIGNMENT.fullmatch(_PREFIX.sub("", part.strip()))
        if not match:
            continue
        name = _name(match["label"])
        value = re.sub(r"\s+", "", normalize_expression(match["expression"]))
        if not name or name in choices or value in choices.values():
            return {}
        choices[name] = value
    return choices


def _selection(turn: str) -> tuple[bool, str | None]:
    if "?" in turn or turn.rstrip("。").endswith("吗"):
        return bool(re.search(r"选|用|按|挑", turn)), None

    filler = {"麻烦了", "谢谢", "辛苦了", "我想了想", "算了", "好", "好的", "选好了", "就它了", "就这个了"}
    parts = [part.strip() for part in _CLAUSE.split(turn) if part.strip()]
    choices: set[str] = set()
    unresolved = False
    recognized = False
    for part in parts:
        if part in filler:
            continue
        if _NON_CONFIRM.search(part) or _TENTATIVE.match(part):
            choices.clear()
            unresolved = True
            recognized = True
            continue
        selected = _CONFIRM.fullmatch(part)
        if selected is None:
            return (True, None) if unresolved else (False, None)
        recognized = True
        if selected["verb"] in _CHANGE_VERBS:
            # A later explicit replacement supersedes a tentative or rejected choice.
            choices.clear()
            unresolved = False
        choices.add(_name(selected["label"]))
    if not unresolved and len(choices) == 1:
        return True, next(iter(choices))
    return recognized, None


_ALIAS_SUFFIX = re.compile(r"(?:上面|里面|条目|上|里)$")


def _match_choice(choices: dict[str, str], selection: str | None) -> str | None:
    if selection is None:
        return None
    if selection in choices:
        return choices[selection]
    alias = _ALIAS_SUFFIX.sub("", selection)
    alternatives = [expression for name, expression in choices.items() if alias and _ALIAS_SUFFIX.sub("", name) == alias]
    return alternatives[0] if len(alternatives) == 1 else None


def _picked_expression(turn: str, choices: dict[str, str]) -> str | None:
    inline = _INLINE_REQUEST.fullmatch(turn)
    selection = inline["selection"] if inline and _SIMPLE_REQUEST.fullmatch(inline["request"]) else turn
    return _match_choice(choices, _selection(selection)[1])


def _remember_calculation(history: Sequence[dict[str, str]]) -> _CalculationState:
    state = _CalculationState()
    previous_binding: dict[str, str] = {}
    for item in history:
        if item.get("role") != "student":
            continue
        turn = _student_text(item.get("content") or "")
        if _NEW_TOPIC.match(turn):
            state.choices.clear()
            state.expression = None
            if state.saw_pause:
                state.pending = "await_confirmation"

        binding = _bindings(turn)
        hold = calculation_hold(turn)
        explicit = explicit_single_expression(turn)
        picked = _picked_expression(turn, state.choices)
        revoking = _REVOKE.match(turn) and (state.choices or state.expression or state.saw_pause)
        changing_after_pause = state.saw_pause and (_CORRECTION_CUE.match(turn) or _TENTATIVE.match(turn))
        if hold == "await_confirmation" or ((revoking or changing_after_pause) and not picked and not explicit):
            state.saw_pause = True
            state.pending = "await_confirmation"
            state.expression = None
        elif hold == "defer":
            state.saw_pause = True
            if state.pending != "await_confirmation":
                state.pending = "defer"
        elif hold in {"quoted_example", "teach"}:
            binding = {}
        elif explicit:
            state.expression = explicit
            state.choices.clear()
            state.pending = None
        elif binding:
            consecutive = {**previous_binding, **binding}
            state.choices = consecutive if len(previous_binding) == len(binding) == 1 else binding
            if state.expression not in state.choices.values():
                state.expression = None
        elif picked:
            state.expression = picked
            state.pending = None
        elif _RESUME.fullmatch(turn) and state.pending == "defer" and state.expression:
            state.pending = None
        previous_binding = binding
    return state


def calculation_after_pause(
    message: str, history: Sequence[dict[str, str]],
) -> tuple[bool, PocketDecision | None]:
    """Recover calculation authority from original student turns after a pause."""
    state = _remember_calculation(history)
    current = _student_text(message)
    picked = _picked_expression(current, state.choices) if not _NEW_TOPIC.match(current) else None
    if _REVOKE.match(current) and not picked and (state.choices or state.expression or state.saw_pause):
        return True, PocketDecision(
            kind="clarify",
            question="已撤回之前的选择。请告诉我接下来要算哪条算式。",
            missing=["expression"],
            reason="calculation_choice_revoked",
        )
    if not state.saw_pause:
        return False, None

    resume = bool(_RESUME.fullmatch(current))
    inline = _INLINE_REQUEST.fullmatch(current)
    requests_calculation = bool(
        resume or _SIMPLE_REQUEST.fullmatch(current) or _REFERENTIAL_REQUEST.fullmatch(current)
        or (inline and _SIMPLE_REQUEST.fullmatch(inline["request"]))
    )
    explicit = explicit_single_expression(current)
    if picked and not requests_calculation:
        return False, PocketDecision(
            kind="clarify",
            question="已记下这次确认。等你要求计算时，我再算。",
            reason="calculation_choice_recorded",
        )

    chosen = explicit or picked
    if not chosen and not _NEW_TOPIC.match(current) and (state.pending is None or (resume and state.pending == "defer")):
        chosen = state.expression
    if chosen and (explicit or requests_calculation):
        return False, PocketDecision(
            kind="call_tool",
            tool="evaluate_expression",
            arguments={"expression": chosen},
            present_directly=True,
            reason="confirmed_after_pause",
        )
    if requests_calculation:
        return True, PocketDecision(
            kind="clarify",
            question="这个计算之前暂缓了。请明确要算哪一个，或直接发算式。",
            missing=["expression"],
            reason="calculation_waiting_for_confirmation",
        )
    return state.pending is not None, None


def _recent_choices(student_turns: list[str]) -> dict[str, str]:
    for index in range(len(student_turns) - 1, -1, -1):
        turn = student_turns[index]
        bindings = _bindings(turn)
        if len(bindings) == 2:
            return bindings
        if len(bindings) == 1 and index > 0:
            preceding = _bindings(student_turns[index - 1])
            if len(preceding) == 1:
                combined = {**preceding, **bindings}
                if len(combined) == len(set(combined.values())) == 2:
                    return combined
        if bindings or not _selection(turn)[0]:
            break
    return {}


def resolve_confirmed_calculation(
    message: str, history: Sequence[dict[str, str]]
) -> PocketDecision | None:
    """Use explicit bindings followed by a confirmation on a calculation request."""
    current = unicodedata.normalize("NFKC", message).strip()
    inline = None
    if not _SIMPLE_REQUEST.fullmatch(current):
        inline = _INLINE_REQUEST.fullmatch(current)
        if inline is None or not _SIMPLE_REQUEST.fullmatch(inline["request"]):
            return None

    student_turns = (
        unicodedata.normalize("NFKC", turn.get("content") or "").replace("−", "-").strip()
        for turn in history[-12:]
        if turn.get("role") == "student"
    )
    turns = [turn for turn in student_turns if turn]
    if not turns:
        return None

    selection = inline["selection"] if inline else turns[-1]
    before_selection = turns if inline else turns[:-1]
    is_selection, chosen = _selection(selection)
    active = _recent_choices(before_selection if is_selection else turns)
    if not is_selection and any(_CORRECTION_CUE.match(part.strip()) for part in _CLAUSE.split(selection)):
        active = _recent_choices(before_selection)
        if active:
            return PocketDecision(
                kind="clarify",
                question="你刚才改选了哪一个算式？请告诉我名称或直接发算式。",
                missing=["expression"],
                reason="unresolved_calculation_change",
            )
    if inline and (not is_selection or not active):
        return None
    if not is_selection and not active:
        return None

    expression = _match_choice(active, chosen)
    if expression is not None:
        return PocketDecision(
            kind="call_tool",
            tool="evaluate_expression",
            arguments={"expression": expression},
            present_directly=True,
            reason="confirmed_calculation",
        )
    labels = " 或 ".join(active)
    question = f"这次要计算 {labels} 中的哪一个？" if labels else "这次要计算哪个式子？请直接发给我。"
    return PocketDecision(
        kind="clarify",
        question=question,
        missing=["expression"],
        reason="unconfirmed_calculation",
    )
