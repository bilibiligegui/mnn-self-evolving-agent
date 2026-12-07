"""Recognize explicit instructions to withhold local arithmetic."""

from __future__ import annotations

import re
import unicodedata
from typing import Literal


CalculationHold = Literal["defer", "await_confirmation", "quoted_example", "teach"]

_QUOTE = re.compile(r'“[^”]*”|「[^」]*」|『[^』]*』|"[^"]*"')
_CLAUSES = re.compile(r"[,;。!?\n]+")
_CALCULATION_CONTEXT = re.compile(r"算式|计算|求值|(?<!打)(?<!预)算(?!了吧)|[0-9]\s*[+×÷*/−-]\s*[0-9]")
_PREFIX = r"(?:我|现在|这次|这回|本轮|这轮|暂时|暂且|暂|先|请|麻烦|帮我|你|还|也|但|不过|就){0,6}"
_HOLD = re.compile(
    rf"^{_PREFIX}(?:不要|不必|无需|不用|别|不)(?:急着|着急|忙着|马上|立即|现在|继续|再)?\s*"
    r"(?:计算|求值|算(?!错|漏|重|偏|坏|作|命|式|学|计))"
)
_DEFER_UNTIL_CONFIRMATION = re.compile(
    rf"^{_PREFIX}等(?:我|你|双方)?(?:再)?(?:确认|选定|挑好|定下)(?:之后|以后|过了|后|了)?"
    r"(?:才|再|的时候再|的时候才)?(?:计算|求值|算)?(?:$|[?.]|[0-9\s])"
)
_INDIRECT_HOLD = re.compile(r"先(?:搁着|挂起|放一放|按(?:下)?暂停键)|等晚些再算|回头再算")
_PENDING = re.compile(
    rf"^{_PREFIX}(?:还没|没有|尚未|没)(?:最终)?(?:决定|想好|确定|确认|选好|选定)"
    r"(?:要?(?:算|用|选)哪(?:一)?(?:个|条|道|份)(?:算式|式子)?)?(?:呢|好|[?.])?$"
)
_REPORTED = re.compile(
    r"^(?:老师|同学|原文|题面)(?:刚才|昨天)?(?:说过|说|写道|举例说|提到)\s*:?\s*〈引文〉"
    r"|^(?:这是|这只是|这里只是)(?:一个)?(?:例句|例子|示例|引文|引用)\s*[:：]?"
    r"|^我(?:只是在|只在|只是|仅仅在)(?:引用|转述|复述)"
    r"|^我(?:只是|只在|在)(?:摘抄|抄录)"
    r"|^.{1,35}(?:只是|是老师留下的)(?:题号)?备注$"
)
_TEACH = re.compile(
    rf"^{_PREFIX}(?:只|单独|单纯)?(?:讲解|讲讲|先讲|讲一下|教我|解释|说明|说说|给.*提示|想知道为什么)"
)
_REQUEST = re.compile(
    rf"^{_PREFIX}(?:(?:直接|真正|实际|改为|换成|改用|改成|只|还是|最后|最终|替我|给我)\s*){{0,4}}"
    r"(?:计算|求值|算一下|算一算|算出|算算|改算|算(?!式))(?!法)"
)
_OTHER_REQUEST = re.compile(r"^(?:请|帮我|麻烦|能否|可以|但请|但是请)\s*")


def calculation_hold(message: str) -> CalculationHold | None:
    """Return a hold only for identifiable current-turn instructions."""
    text = unicodedata.normalize("NFKC", message).strip()
    if not _CALCULATION_CONTEXT.search(text):
        return None

    hold: CalculationHold | None = None
    direct_request = False
    teaching = False
    for clause in map(str.strip, _CLAUSES.split(_QUOTE.sub("〈引文〉", text))):
        if not clause:
            continue
        if _REPORTED.match(clause):
            hold = "quoted_example"
        elif _DEFER_UNTIL_CONFIRMATION.match(clause) or _PENDING.fullmatch(clause):
            hold = "await_confirmation"
            direct_request = False
        elif _HOLD.match(clause) or _INDIRECT_HOLD.search(clause):
            hold = "defer"
            direct_request = False
        elif _REQUEST.match(clause):
            hold = None
            direct_request = True
        elif _TEACH.match(clause) or (hold and _OTHER_REQUEST.match(clause)):
            teaching = True
    if teaching and not direct_request:
        return "teach"
    return hold
