"""按设计 2.1 节的中文 JSON 字段名解析模型输出。"""

from __future__ import annotations

import json
import re
from typing import Any

TUTOR_ACTIONS = {"追问", "下一步提示", "完整解答"}
VERIFY_CONCLUSIONS = {"通过", "需修改", "证据不足"}

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


class ParseError(ValueError):
    pass


def extract_json_object(text: str) -> dict[str, Any] | None:
    if not text or not str(text).strip():
        return None
    raw = text.strip()
    fenced = _FENCE_RE.search(raw)
    if fenced:
        raw = fenced.group(1).strip()
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        snippet = raw[start : end + 1]
        try:
            obj = json.loads(snippet)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            # 尝试去掉尾逗号后再解析
            tightened = re.sub(r",\s*([}\]])", r"\1", snippet)
            try:
                obj = json.loads(tightened)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                return None
    return None


def _field(obj: dict[str, Any], name: str, default: Any = None) -> Any:
    if name in obj:
        return obj[name]
    # 容许全角空格或意外空白，但不接受英文别名
    for key, value in obj.items():
        if str(key).strip() == name:
            return value
    return default


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        text = value.strip()
        if text in ("", "无", "没有", "未确定", "无。"):
            return []
        lines = [ln.strip().lstrip("-•*　 ").strip() for ln in text.splitlines()]
        lines = [ln for ln in lines if ln]
        return lines if lines else [text]
    return [value]


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, dict):
                parts.append(" ".join(str(v) for v in item.values() if v))
            else:
                parts.append(str(item))
        return "\n".join(p for p in parts if p).strip()
    return str(value).strip()


def _is_empty_request(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, list):
        return len(value) == 0
    if isinstance(value, str):
        return value.strip() in ("", "无", "没有", "无。", "[]")
    return False


def parse_labeled_block(text: str, keys: list[str]) -> dict[str, str]:
    """解析「字段名: 值」文本块，作为 JSON 失败时的回退。"""
    found: list[tuple[int, int, str]] = []
    for key in keys:
        for m in re.finditer(
            rf"(?m)^(?:[-*]\s*)?(?:\*\*)?{re.escape(key)}(?:\*\*)?\s*[:：]",
            text,
        ):
            found.append((m.start(), m.end(), key))
    if not found:
        return {}
    found.sort()
    result: dict[str, str] = {}
    for i, (_, val_start, key) in enumerate(found):
        val_end = found[i + 1][0] if i + 1 < len(found) else len(text)
        result[key] = text[val_start:val_end].strip()
    return result


def _parse_object_or_labels(text: str, keys: list[str]) -> dict[str, Any]:
    obj = extract_json_object(text)
    if obj is not None:
        return obj
    labels = parse_labeled_block(text, keys)
    if labels:
        return labels
    raise ParseError("无法按 2.1 节字段名解析模型输出")


def parse_tutor_output(text: str) -> dict[str, Any]:
    keys = ["动作", "教学要求", "题目", "已确认条件", "已确认步骤", "学生卡住的位置", "给学生的说明"]
    obj = _parse_object_or_labels(text, keys)
    action = _as_text(_field(obj, "动作"))
    action = action.replace(" ", "").replace("｜", "|")
    # 若模型写成「动作: 下一步提示 | ...」取第一个合法值
    chosen = None
    for candidate in TUTOR_ACTIONS:
        if action == candidate or action.startswith(candidate):
            chosen = candidate
            break
    if chosen is None:
        for candidate in TUTOR_ACTIONS:
            if candidate in action:
                chosen = candidate
                break
    if chosen is None:
        raise ParseError("动作字段无效")
    return {
        "动作": chosen,
        "教学要求": _as_text(_field(obj, "教学要求")),
        "题目": _as_text(_field(obj, "题目")),
        "已确认条件": _as_list(_field(obj, "已确认条件")),
        "已确认步骤": _as_list(_field(obj, "已确认步骤")),
        "学生卡住的位置": _as_text(_field(obj, "学生卡住的位置")),
        "给学生的说明": _as_text(_field(obj, "给学生的说明")),
    }


def parse_solver_output(text: str) -> dict[str, Any]:
    keys = ["关键推导", "计算请求", "给学生看的草稿"]
    obj = _parse_object_or_labels(text, keys)
    requests = _field(obj, "计算请求")
    if _is_empty_request(requests):
        calc = []
    else:
        calc = _as_list(requests)
    return {
        "关键推导": _as_list(_field(obj, "关键推导")),
        "计算请求": calc,
        "给学生看的草稿": _as_text(_field(obj, "给学生看的草稿")),
    }


def parse_verifier_output(text: str) -> dict[str, Any]:
    keys = ["结论", "问题列表", "对主助手的建议"]
    obj = _parse_object_or_labels(text, keys)
    conclusion = _as_text(_field(obj, "结论"))
    chosen = None
    for candidate in VERIFY_CONCLUSIONS:
        if candidate in conclusion:
            chosen = candidate
            break
    if chosen is None:
        raise ParseError("结论字段无效")
    issues = _field(obj, "问题列表")
    if isinstance(issues, str) and issues.strip() in ("无", "没有", "无。", ""):
        issues = []
    else:
        issues = _as_list(issues)
    return {
        "结论": chosen,
        "问题列表": issues,
        "对主助手的建议": _as_text(_field(obj, "对主助手的建议")),
    }


def parse_compose_output(text: str) -> str:
    """取出主助手组织后的发给学生的正文。"""
    if not text or not text.strip():
        raise ParseError("组织回复为空")
    try:
        obj = _parse_object_or_labels(text, ["给学生的说明", "给学生看的草稿"])
        body = _as_text(_field(obj, "给学生的说明")) or _as_text(_field(obj, "给学生看的草稿"))
        if body:
            return body
    except ParseError:
        pass
    raw = text.strip()
    fenced = _FENCE_RE.search(raw)
    if fenced:
        raw = fenced.group(1).strip()
    # 不像 JSON 则视为纯正文
    if raw.startswith("{") and extract_json_object(raw) is None:
        raise ParseError("组织回复无法解析")
    if raw.startswith("{"):
        raise ParseError("组织回复缺少给学生的说明")
    return raw
