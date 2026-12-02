"""Pocket 结构化决策：call_tool / clarify / use_cloud。"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from geothink_phase1.parse import extract_json_object

from .tools import tool_descriptions
from .usage import UsageEvent, estimate_tokens, record

DecisionKind = Literal["call_tool", "clarify", "use_cloud"]

PocketBackend = Callable[[str, dict[str, Any]], str]

_pocket_override: PocketBackend | None = None


def set_pocket_override(fn: PocketBackend | None) -> None:
    """测试用可注入假后端。设置此项不会把 real_weights_loaded 置为 True。"""
    global _pocket_override
    _pocket_override = fn


def pocket_override() -> PocketBackend | None:
    return _pocket_override


@dataclass
class PocketDecision:
    kind: DecisionKind
    tool: str | None = None
    arguments: dict[str, Any] = field(default_factory=dict)
    question: str | None = None
    missing: list[str] = field(default_factory=list)
    reason: str | None = None
    present_directly: bool | None = None
    raw_text: str = ""
    parse_ok: bool = True
    fallback_to_cloud: bool = False


def _close_truncated_json(text: str) -> str:
    """补全小模型偶发截断的闭合括号，不改变官方教学解析器。"""
    if not text:
        return text
    start = text.find("{")
    if start < 0:
        return text
    s = text[start:]
    in_str = False
    escape = False
    stack: list[str] = []
    for ch in s:
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
            continue
        if ch == "{":
            stack.append("}")
        elif ch == "[":
            stack.append("]")
        elif ch in "}]":
            if stack and stack[-1] == ch:
                stack.pop()
    if in_str:
        s += '"'
    s = s.rstrip()
    if s.endswith(","):
        s = s[:-1]
    if stack:
        s += "".join(reversed(stack))
    return text[:start] + s


def decision_system_prompt() -> str:
    return (
        "你是本地工具调度器，不是教学动作选择器。不要选择追问、下一步提示或完整解答。"
        "根据用户当前原话、必要上下文和已注册工具，只输出一个 JSON 对象，不要 Markdown 围栏。"
        'decision 只能是 call_tool、clarify 或 use_cloud 三者之一。\n'
        "call_tool：已有合适工具且必要参数齐全，需含 tool（工具名）和 arguments（对象）。\n"
        "clarify：意图明确但缺少必要参数，需含 question，可选 missing 数组。\n"
        "use_cloud：没有合适工具，或需要复杂推理 / 教学讲解。\n"
        "已注册工具：\n"
        f"{tool_descriptions()}\n"
        "若用户是在解题、要提示、要讲解几何步骤，应输出 use_cloud。\n"
        '格式示例：{"decision":"call_tool","tool":"evaluate_expression","arguments":{"expression":"1+2"}}\n'
        '格式示例：{"decision":"clarify","question":"请给出表达式","missing":["expression"]}\n'
        '格式示例：{"decision":"use_cloud","reason":"需要讲解"}'
    )


def build_decision_prompt(user_text: str, context: dict[str, Any] | None = None) -> str:
    """原规则 + 少量对照示例，并以「输出：」收束，便于 0.3B 直接补全 JSON。

    把规则整段塞进单一 user 消息时，0.3B 容易把「解题则 use_cloud」和示例
    「需要讲解」套到「请计算」上；只用 system/user 分角色时，又会把教学追问
    抄成 call_tool。此处不改写模型已给出的 use_cloud。
    """
    ctx = context or {}
    recent = (ctx.get("recent_text") or "").strip()
    examples = (
        "示例：\n"
        '用户：请计算 9*8\n'
        '输出：{"decision":"call_tool","tool":"evaluate_expression","arguments":{"expression":"9*8"}}\n'
        '用户：请计算 12/4\n'
        '输出：{"decision":"call_tool","tool":"evaluate_expression","arguments":{"expression":"12/4"}}\n'
        '用户：先给我一点提示\n'
        '输出：{"decision":"use_cloud","reason":"教学提示"}\n'
        '用户：这道几何题怎么做？先讲思路\n'
        '输出：{"decision":"use_cloud","reason":"教学讲解"}\n'
    )
    tail = f"用户：{user_text}\n"
    if recent:
        tail += f"必要上下文：\n{recent}\n"
    tail += "输出："
    return f"{decision_system_prompt()}\n{examples}{tail}"


def _normalize_decision(obj: dict[str, Any], raw_text: str) -> PocketDecision:
    kind = str(obj.get("decision") or obj.get("决定") or obj.get("kind") or "").strip()
    if not kind and "call_tool" in obj:
        kind = "call_tool"
        if not obj.get("tool"):
            val = obj.get("call_tool")
            if isinstance(val, str):
                obj = dict(obj)
                obj["tool"] = val
            elif isinstance(val, dict):
                obj = {**obj, **{k: v for k, v in val.items() if k in {"tool", "arguments", "name"}}}
                obj.setdefault("tool", val.get("tool") or val.get("name"))
    aliases = {
        "call_tool": "call_tool",
        "tool": "call_tool",
        "调用工具": "call_tool",
        "clarify": "clarify",
        "追问参数": "clarify",
        "澄清": "clarify",
        "use_cloud": "use_cloud",
        "cloud": "use_cloud",
        "云端": "use_cloud",
    }
    mapped = aliases.get(kind)
    if mapped is None:
        return PocketDecision(
            kind="use_cloud",
            reason="unrecognized_decision",
            raw_text=raw_text,
            parse_ok=False,
            fallback_to_cloud=True,
        )
    if mapped == "call_tool":
        tool = obj.get("tool") or obj.get("工具") or obj.get("name")
        args = obj.get("arguments") or obj.get("参数") or obj.get("args") or {}
        if not isinstance(args, dict):
            args = {}
        present = obj.get("present_directly")
        if present is None:
            present = obj.get("直接展示")
        return PocketDecision(
            kind="call_tool",
            tool=str(tool) if tool else None,
            arguments=dict(args),
            present_directly=None if present is None else bool(present),
            raw_text=raw_text,
            parse_ok=True,
        )
    if mapped == "clarify":
        missing = obj.get("missing") or obj.get("缺少") or []
        if isinstance(missing, str):
            missing = [missing]
        question = obj.get("question") or obj.get("追问") or obj.get("问题") or "请补充计算所需的表达式或参数。"
        return PocketDecision(
            kind="clarify",
            question=str(question),
            missing=[str(x) for x in missing],
            raw_text=raw_text,
            parse_ok=True,
        )
    return PocketDecision(
        kind="use_cloud",
        reason=str(obj.get("reason") or obj.get("原因") or "use_cloud"),
        raw_text=raw_text,
        parse_ok=True,
        fallback_to_cloud=False,
    )


def parse_decision(text: str | None) -> PocketDecision:
    if not text or not str(text).strip():
        return PocketDecision(
            kind="use_cloud",
            reason="empty_pocket_output",
            raw_text=text or "",
            parse_ok=False,
            fallback_to_cloud=True,
        )
    obj = extract_json_object(text)
    if not isinstance(obj, dict):
        obj = extract_json_object(_close_truncated_json(text))
    if not isinstance(obj, dict):
        return PocketDecision(
            kind="use_cloud",
            reason="invalid_pocket_output",
            raw_text=text,
            parse_ok=False,
            fallback_to_cloud=True,
        )
    return _normalize_decision(obj, text)


def decide(user_text: str, context: dict[str, Any] | None = None) -> PocketDecision:
    """调用 Pocket 后端（假后端或真实模型）得到结构化决策。失败则回退 use_cloud。"""
    from .settings import pocket_logic_enabled, real_runtime_ready, real_weights_loaded

    prompt = build_decision_prompt(user_text, context)
    started = time.perf_counter()
    raw = ""
    backend_name = "none"
    try:
        if _pocket_override is not None:
            backend_name = "override"
            raw = _pocket_override(user_text, context or {})
        elif pocket_logic_enabled() and real_runtime_ready():
            from .mnn_backend import infer_text

            backend_name = "mnn"
            raw = infer_text(prompt)
        else:
            return PocketDecision(
                kind="use_cloud",
                reason="pocket_unavailable",
                parse_ok=True,
                fallback_to_cloud=True,
            )
    except Exception as exc:
        record(
            UsageEvent(
                kind="pocket",
                role="decide",
                elapsed_ms=int((time.perf_counter() - started) * 1000),
                ok=False,
                note=f"pocket_backend_error:{exc}",
            )
        )
        return PocketDecision(
            kind="use_cloud",
            reason=f"pocket_backend_error:{exc}",
            parse_ok=False,
            fallback_to_cloud=True,
        )

    elapsed = int((time.perf_counter() - started) * 1000)
    decision = parse_decision(raw)
    record(
        UsageEvent(
            kind="pocket",
            role="decide",
            elapsed_ms=elapsed,
            input_tokens=estimate_tokens(prompt),
            output_tokens=estimate_tokens(raw),
            ok=decision.parse_ok,
            note=backend_name,
            extra={"real_weights_loaded": real_weights_loaded()},
        )
    )
    return decision
