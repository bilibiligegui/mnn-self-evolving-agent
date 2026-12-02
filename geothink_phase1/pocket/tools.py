"""已注册工具：查找、参数校验、执行。至少包含 calc_tool。"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from geothink_phase1.calc_tool import (
    CalcError,
    evaluate_expression,
    extract_expression,
    is_instruction_like,
    run_calculations,
)

DEFAULT_TOOL_TIMEOUT_S = 8.0


@dataclass
class ToolSpec:
    name: str
    description: str
    handler: Callable[..., Any]
    parameters: dict[str, dict[str, Any]]
    side_effects: bool = False
    requires_confirmation: bool = False
    present_directly: bool = True
    aliases: list[str] = field(default_factory=list)


_REGISTRY: dict[str, ToolSpec] = {}


def _register(spec: ToolSpec) -> None:
    _REGISTRY[spec.name] = spec
    for alias in spec.aliases:
        _REGISTRY[alias] = spec


def discard_tool(name: str) -> None:
    """去掉一个动态工具。不删除内置计算工具。"""
    spec = _REGISTRY.get(name)
    if spec is None or spec.name in {"evaluate_expression", "run_calculations", "calc_tool"}:
        return
    for key, value in list(_REGISTRY.items()):
        if value.name == spec.name:
            _REGISTRY.pop(key, None)


def reset_extra_tools() -> None:
    """去掉动态注册的工具，保留内置 calc。"""
    builtin = {"evaluate_expression", "run_calculations", "calc_tool"}
    for name in list(_REGISTRY):
        if name not in builtin and _REGISTRY[name].name not in builtin:
            _REGISTRY.pop(name, None)


def registered_tools() -> list[ToolSpec]:
    seen: set[str] = set()
    out: list[ToolSpec] = []
    for spec in _REGISTRY.values():
        if spec.name in seen:
            continue
        seen.add(spec.name)
        out.append(spec)
    return out


def find_tool(name: str | None) -> ToolSpec | None:
    if not name:
        return None
    return _REGISTRY.get(str(name).strip())


def tool_descriptions() -> str:
    lines = []
    for spec in registered_tools():
        params = []
        for key, meta in spec.parameters.items():
            req = "必填" if meta.get("required") else "可选"
            aliases = meta.get("aliases") or []
            extra = f"（别名：{', '.join(aliases)}）" if aliases else ""
            params.append(f"{key}:{meta.get('type', 'any')}:{req}{extra}")
        lines.append(
            f"- {spec.name}：{spec.description} 参数：{'; '.join(params) or '无'}"
        )
    return "\n".join(lines)


def _first_present(args: dict[str, Any], names: list[str]) -> Any:
    for name in names:
        if name in args and args[name] is not None:
            return args[name]
    return None


def bind_arguments(spec: ToolSpec, raw: dict[str, Any] | None) -> tuple[dict[str, Any] | None, str | None]:
    raw = dict(raw or {})
    bound: dict[str, Any] = {}
    missing: list[str] = []
    for key, meta in spec.parameters.items():
        names = [key, *list(meta.get("aliases") or [])]
        value = _first_present(raw, names)
        if value is None or value == "":
            if meta.get("required"):
                missing.append(key)
            continue
        typ = meta.get("type")
        if typ == "list" and not isinstance(value, list):
            value = [value]
        if typ == "string":
            value = str(value)
        bound[key] = value
    if missing:
        return None, "missing:" + ",".join(missing)
    return bound, None


def _eval_expression_tool(*, expression: str, **_kw: Any) -> dict[str, Any]:
    if is_instruction_like(expression):
        raise CalcError("拒绝执行非计算指令")
    value = evaluate_expression(expression)
    return {"表达式": expression, "结果": value, "ok": True}


def _run_calculations_tool(*, requests: list[Any], **_kw: Any) -> dict[str, Any]:
    results, elapsed = run_calculations(requests)
    return {"results": results, "elapsed_ms": elapsed, "ok": all(item.get("ok") for item in results)}


def _calc_tool_dispatch(**kwargs: Any) -> dict[str, Any]:
    if "requests" in kwargs or "计算请求" in kwargs:
        requests = kwargs.get("requests") or kwargs.get("计算请求")
        return _run_calculations_tool(requests=list(requests or []))
    expr = kwargs.get("expression") or kwargs.get("expr") or kwargs.get("表达式")
    if expr is None and "requests" not in kwargs:
        # 单值容错
        if len(kwargs) == 1:
            expr = next(iter(kwargs.values()))
    if expr is None:
        raise CalcError("缺少表达式或计算请求")
    return _eval_expression_tool(expression=extract_expression(expr))


_register(
    ToolSpec(
        name="evaluate_expression",
        description="计算单个四则或乘方表达式，返回数值。不做符号计算。",
        handler=_eval_expression_tool,
        parameters={
            "expression": {
                "type": "string",
                "required": True,
                "aliases": ["expr", "表达式", "计算"],
            }
        },
        side_effects=False,
        present_directly=True,
    )
)
_register(
    ToolSpec(
        name="run_calculations",
        description="批量执行计算请求，返回每条表达式的结果列表。",
        handler=_run_calculations_tool,
        parameters={
            "requests": {
                "type": "list",
                "required": True,
                "aliases": ["计算请求", "items"],
            }
        },
        side_effects=False,
        present_directly=True,
    )
)
_register(
    ToolSpec(
        name="calc_tool",
        description="计算工具入口：可传单个 expression，或 requests 列表。内部转发 evaluate_expression / run_calculations。",
        handler=_calc_tool_dispatch,
        parameters={
            "expression": {
                "type": "string",
                "required": False,
                "aliases": ["expr", "表达式", "计算"],
            },
            "requests": {
                "type": "list",
                "required": False,
                "aliases": ["计算请求", "items"],
            },
        },
        side_effects=False,
        present_directly=True,
        aliases=[],
    )
)


def register_tool(spec: ToolSpec) -> None:
    """注册通过验收的新工具（例如已编译的生成函数包装）。"""
    _register(spec)


@dataclass
class ToolExecution:
    ok: bool
    result: Any = None
    error: str | None = None
    timed_out: bool = False
    status_unknown: bool = False
    elapsed_ms: int = 0
    present_directly: bool = True


def execute_tool(
    spec: ToolSpec,
    arguments: dict[str, Any],
    *,
    confirmed: bool = False,
    timeout_s: float = DEFAULT_TOOL_TIMEOUT_S,
) -> ToolExecution:
    if spec.requires_confirmation and not confirmed:
        return ToolExecution(ok=False, error="needs_confirmation", present_directly=False)
    started = time.perf_counter()
    try:
        value = spec.handler(**arguments)
    except Exception as exc:  # 校验后的执行错误，交给调用方决定是否回退云端
        elapsed = int((time.perf_counter() - started) * 1000)
        return ToolExecution(
            ok=False,
            error=str(exc),
            elapsed_ms=elapsed,
            present_directly=spec.present_directly,
        )
    elapsed = int((time.perf_counter() - started) * 1000)
    if elapsed > timeout_s * 1000 and spec.side_effects:
        # 副作用工具超时且调用已返回但仍视为需核实：这里同步调用已结束，只标记超时边界。
        return ToolExecution(
            ok=False,
            result=value,
            error="timeout_verify_status",
            timed_out=True,
            status_unknown=True,
            elapsed_ms=elapsed,
            present_directly=False,
        )
    return ToolExecution(
        ok=True,
        result=value,
        elapsed_ms=elapsed,
        present_directly=spec.present_directly,
    )


def format_tool_reply(spec: ToolSpec, execution: ToolExecution) -> str:
    if execution.timed_out and execution.status_unknown:
        return (
            "这次工具调用超时，且无法确认是否已经执行完毕。"
            "请先核实当前状态，不要立即用同一参数再执行一次，以免重复操作。"
        )
    if not execution.ok:
        return f"工具 {spec.name} 未能完成：{execution.error or '未知错误'}"
    result = execution.result
    if spec.name in {"evaluate_expression", "calc_tool"} and isinstance(result, dict) and "结果" in result:
        if result.get("ok"):
            return f"计算结果：{result.get('表达式')} = {result.get('结果')}"
        return f"计算未能完成：{result.get('error') or '未知错误'}"
    if spec.name == "run_calculations" and isinstance(result, dict):
        lines = []
        for item in result.get("results") or []:
            if item.get("ok"):
                lines.append(f"{item.get('表达式')} = {item.get('结果')}")
            else:
                lines.append(f"{item.get('表达式')} 未能计算：{item.get('error')}")
        return "计算结果：\n" + "\n".join(lines)
    return f"工具 {spec.name} 已返回：{result}"
