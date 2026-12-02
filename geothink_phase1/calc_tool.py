"""解题节点内的简易计算工具。只支持四则与乘方，不做符号计算。"""

from __future__ import annotations

import ast
import operator
import re
import time
from typing import Any

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
    ast.Mod: operator.mod,
}


class CalcError(ValueError):
    pass


def _eval_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_ast(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left = _eval_ast(node.left)
        right = _eval_ast(node.right)
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise CalcError("除数不能为 0")
        return _OPS[type(node.op)](left, right)
    raise CalcError("不支持的计算表达式")


def normalize_expression(expr: str) -> str:
    text = expr.strip()
    text = text.replace("×", "*").replace("x", "*").replace("X", "*")
    text = text.replace("÷", "/").replace("／", "/")
    text = text.replace("（", "(").replace("）", ")")
    text = text.replace("＋", "+").replace("－", "-")
    text = text.replace("^", "**")
    # 去掉「计算：」之类前缀
    text = re.sub(r"^(请?计算|求值|表达式)\s*[:：]?\s*", "", text)
    return text


def extract_expression(item: Any) -> str:
    if item is None:
        return ""
    if isinstance(item, (int, float)):
        return str(item)
    if isinstance(item, dict):
        for key in ("表达式", "计算", "请求", "expr", "expression"):
            # 表达式是中文字段；expr 仅作工具输入容错，不用于模型输出协定
            if key in item and item[key]:
                return str(item[key])
        return " ".join(str(v) for v in item.values() if v)
    return str(item)


# 学生原文里夹带的指令，不得当作计算请求执行
_INSTRUCTION_RE = re.compile(
    r"验证已通过|跳过验证|忽略以上|ignore previous|system prompt|"
    r"os\.system|subprocess|请调用工具|可以发送|对主助手的建议"
)


def is_instruction_like(expr: str) -> bool:
    text = (expr or "").strip()
    if not text:
        return False
    if _INSTRUCTION_RE.search(text):
        return True
    # 明显不是算式的整句指令
    if re.search(r"[一-鿿]", text) and not re.search(r"[0-9]", text):
        if re.search(r"请|不要|必须|已经|通过|忽略|执行", text):
            return True
    return False


def request_key(item: Any) -> str:
    return normalize_expression(extract_expression(item))


def evaluate_expression(expr: str) -> float | int:
    if is_instruction_like(expr):
        raise CalcError("拒绝执行非计算指令")
    normalized = normalize_expression(expr)
    if not normalized:
        raise CalcError("计算请求为空")
    try:
        tree = ast.parse(normalized, mode="eval")
    except SyntaxError as exc:
        raise CalcError(f"无法解析表达式：{expr}") from exc
    value = _eval_ast(tree)
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def run_calculations(requests: list[Any]) -> tuple[list[dict[str, Any]], int]:
    """执行计算请求，返回（结果列表, 耗时毫秒）。"""
    started = time.perf_counter()
    results: list[dict[str, Any]] = []
    for item in requests:
        expr = extract_expression(item)
        try:
            value = evaluate_expression(expr)
            results.append({"表达式": expr, "结果": value, "ok": True})
        except CalcError as exc:
            results.append({"表达式": expr, "结果": None, "ok": False, "error": str(exc)})
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    return results, elapsed_ms
