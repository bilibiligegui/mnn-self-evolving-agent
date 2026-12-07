"""Bind one clearly requested arithmetic expression from the current message."""

from __future__ import annotations

import ast
import re
import unicodedata

from geothink_phase1.calc_tool import normalize_expression


_DIRECT_REQUEST = re.compile(
    r"(?:(?:我有(?:一)?道新算式|我另给(?:一)?个式子|换(?:一)?道题|这是一道新题|算一道新的|这题重来|"
    r"旧的先放一边|换个算式|我另发一个算式|这次换个算式)[,:]\s*)?"
    r"(?:现在|这次|就|只|直接|麻烦|请|帮我){0,4}(?:计算|算一下|算一算|求值|算|求)\s*:?\s*"
    r"(?P<expression>[0-9.+*/() \t−\-×÷]{1,120}?)"
    r"(?:\s*[,;]\s*(?:只要结果|只报数值|给我结果))?\s*[。.!?]?"
)
_OPERATORS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.UAdd, ast.USub)
_EXPRESSION_NODES = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, *_OPERATORS)


def explicit_single_expression(message: str) -> str | None:
    """Recognize a complete single-expression request without evaluating it."""
    text = unicodedata.normalize("NFKC", message).strip()
    match = _DIRECT_REQUEST.fullmatch(text)
    if match is None:
        return None

    expression = normalize_expression(match["expression"].replace("−", "-"))
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        return None

    nodes = list(ast.walk(tree))
    if not any(isinstance(node, ast.BinOp) for node in nodes):
        return None
    if any(not isinstance(node, _EXPRESSION_NODES) for node in nodes):
        return None
    if any(isinstance(node, ast.Constant) and type(node.value) not in (int, float) for node in nodes):
        return None
    return expression
