"""Arithmetic with a restricted syntax tree. Python eval() is never used."""

from __future__ import annotations

import ast
import operator

from utils.error_handler import ErrorType, ToolError

_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_MAX_EXPRESSION_LENGTH = 200
_MAX_ABSOLUTE_EXPONENT = 20


def calculate(expression: str) -> dict[str, object]:
    """Evaluate a numeric expression and return the exact operands and result."""
    if not isinstance(expression, str) or not expression.strip():
        raise ToolError(
            ErrorType.INVALID_INPUT,
            "The calculator needs a non-empty expression.",
            "calculate",
            recoverable=True,
        )
    cleaned = expression.strip()
    if len(cleaned) > _MAX_EXPRESSION_LENGTH:
        raise ToolError(
            ErrorType.INVALID_INPUT,
            "The expression is too long.",
            "calculate",
            recoverable=True,
        )
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise ToolError(
            ErrorType.INVALID_INPUT,
            f"The expression is not valid arithmetic ({exc.msg}).",
            "calculate",
            recoverable=True,
        ) from exc
    try:
        result = _evaluate(tree)
    except ToolError:
        raise
    except ZeroDivisionError as exc:
        raise ToolError(
            ErrorType.INVALID_INPUT,
            "Division by zero is not allowed.",
            "calculate",
            recoverable=True,
        ) from exc
    except OverflowError as exc:
        raise ToolError(
            ErrorType.INVALID_INPUT,
            "The calculation overflowed.",
            "calculate",
            recoverable=True,
        ) from exc

    if isinstance(result, float) and result.is_integer():
        result = int(result)
    return {"expression": cleaned, "result": result}


def _evaluate(node: ast.AST) -> int | float:
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ToolError(
                ErrorType.INVALID_INPUT,
                "Only numbers are allowed in a calculation.",
                "calculate",
            )
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _evaluate(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left = _evaluate(node.left)
        right = _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_ABSOLUTE_EXPONENT:
            raise ToolError(
                ErrorType.INVALID_INPUT,
                "The exponent is too large.",
                "calculate",
            )
        return _BINARY_OPERATORS[type(node.op)](left, right)
    raise ToolError(
        ErrorType.INVALID_INPUT,
        "Only numbers and the operators + - * / // % ** are allowed.",
        "calculate",
    )
