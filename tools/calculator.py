"""calculator tool: safe AST-based arithmetic evaluation.

Whitelists numeric literals, binary +-*/// % **, unary +/-, and parens.
Everything else (names, attribute access, calls, comparisons, bool ops,
string ops, comprehensions, ...) is rejected before evaluation.
"""

from __future__ import annotations

import ast
import operator as op

from .base import Tool, ToolResult


_BIN_OPS = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.FloorDiv: op.floordiv,
    ast.Mod: op.mod,
    ast.Pow: op.pow,
}
_UNARY_OPS = {
    ast.USub: op.neg,
    ast.UAdd: op.pos,
}


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        raise ValueError(f"disallowed constant: {node.value!r}")
    if isinstance(node, ast.BinOp):
        fn = _BIN_OPS.get(type(node.op))
        if not fn:
            raise ValueError(f"disallowed binary operator: {type(node.op).__name__}")
        return fn(_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp):
        fn = _UNARY_OPS.get(type(node.op))
        if not fn:
            raise ValueError(f"disallowed unary operator: {type(node.op).__name__}")
        return fn(_eval(node.operand))
    raise ValueError(f"disallowed AST node: {type(node).__name__}")


class CalculatorTool(Tool):
    name = "calculator"
    description = (
        "Evaluate a pure arithmetic expression. Supports +, -, *, /, //, %, "
        "**, parentheses, and unary +/-. No variables, no function calls. "
        "Use this for any numeric reasoning (growth rates, ratios, sums) "
        "rather than computing in your head."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "Arithmetic expression, e.g. '(1234.5 - 980.2) / 980.2 * 100'.",
            }
        },
        "required": ["expression"],
    }

    def run(self, *, expression: str) -> ToolResult:
        try:
            tree = ast.parse(expression, mode="eval")
            value = _eval(tree)
        except (SyntaxError, ValueError, ZeroDivisionError, OverflowError) as e:
            return ToolResult(
                ok=False,
                content=f"calculator error: {e}",
                data={"expression": expression},
            )
        return ToolResult(
            ok=True,
            content=f"{expression} = {value}",
            data={"expression": expression, "value": value},
        )
