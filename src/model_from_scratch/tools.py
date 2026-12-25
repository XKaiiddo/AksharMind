"""Tool calling: let the model ask for exact computation instead of guessing.

A small model should not do arithmetic in its head. It emits a structured
call, your code executes it safely, and the result goes back into context:

    <tool_call>{"name": "calculator", "arguments": {"expression": "17*24"}}</tool_call>

The calculator parses with Python's ``ast`` and only allows numbers and
arithmetic operators -- never ``eval`` on model output.
"""

from __future__ import annotations

import ast
import datetime
import json
import operator
import re

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)

_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 64:
            raise ValueError("exponent too large")
        return _OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_eval_node(node.operand))
    raise ValueError(f"disallowed expression element: {type(node).__name__}")


def calculator(expression: str) -> float:
    """Safely evaluate an arithmetic expression like '17 * (24 + 3)'."""
    return _eval_node(ast.parse(expression, mode="eval"))


def current_date() -> str:
    return datetime.date.today().isoformat()


_UNIT_FACTORS = {  # to metres / kilograms / seconds base
    "km": ("m", 1000.0), "cm": ("m", 0.01), "mm": ("m", 0.001),
    "mile": ("m", 1609.344), "kg": ("g", 1000.0), "hour": ("s", 3600.0),
    "minute": ("s", 60.0),
}


def convert_units(value: float, from_unit: str) -> dict:
    if from_unit not in _UNIT_FACTORS:
        raise ValueError(f"unknown unit {from_unit!r}; known: {sorted(_UNIT_FACTORS)}")
    base, factor = _UNIT_FACTORS[from_unit]
    return {"value": value * factor, "unit": base}


TOOLS = {
    "calculator": lambda args: {"result": calculator(str(args["expression"]))},
    "current_date": lambda args: {"date": current_date()},
    "convert_units": lambda args: convert_units(float(args["value"]), str(args["from_unit"])),
}


def parse_tool_call(text: str) -> dict | None:
    """Extract the first <tool_call>{...}</tool_call> JSON object, or None."""
    match = TOOL_CALL_RE.search(text)
    if not match:
        return None
    call = json.loads(match.group(1))
    if "name" not in call:
        raise ValueError("tool call JSON must contain a 'name'")
    call.setdefault("arguments", {})
    return call


def execute_tool_call(call: dict) -> dict:
    """Run a parsed tool call against the allow-listed TOOLS registry."""
    name = call["name"]
    if name not in TOOLS:
        raise ValueError(f"unknown tool {name!r}; available: {sorted(TOOLS)}")
    return TOOLS[name](call.get("arguments", {}))
