"""Reply parsing for arm C2 (format-independent part).

Rules (fixed before any call, from the task statement):
  * take the LAST JSON object that has the key "h" (strict JSON; objects are located by trying json.JSONDecoder.raw_decode at
    every '{' of the reply text, so prose and code fences around the JSON are fine);
  * status
      ok         h is a non-empty string that SymPy parses and every symbol/function name used is in the case alphabet;
      invalid    no JSON object with key "h", or h is not a string/number, or SymPy cannot parse it, or a symbol
                 outside the alphabet is used;
      empty      the reply text is blank, or h is null / an empty string;
      truncated  the generation stopped at the token limit (finish_reason length / max_tokens) and no JSON object with
                 key "h" could be read (a reply that hit the limit but still contains a readable h is judged by its h).
"""
from __future__ import annotations

import ast
import json
import re

DEC = json.JSONDecoder()


def last_h_object(text: str):
    """(object, start, end) of the last JSON object with key 'h' in text, or None."""
    best = None
    for m in re.finditer(r"\{", text):
        try:
            obj, end = DEC.raw_decode(text, m.start())
        except ValueError:
            continue
        if isinstance(obj, dict) and "h" in obj:
            if best is None or m.start() > best[1]:
                best = (obj, m.start(), end)
    return best


_ALLOWED_NODES = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Name, ast.Call, ast.Load,
                  ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.BitXor, ast.Mod, ast.USub, ast.UAdd,
                  ast.Tuple, ast.Compare, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq,
                  ast.BoolOp, ast.And, ast.Or, ast.Not)


def safe_names(expr: str):
    """Validate the Python syntax tree of expr (no attribute access, subscripts, lambdas, comprehensions, strings,
    keyword arguments) and return (names_used_as_variables, names_called_as_functions). Raises ValueError."""
    if len(expr) > 20000:
        raise ValueError("expression too long")
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"syntax error: {exc.msg}") from exc
    names, calls = set(), set()
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            raise ValueError(f"disallowed syntax: {type(node).__name__}")
        if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float)):
            raise ValueError("disallowed constant (only numbers)")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.keywords:
                raise ValueError("disallowed call form")
            calls.add(node.func.id)
    func_ids = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and id(node) not in func_ids:
            names.add(node.id)
    return names, calls
