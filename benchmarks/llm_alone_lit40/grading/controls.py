"""Named wrong-answer controls of the reference solutions, and the LaTeX renderer used for candidates.

The named controls of every case (the case record's ``wrong_answer_controls``) live in the case's reference module
(``refs/<original_id>.py``, field ``controls``); this module exposes them by name. ``render_latex`` prints a canonical
SymPy expression in the notation of a case's atoms; ``experiments/checker_comparison`` uses it to print the constructed
wrong candidates.
"""
from __future__ import annotations

from typing import Dict, List

import sympy as sp

from .refs import load_case
from .refs._base import Control

__all__ = ["control_names", "get_control", "render_latex"]


def control_names(original_id: str) -> List[str]:
    return [c.name for c in load_case(original_id).controls]


def get_control(original_id: str, name: str) -> Control:
    for c in load_case(original_id).controls:
        if c.name == name:
            return c
    raise KeyError(f"{original_id}: no control {name}")


def render_latex(expr: sp.Expr, names: Dict[sp.Symbol, str]) -> str:
    return sp.latex(sp.sympify(expr), symbol_names=names)
