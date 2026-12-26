"""The formulas of the guides read the same on GitHub and in the built documentation.

GitHub applies Markdown to the text between dollar signs before it draws the formula: ``\\,``, ``\\{`` and
``\\|`` lose their backslash, and ``*``, or ``_`` after a brace or a bar, can start italics, which leaves the formula as text.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GUIDES = sorted([*ROOT.glob("*.md"), *(ROOT / "docs").rglob("*.md")])
FORMULA = re.compile(r"(?<![\\$])\$(?!\s)([^$]+?)(?<![\s\\])\$(?!\d)")


@pytest.mark.parametrize("path", GUIDES, ids=lambda path: path.relative_to(ROOT).as_posix())
def test_markdown_leaves_the_formulas_alone(path):
    text = re.sub(r"^```.*?^```", "", path.read_text(encoding="utf-8"), flags=re.S | re.M)
    text = re.sub(r"(?<!`)(`+)(?!`).+?(?<!`)\1(?!`)", "", text, flags=re.S)
    assert "$$" not in text, "write a displayed formula as a ```math block"
    assert ")$)" not in text, "GitHub leaves a formula in parentheses as text when it ends in a parenthesis"
    changed = [f for f in FORMULA.findall(text) if re.search(r"\\[^A-Za-z\s]|\*|[^\w\s]_", f)]
    assert not changed, "use \\thinspace, \\lbrace, \\lVert, \\ast, and \\mathcal M_x for \\mathcal{M}_x"
