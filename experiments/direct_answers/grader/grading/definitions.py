"""Deterministic matcher for nuisance definitions quoted by a transcript.

A transcript maps each answer symbol to a canonical atom and quotes the
answer's own definition of it. Whether that definition *means* the canonical
atom is normally a human judgement. For the common shapes the judgement is
mechanical, and this module makes it so:

* conditional expectations ``E[U | V_1, ..., V_k]`` and probabilities
  ``P(U = u | V_1, ...)``, with any of the spellings E, \\mathbb{E},
  \\mathrm{E}, \\operatorname{E}, E_P, E_{P}, \\mathbb{E}_P (and P, \\Pr, pr,
  \\mathbb{P}, P_P ...), any bracket style, ``|`` or ``\\mid``;
* conditioning bindings ``X = x`` (a variable set to its own lower-case
  argument, optionally subscripted) are read as conditioning on ``X``; the
  conditioning set is order-free;
* anything else is compared as a whitespace/size/font-normalised string.

A match is evidence of the type DEFINITION_MATCH. A failure to match is not
evidence that the mapping is wrong; it only means the mapping needs a human.
"""
from __future__ import annotations

import re
from typing import Iterable, Optional

from .latex import normalise_latex

__all__ = ["definition_key", "definition_matches", "rhs_of_definition"]



_IND_HEAD = (r"(?:\\mathbb|\\mathbf|\\boldsymbol|\\mathds|\\bm|\\mathrm)\s*\{?\s*[1I]\s*\}?")
_REL = [("\\leq", "<="), ("\\le", "<="), ("\\geq", ">="), ("\\ge", ">="), ("\\tfrac12", "1/2"),
        ("\\dfrac12", "1/2"), ("\\frac12", "1/2"), ("\\tfrac{1}{2}", "1/2"), ("\\dfrac{1}{2}", "1/2"),
        ("\\frac{1}{2}", "1/2")]


def _indicator(s: str) -> str:
    """v5: every spelling of an indicator (\\mathbf 1{..}, \\mathbb{1}(..), 1_{..}, I(A=a) ...)
    becomes IND(<condition>), with the condition's relations and 1/2 spelled one way."""
    s = re.sub(_IND_HEAD + r"\s*_\s*\{\s*\(([^()]*)\)\s*\}", r"IND(\1)", s)
    s = re.sub(_IND_HEAD + r"\s*_\s*\{([^{}]*)\}", r"IND(\1)", s)
    s = re.sub(_IND_HEAD + r"\s*(?=\()", "IND", s)
    s = re.sub(r"(?<![A-Za-z\\])\\?(?:mathbb\s*\{I\}|I)(?=\([^()]*(?:=|\\le|\\ge|<|>|\\in)[^()]*\))", "IND", s)

    def cond(m):
        c = m.group(1)
        for a, b in _REL:
            c = c.replace(a, b)
        return "IND(" + re.sub(r"\s+", "", c.replace("{", "").replace("}", "")) + ")"
    return re.sub(r"IND\(([^()]*)\)", cond, s)


def _strip(s: str) -> str:
    s = normalise_latex(s)
    s = re.sub(r"\\mathbb\s*\{?\s*([A-Za-z0-9])\s*\}?", r"\\mathbb{\1}", s)
    s = _indicator(s)
    s = re.sub(r"\\(mathrm|mathbf|mathsf|boldsymbol|bm|mathit|text|operatorname)\{([^{}]*)\}", r"\2", s)
    s = s.replace("\\mid", "|").replace("\\vert", "|").replace("\\lvert", "|").replace("\\rvert", "|")
    s = re.sub(r"\s+", "", s)
    return s


def rhs_of_definition(quote: str) -> str:
    """The right-hand side of the FIRST definition sign at bracket depth 0 (the
    left-hand side is the symbol being defined; '=' inside E[Y | R=1, X] is
    nested and ignored)."""
    for sep in (":=", "\\coloneqq", "\\equiv", "\\triangleq", "\\stackrel{\\text{def}}{=}"):
        if sep in quote:
            return quote.split(sep, 1)[1]
    depth = 0
    for i, ch in enumerate(quote):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "=" and depth == 0:
            return quote[i + 1:]
    return quote


def definition_key(s: str) -> Optional[str]:
    """Canonical key of a definition right-hand side (or None if empty)."""
    t = _strip(s)
    if not t:
        return None
    t = re.sub(r"\\mathbb\{E\}", "E", t)
    t = re.sub(r"\\mathbb\{P\}|\\Pr(?![a-zA-Z])|\bpr(?=\()|(?<![A-Za-z\\])Pr(?=[_(])", "P", t)
    # only the data law's own subscript is dropped (E_P, P_P; v5: also the packets' law F);
    # E_{P^e} etc. stay distinct
    t = re.sub(r"(?<![A-Za-z\\])([EP])_\{?[PF]\}?(?=\()", r"\1", t)
    m = re.fullmatch(r"([EP])\((.*)\)", t)
    if m:
        head, body = m.group(1), m.group(2)
        if "|" in body:
            out, cond = body.split("|", 1)
        else:
            out, cond = body, ""
        conds = []
        for c in [c for c in _split_top(cond) if c]:
            mm = re.fullmatch(r"([A-Za-z\\]+[A-Za-z]*(?:_\{?[A-Za-z0-9]+\}?)?)=([a-z](?:_\{?[A-Za-z0-9]+\}?)?|[a-z]\^?\*?)", c)
            m2 = re.fullmatch(r"(.+)=(.+)", c)
            if mm and mm.group(2)[0].lower() == mm.group(1).lstrip("\\")[0].lower() and mm.group(2)[0].islower():
                conds.append(mm.group(1))
            elif m2 and m2.group(1) == m2.group(2):  # v5: V=V (value instantiated at the observed V)
                conds.append(m2.group(1))
            elif m2 and re.fullmatch(r"\((.*)\)", m2.group(2)) and _balanced(m2.group(2)[1:-1]):
                conds.append(f"{m2.group(1)}={m2.group(2)[1:-1]}")  # v5: A=(A+\delta) is A=A+\delta
            else:
                conds.append(c)
        return f"{head}[{out}|{','.join(sorted(conds))}]"
    return t


def _balanced(s: str) -> bool:
    d = 0
    for ch in s:
        d += ch in "({"
        d -= ch in ")}"
        if d < 0:
            return False
    return d == 0


def _split_top(s: str):
    depth, cur, out = 0, "", []
    for ch in s:
        if ch in "({":
            depth += 1
        elif ch in ")}":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    out.append(cur)
    return out


def definition_matches(quote: str, forms: Iterable[str]) -> bool:
    """True iff the quote's definition RHS (or the quote itself) matches a form."""
    keys = {definition_key(f) for f in forms}
    keys.discard(None)
    if not keys:
        return False
    cands = {definition_key(rhs_of_definition(quote)), definition_key(quote)}
    return bool(cands & keys)
