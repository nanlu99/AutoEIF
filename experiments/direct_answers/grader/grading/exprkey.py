"""v5: a normal form for the right-hand sides of definitions (products, ratios, integrals, E[.]/P(.)).

``definitions.definition_key`` compares conditional expectations and probabilities as strings. Many
definitions are not of that shape: ``w = \\pi^e(a|s) / \\pi^b(a|s)``, ``v_0(s) = \\int q_0(s,a)
\\pi^e_0(a|s) \\sigma(da)``, ``\\eta_0 \\cdot E[\\eta_1 | S]``. ``expr_form`` reads such a right-hand side
into a SymPy expression whose atoms are OPAQUE calls (a head with its scripts and its arguments, or a
whole ``E[..|..]`` / ``P(..|..)`` keyed by ``definition_key``), so that

* the order of factors, ``\\frac{a}{b}`` versus ``a/b`` and redundant brackets do not matter, and
* an integral ``\\int F(\\ldots)\\,\\sigma(da)`` is an opaque ``INT`` of its integrand with the bound
  variable renamed (the bounds are ignored: the measure names the domain).

Nothing is interpreted beyond that: a call is never expanded, ``E`` is never moved through a sum, and
anything outside the grammar (sums, limits, text) is a failure (None), i.e. no mechanical match.
Two forms are equal iff the SymPy difference is exactly zero.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

import sympy as sp

from .definitions import definition_key
from .latex import normalise_latex, tokenize

__all__ = ["expr_form", "forms_equal", "apply_renaming", "call_heads"]

_LAW_SUB = {"P", "F"}
_SKIP = {"\\mathbb", "\\mathrm", "\\mathbf", "\\mathit", "\\operatorname", "\\text"}
_OPERATORS = {"+", "-", "/", "\\cdot", "=", ",", "|", "\\mid"}
_NOT_A_HEAD = {"\\frac", "\\int", "\\sum", "\\prod", "\\lim", "\\sqrt", "\\cdot", "\\mid", "\\vert", "\\in",
               "\\sup", "\\inf", "\\max", "\\min", "\\exp", "\\log", "\\ln", "\\partial", "\\nabla"}


class _Fail(Exception):
    pass


def toks_of(s: str) -> List[str]:
    """Normalised tokens with the data law's own subscript (P, F) dropped."""
    t = tokenize(normalise_latex(s))
    out: List[str] = []
    i = 0
    while i < len(t):
        if t[i] == "_" and i + 3 < len(t) and t[i + 1] == "{" and t[i + 2] in _LAW_SUB and t[i + 3] == "}":
            i += 4
            continue
        if t[i] == "_" and i + 1 < len(t) and t[i + 1] in _LAW_SUB:
            i += 2
            continue
        out.append(t[i])
        i += 1
    s2 = " ".join(out)
    s2 = re.sub(r",\s*[PF]\s*\}", " }", s2)
    s2 = re.sub(r"\{\s*[PF]\s*,", "{", s2)
    return s2.split()


def _close(t: Sequence[str], i: int) -> int:
    depth = 0
    for j in range(i, len(t)):
        if t[j] in ("(", "{", "["):
            depth += 1
        elif t[j] in (")", "}", "]"):
            depth -= 1
            if depth == 0:
                return j
    raise _Fail("unbalanced")


def _split_top(t: Sequence[str], seps=(",",)) -> List[List[str]]:
    out, cur, depth = [], [], 0
    for x in t:
        if x in ("(", "{", "["):
            depth += 1
        elif x in (")", "}", "]"):
            depth -= 1
        if depth == 0 and x in seps:
            out.append(cur)
            cur = []
        else:
            cur.append(x)
    out.append(cur)
    return out


# ---------------------------------------------------------------- renaming
def call_heads(tokens: Sequence[str]) -> List[Tuple[Tuple[str, ...], int, int]]:
    """(head tokens, arity, index of its '(') for every call ``head(args)`` in the tokens."""
    out = []
    for i, x in enumerate(tokens):
        if x == "(" and i > 0:
            j = i - 1
            # head: back over scripts and one base token
            while j >= 0 and tokens[j] in ("}",):
                k = j
                depth = 0
                while k >= 0:
                    if tokens[k] == "}":
                        depth += 1
                    elif tokens[k] == "{":
                        depth -= 1
                        if depth == 0:
                            break
                    k -= 1
                if k < 1 or tokens[k - 1] not in ("_", "^"):
                    break
                j = k - 2
            if j < 0:
                continue
            base = tokens[j]
            if not (re.fullmatch(r"[A-Za-z]|\\[A-Za-z]+", base) and base not in _NOT_A_HEAD):
                continue
            try:
                args = _split_top(tokens[i + 1:_close(tokens, i)])
            except _Fail:
                continue
            out.append((tuple(tokens[j:i]), len(args), i))
    return out


def apply_renaming(tokens: List[str], exact: Dict[Tuple[str, ...], List[str]],
                   heads: Dict[Tuple[Tuple[str, ...], int], Tuple[str, ...]]) -> List[str]:
    """Replace verified fragments by their atom's own spelling (exact), then call heads by the atom's head."""
    toks = list(tokens)
    if exact:
        keys = sorted(exact, key=lambda k: -len(k))
        out, i = [], 0
        while i < len(toks):
            for k in keys:
                if tuple(toks[i:i + len(k)]) == k and not (i + len(k) < len(toks) and toks[i + len(k)] in ("(", "_", "^")
                                                              and len(k) == 1 and False):
                    out.extend(exact[k])
                    i += len(k)
                    break
            else:
                out.append(toks[i])
                i += 1
        toks = out
    if heads:
        res = list(toks)
        offs = 0
        for h, ar, idx in sorted(call_heads(toks), key=lambda x: x[2]):
            tgt = heads.get((h, ar))
            if tgt and tuple(tgt) != h:
                start = idx - len(h) + offs
                res[start:start + len(h)] = list(tgt)
                offs += len(tgt) - len(h)
        toks = res
    return toks


# ---------------------------------------------------------------- parser
class _P:
    def __init__(self, toks: Sequence[str]):
        self.t = list(toks)
        self.i = 0

    def peek(self, k=0):
        return self.t[self.i + k] if self.i + k < len(self.t) else None

    def take(self, exp=None):
        x = self.peek()
        if x is None or (exp is not None and x != exp):
            raise _Fail(f"expected {exp!r} got {x!r}")
        self.i += 1
        return x

    def parse(self):
        e = self.expr()
        if self.peek() is not None:
            raise _Fail(f"trailing {self.peek()!r}")
        return e

    def expr(self):
        e = self.term()
        while self.peek() in ("+", "-"):
            op = self.take()
            r = self.term()
            e = e + r if op == "+" else e - r
        return e

    def _starts(self, x):
        if x is None:
            return False
        if x in ("(", "{") or re.fullmatch(r"[0-9]+(?:\.[0-9]+)?|[A-Za-z]", x):
            return True
        return x.startswith("\\") and x not in _OPERATORS and x not in ("\\mid", "\\vert", "\\in", "\\sum", "\\lim")

    def term(self):
        e = self.unary()
        while True:
            x = self.peek()
            if x == "\\cdot":
                self.take()
                e = e * self.unary()
            elif x == "/":
                self.take()
                e = e / self.unary()
            elif self._starts(x):
                e = e * self.power()
            else:
                return e

    def unary(self):
        if self.peek() == "-":
            self.take()
            return -self.unary()
        if self.peek() == "+":
            self.take()
            return self.unary()
        return self.power()

    def power(self):
        b = self.atom()
        if self.peek() == "^":
            self.take()
            if self.peek() == "{":
                self.take("{")
                e = self.expr()
                self.take("}")
            else:
                e = self.atom()
            return b ** e
        return b

    def _scripts(self) -> str:
        s = ""
        while self.peek() in ("_", "^"):
            op = self.take()
            if self.peek() == "{":
                j = _close(self.t, self.i)
                inner = self.t[self.i + 1:j]
                self.i = j + 1
                s += op + "{" + " ".join(inner) + "}"
            else:
                s += op + "{" + self.take() + "}"
        return s

    def _arg(self, toks: Sequence[str]) -> str:
        parts = _split_top(toks, ("|", "\\mid", "\\vert"))
        outs = []
        for p in parts:
            p = [x for x in p if x]
            if not p:
                outs.append("")
                continue
            try:
                outs.append(str(_P(p).parse()))
            except _Fail:
                outs.append(" ".join(p))
        return "|".join(outs)

    def atom(self):
        x = self.peek()
        if x is None:
            raise _Fail("end")
        if x in ("(", "{"):
            self.take()
            e = self.expr()
            self.take(")" if x == "(" else "}")
            return e
        if re.fullmatch(r"[0-9]+", x):
            self.take()
            return sp.Integer(x)
        if re.fullmatch(r"[0-9]+\.[0-9]+", x):
            self.take()
            return sp.Rational(x)
        if x == "\\frac":
            self.take()
            a = self.group()
            b = self.group()
            return a / b
        if x == "\\int":
            return self.integral()
        if x in ("\\sum", "\\prod", "\\lim", "\\sup", "\\inf", "\\max", "\\min"):
            raise _Fail("unsupported operator")
        if x == "\\mathbb" and self.peek(1) == "{" and self.peek(2) in ("E", "P") and self.peek(3) == "}":
            self.i += 4
            return self.ep(self.t[self.i - 2])
        if x in ("E", "P") or x in ("\\Pr",):
            self.take()
            return self.ep("P" if x == "\\Pr" else x)
        if x in _SKIP:  # \mathrm{Var}, \mathbf{1} ...: keep the word as a head
            self.take()
            self.take("{")
            j = _close(self.t, self.i - 1)
            word = "".join(self.t[self.i:j])
            self.i = j + 1
            return self.call_or_symbol(word)
        if re.fullmatch(r"[A-Za-z]|\\[A-Za-z]+", x) and x not in _NOT_A_HEAD:
            self.take()
            head = x
            # accents / calligraphic letters take one argument as part of the head
            if head in ("\\bar", "\\tilde", "\\hat", "\\widetilde", "\\widehat", "\\overline", "\\mathcal"):
                if self.peek() == "{":
                    j = _close(self.t, self.i)
                    head += "{" + "".join(self.t[self.i + 1:j]) + "}"
                    self.i = j + 1
                else:
                    head += self.take()
            return self.call_or_symbol(head)
        raise _Fail(f"unsupported token {x!r}")

    def group(self):
        if self.peek() == "{":
            self.take("{")
            e = self.expr()
            self.take("}")
            return e
        return self.atom()

    def ep(self, head: str):
        if self.peek() == "_":  # E_{P^e}: a different law, keep as part of the key
            j0 = self.i
            self._scripts()
            sc = " ".join(self.t[j0:self.i])
        else:
            sc = ""
        if self.peek() == "(":
            j = _close(self.t, self.i)
            raw = " ".join([head] + ([sc] if sc else []) + self.t[self.i:j + 1])
            self.i = j + 1
            return sp.Symbol("EP<" + (definition_key(raw) or raw) + ">")
        return sp.Symbol(head + sc.replace(" ", ""))

    def call_or_symbol(self, head: str):
        head += self._scripts()
        if self.peek() == "(":
            j = _close(self.t, self.i)
            args = _split_top(self.t[self.i + 1:j])
            self.i = j + 1
            return sp.Symbol(head + "(" + ";".join(self._arg(a) for a in args) + ")")
        return sp.Symbol(head)

    def integral(self):
        self.take("\\int")
        while self.peek() in ("_", "^"):  # bounds are ignored: the measure names the domain
            self.take()
            if self.peek() == "{":
                self.i = _close(self.t, self.i) + 1
            else:
                self.take()
        # the bound variable: d<var> as the last factor or inside a measure (d var)
        j = self.i
        end = len(self.t)
        depth = 0
        for k in range(self.i, len(self.t)):
            x = self.t[k]
            if x in ("(", "{"):
                depth += 1
            elif x in (")", "}"):
                depth -= 1
                if depth < 0:
                    end = k
                    break
            elif depth == 0 and x in ("+", "-") and k > self.i:
                end = k
                break
        body = self.t[j:end]
        var = None
        for k, x in enumerate(body):
            if x == "d" and k + 1 < len(body) and re.fullmatch(r"[A-Za-z]|\\[A-Za-z]+", body[k + 1]) \
                    and (k == 0 or body[k - 1] in ("(", ",", ")", "}", "\\cdot")):
                var = [body[k + 1]]
                m = k + 2
                if m + 1 < len(body) and body[m] == "_":
                    if body[m + 1] == "{":
                        e = _close(body, m + 1)
                        var += body[m:e + 1]
                    else:
                        var += body[m:m + 2]
                m2 = k + 1 + len(var)
                while m2 < len(body) and body[m2] in ("'", "\u2032"):
                    var.append(body[m2])
                    m2 += 1
                if var:
                    break
        if var is None:
            raise _Fail("integral without a recognisable differential")
        star = ["\\xi"]
        out, k = [], 0
        while k < len(body):
            if tuple(body[k:k + len(var)]) == tuple(var):
                out.extend(star)
                k += len(var)
            else:
                out.append(body[k])
                k += 1
        sub = _P(out)
        e = sub.term()
        if sub.peek() is not None:
            raise _Fail("integrand")
        self.i = end
        return sp.Function("INT")(e)


def expr_form(text: str, exact=None, heads=None) -> Optional[sp.Expr]:
    """The SymPy normal form of a definition's right-hand side, or None if it is outside the grammar."""
    try:
        toks = toks_of(text)
        if exact or heads:
            toks = apply_renaming(toks, exact or {}, heads or {})
        if not toks:
            return None
        return _P(toks).parse()
    except (_Fail, RecursionError, ValueError, TypeError):
        return None


def forms_equal(a: Optional[sp.Expr], b: Optional[sp.Expr]) -> bool:
    if a is None or b is None:
        return False
    if a == b:
        return True
    try:
        return sp.cancel(sp.together(sp.expand(a - b))) == 0
    except Exception:  # noqa: BLE001
        return False
