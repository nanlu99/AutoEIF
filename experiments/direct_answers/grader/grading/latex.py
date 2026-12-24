"""Lossless LaTeX normalisation and re-parsing of quoted answer expressions.

The grader never *interprets* free text. It re-parses only LaTeX fragments that
a transcript quotes verbatim from an answer, after replacing every fragment the
transcript's symbol map names with an opaque placeholder. The result is then
compared with the transcript's own SymPy expression; agreement makes a
transcript (including a MODEL_ADVISORY one) mechanically checkable.

Normalisation rules (all lossless: they change typography, never mathematics).
Each rule has an id that is recorded in the parse log.

  N1  strip enclosing math delimiters  $ $$ \\( \\) \\[ \\]  and a trailing , . ;
  N2  drop delimiter-size commands  \\left \\right \\bigl \\bigr \\Bigl \\Bigr
      \\biggl \\biggr \\Biggl \\Biggr \\big \\Big \\bigg \\Bigg
  N3  drop spacing / style commands  \\, \\; \\: \\! \\quad \\qquad \\  ~
      \\displaystyle \\textstyle
  N4  grouping delimiters to parentheses  \\{ \\} \\lbrace \\rbrace [ ] \\lbrack
      \\rbrack  ->  ( )
  N5  \\dfrac \\tfrac -> \\frac
  N6  multiplication signs \\cdot \\times \\ast * -> \\cdot
  N7  single-token scripts braced:  x_1 -> x_{1},  x^2 -> x^{2}
  N8  font wrappers on what remains after placeholder substitution:
      \\mathrm{..} \\mathbf{..} \\mathsf{..} \\boldsymbol{..} \\bm{..}
      \\mathit{..} (non-placeholder) \\operatorname{..} -> contents
      (\\mathbb is NOT stripped: \\mathbb{1}/\\mathbb{E} are meaningful and must
      be named by the symbol map.)
  N9  a bare letter e left unmapped after substitution is Euler's number
      (e^{x} = exp(x)); a transcript that uses e for anything else must map it.
  N10 (v5) Unicode mathematics -> LaTeX: U+2212 minus; the dot / times / asterisk
      operators -> \\cdot; superscript / subscript digits and signs -> ^{..} / _{..};
      Greek letters -> \\name. Applied to the quote AND to every mapped fragment.
  N11 (v5) layout: an empty group {} is dropped; alignment marks & are dropped; a line
      break \\\\ (optionally followed by [2pt]) is dropped ONLY when it continues the
      expression, i.e. the token before it or after it is a binary operator (+ - \\cdot),
      or it ends the quote; any other line break is kept and the parse fails.
  N12 (v5) \\underbrace{X}_{label} and \\overbrace{X}^{label} -> X (the label is an
      annotation, never part of the expression).
  N13 (v5) a \\text{..} whose content is only punctuation is dropped.
  N17 (v5) a quote of the form LHS = RHS with exactly one top-level = and an LHS that
      contains no mapped fragment is read as its RHS (the quote is meant to be the RHS).
  A / (a division sign) followed by a juxtaposed factor without an explicit operator
  (a/b c) is AMBIGUOUS and is rejected by the fallback parser (v5).

Nothing is ever inserted: no missing term, factor, centring or assumption.

Parsing: SymPy's ``parse_latex(backend="lark")`` is the primary parser (it needs
the ``lark`` package, 1.x). Because that backend is fragile on
juxtaposition and multi-character names, every mapped fragment becomes a
parenthesised placeholder ``(\\mathit{zq<k>})``. If lark fails or returns an
unresolved parse tree, a small documented recursive-descent parser
(``_MiniParser``: numbers, placeholders, single letters, Greek commands,
+ - \\cdot /, juxtaposition, ^, \\frac, \\sqrt, \\exp, \\log, \\ln, parentheses)
is tried. Which parser succeeded is recorded. Failure of both is a
PARSER_LIMITATION, never evidence about the mathematics.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import sympy as sp

__all__ = ["ws_normalise", "quote_present", "normalise_latex", "tokenize",
           "reparse", "ReparseResult", "LARK_AVAILABLE", "NORMALISATION_RULES"]

try:  # pragma: no cover - environment probe
    import lark  # noqa: F401
    from sympy.parsing.latex import parse_latex as _parse_latex
    LARK_AVAILABLE = True
except Exception:  # noqa: BLE001
    LARK_AVAILABLE = False

NORMALISATION_RULES = {
    "N1": "strip enclosing math delimiters and trailing punctuation",
    "N2": "drop delimiter-size commands (\\left, \\right, \\bigl, ...)",
    "N3": "drop spacing/style commands (\\, \\; \\quad \\displaystyle ...)",
    "N4": "grouping delimiters \\{ \\} [ ] -> ( )",
    "N5": "\\dfrac, \\tfrac -> \\frac",
    "N6": "multiplication signs \\times \\ast * -> \\cdot",
    "N7": "brace single-token sub/superscripts",
    "N8": "strip font wrappers (\\mathrm, \\mathbf, \\mathsf, \\boldsymbol, \\bm, \\mathit, \\operatorname)",
    "N9": "unmapped bare e read as Euler's number",
    "N10": "Unicode mathematics (minus, dots, sub/superscript digits, Greek) -> LaTeX",
    "N11": "empty groups, alignment marks and continuation line breaks dropped",
    "N12": "\\underbrace/\\overbrace annotations dropped",
    "N13": "punctuation-only \\text{} dropped",
    "N17": "LHS = RHS quote read as its RHS",
}


# ------------------------------------------------------------------ quotes
def ws_normalise(s: str) -> str:
    """Collapse every whitespace run to one space and strip the ends."""
    return re.sub(r"\s+", " ", s or "").strip()


def quote_present(quote: str, raw: str) -> bool:
    """True iff ``quote`` occurs verbatim in ``raw`` up to whitespace runs."""
    q = ws_normalise(quote)
    return bool(q) and q in ws_normalise(raw)


# ------------------------------------------------------------ normalisation
_SIZE = r"\\(?:left|right|bigl|bigr|Bigl|Bigr|biggl|biggr|Biggl|Biggr|bigg|Bigg|big|Big|middle)(?![a-zA-Z])"
_SPACE = r"\\(?:,|;|:|!|quad(?![a-zA-Z])|qquad(?![a-zA-Z])|displaystyle(?![a-zA-Z])|textstyle(?![a-zA-Z])| )"


_UNI_OPS = {"\u2212": "-", "\u00b7": r"\cdot ", "\u22c5": r"\cdot ", "\u2219": r"\cdot ",
            "\u00d7": r"\cdot ", "\u2217": r"\cdot "}
_SUP = dict(zip("\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079\u207a\u207b",
                "0123456789+-"))
_SUB = dict(zip("\u2080\u2081\u2082\u2083\u2084\u2085\u2086\u2087\u2088\u2089\u208a\u208b",
                "0123456789+-"))
_GREEK_UNI = {
    "\u03b1": "alpha", "\u03b2": "beta", "\u03b3": "gamma", "\u03b4": "delta", "\u03b5": "varepsilon",
    "\u03f5": "epsilon", "\u03b6": "zeta", "\u03b7": "eta", "\u03b8": "theta", "\u03b9": "iota",
    "\u03ba": "kappa", "\u03bb": "lambda", "\u03bc": "mu", "\u03bd": "nu", "\u03be": "xi", "\u03c0": "pi",
    "\u03c1": "rho", "\u03c3": "sigma", "\u03c4": "tau", "\u03c5": "upsilon", "\u03c6": "phi",
    "\u03d5": "varphi", "\u03c7": "chi", "\u03c8": "psi", "\u03c9": "omega", "\u03d6": "varpi",
    "\u0393": "Gamma", "\u0394": "Delta", "\u0398": "Theta", "\u039b": "Lambda", "\u039e": "Xi",
    "\u03a0": "Pi", "\u03a3": "Sigma", "\u03a6": "Phi", "\u03a8": "Psi", "\u03a9": "Omega"}


def _unicode_math(t: str) -> str:
    """N10: Unicode mathematics to LaTeX (typography only)."""
    for k, v in _UNI_OPS.items():
        t = t.replace(k, v)
    t = re.sub("[" + "".join(_SUP) + "]+", lambda m: "^{" + "".join(_SUP[c] for c in m.group(0)) + "}", t)
    t = re.sub("[" + "".join(_SUB) + "]+", lambda m: "_{" + "".join(_SUB[c] for c in m.group(0)) + "}", t)
    return "".join((("\\" + _GREEK_UNI[c] + " ") if c in _GREEK_UNI else c) for c in t)


def _match_brace(t: str, i: int) -> int:
    """Index of the } closing the { at t[i] (or -1)."""
    depth = 0
    for j in range(i, len(t)):
        if t[j] == "{" and (j == 0 or t[j - 1] != "\\"):
            depth += 1
        elif t[j] == "}" and (j == 0 or t[j - 1] != "\\"):
            depth -= 1
            if depth == 0:
                return j
    return -1


def _drop_annotations(t: str) -> str:
    """N12: \\underbrace{X}_{label} / \\overbrace{X}^{label} -> X."""
    pat = re.compile(r"\\(under|over)brace\s*\{")
    while True:
        m = pat.search(t)
        if not m:
            return t
        o = m.end() - 1
        c = _match_brace(t, o)
        if c < 0:
            return t
        inner = t[o + 1:c]
        rest = t[c + 1:]
        lab = re.match(r"\s*[_^]\s*", rest)
        if lab:
            k = lab.end()
            if k < len(rest) and rest[k] == "{":
                e = _match_brace(rest, k)
                rest = rest[e + 1:] if e >= 0 else rest[k:]
            elif k < len(rest):
                rest = rest[k + 1:]
        t = t[:m.start()] + "(" + inner + ")" + rest


_BINOP = ("+", "-", "\\cdot")
_EDGE = r"(?:\s|~|\\[,;:! ]|\\q?quad(?![a-zA-Z])|\\(?:displaystyle|textstyle)(?![a-zA-Z]))"


def _edge(t: str, side: str) -> str:
    """Strip spacing commands and whitespace from the right (r) or left (l) end."""
    return re.sub(_EDGE + "+$", "", t) if side == "r" else re.sub("^" + _EDGE + "+", "", t)


def _line_breaks(t: str, log: List[str]) -> str:
    """N11: drop {} , & and continuation line breaks; keep every other line break."""
    t0 = t
    t = re.sub(r"\{\s*\}", " ", t)
    t = t.replace("&", " ")
    parts = re.split(r"\\\\(?:\s*\[[^\]]*\])?", t)  # \\ and \\[2pt]
    if len(parts) > 1:
        out = parts[0]
        for nxt in parts[1:]:
            a, b = _edge(out, "r"), _edge(nxt, "l")
            if not b.strip():  # trailing line break
                out = a
            elif a.endswith(_BINOP) or b.startswith(_BINOP):
                out = a + " " + b
            else:
                out = a + " \\\\ " + b  # ambiguous: keep, the parser will reject
        t = out
    if t != t0:
        log.append("N11")
    return t


def normalise_latex(s: str, log: Optional[List[str]] = None) -> str:
    """Apply rules N1-N7 and N10-N13 (N8 is applied after placeholder substitution)."""
    log = log if log is not None else []

    def sub(rule, pat, rep, txt):
        new = re.sub(pat, rep, txt)
        if new != txt and rule not in log:
            log.append(rule)
        return new

    t = s.strip()
    t0 = t
    t = re.sub(r"^\$\$|\$\$$", "", t).strip()
    t = re.sub(r"^\$|\$$", "", t).strip()
    t = re.sub(r"^\\\(|\\\)$|^\\\[|\\\]$", "", t).strip()
    t = re.sub(r"[,.;]\s*$", "", t).strip()
    if t != t0:
        log.append("N1")
    t1 = _unicode_math(t)
    if t1 != t and "N10" not in log:
        log.append("N10")
    t = t1
    t1 = _drop_annotations(t)
    if t1 != t:
        log.append("N12")
    t = t1
    t1 = re.sub(r"\\text\s*\{\s*[.,;:]*\s*\}", " ", t)
    if t1 != t:
        log.append("N13")
    t = t1
    t = _line_breaks(t, log)
    t = re.sub(r"[,.;]\s*$", "", t.strip()).strip()
    t = sub("N2", _SIZE, " ", t)
    t = sub("N3", _SPACE, " ", t)
    t = sub("N3", r"~", " ", t)
    t = sub("N4", r"\\\{|\\lbrace(?![a-zA-Z])|\\lbrack(?![a-zA-Z])|\[", "(", t)
    t = sub("N4", r"\\\}|\\rbrace(?![a-zA-Z])|\\rbrack(?![a-zA-Z])|\]", ")", t)
    t = sub("N5", r"\\[dt]frac(?![a-zA-Z])", r"\\frac", t)
    t = sub("N6", r"\\times(?![a-zA-Z])|\\ast(?![a-zA-Z])|\*", r"\\cdot ", t)
    t = sub("N7", r"([_^])\s*([A-Za-z0-9])", r"\1{\2}", t)
    t = sub("N7", r"([_^])\s*(\\[A-Za-z]+)", r"\1{\2}", t)
    return re.sub(r"\s+", " ", t).strip()


_TOKEN = re.compile(r"\\[A-Za-z]+|\\.|[0-9]+(?:\.[0-9]+)?|\S")


def tokenize(s: str) -> List[str]:
    return _TOKEN.findall(s)


def _strip_fonts(tokens: List[str]) -> List[str]:
    """N8: drop font-wrapper commands together with their braces."""
    out: List[str] = []
    i = 0
    wrappers = {"\\mathrm", "\\mathbf", "\\mathsf", "\\boldsymbol", "\\bm", "\\mathit",
                "\\operatorname", "\\text", "\\textrm", "\\mathnormal"}
    pending_close: List[int] = []  # depth markers of braces to drop
    depth = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in wrappers and i + 1 < len(tokens) and tokens[i + 1] == "{":
            # placeholder \mathit{zq..} is kept intact
            if tok == "\\mathit" and i + 2 < len(tokens) and tokens[i + 2].startswith("zq"):
                out.extend(tokens[i:i + 4])
                i += 4
                continue
            depth += 1
            pending_close.append(depth)
            i += 2
            continue
        if tok == "{":
            depth += 1
            out.append(tok)
        elif tok == "}":
            if pending_close and pending_close[-1] == depth:
                pending_close.pop()
            else:
                out.append(tok)
            depth -= 1
        else:
            out.append(tok)
        i += 1
    return out


def _placeholder(k: int) -> str:
    letters = "abcdefghijklmnopqrstuvwxyz"
    a, b = divmod(k, 26)
    return "zq" + letters[a % 26] + letters[b]


def _replace_fragments(tokens: List[str], frags: Sequence[Tuple[List[str], str]]) -> Tuple[List[str], List[str]]:
    """Replace token subsequences (longest first) by placeholder groups."""
    used: List[str] = []
    order = sorted(range(len(frags)), key=lambda i: -len(frags[i][0]))
    out = list(tokens)
    for i in order:
        ftoks, name = frags[i]
        if not ftoks:
            continue
        j = 0
        res: List[str] = []
        hit = False
        while j < len(out):
            if out[j:j + len(ftoks)] == ftoks:
                res.extend(["(", "\\mathit", "{", name, "}", ")"])
                j += len(ftoks)
                hit = True
            else:
                res.append(out[j])
                j += 1
        out = res
        if hit:
            used.append(name)
    return out, used


# ------------------------------------------------------------ mini parser
_GREEK = {"alpha", "beta", "gamma", "delta", "epsilon", "varepsilon", "zeta", "eta", "theta",
          "vartheta", "iota", "kappa", "lambda", "mu", "nu", "xi", "pi", "varpi", "rho", "sigma",
          "tau", "upsilon", "phi", "varphi", "chi", "psi", "omega", "Gamma", "Delta", "Theta",
          "Lambda", "Xi", "Pi", "Sigma", "Upsilon", "Phi", "Psi", "Omega"}


class _ParseError(Exception):
    pass


class _MiniParser:
    """expr := term (('+'|'-') term)* ; term := unary (('\\cdot'|'/'|juxt) unary)* ;
    unary := ('-'|'+') unary | power ; power := atom ('^' group)? ;
    atom := number | placeholder | letter[_group] | \\greek[_group] | '(' expr ')'
          | '{' expr '}' | \\frac group group | \\sqrt group | \\exp atom | \\log atom
    """

    def __init__(self, tokens: List[str]):
        self.t = [x for x in tokens if x.strip()]
        self.i = 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def take(self, expect=None):
        tok = self.peek()
        if tok is None or (expect is not None and tok != expect):
            raise _ParseError(f"expected {expect!r} got {tok!r} at {self.i}")
        self.i += 1
        return tok

    def parse(self):
        e = self.expr()
        if self.peek() is not None:
            raise _ParseError(f"trailing token {self.peek()!r}")
        return e

    def expr(self):
        e = self.term()
        while self.peek() in ("+", "-"):
            op = self.take()
            r = self.term()
            e = e + r if op == "+" else e - r
        return e

    def _starts_atom(self, tok):
        if tok is None:
            return False
        if tok in ("(", "{") or re.fullmatch(r"[0-9.]+|[A-Za-z]", tok):
            return True
        return tok.startswith("\\") and tok[1:] in (_GREEK | {"frac", "sqrt", "exp", "log", "ln", "mathit"})

    def term(self):
        e = self.unary()
        while True:
            tok = self.peek()
            if tok == "\\cdot":
                self.take()
                e = e * self.unary()
            elif tok == "/":
                self.take()
                e = e / self.unary()
            elif self._starts_atom(tok):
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

    def group(self):
        if self.peek() == "{":
            self.take("{")
            e = self.expr()
            self.take("}")
            return e
        return self.atom()

    def power(self):
        base = self.atom()
        if self.peek() == "^":
            self.take()
            ex = self.group()
            return base ** ex
        return base

    def _subscript_name(self, base: str) -> str:
        if self.peek() == "_":
            self.take()
            if self.peek() == "{":
                self.take("{")
                parts = []
                while self.peek() != "}":
                    parts.append(self.take())
                self.take("}")
                return f"{base}_{{{''.join(parts)}}}"
            return f"{base}_{{{self.take()}}}"
        return base

    def atom(self):
        tok = self.peek()
        if tok is None:
            raise _ParseError("unexpected end")
        if tok == "(":
            self.take()
            e = self.expr()
            self.take(")")
            return e
        if tok == "{":
            return self.group()
        if re.fullmatch(r"[0-9]+", tok):
            self.take()
            return sp.Integer(tok)
        if re.fullmatch(r"[0-9]+\.[0-9]+", tok):
            self.take()
            return sp.Rational(tok)
        if tok == "\\mathit":
            self.take()
            self.take("{")
            parts = []
            while self.peek() not in ("}", None):
                parts.append(self.take())
            self.take("}")
            return sp.Symbol("".join(parts))
        if tok == "\\frac":
            self.take()
            a = self.group()
            b = self.group()
            return a / b
        if tok == "\\sqrt":
            self.take()
            return sp.sqrt(self.group())
        if tok == "\\exp":
            self.take()
            return sp.exp(self.power())
        if tok in ("\\log", "\\ln"):
            self.take()
            return sp.log(self.power())
        if re.fullmatch(r"[A-Za-z]", tok):
            self.take()
            return sp.Symbol(self._subscript_name(tok))
        if tok.startswith("\\") and tok[1:] in _GREEK:
            self.take()
            return sp.Symbol(self._subscript_name(tok[1:]))
        raise _ParseError(f"unsupported token {tok!r}")


# ------------------------------------------------------- v5 structural guards
_ATOM_START = re.compile(r"[A-Za-z]|[0-9.]+")


def _atom_start(tok: Optional[str]) -> bool:
    if tok is None:
        return False
    if tok in ("(", "{") or _ATOM_START.fullmatch(tok):
        return True
    return tok.startswith("\\") and tok[1:] in (_GREEK | {"frac", "sqrt", "exp", "log", "ln", "mathit"})


def _skip_group(t: List[str], i: int) -> int:
    """Index just after the group starting at t[i] (a ( or { group); i if none."""
    pairs = {"(": ")", "{": "}"}
    if i >= len(t) or t[i] not in pairs:
        return i
    depth = 0
    for j in range(i, len(t)):
        if t[j] in ("(", "{"):
            depth += 1
        elif t[j] in (")", "}"):
            depth -= 1
            if depth == 0:
                return j + 1
    return len(t)


def _operand_end(t: List[str], i: int) -> int:
    """Index just after the single operand (with scripts) starting at t[i]."""
    if i >= len(t):
        return i
    tok = t[i]
    if tok in ("(", "{"):
        j = _skip_group(t, i)
    elif tok == "\\frac":
        j = _skip_group(t, _skip_group(t, i + 1))
    elif tok in ("\\sqrt", "\\mathit"):
        j = _skip_group(t, i + 1)
    elif tok in ("\\exp", "\\log", "\\ln"):
        return _operand_end(t, i + 1)
    else:
        j = i + 1
    while j < len(t) and t[j] in ("_", "^"):
        j = _skip_group(t, j + 1) if j + 1 < len(t) and t[j + 1] == "{" else j + 2
    return j


def ambiguity(tokens: List[str]) -> Optional[str]:
    """N-guard (v5): a division sign whose divisor is followed by a juxtaposed factor with no
    explicit operator (a/b c) can be read as (a/b)c or a/(bc); such a quote is rejected."""
    for i, tok in enumerate(tokens):
        if tok == "/":
            j = _operand_end(tokens, i + 1)
            if j < len(tokens) and _atom_start(tokens[j]):
                return f"ambiguous: factor juxtaposed after the divisor of '/' at token {i}"
    return None


def _drop_lhs(tokens: List[str], rules: List[str]) -> List[str]:
    """N17: LHS = RHS with one top-level '=' and an unmapped LHS -> RHS."""
    depth, eq = 0, []
    for i, tok in enumerate(tokens):
        if tok in ("(", "{"):
            depth += 1
        elif tok in (")", "}"):
            depth -= 1
        elif tok == "=" and depth == 0:
            eq.append(i)
    if len(eq) != 1:
        return tokens
    lhs = tokens[:eq[0]]
    if any(t.startswith("zq") for t in lhs):
        return tokens
    if "N17" not in rules:
        rules.append("N17")
    return tokens[eq[0] + 1:]


# ------------------------------------------------------------------ reparse
@dataclass
class ReparseResult:
    ok: bool
    expr: Optional[sp.Expr] = None
    parser: Optional[str] = None
    normalised: str = ""
    rules: List[str] = field(default_factory=list)
    error: str = ""
    unmapped: List[str] = field(default_factory=list)


def _lark_parse(s: str):
    if not LARK_AVAILABLE:
        raise _ParseError("lark unavailable")
    e = _parse_latex(s, backend="lark")
    if not isinstance(e, sp.Basic):
        raise _ParseError(f"lark returned {type(e).__name__} (ambiguous parse)")
    return e


def reparse(latex_quote: str, symbol_map: Sequence[Tuple[str, sp.Expr]],
            implicit: Mapping[str, sp.Expr]) -> ReparseResult:
    """Re-parse a verbatim LaTeX quote under a symbol map.

    ``symbol_map``: (answer LaTeX fragment, canonical SymPy expression) pairs.
    ``implicit``: plain symbol names allowed to map to themselves (observed
    variables whose canonical name is the same letter).
    """
    rules: List[str] = []
    norm = normalise_latex(latex_quote, rules)
    toks = tokenize(norm)
    frags = []
    targets: Dict[str, sp.Expr] = {}
    for k, (frag, canon) in enumerate(symbol_map):
        ftoks = tokenize(normalise_latex(frag))
        name = _placeholder(k)
        frags.append((ftoks, name))
        targets[name] = canon
    toks, _used = _replace_fragments(toks, frags)
    toks = _strip_fonts(toks)
    toks = _drop_lhs(toks, rules)
    text = " ".join(toks)
    amb = ambiguity(toks)
    if amb:
        return ReparseResult(False, None, None, text, rules, amb)
    if "N8" not in rules and any(w in norm for w in ("\\mathrm", "\\mathbf", "\\mathsf", "\\boldsymbol", "\\operatorname")):
        rules.append("N8")
    errors = []
    parsed = None
    used_parser = None
    for name, fn in (("lark", _lark_parse), ("mini", lambda s: _MiniParser(tokenize(s)).parse())):
        try:
            parsed = fn(text)
            used_parser = name
            break
        except Exception as ex:  # noqa: BLE001 - any parser failure is a parse failure
            errors.append(f"{name}: {type(ex).__name__}: {str(ex)[:160]}")
    if parsed is not None and (not isinstance(parsed, sp.Expr)
                               or parsed.has(sp.Integral, sp.Sum, sp.Product, sp.Derivative, sp.Limit)):
        # v5: a relation (a = b) or an unevaluated integral / sum / derivative is not an expression
        # this grader reads back
        errors.append(f"{used_parser}: not a plain expression ({type(parsed).__name__})")
        parsed = None
    if parsed is None:
        return ReparseResult(False, None, None, text, rules, " | ".join(errors))
    sub = {}
    unmapped = []
    for s in parsed.free_symbols:
        if s.name in targets:
            sub[s] = targets[s.name]
        elif s.name in implicit:
            sub[s] = implicit[s.name]
        elif s.name == "e":  # N9: a bare, unmapped e is Euler's number (e^{x} = exp(x))
            sub[s] = sp.E
            if "N9" not in rules:
                rules.append("N9")
        else:
            unmapped.append(s.name)
    if unmapped:
        return ReparseResult(False, None, used_parser, text, rules,
                             f"unmapped symbols after parse: {sorted(unmapped)}", sorted(unmapped))
    try:
        done = parsed.xreplace(sub)
    except Exception as ex:  # noqa: BLE001 - an unresolved parse tree is a parse failure
        return ReparseResult(False, None, used_parser, text, rules, f"{used_parser}: unresolved parse tree: {ex}")
    return ReparseResult(True, done, used_parser, text, rules)
