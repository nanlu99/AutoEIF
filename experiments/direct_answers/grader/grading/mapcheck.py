"""Mechanical confirmation of symbol-map entries.

A transcript (``TRANSCRIPT.md``) maps each answer fragment F to a canonical atom. The re-parse
check shows that the transcript's SymPy expression is a faithful reading of the quoted LaTeX
GIVEN the map. What it cannot show is that the map itself is right: that the answer's
``\\mu(X,A)`` really is the canonical regression ``E[Y | X, A]``.

The transcript's claim "F means atom A" is treated only as a hypothesis, and tested against
text the grader reads itself. Nothing the transcriber chose as ``definition_quote`` is trusted;
the definitions are re-extracted from the raw answer (and from the frozen packet) here.

Rules (each verified entry records which one applied):

  G4_DEFINITION   the fragment, or the quoted definition, matches an atom definition form.
  G4_NOTATION     an observed variable / constant spelled as in the packet.
  A_PACKET_DEF    (a) F is a symbol the FROZEN PACKET itself defines (``y(x) = E_F[Y | R=1, X=x]``,
                  ``Q_1(a, h_1) = ...``) and the packet's definition, instantiated at F's
                  arguments, equals the atom's definition form; or F spells the packet's own
                  definition of the target.
  A_OBSERVED_VALUE  (a) the lower-case value of an observed variable (``y`` for ``Y``), which the
                  packets use for the value of the variable, provided the answer does not itself
                  define that letter as something else.
  A_INDICATOR     (a) an indicator ``1{V = c}`` of a packet variable with finite support whose
                  canonical expression takes the value 1 at V = c and 0 at every other support
                  point (checked exactly on the support).
  B_ANSWER_DEF    (b) F is defined by the ANSWER's own text (``\\mu_x(Z) = E_P[Y | X = x, Z]``);
                  the definition is found in the raw answer by this module, its left-hand side
                  must match F (index letters bind to numerals only, argument letters bind to
                  the arguments of F), every matching definition must give the same result, and
                  its right-hand side, instantiated at F's arguments, must equal an atom
                  definition form. An alias chain (``g = \\varpi``) is followed to a definition.

Anything that does not verify stays unverified, i.e. goes to the review queue. Equality under a
mapping supplied only by the advisory transcriber is never accepted by itself.
"""
from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import sympy as sp

from .definitions import definition_key
from .exprkey import apply_renaming, call_heads, expr_form, forms_equal, toks_of
from .latex import normalise_latex, tokenize
from .refs._base import KNOWN, NUISANCE, OBSERVED, TARGET, CaseRef

__all__ = ["Definition", "extract_definitions", "lhs_match", "instantiate", "verify_fragment",
           "indicator_rule", "RULES_G5"]

RULES_G5 = ("A_PACKET_DEF", "A_OBSERVED_VALUE", "A_INDICATOR", "B_ANSWER_DEF")

Definition = Tuple[str, str, str]  # (lhs_text, rhs_text, source)


# ------------------------------------------------------------------ extraction
_MATH_SPANS = [
    re.compile(r"\$\$(.+?)\$\$", re.S), re.compile(r"(?<!\$)\$(?!\$)(.+?)(?<!\$)\$(?!\$)", re.S),
    re.compile(r"\\\((.+?)\\\)", re.S), re.compile(r"\\\[(.+?)\\\]", re.S),
    re.compile(r"\\begin\{(?:align|aligned|equation|gather|eqnarray|split|multline)\*?\}(.+?)"
               r"\\end\{(?:align|aligned|equation|gather|eqnarray|split|multline)\*?\}", re.S),
]
_LHS = re.compile(
    r"((?:\\(?:mathcal|mathbf|mathrm|bar|tilde|hat|widetilde|widehat|overline|boldsymbol)\s*"
    r"(?:\{[^{}]*\}|[A-Za-z]|\\[A-Za-z]+)|\\[A-Za-z]+|[A-Za-z\u0370-\u03ff\u1d00-\u1dbf])"
    r"(?:\s*[_^]\s*(?:\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}|\\[A-Za-z]+|[A-Za-z0-9*]))*"
    r"(?:\s*\((?:[^()]|\([^()]*\))*\))?)\s*$")
_SIGNS = (":=", "\\coloneqq", "\\equiv", "\\triangleq", "=")
_STOP_REL = ("\\geq", "\\leq", "\\ge", "\\le", "\\in", "\\to", "\\approx", "\u2265", "\u2264", ">", "<")


def _depth0_positions(seg: str, tokens: Sequence[str]) -> List[int]:
    out, depth, i = [], 0, 0
    while i < len(seg):
        ch = seg[i]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif depth == 0:
            for t in tokens:
                if seg.startswith(t, i) and not (t[-1:].isalpha() and t[:1] == "\\"
                                                 and seg[i + len(t):i + len(t) + 1].isalpha()):
                    out.append(i)
                    break
        i += 1
    return out


def _split_depth0(seg: str, seps: Sequence[str]) -> List[str]:
    pieces, depth, cur, i = [], 0, "", 0
    while i < len(seg):
        ch = seg[i]
        hit = None
        if depth == 0:
            for sp_ in seps:
                if seg.startswith(sp_, i) and not (sp_ in (",", ";") and i > 0 and seg[i - 1] == "\\"):
                    hit = sp_
                    break
        if hit:
            pieces.append(cur)
            cur = ""
            i += len(hit)
            continue
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        cur += ch
        i += 1
    pieces.append(cur)
    return pieces


def _definitions_in_piece(piece: str, source: str) -> List[Definition]:
    piece = piece.replace("&", " ").strip()
    if not piece:
        return []
    for sign in _SIGNS:
        pos = [i for i in _depth0_positions(piece, (sign,))
               if not (sign == "=" and (piece[max(0, i - 1):i] in (":", "<", ">", "!", "=")
                                        or piece[i + 1:i + 2] == "="))]
        if pos:
            break
    else:
        return []
    i = pos[0]
    lhs_text = piece[:i]
    rest = piece[i + len(sign):]
    # right-hand side: up to the next definiens sign / relation at depth 0 (a chain's later
    # members are assertions, not the definition)
    cut = len(rest)
    for t in _SIGNS + _STOP_REL:
        for j in _depth0_positions(rest, (t,)):
            if t == "=" and (rest[max(0, j - 1):j] in (":", "<", ">", "!") or rest[j + 1:j + 2] == "="):
                continue
            cut = min(cut, j)
            break
    rhs_text = rest[:cut].strip()
    m = _LHS.search(lhs_text.rstrip())
    if not m or not rhs_text:
        return []
    return [(m.group(1).strip(), rhs_text, source)]


def extract_definitions(text: str, source: str) -> List[Definition]:
    """Definitions ``LHS = RHS`` (first definiens only) found in the text, math spans and prose."""
    segs: List[str] = []
    rest = text or ""
    for rx in _MATH_SPANS:
        for m in rx.finditer(rest):
            segs.append(m.group(m.lastindex or 0))
        rest = rx.sub(" \n ", rest)
    segs.extend(rest.splitlines())
    out: List[Definition] = []
    for seg in segs:
        for p in _split_depth0(seg, [",", ";", "\\\\", "\\quad", "\\qquad", "\\;", ". ", " and ", " where ",
                                     " with "]):
            out.extend(_definitions_in_piece(p, source))
    return out


# ------------------------------------------------------------------ unification
_LAW_SUB = {"P", "F"}


def _toks(s: str) -> List[str]:
    """Normalised tokens with the data law's own subscript (P, F) dropped."""
    t = tokenize(normalise_latex(s))
    out: List[str] = []
    i = 0
    while i < len(t):
        if t[i] == "_" and i + 2 < len(t) and t[i + 1] == "{" and t[i + 2] in _LAW_SUB and i + 3 < len(t) \
                and t[i + 3] == "}":
            i += 4
            continue
        if t[i] == "_" and i + 1 < len(t) and t[i + 1] in _LAW_SUB:
            i += 2
            continue
        out.append(t[i])
        i += 1
    # inside a subscript group a data-law member is dropped:  _{a , P} -> _{a}
    s2 = " ".join(out)
    s2 = re.sub(r",\s*[PF]\s*\}", " }", s2)
    s2 = re.sub(r"\{\s*[PF]\s*,", "{", s2)
    return s2.split()


def _group(tokens: Sequence[str], i: int) -> int:
    """Index after the bracket group opening at tokens[i]."""
    depth = 0
    for j in range(i, len(tokens)):
        if tokens[j] in ("(", "{"):
            depth += 1
        elif tokens[j] in (")", "}"):
            depth -= 1
            if depth == 0:
                return j + 1
    return len(tokens)


def _split_args(tokens: Sequence[str]) -> List[List[str]]:
    """Top-level comma split of the inside of an argument list."""
    args, cur, depth = [], [], 0
    for t in tokens:
        if t in ("(", "{"):
            depth += 1
        elif t in (")", "}"):
            depth -= 1
        if t == "," and depth == 0:
            args.append(cur)
            cur = []
        else:
            cur.append(t)
    args.append(cur)
    return args


def _var_like(arg: Sequence[str]) -> bool:
    """A generic variable: one letter, optionally with a subscript (s, a, h_1, z_{k})."""
    if not arg or not re.fullmatch(r"[A-Za-z]|\\[A-Za-z]+", arg[0]):
        return False
    if len(arg) == 1:
        return arg[0] not in ("\\mathit",) and not arg[0].startswith("zq")
    return arg[1] == "_" and len(arg) in (3, 5) and (len(arg) == 3 or (arg[2] == "{" and arg[4] == "}"))


def _same_ignoring_case_pair(lo: Sequence[str], up: Sequence[str]) -> bool:
    return len(lo) == len(up) and all(a == b or (len(a) == 1 and len(b) == 1 and a.islower() and a.upper() == b)
                                      for a, b in zip(lo, up))


def lhs_match(lhs: str, frag: str) -> Optional[Dict[Tuple[str, ...], List[str]]]:
    """Unify a definition's left-hand side with a fragment. Returns bindings of the definition's
    variables (a variable is a lower-case letter, optionally subscripted, in an ARGUMENT position;
    an index letter in a script binds to a numeral only) or None."""
    L, T = _toks(lhs), _toks(frag)
    if not L or not T:
        return None
    # split off the argument list (the last top-level ( ... ) group, if the fragment ends with it)
    def split(tokens):
        for i, t in enumerate(tokens):
            if t == "(" and i > 0:
                j = _group(tokens, i)
                if j == len(tokens):
                    return list(tokens[:i]), _split_args(tokens[i + 1:j - 1])
                return list(tokens), None
        return list(tokens), None
    lh, la = split(L)
    th, ta = split(T)
    if (la is None) != (ta is None):
        return None
    bind: Dict[Tuple[str, ...], List[str]] = {}
    # head with scripts: tokens equal, except an index letter may bind to a numeral
    if len(lh) != len(th) or not lh or lh[0] != th[0]:
        return None
    for k in range(1, len(lh)):
        a, b = lh[k], th[k]
        if a == b:
            continue
        if re.fullmatch(r"[a-z]", a) and re.fullmatch(r"[0-9]+", b) and lh[k - 1] in ("{", "_", ","):
            key = (a,)
            if key in bind and bind[key] != [b]:
                return None
            bind[key] = [b]
            continue
        return None
    if la is None:
        return bind
    if len(la) != len(ta):
        return None
    for x, y in zip(la, ta):
        if x == y:
            continue
        if _var_like(x):
            key = tuple(x)
            if key in bind and bind[key] != y:
                return None
            bind[key] = list(y)
        elif _same_ignoring_case_pair(x, y):
            continue
        else:
            return None
    return bind


def instantiate(rhs: str, bind: Dict[Tuple[str, ...], List[str]]) -> str:
    """Replace the definition's variables in the right-hand side by the fragment's arguments."""
    toks = _toks(rhs)
    if not bind:
        return " ".join(toks)
    keys = sorted(bind, key=lambda k: -len(k))
    out: List[str] = []
    i = 0
    while i < len(toks):
        for k in keys:
            if tuple(toks[i:i + len(k)]) == k and (len(k) > 1 or True):
                # a variable is a whole token run: do not match inside a longer name
                val = bind[k]
                out.extend(val if len(val) == 1 else ["("] + list(val) + [")"])
                i += len(k)
                break
        else:
            out.append(toks[i])
            i += 1
    return " ".join(out)


# ------------------------------------------------------------------ verification
def _forms_keys(forms: Iterable[str]) -> set:
    ks = {definition_key(f) for f in forms}
    ks.discard(None)
    return ks


def _packet_target_forms(packet_defs: List[Definition], case: CaseRef) -> List[str]:
    """RHS of the packet's definition of the target (psi(P) = ..., Psi(P) = ...)."""
    heads = {definition_key(x) for x in (r"\Psi", r"\psi", r"\theta", r"\tau", r"\rho", r"\Phi")}
    heads |= {definition_key(a.latex) for a in case.atoms if a.kind == TARGET}
    heads |= {definition_key(a.alt_latex) for a in case.atoms if a.kind == TARGET and a.alt_latex}
    out = []
    for lhs, rhs, _src in packet_defs:
        k = definition_key(re.sub(r"\([^()]*\)$", "", lhs.strip()))
        if k in heads or definition_key(lhs) in heads:
            out.append(rhs)
    return out


def build_renaming(verified: List[Tuple[str, sp.Expr]], case: CaseRef):
    """From the entries already verified: the answer's fragment -> the atom's own spelling (exact), the
    answer's call head -> the atom's call head (same arity), and the set of GROUNDED heads (the heads of
    verified symbols, in the answer's and in the atom's spelling). This lets a definition that uses the
    answer's own names (q for Q, m for mu) be compared with the atom's forms, which use the atoms' names."""
    exact, heads, grounded = {}, {}, set()
    for frag, canon in verified:
        syms = list(canon.free_symbols)
        if not (len(syms) == 1 and canon == syms[0]):
            continue
        atom = case.atom(syms[0].name)
        if atom.kind not in (NUISANCE, KNOWN) or not atom.latex:
            continue
        ft, at = toks_of(frag), toks_of(atom.latex)
        if ft and at and ft != at:
            exact[tuple(ft)] = at
        fh = [(h, a) for h, a, i in call_heads(ft)]
        ah = [(h, a) for h, a, i in call_heads(at)]
        grounded.update(h for h, _a in fh)
        grounded.update(h for h, _a in ah)
        if fh and ah and fh[-1][1] == ah[-1][1] and fh[-1][0] != ah[-1][0]:
            heads[(fh[-1][0], fh[-1][1])] = ah[-1][0]
    return exact, heads, grounded


_PACKET_HEADS: Dict[str, set] = {}


def packet_heads(packet_defs_text: str) -> set:
    """Call heads that occur in the frozen packet's mathematics (symbols the packet itself fixes)."""
    if packet_defs_text not in _PACKET_HEADS:
        heads = set()
        spans: List[str] = []
        for rx in _MATH_SPANS:
            spans += [m.group(m.lastindex or 0) for m in rx.finditer(packet_defs_text)]
        for sp_ in spans:
            heads.update(h for h, _a, _i in call_heads(toks_of(sp_)))
        _PACKET_HEADS[packet_defs_text] = heads
    return _PACKET_HEADS[packet_defs_text]


_EP_HEADS = {("E",), ("P",), ("\\Pr",), ("\\mathbb",)}


def ungrounded(tokens: List[str], ground: set) -> List[Tuple[str, ...]]:
    """Call heads in the tokens that are neither E/P wrappers nor grounded."""
    out = []
    for h, _a, _i in call_heads(tokens):
        if h in _EP_HEADS or h in ground or h in (("d",),):
            continue
        out.append(h)
    return out


def _bare_value(inst: str) -> bool:
    """A right-hand side that is a single number or symbol is a value assignment (``\\pi(Z) = c``), not a
    definition of a function."""
    return len(toks_of(inst)) == 1


def verify_fragment(frag: str, atom, case: CaseRef, answer_defs: List[Definition],
                    packet_defs: List[Definition], depth: int = 0, exact=None, heads=None,
                    ground: Optional[set] = None) -> Optional[Tuple[str, str]]:
    """(rule, evidence) if the answer's / packet's own definitions show that frag means ``atom``."""
    if depth > 3:
        return None
    exact, heads = exact or {}, heads or {}
    forms = list(atom.def_forms)
    if atom.kind == TARGET:
        forms += _packet_target_forms(packet_defs, case)
    keys = _forms_keys(forms)
    if not keys:
        return None
    form_exprs = [expr_form(f) for f in forms]
    results: List[Tuple[str, str, str]] = []
    renamed = False
    for defs in (packet_defs, answer_defs):
        for lhs, rhs, src in defs:
            bind = lhs_match(lhs, frag)
            if bind is None:
                continue
            inst = instantiate(rhs, bind)
            inst_r = " ".join(apply_renaming(toks_of(inst), exact, heads)) if (exact or heads) else inst
            # every function symbol the definition uses must itself be fixed: by the packet, or by an
            # already verified entry (otherwise `g` in the definition is just a name that happens to
            # coincide with the atom's)
            if ground is not None and ungrounded(toks_of(inst_r), ground):
                results.append((src, "NO", f"{lhs} = {rhs}  ->  uses unfixed symbols "
                                           f"{[''.join(h) for h in ungrounded(toks_of(inst_r), ground)]}"))
                continue
            ok = definition_key(inst) in keys
            if not ok and inst_r != inst:
                ok = renamed = definition_key(inst_r) in keys
            if not ok:
                e = expr_form(inst, exact, heads)
                ok = e is not None and any(forms_equal(e, fe) for fe in form_exprs)
                renamed = renamed or (ok and bool(exact or heads))
            if not ok:
                # alias: the definiens is itself a symbol that the same texts define
                rest = re.sub(r"\s+", " ", inst).strip()
                if _LHS.fullmatch(rest.replace(" ", "")) is not None and rest != frag and not _bare_value(inst):
                    sub = verify_fragment(rest, atom, case, answer_defs, packet_defs, depth + 1, exact, heads, ground)
                    if sub:
                        ok = True
            if not ok and _bare_value(inst):
                continue  # `\pi(Z) = c` (a hypothesis or a value), not a definition
            results.append((src, "OK" if ok else "NO", f"{lhs} = {rhs}  ->  {inst}"))
    if not results or any(r[1] != "OK" for r in results):
        return None
    srcs = {r[0] for r in results}
    rule = "B_ANSWER_DEF" if "answer" in srcs else "A_PACKET_DEF"
    return rule, ("[via verified symbols] " if renamed else "") + "; ".join(r[2] for r in results)[:300]


def indicator_rule(frag: str, canon: sp.Expr, case: CaseRef) -> Optional[str]:
    """A_INDICATOR: ``1{V = c}`` of a packet variable with finite support and a canonical
    expression equal to the indicator on every support point."""
    key = definition_key(frag)
    m = re.fullmatch(r"IND\(([^<>=!]+)=(-?[0-9]+)\)", key or "")
    if not m:
        return None
    var_key, c = m.group(1), sp.Integer(m.group(2))
    for a in case.atoms:
        if a.kind != OBSERVED or a.support is None:
            continue
        if var_key not in {definition_key(a.latex), definition_key(a.name)}:
            continue
        if canon.free_symbols - {a.symbol}:
            return None
        if all(sp.simplify(canon.subs(a.symbol, v) - (1 if sp.Integer(v) == c else 0)) == 0 for v in a.support):
            return f"1{{{a.name}={c}}} equals the canonical expression on the support {list(a.support)}"
    return None
