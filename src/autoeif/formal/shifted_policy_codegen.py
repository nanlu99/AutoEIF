"""Lean text for the continuous shifted-policy route.

``θ = E[m(A + δ, L)] = ∫∫ m(a, l) f(a − δ, l) da dν(l)`` for a CONTINUOUS treatment on
the whole real line, a covariate with dominating measure ``ν`` (counting measure
for a discrete one) and the translation ``d(a, l) = a + δ`` (Jacobian one). The
analytic core is ``lean/proofs/ShiftedPolicyMean.lean``, inlined: the
translation identity, the ratio bound from domination, the weighted residual,
the DERIVED L² of the shifted regression, centring iff the constant is θ,
representation, and the StatLean adapter.

Three bound objects:

* ``hRepr`` -- rendered from :func:`representer_for` (the ESTIMAND):
  ``f(A − δ, L) f(A, L)⁻¹ (Y − m(A, L)) + m(A + δ, L)``; proved pointwise equal to
  the prelude's ``hRepr`` (no positivity needed: both divide by the same
  ``f(A, L)``);
* ``deriv`` -- ``⟪hRepr, ·⟫``, pinned outside the artifact;
* ``candidate.raw`` -- the IR the derivation produced (the printed single
  fraction over ``f(A, L)``); bound to the prelude's ``candidateRaw`` at the
  prelude's ``target`` ALMOST SURELY, through ``ShiftLaw.ae_density_pos`` -- and only
  almost surely: on the null set ``{f(A, L) = 0}`` Lean's ``x / 0 = 0`` makes the two
  differ. The coefficient of the field identity ``f · f⁻¹ = 1`` the binding needs is
  computed here by polynomial division -- untrusted proof search; the kernel
  decides. At δ = 0 (no shift) the derivation returns ``Y − E[Y]`` and the binding
  is the prelude's ``zero_shift_candidate_ae_eq``.

What the IR atoms MEAN, stated by the law hypothesis ``ShiftLaw``: ``f_{A,L}(a, l)``
is ``fAL a l`` (``law``: the law of ``(L, A)`` is ``(ν ⊗ λ).withDensity fAL``);
``E[Y | σ(A, L)]`` at the observation and ``E[Y | A = A* + δ, σ(L)]`` are
``m (A ω) (L ω)`` and ``m (A ω + δ) (L ω)`` (``nuis : P[Y | mSub] =ᵐ m(A, L)``; the
shifted reading is version-free under domination, ``regShift_version_free``);
the translated-law integral is the prelude's ``target ν δ fAL m``, after its
whole structure is checked. The renderer spells ``A − δ`` as ``(−1)·δ + A``; the
proofs rewrite it with ``show … by ring`` -- kernel-checked, never assumed.
"""
from __future__ import annotations

from fractions import Fraction
from typing import Any, Dict, List, Optional, Tuple

import sympy as sp

from ..ir import (
    Add,
    CondExp,
    Const,
    EventCondExp,
    IRNode,
    ModifiedMeasureIntegral,
    Mul,
    Nuisance,
    Obs,
    Pow,
    ScalarParam,
    serialize,
)
from ..spec import ProblemSpec
from .lean_codegen import CoordMap, LeanRenderError, _rat, lean_expr, lean_lambda
from .lean_names import Reservations, plain_ascii

NS = "AutoEIF.ShiftedPolicyMean"
TOP = "(⊤ : Submodule ℝ ↥(L2ZeroMean P))"

#: Identifiers the generated text binds itself, and Lean keywords. Every coordinate
#: and a scalar shift are spelled ``obs_<name>`` in Lean, prefixed again while that
#: is one of these names (:mod:`autoeif.formal.lean_names`; the shift falls back to
#: ``obs_par_<name>`` if it would share a coordinate's spelling); the derivation,
#: the IR and the report keep the user's names.
_RESERVED = frozenset({
    "P", "h", "hh", "hω", "hne", "hc", "hL", "hd", "Ω", "ω", "ι", "ν", "T", "m", "m₀",
    "mSub", "fAL", "deriv", "hRepr", "candidate", "a", "l",
    "at", "by", "do", "fun", "have", "in", "let", "then", "else", "if", "match", "with",
    "from", "show", "end", "open", "theorem", "def", "variable", "where", "calc",
    "return", "for", "instance", "namespace", "section", "universe", "Type", "Prop",
    "Sort", "local", "macro", "syntax", "structure", "class", "abbrev", "example"})


_PLACEHOLDERS = {"outcome": "zzOut", "treatment": "zzTrt", "covariate": "zzCov",
                 "delta": "zzShift"}


def _placeholder_text() -> str:
    """This generator's Lean text with placeholder names: what it binds itself."""
    from ..spec import ProblemSpec as _PS

    p = _PLACEHOLDERS
    spec = _PS.from_dict({"estimand": {"kind": "shifted_policy_mean", **p},
                          "model": {"kind": "nonparametric",
                                    "observation": [p["outcome"], p["treatment"],
                                                    p["covariate"]]}})
    rep = representer_for(spec)
    return "\n".join((body(spec, rep), expected_type(spec), candidate_binding(spec, rep),
                      hrepr_binding(spec), deriv_binding(spec)))


#: Measured, not hand-kept: see :mod:`autoeif.formal.lean_names`.
_NAMES = Reservations(_placeholder_text, _PLACEHOLDERS.values(), extra=_RESERVED)


def _ln(name: str) -> str:
    return _NAMES.spell(name)


def names(spec: ProblemSpec) -> Dict[str, Any]:
    p = spec.estimand.params
    order = tuple(c for c in spec.model.observation if c in (p["treatment"], p["covariate"]))
    lean = {"y": _ln(p["outcome"]), "a": _ln(p["treatment"]), "l": _ln(p["covariate"])}
    dname = spec.shift_parameter()
    if dname is None:
        d_lean = "0"
    else:
        d_lean = _ln(dname)
        if d_lean in lean.values():
            d_lean = _ln(f"par_{dname}")
    return {"y": p["outcome"], "a": p["treatment"], "l": p["covariate"], "order": order,
            "fhead": "f_" + "_".join(order), "dname": dname, "D": d_lean, "lean": lean}


def name_clash(spec: ProblemSpec) -> Optional[str]:
    """``None``, or why two objects would be ONE Lean identifier, or why a name
    cannot be spelled in Lean at all (a shift named ``λ`` or ``ℝ``: δ's name is
    checked by ``str.isidentifier``, which accepts them). The route declines."""
    p = spec.estimand.params
    dname = spec.shift_parameter()
    for role, name in (("outcome", p["outcome"]), ("treatment", p["treatment"]),
                       ("covariate", p["covariate"]), ("shift", dname)):
        if name is not None and not plain_ascii(name):
            return (f"the {role} name {name!r} is not a plain ASCII identifier; the Lean "
                    f"certificate cannot spell it")
    n = names(spec)
    idents = [("outcome", n["lean"]["y"]), ("treatment", n["lean"]["a"]),
              ("covariate", n["lean"]["l"])]
    if n["dname"] is not None:
        idents.append(("shift", n["D"]))
    seen: Dict[str, str] = {}
    for role, ident in idents:
        if ident in seen:
            return (f"the {seen[ident]} and the {role} both render to the Lean identifier "
                    f"{ident!r}; a certificate would identify the two")
        seen[ident] = role
    return None


# ----------------------------------------------------------- the representer

def _minus(n) -> IRNode:
    """``A − δ`` as the derivation spells it."""
    if n["dname"] is None:
        return Obs(n["a"])
    return Add((Obs(n["a"]), Mul((Const(Fraction(-1)), ScalarParam(n["dname"])))))


def _plus(n) -> IRNode:
    """``A + δ``."""
    if n["dname"] is None:
        return Obs(n["a"])
    return Add((Obs(n["a"]), ScalarParam(n["dname"])))


def _f(n, a_arg: IRNode) -> IRNode:
    at = {n["a"]: a_arg, n["l"]: Obs(n["l"])}
    return Nuisance(n["fhead"], tuple(at[c] for c in n["order"]))


def representer_for(spec: ProblemSpec) -> IRNode:
    """``K = f(A − δ, L) f(A, L)⁻¹ (Y − m(A, L)) + m(A + δ, L)`` from the ESTIMAND
    alone -- Díaz et al. (2023) Theorem 2 case (ii) at τ = 1."""
    n = names(spec)
    y = Obs(n["y"])
    m_here = CondExp(y, (n["a"], n["l"]))
    m_shift = (m_here if n["dname"] is None
               else EventCondExp(y, ((n["a"], _plus(n)),), given=(n["l"],)))
    ratio = Mul((_f(n, _minus(n)), Pow(_f(n, Obs(n["a"])), -1)))
    return Add((Mul((ratio, Add((y, Mul((Const(Fraction(-1)), m_here)))))), m_shift))


# ----------------------------------------------------------- the spellings

class _ShiftCoords(CoordMap):
    """``f_{A,L}`` as ``fAL a l``, the two regressions as ``m``, the translated-law
    integral as the prelude's ``target`` -- each only after its shape is checked."""

    def __init__(self, n):
        L = n["lean"]
        super().__init__(
            obs={n["y"]: f"({L['y']} {{o}})", n["a"]: f"({L['a']} {{o}})",
                 n["l"]: f"({L['l']} {{o}})"},
            param=({n["dname"]: f"({n['D']})"} if n["dname"] is not None else {}),
            event=self._event, condexp=self._condexp, integral=self._integral)
        self.n = n

    def render_nuisance(self, name, args, omega):
        n = self.n
        if name != n["fhead"] or len(args) != 2:
            raise LeanRenderError(f"no rendering for nuisance {name!r} in this route")
        at = dict(zip(n["order"], args))
        return f"(fAL {at[n['a']]} {at[n['l']]})"

    def _condexp(self, node, omega):
        n = self.n
        if node.body != Obs(n["y"]) or tuple(node.given) != tuple(sorted((n["a"], n["l"]))):
            raise LeanRenderError(f"not the regression E[{n['y']} | σ({n['a']}, "
                                  f"{n['l']})]: {node}")
        L = n["lean"]
        return f"(m ({L['a']} {omega}) ({L['l']} {omega}))"

    def _event(self, node, omega):
        n = self.n
        ev = dict(node.events)
        if (node.body != Obs(n["y"]) or set(ev) != {n["a"]}
                or tuple(node.given) != (n["l"],)):
            raise LeanRenderError(f"not a regression of {n['y']} at a {n['a']}-level given "
                                  f"{n['l']}: {node}")
        lvl = lean_expr(ev[n["a"]], omega=omega, coords=self)
        return f"(m {lvl} ({n['lean']['l']} {omega}))"

    def _integral(self, node, omega):
        n = self.n
        ok = (not node.fixed and len(node.laws) == 1
              and node.integrand == CondExp(Obs(n["y"]), (n["a"], n["l"])))
        if ok:
            (rl,) = node.laws
            by = {c: (meas, s) for c, meas, s in zip(rl.coords, rl.measures, rl.shifts)}
            want = ScalarParam(n["dname"]) if n["dname"] is not None else None
            ok = (rl.head == n["fhead"] and set(rl.coords) == {n["a"], n["l"]}
                  and by[n["a"]] == ("Lebesgue", want) and by[n["l"]] == ("counting", None))
        if not ok:
            raise LeanRenderError(f"not the translated-law integral ∫∫ m(a, l) f(a − δ, l) "
                                  f"da dν(l) of this estimand: {node}")
        return f"({NS}.target ν ({n['D']}) fAL m)"


def _coords(spec: ProblemSpec) -> _ShiftCoords:
    return _ShiftCoords(names(spec))


# ----------------------------------------------------------- proof search

def _affine(node: IRNode, n) -> Optional[Tuple[Fraction, Fraction, Fraction]]:
    """``(k_A, k_δ, c)`` with ``node = k_A·A + k_δ·δ + c``, or ``None``."""
    if node == Obs(n["a"]):
        return (Fraction(1), Fraction(0), Fraction(0))
    if n["dname"] is not None and node == ScalarParam(n["dname"]):
        return (Fraction(0), Fraction(1), Fraction(0))
    if isinstance(node, Const):
        return (Fraction(0), Fraction(0), node.value)
    if isinstance(node, Add):
        parts = [_affine(a, n) for a in node.args]
        known = [p for p in parts if p is not None]
        if len(known) != len(parts):
            return None
        return (sum((p[0] for p in known), Fraction(0)), sum((p[1] for p in known), Fraction(0)),
                sum((p[2] for p in known), Fraction(0)))
    if isinstance(node, Mul):
        k, rest = Fraction(1), []
        for a in node.args:
            if isinstance(a, Const):
                k *= a.value
            else:
                rest.append(a)
        if len(rest) != 1:
            return None
        inner = _affine(rest[0], n)
        return None if inner is None else (k * inner[0], k * inner[1], k * inner[2])
    return None


_HERE = (Fraction(1), Fraction(0), Fraction(0))
_MINUS = (Fraction(1), Fraction(-1), Fraction(0))
_PLUS = (Fraction(1), Fraction(1), Fraction(0))


def _a_args(node: IRNode, n, out: List[IRNode]) -> None:
    """Every argument at which a treatment-slot atom is read (density and event)."""
    if isinstance(node, ModifiedMeasureIntegral):
        return                                   # rendered whole, as `target`
    if isinstance(node, Nuisance) and node.name == n["fhead"]:
        out.append(node.args[n["order"].index(n["a"])])
    if isinstance(node, EventCondExp):
        out.extend(lvl for c, lvl in node.events if c == n["a"])
    for c in node.children():
        _a_args(c, n, out)


def _rewrites(nodes: List[IRNode], n, co: _ShiftCoords) -> List[str]:
    """``show <rendered> = A ω ∓ δ by ring`` for each argument whose rendering is not
    already the prelude's term. True by `ring` whatever the candidate is."""
    A, D = f"{n['lean']['a']} ω", n["D"]
    plus = lean_expr(_plus(n), coords=co) if n["dname"] is not None else None
    out: List[str] = []
    seen = set()
    for x in nodes:
        s = lean_expr(x, coords=co)
        if s in seen:
            continue
        seen.add(s)
        key = _affine(x, n)
        if key == _MINUS and n["dname"] is not None:
            out.append(f"show {s} = {A} - {D} by ring")
        elif key == _PLUS and n["dname"] is not None and s != plus:
            out.append(f"show {s} = {A} + {D} by ring")
    return out


def _rw_line(rws: List[str]) -> str:
    return f"  rw [{', '.join(rws)}]\n" if rws else ""


class _Atoms:
    """SymPy symbols for the Lean atoms of the goal AFTER the argument rewrites."""

    def __init__(self, n, co: _ShiftCoords):
        self.n, self.co = n, co
        self.by_key: Dict[Any, sp.Symbol] = {}
        self.lean: Dict[sp.Symbol, str] = {}
        L = n["lean"]
        self.A, self.L, self.Y = f"({L['a']} ω)", f"({L['l']} ω)", f"({L['y']} ω)"

    def atom(self, key, lean: str) -> sp.Symbol:
        if key not in self.by_key:
            s = sp.Symbol(f"x{len(self.by_key)}")
            self.by_key[key] = s
            self.lean[s] = lean
        return self.by_key[key]

    def f(self, key, node) -> sp.Symbol:
        n = self.n
        if key == _HERE:
            return self.atom(("F", key), f"(fAL {self.A} {self.L})")
        if key == _MINUS and n["dname"] is not None:
            return self.atom(("F", key), f"(fAL ({n['lean']['a']} ω - {n['D']}) {self.L})")
        return self.atom(("F?", serialize(node)), lean_expr(node, coords=self.co))

    def m(self, key, node) -> sp.Symbol:
        n = self.n
        if key == _HERE:
            return self.atom(("M", key), f"(m {self.A} {self.L})")
        if key == _PLUS and n["dname"] is not None:
            return self.atom(("M", key), f"(m ({n['lean']['a']} ω + {n['D']}) {self.L})")
        return self.atom(("M?", serialize(node)), lean_expr(node, coords=self.co))

    def inv(self) -> sp.Symbol:
        return self.atom(("u",), f"(fAL {self.A} {self.L})⁻¹")

    def to_sym(self, node: IRNode) -> sp.Expr:
        n = self.n
        if isinstance(node, Const):
            return sp.Rational(node.value.numerator, node.value.denominator)
        if isinstance(node, Obs) and node.name == n["y"]:
            return self.atom(("Y",), self.Y)
        if isinstance(node, ScalarParam) and node.name == n["dname"]:
            return self.atom(("D",), f"({n['D']})")
        if isinstance(node, Nuisance) and node.name == n["fhead"]:
            arg = node.args[n["order"].index(n["a"])]
            return self.f(_affine(arg, n), node)
        if isinstance(node, CondExp):
            return self.m(_HERE, node)
        if isinstance(node, EventCondExp):
            lvl = dict(node.events).get(n["a"])
            key = _affine(lvl, n) if lvl is not None else None
            return self.m(key, node)
        if isinstance(node, ModifiedMeasureIntegral):
            return self.atom(("T",), lean_expr(node, coords=self.co))
        if isinstance(node, Add):
            return sp.Add(*[self.to_sym(a) for a in node.args])
        if isinstance(node, Mul):
            return sp.Mul(*[self.to_sym(a) for a in node.args])
        if isinstance(node, Pow):
            base = node.base
            if (node.exp < 0 and isinstance(base, Nuisance) and base.name == n["fhead"]
                    and _affine(base.args[n["order"].index(n["a"])], n) == _HERE):
                return self.inv() ** (-node.exp)
            if node.exp > 0:
                return self.to_sym(base) ** node.exp
        return self.atom(("?", serialize(node)), lean_expr(node, coords=self.co))

    def to_lean(self, e: sp.Expr) -> str:
        if isinstance(e, sp.Symbol):
            return self.lean[e]
        if e.is_Rational:
            return _rat(Fraction(int(e.p), int(e.q)))
        if e.is_Add:
            return "(" + " + ".join(self.to_lean(a) for a in
                                    sorted(e.args, key=sp.default_sort_key)) + ")"
        if e.is_Mul:
            return "(" + " * ".join(self.to_lean(a) for a in
                                    sorted(e.args, key=sp.default_sort_key)) + ")"
        if e.is_Pow and e.exp.is_Integer and int(e.exp) > 0:
            return f"({self.to_lean(e.base)} ^ {int(e.exp)})"
        raise LeanRenderError(f"no Lean spelling for the coefficient term {e}")


def binding_coefficient(spec: ProblemSpec, candidate: IRNode) -> Optional[str]:
    """The ``q`` with ``raw − candidateRaw = q · (f f⁻¹ − 1)`` as polynomials in the
    goal's atoms, rendered in Lean, or ``None`` when the difference is not such a
    multiple (the kernel will then refuse whatever is emitted)."""
    n = names(spec)
    at = _Atoms(n, _coords(spec))
    raw = at.to_sym(candidate)
    F0, u = at.f(_HERE, None), at.inv()
    fm, ms, mo = at.f(_MINUS, None), at.m(_PLUS, None), at.m(_HERE, None)
    y, t = at.atom(("Y",), at.Y), at.atom(("T",), f"({NS}.target ν ({n['D']}) fAL m)")
    cand = fm * u * (y - mo) + ms - t
    diff = sp.expand(raw - cand)
    if diff == 0:
        return "0"
    gens = [u, F0] + sorted((s for s in diff.free_symbols if s not in (u, F0)),
                            key=sp.default_sort_key)
    (q,), r = sp.reduced(diff, [F0 * u - 1], *gens, order="lex")
    if r != 0:
        return None
    return at.to_lean(sp.expand(q))


# ----------------------------------------------------------------- Lean text

_SIG = ("(mSub : MeasurableSpace Ω) [m₀ : MeasurableSpace Ω] (P : Measure Ω) "
        "[IsProbabilityMeasure P] {ι : Type*} [MeasurableSpace ι] (ν : Measure ι) [SFinite ν]")
_AMBIENT = "[m₀ : MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P] {ι : Type*}"


def _sig(n) -> str:
    L = n["lean"]
    s = f"({L['a']} : Ω → ℝ) ({L['l']} : Ω → ι) ({L['y']} : Ω → ℝ) (fAL m : ℝ → ι → ℝ)"
    return s + (f" ({n['D']} : ℝ)" if n["dname"] is not None else "")


def _fns(n) -> str:
    L = n["lean"]
    s = f"{L['a']} {L['l']} {L['y']} fAL m"
    return s + (f" {n['D']}" if n["dname"] is not None else "")


def _prelude_args(n) -> str:
    L = n["lean"]
    return f"{n['D']} fAL m {L['a']} {L['l']} {L['y']}"


def _hyp(n) -> str:
    L = n["lean"]
    return f"(h : {NS}.ShiftLaw mSub P ν {n['D']} {L['a']} {L['l']} {L['y']} fAL m)"


def _args(n) -> str:
    return f"mSub P ν {_fns(n)} h"


def _memlp(n) -> str:
    return f"(hRepr_memLp {_args(n)})"


def expected_type(spec: ProblemSpec) -> str:
    n = names(spec)
    return (f"∀ {{Ω : Type*}} {_SIG} {_sig(n)}\n    {_hyp(n)},\n"
            f"  Pathwise.IsEfficientInfluenceFunction\n"
            f"    P {TOP}\n"
            f"    (deriv P {_fns(n)} {_memlp(n)} {TOP})\n"
            f"    (candidate {_args(n)}).toL2ZeroMean")


def candidate_binding(spec: ProblemSpec, candidate: IRNode) -> str:
    n = names(spec)
    return (f"∀ {{Ω : Type*}} {_SIG} {_sig(n)}\n    {_hyp(n)},\n"
            f"  (candidate {_args(n)}).raw = {lean_lambda(candidate, coords=_coords(spec))}")


def hrepr_binding(spec: ProblemSpec) -> str:
    n = names(spec)
    return (f"∀ {{Ω : Type*}} {{ι : Type*}} {_sig(n)},\n"
            f"  hRepr {_fns(n)} = {lean_lambda(representer_for(spec), coords=_coords(spec))}")


def deriv_binding(spec: ProblemSpec) -> str:
    n = names(spec)
    return (f"∀ {{Ω : Type*}} {_AMBIENT} {_sig(n)}\n"
            f"    (hh : MemLp (hRepr {_fns(n)}) 2 P) (T : Submodule ℝ ↥(L2ZeroMean P)),\n"
            f"  deriv P {_fns(n)} hh T = (_root_.innerSL ℝ (hh.toLp (hRepr {_fns(n)}))).comp\n"
            f"      ((L2ZeroMean P).subtypeL.comp T.subtypeL)")


def _binding_proof(spec: ProblemSpec, candidate: IRNode, raw: str) -> str:
    n = names(spec)
    L = n["lean"]
    co = _coords(spec)
    if n["dname"] is None:
        # δ = 0: the derivation returns Y − E[Y]; the prelude's reduction lemma.
        return (f"  have e1 : ({raw}) =ᵐ[P] fun ω => {L['y']} ω - ∫ ω', {L['y']} ω' ∂P :=\n"
                f"    Filter.Eventually.of_forall fun ω => by beta_reduce; ring\n"
                f"  exact e1.trans ({NS}.ShiftLaw.zero_shift_candidate_ae_eq h).symm\n")
    args: List[IRNode] = []
    _a_args(candidate, n, args)
    q = binding_coefficient(spec, candidate)
    close = ("  ring\n" if q == "0" else
             f"  linear_combination ({q if q is not None else '0'}) * (mul_inv_cancel₀ hne)\n")
    return (f"  filter_upwards [h.ae_density_pos] with ω hω\n"
            f"  have hne : fAL ({L['a']} ω) ({L['l']} ω) ≠ 0 := hω.ne'\n"
            f"  simp only [{NS}.candidateRaw, {NS}.ratioAt, {NS}.ratio, {NS}.regAt,\n"
            f"    {NS}.regShift]\n"
            + _rw_line(_rewrites(args, n, co)) + close)


def _hrepr_proof(spec: ProblemSpec) -> str:
    n = names(spec)
    head = (f"  funext ω\n"
            f"  simp only [hRepr, {NS}.hRepr, {NS}.ratioAt, {NS}.ratio, {NS}.regAt,\n"
            f"    {NS}.regShift")
    if n["dname"] is None:
        return head + ", sub_zero, add_zero]\n  ring\n"
    args: List[IRNode] = []
    _a_args(representer_for(spec), n, args)
    return head + "]\n" + _rw_line(_rewrites(args, n, _coords(spec))) + "  ring\n"


def body(spec: ProblemSpec, candidate: IRNode) -> str:
    n = names(spec)
    sig, fns, pre = _sig(n), _fns(n), _prelude_args(n)
    co = _coords(spec)
    h_term = lean_lambda(representer_for(spec), coords=co)
    raw = lean_lambda(candidate, coords=co)
    D = n["D"]
    return f'''
/-- The compiled derivative's representer, rendered from the canonical IR built
from the ESTIMAND: `f(A − δ, L) f(A, L)⁻¹ (Y − m(A, L)) + m(A + δ, L)`. -/
noncomputable def hRepr {{ι : Type*}} {sig} : Ω → ℝ :=
  {h_term}

/-- `hRepr` IS the prelude's representer, pointwise (no positivity needed: both
divide by the same `f(A, L)`). -/
theorem hRepr_eq {{ι : Type*}} {sig} :
    hRepr {fns} = {NS}.hRepr {pre} := by
{_hrepr_proof(spec)}
/-- Square-integrability of `hRepr`: a CONCLUSION, from the prelude. -/
theorem hRepr_memLp {_SIG} {sig}
    {_hyp(n)} :
    MemLp (hRepr {fns}) 2 P := by
  rw [hRepr_eq {fns}]
  exact h.hRepr_memLp

/-- **The pathwise derivative**, `dθ(g) = ⟪hRepr, g⟫`, from the COMPILED
representer only. -/
noncomputable def deriv {_AMBIENT} {sig}
    (hh : MemLp (hRepr {fns}) 2 P) (T : Submodule ℝ ↥(L2ZeroMean P)) : ↥T →L[ℝ] ℝ :=
  (_root_.innerSL ℝ (hh.toLp (hRepr {fns}))).comp
    ((L2ZeroMean P).subtypeL.comp T.subtypeL)

/-- **AutoEIF's candidate IS the prelude's candidate at the prelude's target,
almost surely** -- and only almost surely: on the null set `{{f(A, L) = 0}}` Lean's
`x / 0 = 0` makes the two differ. -/
theorem candidate_raw_ae_eq {_SIG} {sig}
    {_hyp(n)} :
    ({raw}) =ᵐ[P] {NS}.candidateRaw {pre} ({NS}.target ν {D} fAL m) := by
{_binding_proof(spec, candidate, raw)}
/-- AutoEIF's candidate as a StatLean `CandidateIF`: obligations transported. -/
noncomputable def candidate {_SIG} {sig}
    {_hyp(n)} : CandidateIF P where
  raw := {raw}
  memLp2 := MemLp.ae_eq (candidate_raw_ae_eq {_args(n)}).symm
    h.candidate_memLp_and_mean_zero.1
  mean_zero :=
    (integral_congr_ae (candidate_raw_ae_eq {_args(n)})).trans
      h.candidate_memLp_and_mean_zero.2

/-- **Headline.** The derivation's candidate is the efficient influence function
of the compiled derivative on the full tangent space, at every law satisfying
`ShiftLaw` -- for every real shift. -/
theorem autoeif_certificate {_SIG} {sig}
    {_hyp(n)} :
    Pathwise.IsEfficientInfluenceFunction P {TOP}
      (deriv P {fns} {_memlp(n)} {TOP})
      (candidate {_args(n)}).toL2ZeroMean := by
  have hc : (candidate {_args(n)}).toL2ZeroMean = ({NS}.candidate h).toL2ZeroMean :=
    CandidateIF.toL2ZeroMean_eq_of_aeEq (candidate_raw_ae_eq {_args(n)})
  have hL : {_memlp(n)}.toLp (hRepr {fns})
      = h.hRepr_memLp.toLp ({NS}.hRepr {pre}) :=
    MemLp.toLp_congr _ _ (Filter.Eventually.of_forall fun ω => congrFun (hRepr_eq {fns}) ω)
  have hd : deriv P {fns} {_memlp(n)} {TOP} = {NS}.derivCLM h {TOP} := by
    simp only [deriv, {NS}.derivCLM, hL]
  rw [hc, hd]
  exact {NS}.shifted_policy_mean_isEIF h
'''
