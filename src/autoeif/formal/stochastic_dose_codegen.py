"""Lean text for the stochastic dose-response route.

``ψ = ∫∫ μ(a, l) ϖ(a) p(l) da dν(l)`` -- Kennedy, Ma, McHugh & Small (2017),
Theorem 1 -- for a CONTINUOUS treatment, a covariate with dominating measure ``ν``
(counting measure for a discrete one), ``ϖ`` the treatment's own MARGINAL density
and ``p`` the covariate's, both of the same law. The analytic core is
``lean/proofs/StochasticDoseResponse.lean``, inlined: domination of the product of
the marginals by the joint law DERIVED from Kennedy et al.'s positivity and a
bounded ``ϖ`` (``DoseLaw.dom``), the weighted residual, both marginal blocks with
mean ψ (``TL_integral``, ``TA_integral``), their L² derived, centring iff the
constant is ``2ψ``, representation, and the StatLean adapter.

Three bound objects:

* ``hRepr`` -- rendered from :func:`representer_for` (the ESTIMAND):
  ``ϖ(A) p(L) f(A, L)⁻¹ (Y − m(A, L)) + T_L(L) + T_A(A)``; proved pointwise equal to
  the prelude's ``hRepr`` (no positivity needed: both divide by the same
  ``f(A, L)``);
* ``deriv`` -- ``⟪hRepr, ·⟫``, pinned outside the artifact;
* ``candidate.raw`` -- the IR the derivation produced (the printed single fraction
  over ``f(A, L)``); bound to the prelude's ``candidateRaw`` at the constant ``2ψ``
  ALMOST SURELY, through ``DoseLaw.ae_density_pos`` -- and only almost surely: on
  the null set ``{f(A, L) = 0}`` Lean's ``x / 0 = 0`` makes the two differ. The
  coefficient of the field identity ``f · f⁻¹ = 1`` the binding needs is computed
  here by polynomial division -- untrusted proof search; the kernel decides.

What the IR atoms MEAN, stated by the law hypothesis ``DoseLaw``: ``f_{A,L}(a, l)`` is
``fAL a l`` (``law``: the law of ``(L, A)`` is ``(ν ⊗ λ).withDensity fAL``); the
marginal densities ``ϖ(A)`` and ``p(L)`` are ``fA (A ω)`` and ``fL (L ω)`` (``lawA``,
``lawL``: the laws of ``A`` and ``L`` under the same ``P``); ``E[Y | σ(A, L)]`` at the
observation is ``m (A ω) (L ω)`` (``nuis``). The three modified-measure integrals --
``A`` redrawn from ``f_A`` with ``L`` held, ``L`` redrawn from ``f_L`` with ``A`` held,
both redrawn -- are the prelude's ``TL fA m (L ω)``, ``TA ν fL m (A ω)`` and
``target ν fA fL m``, each only after its whole structure is checked.
"""
from __future__ import annotations

from fractions import Fraction
from typing import Any, Dict, Optional

import sympy as sp

from ..ir import (
    Add,
    CondExp,
    Const,
    Density,
    IRNode,
    ModifiedMeasureIntegral,
    Mul,
    Nuisance,
    Obs,
    Pow,
    RedrawLaw,
)
from ..spec import ProblemSpec
from .lean_codegen import CoordMap, LeanRenderError, _rat, lean_expr, lean_lambda
from .lean_names import Reservations, plain_ascii

NS = "AutoEIF.StochasticDoseResponse"
TOP = "(⊤ : Submodule ℝ ↥(L2ZeroMean P))"

#: Identifiers the generated text binds itself, and Lean keywords. Every coordinate
#: is spelled ``obs_<name>`` in Lean, prefixed again while that is one of these
#: names; the derivation, the IR and the report keep the user's names. The full set
#: is MEASURED from the generator (:mod:`autoeif.formal.lean_names`); this list
#: only adds names the placeholder rendering might not show.
_RESERVED = frozenset({
    "P", "h", "hh", "hω", "hne", "hc", "hL", "hd", "Ω", "ω", "ι", "ν", "T", "m", "m₀",
    "mSub", "fA", "fL", "fAL", "TL", "TA", "target", "weight", "deriv", "hRepr",
    "candidate", "a", "l", "at", "by", "do", "fun", "have", "in", "let", "then", "else",
    "if", "match", "with", "from", "show", "end", "open", "theorem", "def", "variable",
    "where", "calc", "return", "for", "instance", "namespace", "section", "universe",
    "Type", "Prop", "Sort", "local", "macro", "syntax", "structure", "class", "abbrev",
    "example"})


_PLACEHOLDERS = {"outcome": "zzOut", "treatment": "zzTrt", "covariate": "zzCov"}


def _placeholder_text() -> str:
    """This generator's Lean text with placeholder names: what it binds itself."""
    from ..spec import ProblemSpec as _PS

    p = _PLACEHOLDERS
    spec = _PS.from_dict({"estimand": {"kind": "stochastic_dose_response", **p},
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
    y, a, lv = p["outcome"], p["treatment"], p["covariate"]
    order = tuple(c for c in spec.model.observation if c in (a, lv))
    return {"y": y, "a": a, "l": lv, "order": order,
            "fhead": "f_" + "_".join(order), "fa": f"f_{a}", "fl": f"f_{lv}",
            "lean": {"y": _ln(y), "a": _ln(a), "l": _ln(lv)}}


def name_clash(spec: ProblemSpec) -> Optional[str]:
    """``None``, or why two objects would be ONE Lean identifier, or why a name
    cannot be spelled in Lean at all. The route declines, with the reason."""
    p = spec.estimand.params
    for role in ("outcome", "treatment", "covariate"):
        if not plain_ascii(p[role]):
            return (f"the {role} name {p[role]!r} is not a plain ASCII identifier; the Lean "
                    f"certificate cannot spell it")
    n = names(spec)
    seen: Dict[str, str] = {}
    for role, ident in (("outcome", n["lean"]["y"]), ("treatment", n["lean"]["a"]),
                        ("covariate", n["lean"]["l"])):
        if ident in seen:
            return (f"the {seen[ident]} and the {role} both render to the Lean identifier "
                    f"{ident!r}; a certificate would identify the two")
        seen[ident] = role
    return None


# ----------------------------------------------------------- the representer

def _regression(n) -> IRNode:
    return CondExp(Obs(n["y"]), (n["a"], n["l"]))


def _law_a(n) -> RedrawLaw:
    """``A`` redrawn from its own marginal density, Lebesgue measure."""
    return RedrawLaw(n["fa"], (n["a"],), ("Lebesgue",), (None,))


def _law_l(n) -> RedrawLaw:
    """``L`` redrawn from its own marginal, counting measure."""
    return RedrawLaw(n["fl"], (n["l"],), ("counting",), (None,))


def t_l(n) -> IRNode:
    """``T_L(L) = ∫ f_A(a) E[Y | A = a, L] da``: A redrawn, L held."""
    return ModifiedMeasureIntegral(_regression(n), (_law_a(n),), (n["l"],))


def t_a(n) -> IRNode:
    """``T_A(A) = ∫ f_L(l) E[Y | A, L = l] dν(l)``: L redrawn, A held."""
    return ModifiedMeasureIntegral(_regression(n), (_law_l(n),), (n["a"],))


def psi_ir(n) -> IRNode:
    """``ψ = ∫∫ E[Y | A = a, L = l] f_A(a) f_L(l) da dν(l)``: both redrawn."""
    return ModifiedMeasureIntegral(_regression(n), (_law_a(n), _law_l(n)), ())


def _joint(n) -> IRNode:
    at = {n["a"]: Obs(n["a"]), n["l"]: Obs(n["l"])}
    return Nuisance(n["fhead"], tuple(at[c] for c in n["order"]))


def representer_for(spec: ProblemSpec) -> IRNode:
    """``K = ϖ(A) p(L) f(A, L)⁻¹ (Y − m(A, L)) + T_L(L) + T_A(A)`` from the ESTIMAND
    alone -- Kennedy et al. (2017) Theorem 1 with ``ξ`` expanded:
    ``ϖ(A) p(L)/f(A, L) = ϖ(A)/π(A | L)``."""
    n = names(spec)
    y = Obs(n["y"])
    weight = Mul((Density(n["a"], Obs(n["a"])), Density(n["l"], Obs(n["l"])),
                  Pow(_joint(n), -1)))
    resid = Add((y, Mul((Const(Fraction(-1)), _regression(n)))))
    return Add((Mul((weight, resid)), t_l(n), t_a(n)))


# ----------------------------------------------------------- the spellings

class _DoseCoords(CoordMap):
    """``f_{A,L}`` as ``fAL a l``, the marginal densities as ``fA``/``fL``, the
    regression as ``m``, the three redraw integrals as the prelude's ``TL``, ``TA``
    and ``target`` -- each only after its shape is checked."""

    def __init__(self, n):
        L = n["lean"]
        super().__init__(
            obs={n["y"]: f"({L['y']} {{o}})", n["a"]: f"({L['a']} {{o}})",
                 n["l"]: f"({L['l']} {{o}})"},
            density=self._density, condexp=self._condexp, integral=self._integral)
        self.n = n

    def render_nuisance(self, name, args, omega):
        n = self.n
        if name != n["fhead"] or len(args) != 2:
            raise LeanRenderError(f"no rendering for nuisance {name!r} in this route")
        at = dict(zip(n["order"], args))
        return f"(fAL {at[n['a']]} {at[n['l']]})"

    def _density(self, coord, at, omega):
        n = self.n
        if coord == n["a"]:
            return f"(fA {at})"
        if coord == n["l"]:
            return f"(fL {at})"
        raise LeanRenderError(f"no rendering for the marginal density of {coord!r} in this "
                              f"route")

    def _condexp(self, node, omega):
        n = self.n
        if node != _regression(n):
            raise LeanRenderError(f"not the regression E[{n['y']} | σ({n['a']}, "
                                  f"{n['l']})]: {node}")
        L = n["lean"]
        return f"(m ({L['a']} {omega}) ({L['l']} {omega}))"

    def _integral(self, node, omega):
        n = self.n
        L = n["lean"]
        if node == t_l(n):
            return f"({NS}.TL fA m ({L['l']} {omega}))"
        if node == t_a(n):
            return f"({NS}.TA ν fL m ({L['a']} {omega}))"
        if node == psi_ir(n):
            return f"({NS}.target ν fA fL m)"
        raise LeanRenderError(f"not one of this estimand's redraw integrals (A from "
                              f"{n['fa']} with {n['l']} held, {n['l']} from {n['fl']} with "
                              f"{n['a']} held, or both): {node}")


def _coords(spec: ProblemSpec) -> _DoseCoords:
    return _DoseCoords(names(spec))


# ----------------------------------------------------------- proof search

class _Atoms:
    """SymPy symbols for the Lean atoms of the binding goal after unfolding."""

    def __init__(self, n, co: _DoseCoords):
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

    def F(self) -> sp.Symbol:
        return self.atom(("F",), f"(fAL {self.A} {self.L})")

    def inv(self) -> sp.Symbol:
        return self.atom(("u",), f"(fAL {self.A} {self.L})⁻¹")

    def rendered(self, node: IRNode) -> sp.Symbol:
        s = lean_expr(node, coords=self.co)
        return self.atom(("R", s), s)

    def to_sym(self, node: IRNode) -> sp.Expr:
        n = self.n
        if isinstance(node, Const):
            return sp.Rational(node.value.numerator, node.value.denominator)
        if isinstance(node, Obs) and node.name == n["y"]:
            return self.atom(("Y",), self.Y)
        if node == _joint(n):
            return self.F()
        if isinstance(node, Pow):
            if node.exp < 0 and node.base == _joint(n):
                return self.inv() ** (-node.exp)
            if node.exp > 0:
                return self.to_sym(node.base) ** node.exp
        if isinstance(node, Add):
            return sp.Add(*[self.to_sym(a) for a in node.args])
        if isinstance(node, Mul):
            return sp.Mul(*[self.to_sym(a) for a in node.args])
        # ϖ(A), p(L), m(A, L), T_L, T_A, ψ and anything else: one atom per rendering.
        return self.rendered(node)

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
    """The ``q`` with ``raw − candidateRaw(2ψ) = q · (f f⁻¹ − 1)`` as polynomials in the
    goal's atoms, rendered in Lean, or ``None`` when the difference is not such a
    multiple (the kernel will then refuse whatever is emitted)."""
    n = names(spec)
    at = _Atoms(n, _coords(spec))
    raw = at.to_sym(candidate)
    F, u, y = at.F(), at.inv(), at.atom(("Y",), at.Y)
    va = at.rendered(Density(n["a"], Obs(n["a"])))
    pl = at.rendered(Density(n["l"], Obs(n["l"])))
    mo = at.rendered(_regression(n))
    tl, ta, psi = at.rendered(t_l(n)), at.rendered(t_a(n)), at.rendered(psi_ir(n))
    cand = va * pl * u * (y - mo) + tl + ta - 2 * psi
    diff = sp.expand(raw - cand)
    if diff == 0:
        return "0"
    gens = [u, F] + sorted((s for s in diff.free_symbols if s not in (u, F)),
                           key=sp.default_sort_key)
    (q,), r = sp.reduced(diff, [F * u - 1], *gens, order="lex")
    if r != 0:
        return None
    return at.to_lean(sp.expand(q))


# ----------------------------------------------------------------- Lean text

_SIG = ("(mSub : MeasurableSpace Ω) [m₀ : MeasurableSpace Ω] (P : Measure Ω) "
        "[IsProbabilityMeasure P] {ι : Type*} [MeasurableSpace ι] (ν : Measure ι) [SFinite ν]")
_AMBIENT = ("[m₀ : MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P] {ι : Type*} "
            "[MeasurableSpace ι] (ν : Measure ι)")
_REPR_SIG = "{ι : Type*} [MeasurableSpace ι] (ν : Measure ι)"


def _sig(n) -> str:
    L = n["lean"]
    return (f"({L['a']} : Ω → ℝ) ({L['l']} : Ω → ι) ({L['y']} : Ω → ℝ) (fA : ℝ → ℝ) "
            f"(fL : ι → ℝ) (fAL m : ℝ → ι → ℝ)")


def _fns(n) -> str:
    L = n["lean"]
    return f"{L['a']} {L['l']} {L['y']} fA fL fAL m"


def _prelude_args(n) -> str:
    L = n["lean"]
    return f"ν fA fL fAL m {L['a']} {L['l']} {L['y']}"


def _hyp(n) -> str:
    L = n["lean"]
    return f"(h : {NS}.DoseLaw mSub P ν {L['a']} {L['l']} {L['y']} fA fL fAL m)"


def _args(n) -> str:
    return f"mSub P ν {_fns(n)} h"


def _memlp(n) -> str:
    return f"(hRepr_memLp {_args(n)})"


def expected_type(spec: ProblemSpec) -> str:
    n = names(spec)
    return (f"∀ {{Ω : Type*}} {_SIG} {_sig(n)}\n    {_hyp(n)},\n"
            f"  Pathwise.IsEfficientInfluenceFunction\n"
            f"    P {TOP}\n"
            f"    (deriv P ν {_fns(n)} {_memlp(n)} {TOP})\n"
            f"    (candidate {_args(n)}).toL2ZeroMean")


def candidate_binding(spec: ProblemSpec, candidate: IRNode) -> str:
    n = names(spec)
    return (f"∀ {{Ω : Type*}} {_SIG} {_sig(n)}\n    {_hyp(n)},\n"
            f"  (candidate {_args(n)}).raw = {lean_lambda(candidate, coords=_coords(spec))}")


def hrepr_binding(spec: ProblemSpec) -> str:
    n = names(spec)
    return (f"∀ {{Ω : Type*}} {_REPR_SIG} {_sig(n)},\n"
            f"  hRepr ν {_fns(n)} = {lean_lambda(representer_for(spec), coords=_coords(spec))}")


def deriv_binding(spec: ProblemSpec) -> str:
    n = names(spec)
    return (f"∀ {{Ω : Type*}} {_AMBIENT} {_sig(n)}\n"
            f"    (hh : MemLp (hRepr ν {_fns(n)}) 2 P) (T : Submodule ℝ ↥(L2ZeroMean P)),\n"
            f"  deriv P ν {_fns(n)} hh T = (_root_.innerSL ℝ (hh.toLp (hRepr ν {_fns(n)}))).comp\n"
            f"      ((L2ZeroMean P).subtypeL.comp T.subtypeL)")


def _binding_proof(spec: ProblemSpec, candidate: IRNode) -> str:
    n = names(spec)
    L = n["lean"]
    q = binding_coefficient(spec, candidate)
    close = ("  ring\n" if q == "0" else
             f"  linear_combination ({q if q is not None else '0'}) * (mul_inv_cancel₀ hne)\n")
    return (f"  filter_upwards [h.ae_density_pos] with ω hω\n"
            f"  have hne : fAL ({L['a']} ω) ({L['l']} ω) ≠ 0 := hω.ne'\n"
            f"  simp only [{NS}.candidateRaw, {NS}.weightAt, {NS}.weight, {NS}.regAt]\n"
            + close)


def body(spec: ProblemSpec, candidate: IRNode) -> str:
    n = names(spec)
    sig, fns, pre = _sig(n), _fns(n), _prelude_args(n)
    co = _coords(spec)
    h_term = lean_lambda(representer_for(spec), coords=co)
    raw = lean_lambda(candidate, coords=co)
    return f'''
/-- The compiled derivative's representer, rendered from the canonical IR built
from the ESTIMAND: `ϖ(A) p(L) f(A, L)⁻¹ (Y − m(A, L)) + T_L(L) + T_A(A)`. -/
noncomputable def hRepr {_REPR_SIG} {sig} : Ω → ℝ :=
  {h_term}

/-- `hRepr` IS the prelude's representer, pointwise (no positivity needed: both
divide by the same `f(A, L)`). -/
theorem hRepr_eq {_REPR_SIG} {sig} :
    hRepr ν {fns} = {NS}.hRepr {pre} := by
  funext ω
  simp only [hRepr, {NS}.hRepr, {NS}.weightAt, {NS}.weight, {NS}.regAt]
  ring

/-- Square-integrability of `hRepr`: a CONCLUSION, from the prelude. -/
theorem hRepr_memLp {_SIG} {sig}
    {_hyp(n)} :
    MemLp (hRepr ν {fns}) 2 P := by
  rw [hRepr_eq ν {fns}]
  exact h.hRepr_memLp

/-- **The pathwise derivative**, `dψ(g) = ⟪hRepr, g⟫`, from the COMPILED
representer only. -/
noncomputable def deriv {_AMBIENT} {sig}
    (hh : MemLp (hRepr ν {fns}) 2 P) (T : Submodule ℝ ↥(L2ZeroMean P)) : ↥T →L[ℝ] ℝ :=
  (_root_.innerSL ℝ (hh.toLp (hRepr ν {fns}))).comp
    ((L2ZeroMean P).subtypeL.comp T.subtypeL)

/-- **AutoEIF's candidate IS the prelude's candidate at the constant `2ψ`, almost
surely** -- and only almost surely: on the null set `{{f(A, L) = 0}}` Lean's
`x / 0 = 0` makes the two differ. -/
theorem candidate_raw_ae_eq {_SIG} {sig}
    {_hyp(n)} :
    ({raw}) =ᵐ[P] {NS}.candidateRaw {pre} (2 * {NS}.target ν fA fL m) := by
{_binding_proof(spec, candidate)}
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
`DoseLaw`: Kennedy et al.'s positivity on the treatment support and a bounded
marginal treatment density (domination of the product of the marginals by the
joint law is derived, `DoseLaw.dom`). -/
theorem autoeif_certificate {_SIG} {sig}
    {_hyp(n)} :
    Pathwise.IsEfficientInfluenceFunction P {TOP}
      (deriv P ν {fns} {_memlp(n)} {TOP})
      (candidate {_args(n)}).toL2ZeroMean := by
  have hc : (candidate {_args(n)}).toL2ZeroMean = ({NS}.candidate h).toL2ZeroMean :=
    CandidateIF.toL2ZeroMean_eq_of_aeEq (candidate_raw_ae_eq {_args(n)})
  have hL : {_memlp(n)}.toLp (hRepr ν {fns})
      = h.hRepr_memLp.toLp ({NS}.hRepr {pre}) :=
    MemLp.toLp_congr _ _ (Filter.Eventually.of_forall fun ω => congrFun (hRepr_eq ν {fns}) ω)
  have hd : deriv P ν {fns} {_memlp(n)} {TOP} = {NS}.derivCLM h {TOP} := by
    simp only [deriv, {NS}.derivCLM, hL]
  rw [hc, hd]
  exact {NS}.stochastic_dose_isEIF h
'''
