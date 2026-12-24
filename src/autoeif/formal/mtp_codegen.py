"""Lean text for the single-time modified-treatment-policy route.

``θ = Σ_{s,l} m(d(s), l) f(s, l)`` for a finite discrete treatment on declared
levels, a finite discrete covariate and a policy TABLE ``d``. The analytic
core is ``lean/proofs/ModifiedTreatmentPolicyMean.lean`` (centring, L², the
representation, the unique centring constant, all proved for ANY policy incl.
non-injective ones), with ``ModifiedTreatmentPolicyEIF.lean`` as the thin
full-tangent adapter; both are inlined.

The levels become ``Fin k`` / ``Fin j`` by their POSITION in the declared
supports, and the policy becomes the table ``dPol : Fin k → Fin k`` -- pinned
by an equation outside the artifact like the other bound objects:

* ``hRepr`` -- from :func:`mtp_representer_for` (the ESTIMAND: indicators of
  each cell, the pushforward ratio over ALL preimages, the fixed-event
  regressions); proved pointwise equal to the prelude's ``kernel``;
* ``deriv`` -- ``⟪hRepr, ·⟫``;
* ``candidate.raw`` -- the IR the derivation produced; proved pointwise equal
  to the prelude's ``candidate`` at the prelude's ``target``, cell by cell.

What the IR atoms MEAN here, stated by the law hypothesis ``MTPLaw``: the cell
mass ``f_{A,L}(a, l)`` is ``fAL a l`` (``hlaw``: ``∫ g(A,L) = Σ g·fAL``), and
the fixed-event regression ``E[Y | A = a, L = l]`` is ``m a l`` (``hnuis``:
``E[Y | σ(A,L)] = m(A, L)``, with every cell of positive mass, ``hpos``).
"""
from __future__ import annotations

from fractions import Fraction
from typing import Any, Dict, List

from ..ir import Add, Const, EventCondExp, Indicator, IRNode, Mul, Nuisance, Obs, Pow
from ..spec import ProblemSpec
from .lean_codegen import CoordMap, LeanRenderError, _rat, lean_lambda
from .lean_names import lean_name

NS = "AutoEIF.ModifiedTreatmentPolicyMean"
EIF = "AutoEIF.ModifiedTreatmentPolicyEIF"
TOP = "(⊤ : Submodule ℝ ↥(L2ZeroMean P))"


def names(spec: ProblemSpec) -> Dict[str, Any]:
    p = spec.estimand.params
    order = [c for c in spec.model.observation if c in (p["treatment"], p["covariate"])]
    levels, cov = list(p["levels"]), list(p["covariate_levels"])
    return {"out": p["outcome"], "trt": p["treatment"], "cov": p["covariate"],
            "levels": levels, "cov_levels": cov, "k": len(levels), "j": len(cov),
            "policy": dict(p["policy"]), "fhead": "f_" + "_".join(order), "order": order}


def _lean(n) -> Dict[str, Any]:
    """``n`` with the coordinates spelled as the certificate spells them; the
    lookups (cells, supports, the policy) keep the user's names."""
    return dict(n, out=lean_name(n["out"]), trt=lean_name(n["trt"]), cov=lean_name(n["cov"]))


def _fin(v, support, n) -> str:
    return f"({support.index(Fraction(v))} : Fin {n})"


def _cell_args(n, a, lv):
    by = {n["trt"]: Const(Fraction(a)), n["cov"]: Const(Fraction(lv))}
    return tuple(by[c] for c in n["order"])


def mtp_representer_for(spec: ProblemSpec) -> IRNode:
    """``K = Σ_{a,l} 1{A=a}1{L=l}[r(a,l)(Y − m(a,l)) + m(d(a),l)]`` from the
    ESTIMAND alone, ``r(a,l) = Σ_{s : d(s) = a} f(s,l) / f(a,l)`` over ALL
    preimages; a level with none has ``r = 0`` and only the shifted regression."""
    n = names(spec)
    y = Obs(n["out"])
    neg = Const(Fraction(-1))
    terms = []
    for a in n["levels"]:
        for lv in n["cov_levels"]:
            ind = Mul((Indicator(Obs(n["trt"]), Fraction(a)), Indicator(Obs(n["cov"]), Fraction(lv))))
            shifted = EventCondExp(y, ((n["trt"], Const(Fraction(n["policy"][a]))),
                                       (n["cov"], Const(Fraction(lv)))))
            pre = [s for s in n["levels"] if n["policy"][s] == a]
            parts: List[IRNode] = [shifted]
            if pre:
                mass = [Nuisance(n["fhead"], _cell_args(n, s, lv)) for s in pre]
                num = mass[0] if len(mass) == 1 else Add(tuple(mass))
                ratio = Mul((num, Pow(Nuisance(n["fhead"], _cell_args(n, a, lv)), -1)))
                own = EventCondExp(y, ((n["trt"], Const(Fraction(a))),
                                       (n["cov"], Const(Fraction(lv)))))
                parts.insert(0, Mul((ratio, Add((y, Mul((neg, own)))))))
            body = parts[0] if len(parts) == 1 else Add(tuple(parts))
            terms.append(Mul((ind, body)))
    return Add(tuple(terms))


class _MTPCoords(CoordMap):
    """Cell masses as `fAL a l`, fixed-event regressions as `m a l`, indicators
    as `A ω = a` -- all at `Fin` positions of the declared supports."""

    def __init__(self, n):
        k, j, lv, cv = n["k"], n["j"], n["levels"], n["cov_levels"]
        s = _lean(n)
        ind = {(n["trt"], Fraction(a)): f"(if {s['trt']} {{o}} = {_fin(a, lv, k)} then (1 : ℝ) else (0 : ℝ))"
               for a in lv}
        ind.update({(n["cov"], Fraction(c)): f"(if {s['cov']} {{o}} = {_fin(c, cv, j)} then (1 : ℝ) else (0 : ℝ))"
                    for c in cv})
        super().__init__(indicator_eq=ind, event=self._event)
        self.n = n
        self.back = {_rat(Fraction(v)): Fraction(v) for v in set(lv) | set(cv)}

    def _cell(self, by_coord):
        n = self.n
        return (f"{_fin(by_coord[n['trt']], n['levels'], n['k'])} "
                f"{_fin(by_coord[n['cov']], n['cov_levels'], n['j'])}")

    def render_nuisance(self, name, args, omega):
        if name != self.n["fhead"]:
            raise LeanRenderError(f"no rendering for nuisance {name!r} in this route")
        vals = [self.back.get(a) for a in args]
        if any(v is None for v in vals):
            raise LeanRenderError(f"{name} is not evaluated at declared levels: {args}")
        return f"(fAL {self._cell(dict(zip(self.n['order'], vals)))})"

    def _event(self, node, omega):
        n = self.n
        ev = dict(node.events)
        if (node.given or set(ev) != {n["trt"], n["cov"]} or node.body != Obs(n["out"])
                or not all(isinstance(v, Const) for v in ev.values())):
            raise LeanRenderError(f"not a fixed-cell regression of {n['out']}: {node}")
        return f"(m {self._cell({c: v.value for c, v in ev.items()})})"


def _sig(n) -> str:
    return (f"({n['trt']} : Ω → Fin {n['k']}) ({n['cov']} : Ω → Fin {n['j']}) "
            f"({n['out']} : Ω → ℝ) (fAL m : Fin {n['k']} → Fin {n['j']} → ℝ)")


def _fns(n) -> str:
    return f"{n['trt']} {n['cov']} {n['out']} fAL m"


_SIG = ("(mSub : MeasurableSpace Ω) [m₀ : MeasurableSpace Ω] (P : Measure Ω) "
        "[IsProbabilityMeasure P]")
_AMBIENT = "[m₀ : MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P]"


def _hyp(n) -> str:
    return f"(h : {EIF}.MTPLaw P mSub {n['trt']} {n['cov']} {n['out']} fAL m)"


def _args(n) -> str:
    return f"mSub P {_fns(n)} h"


def _memlp(n) -> str:
    return f"(hRepr_memLp {_args(n)})"


def policy_table(n) -> str:
    entries = ", ".join(_fin(n["policy"][a], n["levels"], n["k"]) for a in n["levels"])
    return f"![{entries}]"


def expected_type(spec: ProblemSpec) -> str:
    n = _lean(names(spec))
    return (f"∀ {{Ω : Type*}} {_SIG} {_sig(n)}\n    {_hyp(n)},\n"
            f"  Pathwise.IsEfficientInfluenceFunction\n"
            f"    P {TOP}\n"
            f"    (deriv P {_fns(n)} {_memlp(n)} {TOP})\n"
            f"    (candidate {_args(n)}).toL2ZeroMean")


def candidate_binding(spec: ProblemSpec, candidate: IRNode) -> str:
    raw = names(spec)
    n = _lean(raw)
    return (f"∀ {{Ω : Type*}} {_SIG} {_sig(n)}\n    {_hyp(n)},\n"
            f"  (candidate {_args(n)}).raw = {lean_lambda(candidate, coords=_MTPCoords(raw))}")


def hrepr_binding(spec: ProblemSpec) -> str:
    raw = names(spec)
    n = _lean(raw)
    return (f"∀ {{Ω : Type*}} {_sig(n)},\n"
            f"  hRepr {_fns(n)} = {lean_lambda(mtp_representer_for(spec), coords=_MTPCoords(raw))}")


def deriv_binding(spec: ProblemSpec, scale: str = "") -> str:
    n = _lean(names(spec))
    rhs = (f"(_root_.innerSL ℝ (hh.toLp (hRepr {_fns(n)}))).comp\n"
           f"      ((L2ZeroMean P).subtypeL.comp T.subtypeL)")
    if scale:
        rhs = f"({scale} : ℝ) • ({rhs})"
    return (f"∀ {{Ω : Type*}} {_AMBIENT} {_sig(n)}\n"
            f"    (hh : MemLp (hRepr {_fns(n)}) 2 P) (T : Submodule ℝ ↥(L2ZeroMean P)),\n"
            f"  deriv P {_fns(n)} hh T = {rhs}")


def policy_binding(spec: ProblemSpec) -> str:
    n = names(spec)
    return f"dPol = {policy_table(n)}"


#: Cell-by-cell: generalise the observed cell, enumerate it, evaluate the
#: indicators and the policy table, clear the cell-mass denominators. `ring1`,
#: never `ring`: `ring` falls back to `ring_nf` instead of failing, which stops
#: `first` before `field_simp` is tried.
_CELLS = ("  generalize hA : {a} ω = a at *\n  generalize hL : {l} ω = l at *\n"
          "  fin_cases a <;> fin_cases l <;>\n"
          "    simp [dPol, Fin.sum_univ_succ, Matrix.cons_val_zero, Matrix.cons_val_one,\n"
          "      Matrix.head_cons] <;>\n"
          "    first | rfl | ring1 | (field_simp [hne]; ring1) | (field_simp [hne]; done) |\n"
          "      (field_simp; ring1) | (field_simp; ring_nf; done)")


def body(spec: ProblemSpec, candidate: IRNode) -> str:
    raw_names = names(spec)
    n = _lean(raw_names)
    k, sig, fns = n["k"], _sig(n), _fns(n)
    co = _MTPCoords(raw_names)
    h_term = lean_lambda(mtp_representer_for(spec), coords=co)
    raw = lean_lambda(candidate, coords=co)
    cells = _CELLS.format(a=n["trt"], l=n["cov"])
    # Positivity of every cell mass as a closed fact, so that `field_simp`'s own
    # discharger (positivity) can show a SUM of cell masses nonzero: the
    # conditional-pmf normaliser p_l = Σ_a f(a, l) that an arrangement writing
    # g_a(l) = f(a, l)/p_l carries (AutoEIF's own arrangement never divides by it).
    pos_facts = "".join(
        f"  have hp_{a}_{lv} : 0 < fAL ({a} : Fin {k}) ({lv} : Fin {n['j']}) := h.hpos _ _\n"
        for a in range(k) for lv in range(n["j"]))
    law = f"dPol fAL m {n['trt']} {n['cov']} {n['out']}"
    return f'''
/-- The policy TABLE, from the specification (positions in the declared
support). Pinned by an equation outside the artifact. -/
def dPol : Fin {k} → Fin {k} := {policy_table(n)}

/-- The compiled derivative's representer, rendered from the canonical IR built
from the ESTIMAND (every cell, the pushforward ratio over ALL preimages). -/
noncomputable def hRepr {sig} : Ω → ℝ :=
  {h_term}

/-- `hRepr` IS the prelude's `kernel` for `dPol`, pointwise. -/
theorem hRepr_eq {sig} :
    hRepr {fns} = {NS}.kernel {law} := by
  funext ω
  have hne : ∀ a l, fAL a l = fAL a l := fun _ _ => rfl
  simp only [hRepr, {NS}.kernel, {NS}.ratioAt, {NS}.ratio, {NS}.shiftedMass,
    {NS}.regAt, {NS}.regShift]
{cells}

/-- Square-integrability of `hRepr`: a CONCLUSION, from the prelude. -/
theorem hRepr_memLp {_SIG} {sig}
    {_hyp(n)} :
    MemLp (hRepr {fns}) 2 P := by
  rw [hRepr_eq {fns}]
  exact {EIF}.kernel_memLp' h dPol

/-- **The pathwise derivative**, `dψ(g) = ⟪hRepr, g⟫`, from the COMPILED
representer only. -/
noncomputable def deriv {_AMBIENT} {sig}
    (hh : MemLp (hRepr {fns}) 2 P) (T : Submodule ℝ ↥(L2ZeroMean P)) : ↥T →L[ℝ] ℝ :=
  (_root_.innerSL ℝ (hh.toLp (hRepr {fns}))).comp
    ((L2ZeroMean P).subtypeL.comp T.subtypeL)

/-- AutoEIF's candidate IS the prelude's candidate at the prelude's target,
cell by cell; the target's finite-sum form is the prelude's `target_eq_sum`. -/
theorem candidate_raw_eq {_SIG} {sig}
    {_hyp(n)} :
    ({raw}) = {NS}.candidate {law} ({NS}.target P dPol m {n['trt']} {n['cov']}) := by
  rw [{NS}.target_eq_sum (P := P) (d := dPol) (m := m) (A := {n['trt']}) (L := {n['cov']})
    (fAL := fAL) h.hlaw]
  funext ω
  have hne : ∀ a l, fAL a l ≠ 0 := fun a l => (h.hpos a l).ne'
{pos_facts}  simp only [{NS}.candidate, {NS}.ratioAt, {NS}.ratio, {NS}.shiftedMass, {NS}.regAt,
    {NS}.regShift]
{cells}

theorem candidate_raw_ae_eq {_SIG} {sig}
    {_hyp(n)} :
    ({raw}) =ᵐ[P] {NS}.candidate {law} ({NS}.target P dPol m {n['trt']} {n['cov']}) :=
  Filter.Eventually.of_forall fun ω => congrFun (candidate_raw_eq {_args(n)}) ω

/-- AutoEIF's candidate as a StatLean `CandidateIF`: obligations transported. -/
noncomputable def candidate {_SIG} {sig}
    {_hyp(n)} : CandidateIF P where
  raw := {raw}
  memLp2 := MemLp.ae_eq (candidate_raw_ae_eq {_args(n)}).symm ({EIF}.candidateIF h dPol).memLp2
  mean_zero :=
    (integral_congr_ae (candidate_raw_ae_eq {_args(n)})).trans
      ({EIF}.candidateIF h dPol).mean_zero

/-- **Headline.** The candidate is the efficient influence function of the
compiled derivative on the full tangent space, at every law satisfying
`MTPLaw`. -/
theorem autoeif_certificate {_SIG} {sig}
    {_hyp(n)} :
    Pathwise.IsEfficientInfluenceFunction P {TOP}
      (deriv P {fns} {_memlp(n)} {TOP})
      (candidate {_args(n)}).toL2ZeroMean := by
  have hc : (candidate {_args(n)}).toL2ZeroMean = ({EIF}.candidateIF h dPol).toL2ZeroMean :=
    CandidateIF.toL2ZeroMean_eq_of_aeEq (candidate_raw_ae_eq {_args(n)})
  have hL : {_memlp(n)}.toLp (hRepr {fns})
      = ({EIF}.kernel_memLp' h dPol).toLp ({NS}.kernel {law}) :=
    MemLp.toLp_congr _ _ (Filter.Eventually.of_forall fun ω => congrFun (hRepr_eq {fns}) ω)
  have hd : deriv P {fns} {_memlp(n)} {TOP} = {EIF}.derivCLM h dPol {TOP} := by
    simp only [deriv, {EIF}.derivCLM, hL]
  rw [hc, hd]
  exact {EIF}.mtp_isEIF h dPol
'''
