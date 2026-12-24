"""Lean text for the optimal-rule-value route (the regular counterpart of the exceptional law in ``autoeif.exceptional_law``).

``Ψ(P) = E_X[max{μ_a(X), μ_b(X)}]`` under the DECLARED hypothesis
``unique_argmax_almost_surely`` -- ``P(μ_a(X) = μ_b(X)) = 0``. The analytic core
is ``lean/proofs/SelectedMaximum.lean``, inlined as the prelude: it proves
centring and square-integrability from eighteen law-level fields
(``SelectedMaximumLaw``) and the EIF property for the engine's STRICT branch
convention with the uniqueness hypothesis as the explicit binder ``hUnique``.

What this module adds is the binding to the RUN, in the same three-object shape
as the other routes:

* ``hRepr`` -- rendered from :func:`optimal_rule_representer_for`, which reads
  the ESTIMAND only (strict selectors, inverse propensities, the selector
  plug-in). It is shown equal to the prelude's ``hReprStrict`` pointwise, and,
  under ``hUnique``, a.e. equal to the ``Step`` representer the prelude's
  ``derivCLM`` is built from;
* ``deriv`` -- ``⟪hRepr, ·⟫``, pinned outside the artifact;
* ``candidate.raw`` -- the IR the derivation produced, pinned outside the
  artifact; it is shown a.e. equal to ``candidateRawStrict`` from the law's
  propensity bounds (the derivation's common denominator ``π_a π_b`` cancels
  only where both are positive, which ``SelectedMaximumLaw`` gives a.e.).

Nothing here proves the tie theorem, and the route does not apply unless the
hypothesis is declared: at an exceptional law the target has no gradient (see
``autoeif.exceptional_law``), and this certificate says nothing there.
"""
from __future__ import annotations

from fractions import Fraction
from typing import Any, Dict

from ..ir import Add, Const, Indicator, IRNode, Mul, Nuisance, Obs, Pow, Select, StrictStep
from ..spec import ProblemSpec
from .lean_codegen import CoordMap, lean_expr, lean_lambda
from .lean_names import lean_function_name, lean_name

NS = "AutoEIF.SelectedMaximum"


def names(spec: ProblemSpec) -> Dict[str, Any]:
    """Coordinate and nuisance names, from the ESTIMAND (never the candidate).

    The prelude's arm "1" is the FIRST declared level and arm "0" the second;
    the nuisance names are the pipeline's own (``m<tag>``, ``pi<tag>``).
    """
    from ..pipeline import _tag

    p = spec.estimand.params
    a, b = p["levels"]
    return {"out": p["outcome"], "trt": p["treatment"], "cov": p["covariate"],
            "m1": f"m{_tag(a)}", "m0": f"m{_tag(b)}",
            "pi1": f"pi{_tag(a)}", "pi0": f"pi{_tag(b)}", "l1": a, "l0": b}


def _spelled(n: Dict[str, Any]) -> Dict[str, Any]:
    """``n`` with the names that become Lean binders spelled for the certificate.

    ``names`` keeps the specification's own spellings, which the IR is built
    from; the text of the generated declarations uses this view.
    """
    return {**n, **{k: lean_name(n[k]) for k in ("out", "trt", "cov")},
            **{k: lean_function_name(n[k]) for k in ("m1", "m0", "pi1", "pi0")}}


def optimal_rule_representer_for(spec: ProblemSpec) -> IRNode:
    """The compiled derivative's representer, built from the ESTIMAND alone.

        K(o) = Σ_r 1{μ_r(x) > μ_{r'}(x)} 1{t = r} (y − μ_r(x)) / π_r(x)
               + max{μ_a(x), μ_b(x)}
    """
    n = names(spec)
    x = Obs(n["cov"])
    m1, m0 = Nuisance(n["m1"], (x,)), Nuisance(n["m0"], (x,))
    pi1, pi0 = Nuisance(n["pi1"], (x,)), Nuisance(n["pi0"], (x,))

    def arm(mu, other, pi, lvl):
        return Mul((
            StrictStep(Add((mu, Mul((Const(Fraction(-1)), other))))),
            Indicator(Obs(n["trt"]), Fraction(lvl)),
            Pow(pi, -1),
            Add((Obs(n["out"]), Mul((Const(Fraction(-1)), mu)))),
        ))

    return Add((arm(m1, m0, pi1, n["l1"]), arm(m0, m1, pi0, n["l0"]),
                Select("max", (m1, m0))))


def _fns(n) -> str:
    s = _spelled(n)
    return (f"{s['cov']} {s['trt']} {s['out']} {s['m1']} {s['m0']} "
            f"{s['pi1']} {s['pi0']}")


def _fn_sig(n) -> str:
    s = _spelled(n)
    return (f"({s['cov']} {s['trt']} {s['out']} : Ω → ℝ) "
            f"({s['m1']} {s['m0']} {s['pi1']} {s['pi0']} : ℝ → ℝ)")


def law_args(n) -> str:
    """The seven Ω → ℝ arguments of ``SelectedMaximumLaw`` after ``mSub``."""
    s = _spelled(n)
    cov = s["cov"]
    i1 = lean_expr(Indicator(Obs(n["trt"]), Fraction(n["l1"])))
    i0 = lean_expr(Indicator(Obs(n["trt"]), Fraction(n["l0"])))
    return (f"(fun ω => {s['m1']} ({cov} ω)) (fun ω => {s['m0']} ({cov} ω)) "
            f"(fun ω => {s['pi1']} ({cov} ω)) (fun ω => {s['pi0']} ({cov} ω)) "
            f"(fun ω => {i1}) (fun ω => {i0}) {s['out']}")


def hyp_binders(n) -> str:
    """The law hypothesis and the declared uniqueness -- the only hypotheses.

    Neither mentions a candidate, an influence function, a tangent space or
    efficiency. ``hUnique`` is ``unique_argmax_almost_surely``, verbatim.
    """
    s = _spelled(n)
    return (f"(ε : ℝ) (h : {NS}.SelectedMaximumLaw P mSub {law_args(n)} ε)\n"
            f"    (hUnique : ∀ᵐ ω ∂P, {s['m1']} ({s['cov']} ω) ≠ {s['m0']} ({s['cov']} ω))")


_SIG = ("(mSub : MeasurableSpace Ω) [m₀ : MeasurableSpace Ω] (P : Measure Ω) "
        "[IsProbabilityMeasure P]")
_AMBIENT = "[m₀ : MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P]"
_TYPE_PREFIX = "∀ {Ω : Type*} " + _SIG
_AMBIENT_PREFIX = "∀ {Ω : Type*} " + _AMBIENT
TOP = "(⊤ : Submodule ℝ ↥(L2ZeroMean P))"


def _cand_args(n) -> str:
    return f"mSub P {_fns(n)} ε h hUnique"


def _memlp(n) -> str:
    return f"(hRepr_memLp mSub P {_fns(n)} ε h hUnique)"


def psi_coords(n) -> CoordMap:
    """``psi_plug`` IS ``Ψ(P) = ∫ max{μ_a, μ_b} dP``: the prelude's ``psi``."""
    s = _spelled(n)
    psi = (f"({NS}.psi P (fun ω => {s['m1']} ({s['cov']} ω)) "
           f"(fun ω => {s['m0']} ({s['cov']} ω)))")
    return CoordMap(param={"psi_plug": psi})


def expected_type(spec: ProblemSpec) -> str:
    """The headline ∀-type, rebuilt from the SPECIFICATION (no shared text)."""
    n = names(spec)
    return (
        f"{_TYPE_PREFIX} {_fn_sig(n)}\n    {hyp_binders(n)},\n"
        f"  Pathwise.IsEfficientInfluenceFunction\n"
        f"    P {TOP}\n"
        f"    (deriv P {_fns(n)} {_memlp(n)} {TOP})\n"
        f"    (candidate {_cand_args(n)}).toL2ZeroMean"
    )


def candidate_binding(spec: ProblemSpec, candidate: IRNode) -> str:
    n = names(spec)
    return (f"{_TYPE_PREFIX} {_fn_sig(n)}\n    {hyp_binders(n)},\n"
            f"  (candidate {_cand_args(n)}).raw = "
            f"{lean_lambda(candidate, coords=psi_coords(n))}")


def hrepr_binding(spec: ProblemSpec) -> str:
    n = names(spec)
    return (f"∀ {{Ω : Type*}} {_fn_sig(n)},\n"
            f"  hRepr {_fns(n)} = {lean_lambda(optimal_rule_representer_for(spec))}")


def deriv_binding(spec: ProblemSpec, scale: str = "") -> str:
    """`deriv` IS ⟪hRepr, ·⟫ on T. ``scale`` exists only for the refusal test."""
    n = names(spec)
    rhs = (f"(_root_.innerSL ℝ (hh.toLp (hRepr {_fns(n)}))).comp\n"
           f"      ((L2ZeroMean P).subtypeL.comp T.subtypeL)")
    if scale:
        rhs = f"({scale} : ℝ) • ({rhs})"
    return (f"{_AMBIENT_PREFIX} {_fn_sig(n)}\n"
            f"    (hh : MemLp (hRepr {_fns(n)}) 2 P) (T : Submodule ℝ ↥(L2ZeroMean P)),\n"
            f"  deriv P {_fns(n)} hh T = {rhs}")


#: Unfold the prelude's strict objects to `if`s and `max`; `max_comm` puts both
#: sides' `max` in one order. Every `if` is then split and each branch closed
#: by algebra, or refuted because its branch conditions are contradictory.
_UNFOLD = (f"{NS}.candidateRawStrict, {NS}.hReprStrict, {NS}.residualTerm, "
           f"{NS}.selStrict₁, {NS}.selStrict₀, {NS}.plugIn, {NS}.strictStep, max_comm")


def body(spec: ProblemSpec, candidate: IRNode) -> str:
    """Everything after the prelude, inside ``namespace AutoEIF.Generated``."""
    n = names(spec)
    fns, sig = _fns(n), _fn_sig(n)
    la = law_args(n)
    h_term = lean_lambda(optimal_rule_representer_for(spec))
    raw = lean_lambda(candidate, coords=psi_coords(n))
    sp = _spelled(n)
    cov = sp["cov"]
    pos = (f"  have hp1 : {sp['pi1']} ({cov} ω) ≠ 0 := ne_of_gt (lt_of_lt_of_le h.eps_pos h1)\n"
           f"  have hp0 : {sp['pi0']} ({cov} ω) ≠ 0 := ne_of_gt (lt_of_lt_of_le h.eps_pos h0)\n")
    # `ring1`, never `ring`: `ring` falls back to `ring_nf` instead of
    # failing, which would stop `first` on a branch it cannot close.
    # One line: a `|` alternative on a continuation line parses as a new
    # command, silently dropping it.
    close = ("  split_ifs <;> first | (exfalso; linarith) | ring1 "
             "| (field_simp; ring1) | linarith")
    return f'''
/-- The compiled derivative's representer, rendered from the canonical IR built
from the ESTIMAND. Never from the candidate. -/
noncomputable def hRepr {sig} : Ω → ℝ :=
  {h_term}

/-- `hRepr` IS the prelude's strict representer, pointwise. No hypothesis:
both sides divide by the same propensities. -/
theorem hRepr_eq_strict {sig} :
    hRepr {fns} = {NS}.hReprStrict {la} := by
  funext ω
  simp only [hRepr, {_UNFOLD}]
{close}

/-- Under the declared uniqueness, `hRepr` is a.e. the prelude's `Step`
representer -- the one `derivCLM` is built from. -/
theorem hRepr_ae_eq {_AMBIENT} {sig}
    (hUnique : ∀ᵐ ω ∂P, {sp['m1']} ({cov} ω) ≠ {sp['m0']} ({cov} ω)) :
    hRepr {fns} =ᵐ[P] {NS}.hRepr {la} := by
  rw [hRepr_eq_strict]
  exact ({NS}.hRepr_ae_eq_strict (P := P)
    (pi1 := fun ω => {sp['pi1']} ({cov} ω)) (pi0 := fun ω => {sp['pi0']} ({cov} ω))
    (I1 := (fun ω => {lean_expr(Indicator(Obs(n['trt']), Fraction(n['l1'])))}))
    (I0 := (fun ω => {lean_expr(Indicator(Obs(n['trt']), Fraction(n['l0'])))}))
    (Y := {sp['out']}) hUnique).symm

/-- Square-integrability of `hRepr`: a CONCLUSION, transported from the
prelude's `hRepr_memLp` (proved from the law) along `hRepr_ae_eq`. -/
theorem hRepr_memLp {_SIG} {sig}
    {hyp_binders(n)} :
    MemLp (hRepr {fns}) 2 P :=
  MemLp.ae_eq (hRepr_ae_eq P {fns} hUnique).symm ({NS}.hRepr_memLp h)

/-- **The pathwise derivative**, `dψ(g) = ⟪hRepr, g⟫`, from the COMPILED
representer only. -/
noncomputable def deriv {_AMBIENT} {sig}
    (hh : MemLp (hRepr {fns}) 2 P) (T : Submodule ℝ ↥(L2ZeroMean P)) : ↥T →L[ℝ] ℝ :=
  (_root_.innerSL ℝ (hh.toLp (hRepr {fns}))).comp
    ((L2ZeroMean P).subtypeL.comp T.subtypeL)

/-- AutoEIF's candidate equals the prelude's strict candidate wherever both
propensities are positive, which the law hypothesis gives almost surely. -/
theorem candidate_raw_ae_eq {_SIG} {sig}
    (ε : ℝ) (h : {NS}.SelectedMaximumLaw P mSub {la} ε) :
    ({raw}) =ᵐ[P] {NS}.candidateRawStrict P {la} := by
  filter_upwards [h.pi1_lb, h.pi0_lb] with ω h1 h0
{pos}  simp only [{_UNFOLD}]
{close}

/-- AutoEIF's candidate as a StatLean `CandidateIF`: its obligations are
TRANSPORTED from the prelude's strict candidate, not assumed. -/
noncomputable def candidate {_SIG} {sig}
    {hyp_binders(n)} : CandidateIF P where
  raw := {raw}
  memLp2 := MemLp.ae_eq (candidate_raw_ae_eq mSub P {fns} ε h).symm
    ({NS}.candidateStrict h hUnique).memLp2
  mean_zero :=
    (integral_congr_ae (candidate_raw_ae_eq mSub P {fns} ε h)).trans
      ({NS}.candidateStrict h hUnique).mean_zero

/-- **Headline.** The candidate is the efficient influence function of the
compiled derivative on the full tangent space, at every law satisfying the
eighteen law-level fields AND the declared `unique_argmax_almost_surely`. -/
theorem autoeif_certificate {_SIG} {sig}
    {hyp_binders(n)} :
    Pathwise.IsEfficientInfluenceFunction P {TOP}
      (deriv P {fns} {_memlp(n)} {TOP})
      (candidate {_cand_args(n)}).toL2ZeroMean := by
  have hc : (candidate {_cand_args(n)}).toL2ZeroMean
      = ({NS}.candidateStrict h hUnique).toL2ZeroMean :=
    CandidateIF.toL2ZeroMean_eq_of_aeEq (candidate_raw_ae_eq mSub P {fns} ε h)
  have hL : {_memlp(n)}.toLp (hRepr {fns})
      = ({NS}.hRepr_memLp h).toLp ({NS}.hRepr {la}) :=
    MemLp.toLp_congr _ _ (hRepr_ae_eq P {fns} hUnique)
  have hd : deriv P {fns} {_memlp(n)} {TOP} = {NS}.derivCLM h {TOP} := by
    simp only [deriv, {NS}.derivCLM, hL]
  rw [hc, hd]
  exact {NS}.selected_maximum_isEIF_strict_convention h hUnique
'''
