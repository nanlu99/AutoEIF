"""Moving-weight conditional mixture source derivative only.

This is NOT an influence function, a representer, a centering or efficiency
claim, a candidate certificate, or a benchmark-row upgrade. The differentiated
curve reads every conditional object and the outer averaging measure at the
path law; the rate is returned in the tilted-weight moment alphabet and is not
reduced to a representer. The oracle below is exact rational arithmetic with no
AutoEIF import, no float and no helper shared with the Lean proof.
"""
from __future__ import annotations

import copy
import json
import os
import shutil
from fractions import Fraction as F
from pathlib import Path

import pytest
from _artifact_dir import artifact_dir
from test_joined_condexp_integrable_path import _compile, _digest, _save

from autoeif.formal import containment
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.runner import STANDARD_AXIOMS, parse_axioms

_REPO = Path(__file__).resolve().parents[1]
_H = "MovingMixtureWeightSource"
_N = "AutoEIF.MovingMixtureWeightContract"
#: Compile order, each module pinned by SHA-256. The entry for the module
#: under test (_H) is last. A pin that still contains the placeholder "@@"
#: fails the fixture.
_PINS = {
    "CondExpPath":
        "6f103081a724f04297d3df4c61604909c71c602feed67659d0cd8ffd232d083f",
    "CondExpIntegrablePath":
        "e63cf6d6761504bd6c96766f5d7d6bba386e49db03ebc5c3c5a414386687240c",
    "SelectedRatioIntegral":
        "3caf82e3170e160bf6730462d216e6d1afef88b136b406d2132380ec536a7b09",
    "SelectedMeanPath":
        "66d2519478aabdb1341c4610159ceabe6c40daaa8ae27c8376d09e54204b7fae",
    "PositiveWeightedMeanSource":
        "dde7452af30a92d60544ab005ae891e9c10f0dac013c91cf3fbd127aa2b08688",
    "ConditionalWeightedSupport":
        "f8771171bc62cade858e742380fa3593659d6de5e0589b8ee2f839597329e0d4",
    "ComplementaryConditionalBranches":
        "d1e665026abd7f6e1428cd6c6fdd19026a1c55f3651a67104524ecd7942bde65",
    _H: "8031804c7f88df7ca3554ab2781aea644d48a742c4a7bc871060b0eda4a2a8a3",
}


def _mixture(point: str, bound: str, law: str) -> dict:
    """Literal Lean text for one independent restatement of the mixture.

    Each restatement gets its own point and bound variable names, so every
    mutation anchor below occurs exactly once in the contract file even though
    the moving conditional propensity itself occurs five times per restatement.
    """
    p = f"({law}[I | m]) {point}"
    n1 = f"({law}[fun {bound} => I {bound} * g {bound} | m]) {point}"
    n0 = f"({law}[fun {bound} => (1 - I {bound}) * g {bound} | m]) {point}"
    d = f"(δ * {p} + (1 - {p}))"
    w = f"δ * I {bound} + (1 - I {bound})"
    a1 = f"({n1} / {p}) *\n        (δ * {p} / {d})"
    a0 = f"({n0} / (1 - {p})) *\n        ((1 - {p}) / {d})"
    return {
        "p": p, "n1": n1, "n0": n0, "d": d, "w": w, "a1": a1, "a0": a0,
        "weight_factor": f"(δ * {p} / {d})",
        "sum": a1 + " +\n      " + a0,
        "rhs": (f"({law}[fun {bound} => ({w}) * g {bound} | m]) {point} /\n"
                f"      ({law}[fun {bound} => {w} | m]) {point}"),
    }


def _rate(point: str, bound: str) -> dict:
    """Literal Lean text for the baseline rate, expanded, with no proof let."""
    w = f"δ * I {bound} + (1 - I {bound})"
    a = f"(P[fun {bound} => ({w}) * g {bound} | m]) {point}"
    b = f"(P[fun {bound} => ({w}) * g {bound} * s {bound} | m]) {point}"
    d = f"(P[fun {bound} => {w} | m]) {point}"
    c = f"(P[fun {bound} => ({w}) * s {bound} | m]) {point}"
    return {
        "A": a, "B": b, "D": d, "C": c,
        "correction": f"{a} * {c} / ({d})^2",
        "expr": (f"s {point} * {a} / {d} + {b} / {d} -\n      "
                 f"{a} * {c} / ({d})^2"),
    }


_PATH = "(affinePath P s t)"
_D = _mixture("x", "y", _PATH)
_O = _mixture("a", "b", _PATH)
_C = _mixture("z", "u", _PATH)
_R = _rate("ω", "v")
_RO = _rate("κ", "e")
_D_INTEGRAL = f"∫ x,\n      {_D['sum']} ∂(affinePath P s t)"
_O_INTEGRAL = f"∫ a,\n      {_O['sum']} ∂(affinePath P s t)"
_C_LHS = f"∫ z,\n      {_C['sum']} ∂(affinePath P s t)"
_C_RHS = f"∫ z, {_C['rhs']}\n      ∂(affinePath P s t)"

_CONTRACT = r"""import AutoEIF.MovingMixtureWeightSource

open MeasureTheory
open scoped ENNReal
open AutoEIF.CondExpPath

namespace AutoEIF.MovingMixtureWeightContract

variable {Ω : Type*} {m₀ : MeasurableSpace Ω}

/-- Independent restatement of the moving-weight mixture source derivative.
Both arm means, both mixture weights and the outer measure are read at the
path law. The rate is written out; no implementation let is relied on. No
overlap, bounded outcome, candidate, centering or efficiency premise appears,
and `l` bounds the WEIGHT, never the conditional selection mass. -/
theorem derivative {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] (R : Measure[m₀] Ω)
    (m₁ : MeasurableSpace Ω)
    (I g s : Ω → ℝ) (δ : ℝ) (hδ : 0 < δ)
    {l K : ℝ} (hl : 0 < l) (hl₁ : l ≤ 1) (hlδ : l ≤ δ)
    (hK₁ : 1 ≤ K) (hKδ : δ ≤ K)
    (hI : Measurable[m₀] I) (hIb : ∀ ω, 0 ≤ I ω ∧ I ω ≤ 1)
    (hg : Integrable g P)
    {M : ℝ} (hM : 0 < M) (hs : Measurable[m₀] s) (hsb : ∀ ω, |s ω| ≤ M)
    (hsmean : ∫ ω, s ω ∂P = 0) :
    HasDerivAt
      (fun t : ℝ => """ + _D_INTEGRAL + r""")
      (∫ ω, """ + _R["expr"] + r""" ∂P) 0 := by
  exact AutoEIF.MovingMixtureWeightSource.hasDerivAt_movingMixtureWeight_affine
    hm P I g s δ hδ hl hl₁ hlδ hK₁ hKδ hI hIb hg hM hs hsb hsmean

/-- The same derivative with NO premise on the mixture parameter beyond
`0 < δ`. This is the statement that settles the overlap question for this
shape: the tilted weight is bounded away from zero for every `δ > 0`, so the
kernel's strictly positive conditional denominator is automatic even where the
conditional selection mass is `0` or `1`. -/
theorem derivative_of_pos {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] (R : Measure[m₀] Ω)
    (I g s : Ω → ℝ) (δ : ℝ) (hδ : 0 < δ)
    (hI : Measurable[m₀] I) (hIb : ∀ ω, 0 ≤ I ω ∧ I ω ≤ 1)
    (hg : Integrable g P)
    {M : ℝ} (hM : 0 < M) (hs : Measurable[m₀] s) (hsb : ∀ ω, |s ω| ≤ M)
    (hsmean : ∫ ω, s ω ∂P = 0) :
    HasDerivAt
      (fun t : ℝ => """ + _O_INTEGRAL + r""")
      (∫ κ, """ + _RO["expr"] + r""" ∂P) 0 := by
  exact
    AutoEIF.MovingMixtureWeightSource.hasDerivAt_movingMixtureWeight_affine_of_pos
      hm P I g s δ hδ hI hIb hg hM hs hsb hsmean

/-- Independent restatement of the per-path-time collapse. Both sides are read
at the path law and the outer integral is against the path law; nothing is
frozen at `P` and no common null set for the family is asserted. -/
theorem collapse {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] (R : Measure[m₀] Ω)
    (I g s : Ω → ℝ) (δ : ℝ) (hδ : 0 < δ)
    (hI : Measurable[m₀] I) (hIb : ∀ ω, 0 ≤ I ω ∧ I ω ≤ 1)
    (hg : Integrable g P)
    {M : ℝ} (hM : 0 < M) (hs : Measurable[m₀] s) (hsb : ∀ ω, |s ω| ≤ M)
    {t : ℝ} (ht : |t| < 1 / M) :
    (""" + _C_LHS + r""") =
      """ + _C_RHS + r""" := by
  exact
    AutoEIF.MovingMixtureWeightSource.integral_mixture_eq_tiltedWeight_affinePath
      hm P I g s δ hδ hI hIb hg hM hs hsb ht

/-- Independent restatement of the pointwise two-sided weight bound. This is
where the strictly positive lower bound comes from, and it is a statement about
the weight alone: no measure and no conditional expectation occurs. -/
theorem weight_bounds {δ l K : ℝ} (hl₁ : l ≤ 1) (hlδ : l ≤ δ)
    (hK₁ : 1 ≤ K) (hKδ : δ ≤ K) {I : Ω → ℝ}
    (hIb : ∀ ω, 0 ≤ I ω ∧ I ω ≤ 1) (ω : Ω) :
    l ≤ δ * I ω + (1 - I ω) ∧ δ * I ω + (1 - I ω) ≤ K := by
  exact AutoEIF.MovingMixtureWeightSource.tiltedWeight_bounds
    hl₁ hlδ hK₁ hKδ hIb ω

/-- Independent restatement of the degenerate weight value. This is the
POINTWISE weight collapse at the degenerate parameter and nothing more; it is
not the reduction of the derivative to the ordinary mean's derivative, which
the module does not prove. -/
theorem degenerate_weight (I : Ω → ℝ) (ω : Ω) :
    (1 : ℝ) * I ω + (1 - I ω) = 1 := by
  exact AutoEIF.MovingMixtureWeightSource.tiltedWeight_at_one I ω

end AutoEIF.MovingMixtureWeightContract
"""

_THEOREMS = (
    "AutoEIF.ComplementaryConditionalBranches.selected_mixture_eq_weighted_condExp",
    "AutoEIF.ComplementaryConditionalBranches."
    "integral_selected_mixture_eq_integral_weighted_condExp",
    "AutoEIF.PositiveWeightedMeanSource.hasDerivAt_positiveWeightedMean_affine",
) + tuple(f"AutoEIF.{_H}.{name}" for name in (
    "tiltedWeight_bounds",
    "tiltedWeight_at_one",
    "measurable_tiltedWeight",
    "integral_mixture_eq_tiltedWeight_affinePath",
    "hasDerivAt_movingMixtureWeight_affine",
    "hasDerivAt_movingMixtureWeight_affine_of_pos",
)) + tuple(f"{_N}.{name}" for name in (
    "derivative", "derivative_of_pos", "collapse", "weight_bounds",
    "degenerate_weight"))
_AUDIT = "import MovingMixtureWeightContract\n" + "\n".join(
    f"#print axioms {t}" for t in _THEOREMS) + "\n"

# Each mutation keeps the file well formed and changes the intended mechanism,
# so the kernel must reject it on a type mismatch rather than on a name or
# parse error. `frozen_propensity` and `frozen_outer_law` are both invisible
# at t = 0, which is why the oracle below discriminates them at t = 1/8 and
# never at the baseline.
_MUTATIONS = {
    # Freeze the moving conditional propensity inside the mixture WEIGHT.
    "frozen_propensity": (
        _D["weight_factor"],
        _D["weight_factor"].replace(f"δ * {_D['p']} /", "δ * (P[I | m]) x /", 1)),
    # Freeze the outer averaging measure of the differentiated curve.
    "frozen_outer_law": (
        f"{_D['a0']} ∂(affinePath P s t)", f"{_D['a0']} ∂P"),
    # Freeze the selected arm numerator's law on the LEFT of the derivative.
    "frozen_arm_numerator_law": (
        _D["n1"], _D["n1"].replace("(affinePath P s t)[", "P[")),
    # Condition the complementary arm on an unrelated sigma-algebra.
    "wrong_conditioning_sigma": (
        _D["n0"], _D["n0"].replace("| m]", "| m₁]")),
    # Freeze the outer law of the collapse's right-hand side.
    "frozen_collapse_outer_law": (
        f"{_C['rhs']}\n      ∂(affinePath P s t)", f"{_C['rhs']}\n      ∂P"),
    # Evaluate the collapse's right-hand side at an unrelated argument law.
    "wrong_argument_law": (
        _C["rhs"], _C["rhs"].replace("(affinePath P s t)[", "(affinePath R s t)[")),
    # Attach the tilt to the complementary arm in the baseline rate. The
    # anchor carries the leading score factor because A occurs twice.
    "wrong_delta_arm_in_rate": (
        f"s ω * {_R['A']} / {_R['D']}",
        f"s ω * {_R['A'].replace('δ * I v + (1 - I v)', 'I v + δ * (1 - I v)')}"
        f" / {_R['D']}"),
    # Reverse the sign of the denominator correction.
    "wrong_correction_sign": (
        f"{_R['D']} -\n      {_R['correction']}",
        f"{_R['D']} +\n      {_R['correction']}"),
    # Drop the square from the correction's denominator.
    "wrong_denominator_power": (
        f"({_R['D']})^2", f"({_R['D']})"),
    # Weaken the premise the positive lower bound is derived from.
    "weakened_weight_bound_premise": (
        "(hl₁ : l ≤ 1) (hlδ : l ≤ δ)\n    (hK₁ : 1 ≤ K) (hKδ : δ ≤ K) {I : Ω → ℝ}",
        "(hl₁ : l ≤ 2) (hlδ : l ≤ δ)\n    (hK₁ : 1 ≤ K) (hKδ : δ ≤ K) {I : Ω → ℝ}"),
}

# ---------------------------------------------------------------------------
# Independent finite oracle. Exact rationals, no AutoEIF code, no floats, and
# no helper shared with the Lean proof. Three conditioning cells: one with zero
# conditional selection mass, one with full conditional selection mass, and one
# strictly mixed cell whose conditional propensity genuinely MOVES along the
# path. The two endpoint cells are what show no overlap is needed.
# ---------------------------------------------------------------------------
_CELLS = (0, 0, 1, 1, 2, 2)
_G = tuple(map(F, (-3, 5, -4, 7, -2, 6)))
_BINARY = tuple(map(F, (0, 0, 1, 1, 0, 1)))
_FRACTIONAL = (F(0), F(0), F(1), F(1), F(1, 4), F(3, 4))
#: Score bound M = 5, so every tilt below satisfies |t| < 1/M.
_SCORE = tuple(map(F, (5, -1, 2, -3, 1, -1)))
_M = F(5)
_BASE = tuple(F(v, 12) for v in (1, 3, 2, 1, 1, 4))
#: A second law whose score is NOT mean zero, so its tilts are finite positive
#: measures rather than probabilities. The collapse and the quotient-rule rate
#: are insensitive to that, which is evidence they do not use normalisation.
_CHANGED = tuple(F(v, 12) for v in (2, 1, 1, 3, 4, 1))
_LAWS = {"baseline": _BASE, "changed": _CHANGED}
#: The tilt grid, including a tilt below one and both signs.
_DELTAS = (F(1, 2), F(1), F(2), F(5))
_TILTS = (F(1, 8), F(1, 10), F(-1, 10), F(-1, 8), F(1, 100))
#: Hand-computed baseline values of the functional at t = 0.
_BASELINE_VALUE = {
    "binary": {F(1, 2): F(83, 36), F(1): F(11, 4), F(2): F(329, 108),
               F(5): F(821, 252)},
    "fractional": {F(1, 2): F(827, 324), F(1): F(11, 4), F(2): F(1153, 396),
                   F(5): F(329, 108)},
}
#: Hand-computed baseline rates for the binary selection.
_BASELINE_RATE = {F(1, 2): F(-853, 108), F(1): F(-31, 4),
                  F(2): F(-7309, 972), F(5): F(-38581, 5292)}


def _div(a, b):
    return a / b if b else F(0)


def _tilted(law, t):
    return tuple(q * (1 + t * sc) for q, sc in zip(law, _SCORE))


def _cell(law, cell):
    return [k for k in range(len(_CELLS)) if _CELLS[k] == cell]


def _weight(selection, delta, swap=False):
    return tuple((i + delta * (1 - i)) if swap else (delta * i + (1 - i))
                 for i in selection)


def _weighted_functional(law, selection, delta, t, swap=False,
                         frozen_outer=False):
    """The collapsed functional: outer average of one conditional ratio."""
    tilt, w, total = _tilted(law, t), _weight(selection, delta, swap), F(0)
    for cell in (0, 1, 2):
        idx = _cell(law, cell)
        num = sum((tilt[k] * w[k] * _G[k] for k in idx), F(0))
        den = sum((tilt[k] * w[k] for k in idx), F(0))
        mass = sum(((law if frozen_outer else tilt)[k] for k in idx), F(0))
        total += mass * _div(num, den)
    return total


def _cell_mixture(law, selection, delta, t, cell, frozen_propensity=False,
                  frozen_arm=False, dropped_arm=False):
    """One cell of the mixture, written in the MOVING branch-weight form."""
    tilt, idx = _tilted(law, t), _cell(law, cell)
    mass = sum((tilt[k] for k in idx), F(0))
    p = sum((tilt[k] * selection[k] for k in idx), F(0)) / mass
    n1 = sum((tilt[k] * selection[k] * _G[k] for k in idx), F(0)) / mass
    n0 = sum((tilt[k] * (1 - selection[k]) * _G[k] for k in idx), F(0)) / mass
    mass0 = sum((law[k] for k in idx), F(0))
    p0 = sum((law[k] * selection[k] for k in idx), F(0)) / mass0
    n10 = sum((law[k] * selection[k] * _G[k] for k in idx), F(0)) / mass0
    weight_p = p0 if frozen_propensity else p
    numerator = n10 if frozen_arm else n1
    den = delta * weight_p + 1 - weight_p
    arm1 = _div(numerator, p) * _div(delta * weight_p, den)
    arm0 = _div(n0, 1 - p) * _div(1 - p, den)
    return mass, (arm1 if dropped_arm else arm1 + arm0), p


def _mixture_functional(law, selection, delta, t, **kwargs):
    return sum((mass * value for mass, value, _p in
                (_cell_mixture(law, selection, delta, t, cell, **kwargs)
                 for cell in (0, 1, 2))), F(0))


def _moments(law, selection, delta, swap=False):
    """(mass, A, B, D, C, score mass) per cell, at the baseline law."""
    w, out = _weight(selection, delta, swap), []
    for cell in (0, 1, 2):
        idx = _cell(law, cell)
        mass = sum((law[k] for k in idx), F(0))
        out.append((
            mass,
            sum((law[k] * w[k] * _G[k] for k in idx), F(0)) / mass,
            sum((law[k] * w[k] * _G[k] * _SCORE[k] for k in idx), F(0)) / mass,
            sum((law[k] * w[k] for k in idx), F(0)) / mass,
            sum((law[k] * w[k] * _SCORE[k] for k in idx), F(0)) / mass,
            sum((law[k] * _SCORE[k] for k in idx), F(0))))
    return out


def _rate_terms(law, selection, delta, swap=False):
    """The three terms of the theorem's rate, each integrated separately."""
    outer = numerator = correction = wrong_power = F(0)
    for mass, a, b, d, c, score_mass in _moments(law, selection, delta, swap):
        outer += score_mass * a / d
        numerator += mass * b / d
        correction += mass * a * c / d ** 2
        wrong_power += mass * a * c / d
    return outer, numerator, correction, wrong_power


def _rate_direct(law, selection, delta, swap=False, frozen_outer=False):
    """The rate again, by exact affine-coefficient differentiation of the
    collapsed functional. No conditional-moment formula is used, so this is an
    independent route to the same number."""
    w, total = _weight(selection, delta, swap), F(0)
    for cell in (0, 1, 2):
        idx = _cell(law, cell)
        m0 = sum((law[k] for k in idx), F(0))
        m1 = F(0) if frozen_outer else sum(
            (law[k] * _SCORE[k] for k in idx), F(0))
        a0 = sum((law[k] * w[k] * _G[k] for k in idx), F(0))
        a1 = sum((law[k] * w[k] * _G[k] * _SCORE[k] for k in idx), F(0))
        d0 = sum((law[k] * w[k] for k in idx), F(0))
        d1 = sum((law[k] * w[k] * _SCORE[k] for k in idx), F(0))
        total += ((m1 * a0 + m0 * a1) * d0 - (m0 * a0) * d1) / d0 ** 2
    return total


def test_oracle_model_is_admissible_and_nondegenerate():
    assert sum(_BASE) == 1 and sum(_CHANGED) == 1
    assert all(q > 0 for q in _BASE) and all(q > 0 for q in _CHANGED)
    assert max(abs(sc) for sc in _SCORE) == _M
    assert all(abs(t) < 1 / _M for t in _TILTS)
    # Probability-path legality holds for the baseline law only.
    assert sum((q * sc for q, sc in zip(_BASE, _SCORE)), F(0)) == 0
    assert sum((q * sc for q, sc in zip(_CHANGED, _SCORE)), F(0)) != 0
    # EVERY cell's outer mass moves, so the outer law is genuinely in motion.
    for cell in (0, 1, 2):
        assert sum((_BASE[k] * _SCORE[k] for k in _cell(_BASE, cell)), F(0)) != 0
    for selection in (_BINARY, _FRACTIONAL):
        assert all(0 <= i <= 1 for i in selection)
        # Both total-division endpoints are present at every path time, which
        # is what shows the identity is not a disguised overlap assumption.
        for t in (F(0), *_TILTS):
            assert _cell_mixture(_BASE, selection, F(2), t, 0)[2] == 0
            assert _cell_mixture(_BASE, selection, F(2), t, 1)[2] == 1
        # The mixed cell's conditional propensity MOVES: the mixture weights
        # are genuinely law-dependent, so freezing them is a real mutation.
        rest = _cell_mixture(_BASE, selection, F(2), F(0), 2)[2]
        assert 0 < rest < 1
        for t in _TILTS:
            assert _cell_mixture(_BASE, selection, F(2), t, 2)[2] != rest
        # No cell's conditional ratio is affine in t at a tilted weight, so a
        # first-order convergence assertion is not vacuous.
        for delta in (F(1, 2), F(2), F(5)):
            for _mass, a, b, d, c, _sm in _moments(_BASE, selection, delta):
                assert a * c != b * d


@pytest.mark.parametrize("law_name", tuple(_LAWS))
@pytest.mark.parametrize("delta", _DELTAS)
def test_exact_collapse_and_rate(law_name, delta):
    law = _LAWS[law_name]
    for name, selection in (("binary", _BINARY), ("fractional", _FRACTIONAL)):
        # The collapse, at the baseline AND at every admissible path time.
        for t in (F(0), *_TILTS):
            mixture = _mixture_functional(law, selection, delta, t)
            assert mixture == _weighted_functional(law, selection, delta, t)
        if law_name == "baseline":
            assert _mixture_functional(law, selection, delta, F(0)) == \
                _BASELINE_VALUE[name][delta]
        # The theorem's rate equals the exact derivative of the functional,
        # by two independent routes.
        outer, numerator, correction, wrong_power = _rate_terms(
            law, selection, delta)
        rate = outer + numerator - correction
        assert rate == _rate_direct(law, selection, delta)
        if law_name == "baseline" and name == "binary":
            assert rate == _BASELINE_RATE[delta]
        # Rate-level discriminators.
        assert outer + numerator != rate          # missing correction
        assert outer + numerator + correction != rate   # reversed sign
        assert outer + 2 * numerator - correction != rate
        if delta != 1:
            # At an untilted weight D = 1, so the power and the arm exchange
            # are inert BY CONSTRUCTION and carry no information there.
            assert outer + numerator - wrong_power != rate
            swapped = _rate_terms(law, selection, delta, swap=True)
            assert swapped[0] + swapped[1] - swapped[2] != rate
        # The other law gives a different rate, so a wrong-law substitution is
        # discriminated rather than silently absorbed.
        other = _CHANGED if law_name == "baseline" else _BASE
        assert _rate_direct(other, selection, delta) != rate


@pytest.mark.parametrize("delta", _DELTAS)
def test_frozen_mutants_need_a_nonzero_tilt(delta):
    """A frozen nuisance or frozen outer law is INVISIBLE at the baseline."""
    t = F(1, 8)
    for selection in (_BINARY, _FRACTIONAL):
        truth0 = _mixture_functional(_BASE, selection, delta, F(0))
        truth = _mixture_functional(_BASE, selection, delta, t)
        for kwargs in ({"frozen_propensity": True}, {"frozen_arm": True}):
            assert _mixture_functional(_BASE, selection, delta, F(0),
                                       **kwargs) == truth0
            assert _mixture_functional(_BASE, selection, delta, t,
                                       **kwargs) != truth
        assert _weighted_functional(_BASE, selection, delta, F(0),
                                    frozen_outer=True) == truth0
        assert _weighted_functional(_BASE, selection, delta, t,
                                    frozen_outer=True) != truth
        assert _rate_direct(_BASE, selection, delta, frozen_outer=True) != \
            _rate_direct(_BASE, selection, delta)
        assert _mixture_functional(_BASE, selection, delta, t,
                                   dropped_arm=True) != truth
        if delta != 1:
            assert _weighted_functional(_BASE, selection, delta, t,
                                        swap=True) != truth


@pytest.mark.parametrize("selection_name", ("binary", "fractional"))
def test_first_order_convergence_at_a_tilted_weight(selection_name):
    """The secant converges to the rate, and the check is not vacuous."""
    selection = _BINARY if selection_name == "binary" else _FRACTIONAL
    for delta in (F(1, 2), F(2), F(5)):
        rate = _rate_direct(_BASE, selection, delta)
        base = _mixture_functional(_BASE, selection, delta, F(0))
        errors = []
        for k in (1, 2, 3, 4, 5):
            h = F(1, 10 ** k)
            errors.append(abs(
                (_mixture_functional(_BASE, selection, delta, h) - base) / h
                - rate))
        assert errors[0] > 0, "an exactly affine functional makes this vacuous"
        assert all(errors[j + 1] < errors[j] for j in range(len(errors) - 1))
        assert errors[-1] * 10 ** 3 < errors[0]


def test_degenerate_parameter_reduces_to_the_ordinary_mean():
    """At delta = 1 the weight is constantly 1 and the functional IS the mean.

    This is recorded so the degenerate claim cannot be mistaken for new
    content: the target collapses onto an ordinary outcome mean, whose
    derivative is E[g*s]. What is NOT trivial, and is pinned here, is that the
    two extra rate terms cancel exactly rather than vanishing separately.
    """
    for law_name, law in _LAWS.items():
        for selection in (_BINARY, _FRACTIONAL):
            assert all(w == 1 for w in _weight(selection, F(1)))
            for t in (F(0), *_TILTS):
                tilt = _tilted(law, t)
                assert _mixture_functional(law, selection, F(1), t) == \
                    sum((q * gv for q, gv in zip(tilt, _G)), F(0))
            outer, numerator, correction, _wp = _rate_terms(
                law, selection, F(1))
            assert outer == correction and outer != 0
            assert numerator == sum(
                (q * gv * sc for q, gv, sc in zip(law, _G, _SCORE)), F(0))
            assert outer + numerator - correction == numerator
    # The functional is exactly affine in t at delta = 1, which is why the
    # convergence test above excludes this parameter value.
    base = _mixture_functional(_BASE, _BINARY, F(1), F(0))
    rate = _rate_direct(_BASE, _BINARY, F(1))
    assert base == F(11, 4) and rate == F(-31, 4)
    for t in _TILTS:
        assert _mixture_functional(_BASE, _BINARY, F(1), t) == base + t * rate


@pytest.fixture(scope="module")
def moving_mixture_kernel(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("moving_mixture_weight").resolve()
    report = {
        "scope": "MOVING_WEIGHT_CONDITIONAL_MIXTURE_SOURCE_DERIVATIVE_ONLY",
        "original_source_cases_accepted": [],
        "original_D01_D03_binding_proved": False,
        "representer_or_centering_proved": False,
        "covariate_marginal_pullback_proved": False,
        "degenerate_parameter_rate_reduction_proved": False,
        "compiled_external_dependencies_authenticated": False,
        "complete": False, "phase": "SETUP", "stages": {}}
    _save(root, report)
    configured = artifact_dir(__file__)
    if configured:
        dest = Path(configured)
        assert dest.is_absolute() and ".." not in dest.parts
        assert dest != Path("/") and dest.parent.is_dir()
        assert all(not p.is_symlink() for p in (dest, *dest.parents))
        dest.mkdir()

        def retain():
            files = {}
            for source in sorted(root.rglob("*")):
                assert not source.is_symlink()
                if source.is_file() and source.suffix in (".lean", ".json",
                                                          ".txt"):
                    rel = source.relative_to(root)
                    target = dest / rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, target)
                    files[str(rel)] = _digest(target)
            (dest / "retention.json").write_text(
                json.dumps(files, indent=2) + "\n")

        request.addfinalizer(retain)
    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 needs pinned dependencies"
    (root / "AutoEIF").mkdir()
    sources = []
    for name, expected in _PINS.items():
        assert "@@" not in expected, f"unfilled pin placeholder: {name}"
        target = root / "AutoEIF" / f"{name}.lean"
        target.write_bytes((_REPO / "lean/proofs" / target.name).read_bytes())
        assert _digest(target) == expected, f"source drift: {name}"
        sources.append(target)
    contract = root / "MovingMixtureWeightContract.lean"
    contract.write_text(_CONTRACT, encoding="utf-8")
    audit = root / "MovingMixtureWeightAudit.lean"
    audit.write_text(_AUDIT, encoding="utf-8")
    external = DEFAULT_CONFIG.lean_path()
    path = str(root) + os.pathsep + external
    boundary = containment.probe(
        containment.lean_ro_paths(DEFAULT_CONFIG.lean_exe, external))
    report.update(source_sha256={p.name: _digest(p) for p in sources},
                  test_source_sha256=_digest(Path(__file__).resolve()),
                  compile_utilities_sha256=_digest(
                      _REPO / "tests/test_joined_condexp_integrable_path.py"),
                  contract_source_sha256=_digest(contract),
                  audit_source_sha256=_digest(audit),
                  lean_path=path,
                  lean_executable=str(DEFAULT_CONFIG.lean_exe),
                  contained=boundary.available,
                  containment=boundary.mechanism,
                  containment_reason=boundary.reason)
    _save(root, report)
    assert boundary.available or boundary.allowed_uncontained, boundary.reason
    for entry in DEFAULT_CONFIG.lean_path_entries():
        for name in _PINS:
            assert not (entry / "AutoEIF" / f"{name}.olean").exists()
    opts = {"lean_path": path, "boundary": boundary, "report": report}
    for source in sources:
        _compile(root, source, label=source.stem, timeout=1800, **opts)
    _compile(root, contract, label="contract", timeout=900, **opts)
    audited = _compile(root, audit, label="audit", timeout=900, **opts)
    report["axioms"] = {}
    for theorem in _THEOREMS:
        axioms = parse_axioms(audited.stdout + "\n" + audited.stderr, theorem)
        report["axioms"][theorem] = axioms
        _save(root, report)
        assert axioms is not None, f"missing axiom audit: {theorem}"
        assert set(axioms) <= STANDARD_AXIOMS, (theorem, axioms)
    report.update(complete=True, positive_passed=True, phase="COMPLETE")
    _save(root, report)
    shutil.copyfile(root / "receipt.json", root / "positive_receipt.json")
    return root, report, opts


@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("REQUIRE_LEAN") != "1",
                    reason="REQUIRE_LEAN=1 not set: the kernel check compiles Lean modules and needs the pinned Lean environment")
@pytest.mark.parametrize("mutation", (None, *_MUTATIONS))
def test_real_lean_moving_mixture_contract(moving_mixture_kernel, mutation):
    root, positive, original_opts = moving_mixture_kernel
    assert positive["complete"] and positive["positive_passed"]
    if mutation is None:
        return
    before, after = _MUTATIONS[mutation]
    assert _CONTRACT.count(before) == 1, f"ambiguous anchor: {mutation}"
    assert after != before
    text = _CONTRACT.replace(before, after).replace(_N, f"{_N}_{mutation}")
    source = root / f"MovingMixtureWeightMutation_{mutation}.lean"
    source.write_text(text, encoding="utf-8")
    report = copy.deepcopy(positive)
    opts = {**original_opts, "report": report}
    label = f"mutation_{mutation}"
    report.update(complete=False, mutation=mutation,
                  mutation_source_sha256=_digest(source))
    try:
        with pytest.raises(AssertionError, match=f"{label}: Lean exit 1"):
            _compile(root, source, label=label, timeout=900, **opts)
        stage = report["stages"][label]
        assert stage["returncode"] == 1 and stage["olean_sha256"] is None
        transcript = "".join((root / f"{label}.{s}.txt").read_text()
                             for s in ("stdout", "stderr")).lower()
        assert "type mismatch" in transcript
        assert not any(s in transcript for s in (
            "unknown identifier", "unknown module", "does not exist",
            "unexpected token", "unsolved goals", "sorryax"))
        report.update(complete=True, phase="EXPECTED_MUTATION_REJECTION",
                      mutation_status="REJECTED_TYPE_MISMATCH")
        _save(root, report)
    finally:
        shutil.copyfile(root / "receipt.json", root / f"{label}.receipt.json")
