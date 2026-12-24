"""Continuous-coordinate change of measure for a fixed external source.

Execute only with the pinned Lean environment. The explicit
propositions keep the moving argument law in all three of its occurrences --
the weight's denominator, both conditional moments, and the outer measure --
and keep the fixed external measure fixed. Nothing here is a candidate, an
influence function, an efficiency claim, or a benchmark verdict, and no
hypothesis mentions the mass of a coordinate fibre.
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
_H = "ContinuousFixedReferenceSource"
_N = "AutoEIF.ContinuousFixedReferenceContract"
#: SHA-256 of lean/proofs/ContinuousFixedReferenceSource.lean. A change to the module must
#: change this pin; an unexplained move means drift. A placeholder is never a valid pin.
_PIN = "7142417c14909b95b5d20c34702fb993cd71ebdefdfcb1389be30213021469b6"
#: `CoordinateDensityBridge` is recorded in the receipt but deliberately not pinned here:
#: its own test module (test_joined_coordinate_density_bridge.py) holds that pin.
_MODULES = ("CondExpPath", "CondExpIntegrablePath", "SelectedRatioIntegral",
            "FixedSelectedMeanPath", "CoordinateDensityBridge", _H)

# ---------------------------------------------------------------------------
# The contract spells every proposition out, independently of the proof file's
# definitions, so a mutation of either text must be rejected by the kernel
# rather than absorbed by a definition. Bound variable names differ from the
# proof file's throughout, and each theorem uses its own, so that every
# mutation target below occurs exactly once in the contract text.
# ---------------------------------------------------------------------------

_SRC = """∫ ω, (((Q.map X).rnDeriv ((affinePath P s t).map X)) (X ω)).toReal *
          (((affinePath P s t)[fun z => I z * g z | MeasurableSpace.comap X mC]) ω /
            ((affinePath P s t)[I | MeasurableSpace.comap X mC]) ω)
        ∂(affinePath P s t)"""

_RATE = """∫ v, (P[fun y => I y * g y * s y | MeasurableSpace.comap X mC]) v /
            (P[I | MeasurableSpace.comap X mC]) v
          - (P[fun y => I y * g y | MeasurableSpace.comap X mC]) v *
              (P[fun y => I y * s y | MeasurableSpace.comap X mC]) v /
            ((P[I | MeasurableSpace.comap X mC]) v) ^ 2 ∂Q"""

_CONTRACT = r"""import AutoEIF.ContinuousFixedReferenceSource

open MeasureTheory
open scoped ENNReal
open AutoEIF.CondExpPath
open AutoEIF.CoordinateDensityBridge
open AutoEIF.ContinuousFixedReferenceSource

namespace AutoEIF.ContinuousFixedReferenceContract

variable {Ω C : Type*} {m₀ : MeasurableSpace Ω} [mC : MeasurableSpace C]

/-- Independent statement of the sub-sigma-algebra change of measure. The
relative density is an input, so no coordinate, fibre or finiteness notion
appears at all. -/
theorem subalgebra_change_of_measure {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (P Q : Measure[m₀] Ω) (R : Measure[m₀] Ω) (w : Ω → ℝ≥0∞)
    (hw : Measurable[m] w) (hwfin : ∀ᵐ b ∂(P.trim hm), w b < ∞)
    (hQ : Q.trim hm = (P.trim hm).withDensity w)
    (φ : Ω → ℝ) (hφ : StronglyMeasurable[m] φ) :
    ∫ k, φ k ∂Q = ∫ k, (w k).toReal * φ k ∂P := by
  have h := integral_subAlgebraDensity_mul hm P Q w hw hwfin hQ φ hφ
  exact h

/-- Independent statement of the coordinate change of measure. The weight is
the actual Radon--Nikodym derivative of the two coordinate pushforwards; the
only absolute-continuity hypothesis is the coordinate one. -/
theorem change_of_measure {X : Ω → C} (hX : Measurable[m₀] X)
    (P Q : Measure[m₀] Ω) (R : Measure[m₀] Ω) (Y : Ω → C)
    (hY : Measurable[m₀] Y)
    [SigmaFinite (Q.map X)] [SigmaFinite (P.map X)]
    [SigmaFinite (P.trim (comap_le hX))]
    (hQP : Q.map X ≪ P.map X) (φ : Ω → ℝ)
    (hφ : StronglyMeasurable[MeasurableSpace.comap X mC] φ) :
    ∫ a, φ a ∂Q = ∫ a, (((Q.map X).rnDeriv (P.map X)) (X a)).toReal * φ a ∂P := by
  have h := integral_coordinateDensityRatio_mul hX P Q hQP φ hφ
  simp only [coordinateDensityRatio] at h
  exact h

/-- Independent statement of the source identity at a single argument law. The
moving density-ratio source on the left and the fixed external-measure source
on the right are written out in full; neither side names a definition. -/
theorem source_identity {X : Ω → C} (hX : Measurable[m₀] X)
    (P Q : Measure[m₀] Ω) (R : Measure[m₀] Ω) (Y : Ω → C)
    (hY : Measurable[m₀] Y)
    [SigmaFinite (Q.map X)] [SigmaFinite (P.map X)]
    [SigmaFinite (P.trim (comap_le hX))]
    (hQP : Q.map X ≪ P.map X) (I g : Ω → ℝ) :
    (∫ u, (((Q.map X).rnDeriv (P.map X)) (X u)).toReal *
        ((P[fun w => I w * g w | MeasurableSpace.comap X mC]) u /
          (P[I | MeasurableSpace.comap X mC]) u) ∂P) =
      ∫ u, ((P[fun w => I w * g w | MeasurableSpace.comap X mC]) u /
        (P[I | MeasurableSpace.comap X mC]) u) ∂Q := by
  have h := densityRatioSelectedSource_eq_fixedExternal hX P Q hQP I g
  simp only [densityRatioSelectedSource, fixedExternalSelectedSource,
    coordinateDensityRatio] at h
  exact h

/-- Independent statement of the composed derivative. The argument law moves in
the weight's denominator, in both conditional moments, and in the outer
measure. The overlap premise bounds a CONDITIONAL expectation; no fibre mass
is assumed positive anywhere. -/
theorem derivative {X : Ω → C} (hX : Measurable[m₀] X)
    (P Q : Measure[m₀] Ω) (R : Measure[m₀] Ω) (Y : Ω → C)
    (hY : Measurable[m₀] Y) [IsProbabilityMeasure P] [SigmaFinite (Q.map X)]
    (hQP : Q ≪ P) (I g s : Ω → ℝ)
    (hI : Measurable[m₀] I) (hIb : ∀ ω, 0 ≤ I ω ∧ I ω ≤ 1)
    (hIg : Integrable (fun ω => I ω * g ω) P)
    (hH : Integrable (P[fun ω => |I ω * g ω| | MeasurableSpace.comap X mC]) Q)
    {ε M : ℝ} (hε : 0 < ε) (hM : 0 < M)
    (hD : ∀ᵐ ω ∂Q, ε ≤ (P[I | MeasurableSpace.comap X mC]) ω)
    (hs : Measurable[m₀] s) (hsb : ∀ ω, |s ω| ≤ M)
    (hsmean : ∫ ω, s ω ∂P = 0) :
    HasDerivAt (fun t : ℝ => @@SRC@@) (@@RATE@@) 0 := by
  have h := hasDerivAt_densityRatioSelectedSource_affine hX P Q hQP I g s
    hI hIb hIg hH hε hM hD hs hsb hsmean
  simp only [densityRatioSelectedSource, coordinateDensityRatio] at h
  exact h

end AutoEIF.ContinuousFixedReferenceContract
""".replace("@@SRC@@", _SRC).replace("@@RATE@@", _RATE)

_THEOREMS = tuple(f"AutoEIF.{_H}.{x}" for x in (
    "integral_subAlgebraDensity_mul",
    "measurable_coordinateDensityRatio_ennreal",
    "integral_coordinateDensityRatio_mul",
    "stronglyMeasurable_condExpRatio",
    "densityRatioSelectedSource_eq_fixedExternal",
    "hasDerivAt_densityRatioSelectedSource_affine",
)) + tuple(f"{_N}.{x}" for x in (
    "subalgebra_change_of_measure", "change_of_measure", "source_identity",
    "derivative"))

_AUDIT = "import ContinuousFixedReferenceContract\n" + "\n".join(
    f"#print axioms {x}" for x in _THEOREMS) + "\n"

# Each mutation changes the intended MECHANISM and stays well formed, so the
# kernel must reject it on a type mismatch rather than on a name or parse
# error. The first three are the mechanism this module exists for: the weight's
# denominator, the outer measure and the conditional moments must ALL follow
# the argument law, and freezing any one of them changes the derivative.
_MUTATIONS = {
    "frozen_density_denominator": (
        "rnDeriv ((affinePath P s t).map X)) (X ω)",
        "rnDeriv (P.map X)) (X ω)"),
    "frozen_outer_law": (
        "\n        ∂(affinePath P s t)",
        "\n        ∂P"),
    "frozen_conditional_numerator": (
        "((affinePath P s t)[fun z => I z * g z | MeasurableSpace.comap X mC]) ω",
        "(P[fun z => I z * g z | MeasurableSpace.comap X mC]) ω"),
    "wrong_read_coordinate": (
        "(X ω)).toReal", "(Y ω)).toReal"),
    "wrong_pushforward_coordinate": (
        "(((Q.map X).rnDeriv ((affinePath", "(((Q.map Y).rnDeriv ((affinePath"),
    "swapped_density_direction": (
        "(Q.map X).rnDeriv ((affinePath P s t).map X)",
        "((affinePath P s t).map X).rnDeriv (Q.map X)"),
    "unselected_numerator": (
        "[fun z => I z * g z |", "[fun z => g z |"),
    "wrong_fixed_reference_law": (
        "(((Q.map X).rnDeriv (P.map X)) (X u)).toReal",
        "(((R.map X).rnDeriv (P.map X)) (X u)).toReal"),
    "sign_reversed_rate": (
        "\n          - (P[fun y => I y * g y | MeasurableSpace.comap X mC]) v *",
        "\n          + (P[fun y => I y * g y | MeasurableSpace.comap X mC]) v *"),
    "wrong_density_baseline": (
        "∫ k, φ k ∂Q = ∫ k, (w k).toReal * φ k ∂P",
        "∫ k, φ k ∂Q = ∫ k, (w k).toReal * φ k ∂R"),
}

#: Tokens that would silently turn this row into its DISCRETE sibling. For a
#: continuous covariate every coordinate fibre is null, so a positive-fibre,
#: finite-level or singleton-measurability hypothesis is not merely unnecessary
#: here, it is false at every index. The guard is textual on purpose: it fails
#: before the Lean compile starts.
_FORBIDDEN = (
    "Fintype", "MeasurableSingletonClass", "Finset", "Fin n", "literalLaw",
    "level", "⁻¹' {", "∑ i,", "∑ c,", "0 < (P.map X) {", "{c}",
)


def test_contract_has_no_discrete_sibling_hypothesis():
    """The continuous row must not import the finite route's premises."""
    source = (_REPO / "lean/proofs" / f"{_H}.lean").read_text(encoding="utf-8")
    for token in _FORBIDDEN:
        assert token not in _CONTRACT, f"contract uses discrete token {token!r}"
        assert token not in source, f"proof source uses discrete token {token!r}"
    # Every mutation target must be unique and must actually change the text,
    # checked here rather than only inside the kernel test, so a malformed
    # mutation table is reported without compiling Lean.
    for name, (before, after) in _MUTATIONS.items():
        assert _CONTRACT.count(before) == 1, f"{name}: target not unique"
        assert after != before, f"{name}: no-op mutation"


# ---------------------------------------------------------------------------
# Independent finite oracle. Exact rational arithmetic, no AutoEIF code, no
# floats, and no shared helper with the compiler or with the Lean proof.
#
# A finite atomic model CANNOT exhibit the continuous phenomenon the row is
# about: on a counting-measure base every fibre has positive mass. What it CAN
# check, exactly, is the algebra the Lean statement encodes -- that the moving
# density-ratio source and the fixed external-measure source agree term by
# term, that the published influence function pairs with the score to give that
# common rate, and that each frozen-mechanism variant disagrees. The oracle is
# evidence about the identity, never about the continuous case.
# ---------------------------------------------------------------------------

#: (covariate, selector, outcome) per atom.
_OBS = ((5, 1, -1), (5, 1, 3), (5, 0, 99), (-2, 1, 4), (-2, 1, -8),
        (7, 1, -5), (9, 1, 8), (11, 0, 12))
#: The baseline law. Level 9 carries mass with no reference weight; level 11
#: carries mass with no reference weight AND no selected mass, exercising the
#: totalized-division branch on both the weight and the conditional ratio.
_LAW = (F(1, 8),) * 8
#: The FIXED external coordinate law, deliberately NOT proportional to the
#: baseline coordinate marginal, so the relative density is non-constant and a
#: constant-weight coincidence cannot hide a wrong mechanism.
_REF = ((5, F(1, 6)), (-2, F(1, 3)), (7, F(1, 2)))
#: A second fixed external law, for the wrong-reference-law discriminator.
_REF_OTHER = ((5, F(1, 3)), (-2, F(1, 3)), (7, F(1, 3)))
#: Mean zero under the baseline, which is what makes the tilt a probability
#: path. Mean zero is NOT needed for the change-of-measure identity, and the
#: oracle checks the identity at a non-centred law as well.
_SCORE = (F(1), F(2), F(-3), F(-2), F(1), F(2), F(-2), F(1))
#: A DIFFERENT coordinate on the same atoms: a coarser partition that is not a
#: relabelling of the covariate. Reading either density through it must move
#: the source.
_OTHER_COORD = (0, 0, 1, 0, 1, 1, 1, 1)
#: A relabelling of the covariate's own levels, for the wrong-read-coordinate
#: discriminator: same value set, different atom-to-level assignment.
_RELABEL = {5: -2, -2: 5, 7: 7, 9: 9, 11: 11}


def _div(a, b):
    """Totalized division, matching Lean's total division exactly."""
    return a / b if b else F(0)


def _tilt(law, t):
    return tuple(p * (1 + t * sc) for p, sc in zip(law, _SCORE))


def _coord(which):
    if which == "X":
        return tuple(x for x, _r, _y in _OBS)
    if which == "relabel":
        return tuple(_RELABEL[x] for x, _r, _y in _OBS)
    return _OTHER_COORD


def _marginal(law, which="X"):
    """The coordinate pushforward of a measure on the observation space."""
    out = {}
    for c, p in zip(_coord(which), law):
        out[c] = out.get(c, F(0)) + p
    return out


def _fibre(law, level):
    """(numerator, denominator) of the selected conditional mean on a fibre."""
    num = den = F(0)
    for (x, r, y), p in zip(_OBS, law):
        if x == level:
            num += p * r * y
            den += p * r
    return num, den


def _selected_mean(law, level):
    num, den = _fibre(law, level)
    return _div(num, den)


def _unselected_mean(law, level):
    """The WRONG mean: the conditional mean of the outcome itself, divided by
    the conditional selection probability."""
    num = den = sel = F(0)
    for (x, _r, y), p in zip(_OBS, law):
        if x == level:
            num += p * y
            den += p
    for (x, r, _y), p in zip(_OBS, law):
        if x == level:
            sel += p * r
    return _div(_div(num, den), _div(sel, den))


def _weight(lift, law, level, which="X"):
    """The relative density of the FIXED external measure's coordinate
    pushforward against the argument law's, read at a coordinate value. The
    external object is a measure on the observation space, exactly as in the
    Lean statement, and only its pushforward is ever used."""
    return _div(_marginal(lift, which).get(level, F(0)),
                _marginal(law, which).get(level, F(0)))


def _source_ratio(lift, law, t=F(0), *, freeze_weight=False,
                  freeze_outer=False, freeze_moments=False,
                  coord="X", read_coord=None, swap=False, unselected=False):
    """The literal moving density-ratio source, written as it reads: outer
    integral under the argument law, weight denominator at the argument law's
    coordinate pushforward, conditional moments at the argument law."""
    tilted = _tilt(law, t)
    outer = law if freeze_outer else tilted
    wlaw = law if freeze_weight else tilted
    mlaw = law if freeze_moments else tilted
    read = _coord(read_coord if read_coord is not None else coord)
    total = F(0)
    for i, (x, _r, _y) in enumerate(_OBS):
        level = read[i]
        if swap:
            w = _div(_marginal(wlaw, coord).get(level, F(0)),
                     _marginal(lift, coord).get(level, F(0)))
        else:
            w = _weight(lift, wlaw, level, coord)
        ratio = (_unselected_mean(mlaw, x) if unselected
                 else _selected_mean(mlaw, x))
        total += outer[i] * w * ratio
    return total


def _lift_corner(ref):
    """A lift of the fixed external coordinate law that puts each level's whole
    mass on the FIRST atom of that level. Dominated by the baseline, pushes
    forward to the external law, and allocates nothing like the density lift,
    so the two together show the identity does not depend on the lift."""
    mass = dict(ref)
    out = [F(0)] * len(_OBS)
    seen = set()
    for i, (x, _r, _y) in enumerate(_OBS):
        if x in mass and x not in seen:
            out[i] = mass[x]
            seen.add(x)
    return tuple(out)


def _lift_density(law, ref):
    """The density lift: baseline mass reweighted by the relative density."""
    mass, marg = dict(ref), _marginal(law)
    return tuple(p * _div(mass.get(x, F(0)), marg[x])
                 for (x, _r, _y), p in zip(_OBS, law))


def _source_fixed(lift, law, t=F(0)):
    """The fixed external-measure source: the same conditional ratio, under a
    FIXED measure that never moves with t."""
    return sum((q * _selected_mean(_tilt(law, t), x)
                for q, (x, _r, _y) in zip(lift, _OBS)), F(0))


def _integrate(measure, values):
    return sum((q * v for q, v in zip(measure, values)), F(0))


def _quotient_rule(law, ref):
    """The rate, fibre by fibre, by the quotient rule. Independent of the
    source expressions above and of the influence function below."""
    total = F(0)
    for level, weight in ref:
        a = b = d = c = F(0)
        for (x, r, y), p, sc in zip(_OBS, law, _SCORE):
            if x == level:
                a += p * r * y
                b += p * r * y * sc
                d += p * r
                c += p * r * sc
        total += weight * _div(b * d - a * c, d * d)
    return total


def _printed_eif(law, ref):
    """The PUBLISHED influence function, assembled from its own printed
    factors -- r{y - y(x)}/e(x) times p_0(x)/p(x) -- not from the derivative."""
    marg, mass = _marginal(law), dict(ref)
    out = []
    for (x, r, y), _p in zip(_OBS, law):
        e_x = _div(_fibre(law, x)[1], marg[x])
        p_x = marg[x]
        p0_x = mass.get(x, F(0))
        out.append(_div(r * (y - _selected_mean(law, x)), e_x) * _div(p0_x, p_x))
    return out


def test_exact_continuous_reference_source_discriminators():
    law = _LAW
    assert sum(law) == 1
    assert sum(w for _lv, w in _REF) == 1
    assert sum(w for _lv, w in _REF_OTHER) == 1
    # The score is mean zero under the baseline, so the tilt is a probability
    # path; the identity itself does not need that, and is checked below at a
    # law under which the score has non-zero mean.
    assert _integrate(law, _SCORE) == 0
    # The fixed external law is dominated by the baseline coordinate marginal,
    # and NOT conversely: levels 9 and 11 carry baseline mass and no reference
    # mass. That asymmetry is what the swapped-direction variant attacks.
    marg = _marginal(law)
    assert all(marg[lv] > 0 for lv, w in _REF if w > 0)
    assert marg[9] > 0 and dict(_REF).get(9, F(0)) == 0
    assert marg[11] > 0 and _fibre(law, 11)[1] == 0

    # --- the identity, and the published influence function ----------------
    corner, density = _lift_corner(_REF), _lift_density(law, _REF)
    assert corner != density, "the two lifts must be genuinely different"
    for lift in (corner, density):
        assert _marginal(lift) == {5: F(1, 6), -2: F(1, 3), 7: F(1, 2),
                                   9: F(0), 11: F(0)}
        for q, p in zip(lift, law):
            assert p != 0 or q == 0, "the lift must be dominated"
    base = _source_ratio(corner, law)
    assert base == F(-3)
    assert base != 0, "a zero source would make every discriminator vacuous"
    # The source depends on the external measure only through its coordinate
    # pushforward, and equals the fixed-measure source for either lift.
    assert _source_ratio(density, law) == base
    assert _source_fixed(corner, law) == base
    assert _source_fixed(density, law) == base
    rate = _quotient_rule(law, _REF)
    assert rate == F(-17, 6)
    assert rate != 0, "a zero rate would make the derivative tests vacuous"
    phi = _printed_eif(law, _REF)
    # The published influence function pairs with the score to give the rate.
    assert _integrate(law, tuple(f * sc for f, sc in zip(phi, _SCORE))) == rate
    # It is centred, and it vanishes off the reference support and where the
    # selector is zero.
    assert _integrate(law, phi) == 0
    for (x, r, _y), f in zip(_OBS, phi):
        if r == 0 or x in (9, 11):
            assert f == 0
    # Nondegeneracy of the mechanism: on the first reference level the fibre
    # ratio is genuinely NONCONSTANT in the path time, so the identity is not
    # being checked on an exactly affine, secant-exact functional.
    a, d = _fibre(law, 5)
    b = sum((p * r * y * sc for (x, r, y), p, sc in zip(_OBS, law, _SCORE)
             if x == 5), F(0))
    c = sum((p * r * sc for (x, r, _y), p, sc in zip(_OBS, law, _SCORE)
             if x == 5), F(0))
    assert a * c != b * d

    # --- the identity holds at every path time, under both lifts -----------
    for t in (F(1, 10), F(-1, 10), F(1, 1000), F(-1, 1000)):
        moving = _source_ratio(corner, law, t)
        assert moving == _source_fixed(corner, law, t)
        assert moving == _source_ratio(density, law, t)
        assert moving == _source_fixed(density, law, t)
        assert sum(_tilt(law, t)) == 1
    # And at a law under which the score is NOT centred, so that the identity
    # is seen to be independent of probability-path legality.
    skew = tuple(F(a, 12) for a in (1, 3, 2, 1, 1, 2, 1, 1))
    assert sum(skew) == 1 and _integrate(skew, _SCORE) != 0
    assert _source_ratio(corner, skew) == _source_fixed(corner, skew)
    assert _source_ratio(corner, skew) != base

    # --- the coordinate-measurability hypothesis is load bearing -----------
    coordinate_measurable = tuple(_selected_mean(law, x) for x, _r, _y in _OBS)
    raw_outcome = tuple(F(y) for _x, _r, y in _OBS)
    weighted = tuple(_weight(corner, law, x) * v
                     for (x, _r, _y), v in zip(_OBS, coordinate_measurable))
    assert _integrate(law, weighted) == base
    assert _integrate(corner, coordinate_measurable) == base
    assert _integrate(density, coordinate_measurable) == base
    raw_weighted = tuple(_weight(corner, law, x) * v
                         for (x, _r, _y), v in zip(_OBS, raw_outcome))
    # For an integrand that is NOT coordinate measurable the identity fails,
    # and it fails differently for different lifts of the same external law.
    assert _integrate(corner, raw_outcome) != _integrate(law, raw_weighted)
    assert _integrate(corner, raw_outcome) != _integrate(density, raw_outcome)

    # --- the exact secant converges to the rate ----------------------------
    errs = []
    for k in (1, 2, 3, 4, 5):
        h = F(1, 10 ** k)
        errs.append(abs(_div(_source_ratio(corner, law, h) - base, h) - rate))
    assert all(errs[j + 1] < errs[j] for j in range(len(errs) - 1))
    assert errs[-1] * 10 ** 3 < errs[0]

    # --- every frozen mechanism disagrees ----------------------------------
    # Freezing the conditional moments makes the source exactly CONSTANT in the
    # path time, so its derivative is exactly zero rather than the rate. This
    # is an exact statement, not a numerical one.
    frozen_moments = [_source_ratio(corner, law, t, freeze_moments=True)
                      for t in (F(0), F(1, 10), F(-1, 7), F(1, 1000))]
    assert set(frozen_moments) == {base}
    # Freezing the weight's denominator, or the outer law, leaves a functional
    # whose secant stays far from the rate at every scale.
    for kwargs in ({"freeze_weight": True}, {"freeze_outer": True}):
        at_zero = _source_ratio(corner, law, F(0), **kwargs)
        assert at_zero == base
        for k in (4, 5, 6):
            h = F(1, 10 ** k)
            secant = _div(_source_ratio(corner, law, h, **kwargs) - at_zero, h)
            assert abs(secant - rate) > F(1, 2)
    # Reading or pushing forward through a different coordinate, swapping the
    # density's direction, using the unselected mean, or substituting another
    # fixed external law each moves the source at the baseline already.
    assert _source_ratio(corner, law, coord="other") != base
    assert _source_ratio(density, law, coord="other") != base
    assert _source_ratio(corner, law, read_coord="relabel") != base
    assert _source_ratio(corner, law, swap=True) != base
    assert _source_ratio(corner, law, unselected=True) != base
    other = _lift_corner(_REF_OTHER)
    assert _source_ratio(other, law) != base
    assert _quotient_rule(law, _REF_OTHER) != rate


@pytest.fixture(scope="module")
def continuous_reference_kernel(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("continuous_reference").resolve()
    report = {"scope": "CONTINUOUS_FIXED_EXTERNAL_SOURCE_CHANGE_OF_MEASURE_ONLY",
              "original_source_cases_accepted": [], "complete": False,
              "compiled_external_dependencies_authenticated": False,
              "stages": {}}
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
                if source.is_file() and source.suffix in (".lean", ".json", ".txt"):
                    rel = source.relative_to(root)
                    target = dest / rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, target)
                    files[str(rel)] = _digest(target)
            (dest / "retention.json").write_text(
                json.dumps(files, indent=2) + "\n")

        request.addfinalizer(retain)
    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 needs pinned dependencies"
    assert _PIN != "@@PIN@@", "measure the module digest before accepting"
    (root / "AutoEIF").mkdir()
    sources = []
    for name in _MODULES:
        target = root / "AutoEIF" / f"{name}.lean"
        target.write_bytes((_REPO / "lean/proofs" / target.name).read_bytes())
        sources.append(target)
    assert _digest(sources[-1]) == _PIN, "continuous reference source drift"
    contract = root / "ContinuousFixedReferenceContract.lean"
    contract.write_text(_CONTRACT, encoding="utf-8")
    audit = root / "ContinuousFixedReferenceAudit.lean"
    audit.write_text(_AUDIT, encoding="utf-8")
    external = DEFAULT_CONFIG.lean_path()
    path = str(root) + os.pathsep + external
    boundary = containment.probe(
        containment.lean_ro_paths(DEFAULT_CONFIG.lean_exe, external))
    report.update(source_sha256={p.name: _digest(p) for p in sources},
                  test_source_sha256=_digest(Path(__file__).resolve()),
                  compile_utilities_sha256=_digest(
                      _REPO / "tests/test_joined_condexp_integrable_path.py"),
                  lean_path=path,
                  lean_executable=str(DEFAULT_CONFIG.lean_exe),
                  contained=boundary.available,
                  containment=boundary.mechanism,
                  containment_reason=boundary.reason)
    _save(root, report)
    assert boundary.available or boundary.allowed_uncontained, boundary.reason
    for entry in DEFAULT_CONFIG.lean_path_entries():
        # The module under test must never be shadowed by an external olean.
        assert not (entry / "AutoEIF" / f"{_H}.olean").exists()
    opts = {"lean_path": path, "boundary": boundary, "report": report}
    for source in sources:
        _compile(root, source, label=source.stem, timeout=1200, **opts)
    _compile(root, contract, label="contract", timeout=900, **opts)
    audited = _compile(root, audit, label="audit", timeout=900, **opts)
    report["axioms"] = {}
    for theorem in _THEOREMS:
        axioms = parse_axioms(audited.stdout + "\n" + audited.stderr, theorem)
        report["axioms"][theorem] = axioms
        _save(root, report)
        assert axioms is not None and set(axioms) <= STANDARD_AXIOMS
    report.update(complete=True, positive_passed=True)
    _save(root, report)
    shutil.copyfile(root / "receipt.json", root / "positive_receipt.json")
    return root, report, opts


@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("REQUIRE_LEAN") != "1",
                    reason="REQUIRE_LEAN=1 not set: the kernel check compiles Lean modules and needs the pinned Lean environment")
@pytest.mark.parametrize("mutation", (None, *_MUTATIONS))
def test_real_lean_continuous_reference_contract(continuous_reference_kernel,
                                                 mutation):
    root, positive, original_opts = continuous_reference_kernel
    assert positive["complete"] and positive["positive_passed"]
    if mutation is None:
        return
    before, after = _MUTATIONS[mutation]
    assert _CONTRACT.count(before) == 1
    assert after != before
    text = _CONTRACT.replace(before, after).replace(_N, f"{_N}_{mutation}")
    source = root / f"ContinuousFixedReferenceMutation_{mutation}.lean"
    source.write_text(text, encoding="utf-8")
    report = copy.deepcopy(positive)
    opts = {**original_opts, "report": report}
    label = f"mutation_{mutation}"
    report.update(complete=False, mutation=mutation)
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
        report.update(complete=True, mutation_status="REJECTED_TYPE_MISMATCH")
        _save(root, report)
    finally:
        shutil.copyfile(root / "receipt.json", root / f"{label}.receipt.json")
