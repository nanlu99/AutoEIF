"""Finite-horizon trajectory source derivative only; needs the pinned Lean environment.

The module under test differentiates the literal one- and two-stage
relative-marginal trajectory sources along an affine tilt. The rate it proves
is the source integrand against the tilt score plus ONE conditional-score
difference per moving marginal ratio, uniformly in the horizon.

Nothing here binds a candidate, identifies the stage weight with any
coordinate density, claims efficiency, or reaches a verdict on any corpus row.
This file accepts a source-derivative component and nothing else; it accepts
no benchmark case, so the report's `original_source_cases_accepted` list stays
empty.

The Lean half runs only with REQUIRE_LEAN=1 with the pinned Lean environment. The exact-arithmetic half is rational arithmetic with no AutoEIF
code in it at all, and runs anywhere.
"""
from __future__ import annotations

import copy
import json
import os
import shutil
from fractions import Fraction as F
from pathlib import Path

import pytest
from _artifact_dir import create_artifact_dir
from test_joined_condexp_integrable_path import _compile, _digest, _save

from autoeif.formal import containment
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.runner import STANDARD_AXIOMS, parse_axioms

_REPO = Path(__file__).resolve().parents[1]
_H = "TrajectorySourceDerivative"
_N = "AutoEIF.TrajectorySourceDerivativeContract"
#: SHA-256 of lean/proofs/TrajectorySourceDerivative.lean. A change to the module must change this pin;
#: the test fails when the module digest differs from it.
_PIN = "b5db0b03daa96bdfd7713ff54909ae37197657f9147705b20a08de612441307f"
#: Compiled in this order, so that every module's imports precede it. The
#: module under test is last, which is the one the pin covers.
_MODULES = ("CondExpPath", "FinitePolicySourcePath", "SelectedRatioIntegral",
            "SelectedProductRatioIntegral", _H)

# ---------------------------------------------------------------------------
# The curves and the rates, spelled out INDEPENDENTLY of the proof file's
# definitions: the trimmed Radon-Nikodym factors, the moving outer law and the
# conditional-score differences are all written in full. A mutation of either
# text must therefore be rejected by the kernel on a type mismatch rather than
# absorbed by an alias. The two headline theorems share no bound-variable name
# that a control below edits, so every mutation target occurs exactly once in
# the contract text -- which `test_mutation_table_and_statement_independence`
# checks without Lean.
# ---------------------------------------------------------------------------

#: One moving stage: the score on the before-action history minus the score on
#: the after-action history.
_STAGE = "((P[s | mB]) ω - (P[s | mA]) ω)"

#: The one-stage curve. The outer law moves, and so does each marginal ratio.
_SRC_ONE = """∫ ω, R ω * (W ω *
        ((((P.withDensity (fun x => ENNReal.ofReal (1 + t * s x))).trim hmB).rnDeriv
          (P.trim hmB) ω).toReal) /
        ((((P.withDensity (fun x => ENNReal.ofReal (1 + t * s x))).trim hmA).rnDeriv
          (P.trim hmA) ω).toReal))
        ∂(P.withDensity (fun x => ENNReal.ofReal (1 + t * s x)))"""

#: The one-stage rate: the source integrand against the tilt score corrected by
#: the single stage, integrated against the FIXED baseline law.
_RATE_ONE = "∫ ω, R ω * W ω * (s ω + " + _STAGE + ") ∂P"

#: The two stages, written with their own bound variables throughout.
_STAGE_FIRST = "((P[z | nB₀]) a - (P[z | nA₀]) a)"
_STAGE_SECOND = "((P[z | nB₁]) a - (P[z | nA₁]) a)"

#: The two-stage curve. Both marginal ratios move; no stage is frozen.
_SRC_TWO = """∫ a, G a * (V₀ a *
        ((((P.withDensity (fun y => ENNReal.ofReal (1 + r * z y))).trim hnB₀).rnDeriv
          (P.trim hnB₀) a).toReal) /
        ((((P.withDensity (fun y => ENNReal.ofReal (1 + r * z y))).trim hnA₀).rnDeriv
          (P.trim hnA₀) a).toReal)) * (V₁ a *
        ((((P.withDensity (fun y => ENNReal.ofReal (1 + r * z y))).trim hnB₁).rnDeriv
          (P.trim hnB₁) a).toReal) /
        ((((P.withDensity (fun y => ENNReal.ofReal (1 + r * z y))).trim hnA₁).rnDeriv
          (P.trim hnA₁) a).toReal))
        ∂(P.withDensity (fun y => ENNReal.ofReal (1 + r * z y)))"""

#: The two-stage rate: one stage correction per moving marginal ratio.
_RATE_TWO = ("∫ a, G a * V₀ a * V₁ a *\n        (z a + " + _STAGE_FIRST
             + " + " + _STAGE_SECOND + ") ∂P")

_CONTRACT = (r"""import AutoEIF.TrajectorySourceDerivative

open MeasureTheory
open scoped ENNReal
open AutoEIF.CondExpPath
open AutoEIF.FinitePolicySourcePath
open AutoEIF.TrajectorySourceDerivative

namespace AutoEIF.TrajectorySourceDerivativeContract

variable {Ω : Type*} {m₀ : MeasurableSpace Ω}

/-- **One moving stage, stated independently.** The curve is the literal
relative-marginal source along the affine tilt, with the trimmed
Radon--Nikodym factors and the moving outer law written out, and the rate is
the source integrand against the tilt score corrected by the single stage's
conditional-score difference, integrated against the fixed baseline. `u` is a
spare path time: it is carried only so that the wrong-argument-law control can
integrate the rate against a MOVING law instead of the baseline, and it has no
other role. -/
theorem one_stage_derivative {mB mA : MeasurableSpace Ω}
    (hmB : mB ≤ m₀) (hmA : mA ≤ m₀) (P : Measure[m₀] Ω)
    [IsProbabilityMeasure P] (W R s H : Ω → ℝ) (u : ℝ)
    {M : ℝ} (hM : 0 < M) (hs : Measurable[m₀] s) (hsb : ∀ ω, |s ω| ≤ M)
    (hW : AEStronglyMeasurable[m₀] W P) (hR : AEStronglyMeasurable[m₀] R P)
    (hH : Integrable H P) (hRW : ∀ᵐ ω ∂P, |R ω * W ω| ≤ H ω) :
    HasDerivAt (fun t : ℝ => @@SRC_ONE@@) (@@RATE_ONE@@) 0 := by
  have h := hasDerivAt_oneStepSource hmB hmA P W R s H hM hs hsb hW hR hH hRW
  simp only [oneStepSource, updatedWeight, marginalDensity, affinePath,
    stageScore] at h
  exact h

/-- **Two moving stages, stated independently.** Both marginal ratios follow
the argument law, and each contributes exactly one conditional-score
difference. The shape is the one-stage shape with one more stage term, which is
the horizon uniformity the module exists to establish. -/
theorem two_stage_derivative {nB₀ nA₀ nB₁ nA₁ : MeasurableSpace Ω}
    (hnB₀ : nB₀ ≤ m₀) (hnA₀ : nA₀ ≤ m₀) (hnB₁ : nB₁ ≤ m₀) (hnA₁ : nA₁ ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] (V₀ V₁ G z K : Ω → ℝ)
    {M : ℝ} (hM : 0 < M) (hz : Measurable[m₀] z) (hzb : ∀ a, |z a| ≤ M)
    (hV₀ : AEStronglyMeasurable[m₀] V₀ P) (hV₁ : AEStronglyMeasurable[m₀] V₁ P)
    (hG : AEStronglyMeasurable[m₀] G P) (hK : Integrable K P)
    (hGV : ∀ᵐ a ∂P, |G a * V₀ a * V₁ a| ≤ K a) :
    HasDerivAt (fun r : ℝ => @@SRC_TWO@@) (@@RATE_TWO@@) 0 := by
  have h := hasDerivAt_twoStepSource hnB₀ hnA₀ hnB₁ hnA₁ P V₀ V₁ G z K hM hz
    hzb hV₀ hV₁ hG hK hGV
  simp only [twoStepSource, updatedWeight, marginalDensity, affinePath,
    stageScore] at h
  exact h

/-- The degenerate stage, stated independently: a stage whose two histories
coincide contributes nothing pointwise. This is the reading a frozen-stage
control produces, and it must NOT be available for a genuinely moving stage. -/
theorem frozen_stage_vanishes (P : Measure[m₀] Ω) (k : MeasurableSpace Ω)
    (y : Ω → ℝ) (c : Ω) :
    (P[y | k]) c - (P[y | k]) c = 0 := by
  have h := stageScore_self k P y
  exact congrFun h c

end AutoEIF.TrajectorySourceDerivativeContract
""".replace("@@SRC_ONE@@", _SRC_ONE).replace("@@RATE_ONE@@", _RATE_ONE)
   .replace("@@SRC_TWO@@", _SRC_TWO).replace("@@RATE_TWO@@", _RATE_TWO))

_THEOREMS = tuple(f"AutoEIF.{_H}.{x}" for x in (
    "horizonRate_nil",
    "horizonRate_one",
    "horizonRate_two",
    "condExp_score_bounds",
    "hasDerivAt_oneStepSource",
    "hasDerivAt_twoStepSource",
    "hasDerivAt_oneStepSource_horizonRate",
    "hasDerivAt_twoStepSource_horizonRate",
    "stageScore_self",
)) + tuple(f"{_N}.{x}" for x in (
    "one_stage_derivative", "two_stage_derivative", "frozen_stage_vanishes"))

_AUDIT = f"import {_H}Contract\n" + "\n".join(
    f"#print axioms {x}" for x in _THEOREMS) + "\n"

# Each control changes the intended MECHANISM and stays well formed, so the
# kernel must reject it on a type mismatch rather than on a name or a parse
# error. Every identifier a control introduces is already in scope in the
# contract, and every target is a single minimal edit of the expected
# statement.
_MUTATIONS = {
    # A frozen stage: both conditional scores are the after-action one, so the
    # stage contributes nothing and the moving marginal ratio is lost.
    "frozen_stage": (_STAGE, "((P[s | mA]) ω - (P[s | mA]) ω)"),
    # The tilt score itself: without it the rate is the stage correction alone,
    # which is the rate of a curve whose outer law does not move.
    "dropped_tilt_score": ("(s ω + " + _STAGE + ")", "(" + _STAGE + ")"),
    # The stage's orientation: the after-action history minus the before-action
    # one, which reverses the sign of the whole correction.
    "sign_reversed_stage": (_STAGE, "((P[s | mA]) ω - (P[s | mB]) ω)"),
    # Horizon uniformity: the second moving ratio must contribute its own
    # stage, so omitting it is the one-stage rate for a two-stage source.
    "dropped_second_stage": (" + " + _STAGE_SECOND, ""),
    # The same error at the level of the whole rate: one stage AND one weight,
    # i.e. the first stage's rate asserted of the two-stage curve.
    "single_stage_rate_for_two": (
        _RATE_TWO, "∫ a, G a * V₀ a * (z a + " + _STAGE_FIRST + ") ∂P"),
    # The rate is an integral against the BASELINE law; integrating it against
    # a tilted law is the standard off-by-one-order error.
    "wrong_argument_law": (
        _STAGE + ") ∂P",
        _STAGE + ") ∂(P.withDensity (fun x => ENNReal.ofReal (1 + u * s x)))"),
    # The source integrand is the reward times the stage weight; dropping the
    # reward leaves the uncentred weight alone.
    "uncentred_source_integrand": (
        "∫ ω, R ω * W ω * (s ω + ", "∫ ω, W ω * (s ω + "),
    # Mispairing the stages: the FIRST stage's before-action history against the
    # SECOND stage's after-action history. This replaces one stage only, giving
    # z + (b0 - a1) + (b1 - a1) against the true z + (b0 - a0) + (b1 - a1): a0
    # disappears and a1 appears twice. It is therefore a HALF-swap and it IS
    # numerically discriminable whenever P[z | nA0] differs from P[z | nA1].
    # The two-stage sum is symmetric only under the FULL transposition
    # (b0 - a1) + (b1 - a0), which this mutant does not implement and which no
    # control exercises.
    "wrong_stage_pairing": (_STAGE_FIRST, "((P[z | nB₀]) a - (P[z | nA₁]) a)"),
    # Freeze the outer law at the baseline while the marginal ratios still
    # move: the tilt score then drops out of the rate.
    "frozen_outer_law": (
        "\n        ∂(P.withDensity (fun x => ENNReal.ofReal (1 + t * s x)))",
        "\n        ∂P"),
    # Orientation of the whole rate.
    "sign_reversed_rate": (_RATE_ONE, "-(" + _RATE_ONE + ")"),
}


def test_mutation_table_and_statement_independence():
    """Checked without Lean, so a malformed control table or a statement that
    leans on the module's own definitions is reported here rather than after a
    long Lean compile."""
    assert len(_MUTATIONS) == 10
    for name, (before, after) in _MUTATIONS.items():
        assert _CONTRACT.count(before) == 1, f"{name}: target not unique"
        assert after != before, f"{name}: no-op mutation"
    # The namespace is opened and closed exactly once, so renaming it for a
    # control cannot leave a mutant sharing the accepted file's declarations.
    assert _CONTRACT.count(_N) == 2
    # No written proposition may name a definition of the module under test or
    # of the modules it imports: an alias could otherwise absorb a control.
    for fragment in (_SRC_ONE, _RATE_ONE, _SRC_TWO, _RATE_TWO):
        for alias in ("stageScore", "horizonRate", "oneStepSource",
                      "twoStepSource", "updatedWeight", "marginalDensity",
                      "affinePath"):
            assert alias not in fragment, f"statement leans on {alias}"


# ---------------------------------------------------------------------------
# Independent finite oracle. Exact rational arithmetic, no AutoEIF code, no
# floats, and no helper shared with the compiler or with the Lean proof. The
# conditional expectations are recomputed from the partition blocks, and the
# curve is written exactly as the accepted curve identity reads it:
#
#   source(t) = sum_w P(w) (1 + t s(w)) R(w) W(w) (1 + t b(w)) / (1 + t a(w))
#
# with b = E[s | before-action history] and a = E[s | after-action history].
# ---------------------------------------------------------------------------

#: Six atoms of one trajectory stage, under a uniform baseline table.
_LAW = (F(1, 6),) * 6
#: The bounded tilt score. Mean zero under the baseline, so the affine tilt is
#: a probability path, and |s| <= 3, so every step size used below keeps both
#: 1 + t s and 1 + t a strictly positive.
_SCORE = (F(2), F(-2), F(1), F(3), F(-1), F(-3))
#: The BEFORE-action history: the coarser of the two partitions.
_BEFORE = (frozenset({0, 1, 2}), frozenset({3, 4, 5}))
#: The AFTER-action history: a genuine refinement of it. Two of its blocks
#: carry two atoms with different scores, so the score is NOT measurable for it
#: and the stage correction is not the trivial one; the other two blocks are
#: singletons, where the after-action score is the score itself.
_AFTER = (frozenset({0, 1}), frozenset({2}), frozenset({3, 4}), frozenset({5}))
#: The reward and the stage weight. Both are arbitrary bounded functions in the
#: theorem, so the weight is free to change sign; the signs below are chosen so
#: that EVERY atom's second-order coefficient is non-negative, which is what
#: makes the remainder's decade ratio derivable by hand rather than guessed.
_REWARD = (F(2), F(1), F(3), F(1), F(2), F(1))
_WEIGHT = (F(1), F(-1), F(2), F(-1), F(1), F(3))
_ATOMS = range(len(_LAW))


def _covers(partition):
    """A partition of the sample space: every atom in exactly one block."""
    return sorted(w for block in partition for w in block) == list(_ATOMS)


def _cond(partition, values):
    """Exact conditional expectation over the partition's blocks."""
    out = [None] * len(_LAW)
    for block in partition:
        mass = sum((_LAW[w] for w in block), F(0))
        assert mass > 0, "a conditioning block must carry baseline mass"
        mean = sum((_LAW[w] * values[w] for w in block), F(0)) / mass
        for w in block:
            out[w] = mean
    return tuple(out)


def _stage_score(before, after, values):
    """stageScore: the score on the before-action history minus the score on
    the after-action history."""
    coarse, fine = _cond(before, values), _cond(after, values)
    return tuple(x - y for x, y in zip(coarse, fine))


def _source(t, *, outer_moves=True, weight=_WEIGHT, reward=_REWARD):
    """The literal one-stage trajectory source along the affine tilt. With
    `outer_moves=False` the outer law is held at the baseline while the two
    marginal ratios still follow the argument law: a different functional."""
    coarse, fine = _cond(_BEFORE, _SCORE), _cond(_AFTER, _SCORE)
    total = F(0)
    for w in _ATOMS:
        outer = (1 + t * _SCORE[w]) if outer_moves else F(1)
        total += (_LAW[w] * outer * reward[w] * weight[w]
                  * (1 + t * coarse[w]) / (1 + t * fine[w]))
    return total


def _rate(stage, *, weight=_WEIGHT, reward=_REWARD, tilt=True, law=_LAW):
    """The rate: the source integrand against the tilt score plus the stage."""
    total = F(0)
    for w in _ATOMS:
        correction = (_SCORE[w] if tilt else F(0)) + stage[w]
        total += law[w] * reward[w] * weight[w] * correction
    return total


def _second_order_terms():
    """The per-atom second-order coefficients. Expanding

        (1 + t s)(1 + t b) - (1 + t (s + b - a))(1 + t a) = t^2 (s - a)(b - a)

    identifies them as P R W (s - a)(b - a), one per atom."""
    coarse, fine = _cond(_BEFORE, _SCORE), _cond(_AFTER, _SCORE)
    return tuple(_LAW[w] * _REWARD[w] * _WEIGHT[w]
                 * (_SCORE[w] - fine[w]) * (coarse[w] - fine[w])
                 for w in _ATOMS)


def _second_order(t):
    """The EXACT remainder factor: dividing the identity above by (1 + t a)
    gives source(t) - source(0) - t * rate = t^2 * this sum, at every t."""
    fine = _cond(_AFTER, _SCORE)
    return sum((c / (1 + t * fine[w]) for w, c in enumerate(_second_order_terms())),
               F(0))


def _series():
    """A second, independent route to the rate and to the second-order
    coefficient: divide the numerator power series by the denominator one.
    q0 = 1, q1 = (s + b) - a q0, q2 = s b - a q1."""
    coarse, fine = _cond(_BEFORE, _SCORE), _cond(_AFTER, _SCORE)
    first = second = F(0)
    for w in _ATOMS:
        q1 = (_SCORE[w] + coarse[w]) - fine[w]
        q2 = _SCORE[w] * coarse[w] - fine[w] * q1
        base = _LAW[w] * _REWARD[w] * _WEIGHT[w]
        first += base * q1
        second += base * q2
    return first, second


def test_exact_trajectory_source_rate_discriminators():
    """The rate against the exact secant, and every wrong mechanism against the
    right one, in exact rational arithmetic.

    The data are chosen so that the functional is not affine in the path time;
    otherwise the secant would be exact, the remainder identically zero, and a
    shrinking-error assertion unsatisfiable. The second-order coefficient is
    asserted to be non-degenerate, and the remainder's fall per decade is
    asserted inside a window derived from the data rather than guessed.
    """
    assert sum(_LAW, F(0)) == 1
    assert _covers(_BEFORE) and _covers(_AFTER)
    # The after-action history REFINES the before-action one: the two are
    # nested, which is checked here rather than assumed.
    for block in _AFTER:
        assert any(block <= whole for whole in _BEFORE), "histories not nested"
    # Mean zero, so the affine tilt is a probability path.
    assert sum((p * sc for p, sc in zip(_LAW, _SCORE)), F(0)) == 0

    coarse = _cond(_BEFORE, _SCORE)
    fine = _cond(_AFTER, _SCORE)
    assert coarse == (F(1, 3), F(1, 3), F(1, 3), F(-1, 3), F(-1, 3), F(-1, 3))
    assert fine == (F(0), F(0), F(1), F(1), F(1), F(-3))
    # The tower property: averaging the after-action score over a before-action
    # block returns the before-action score.
    assert _cond(_BEFORE, fine) == coarse
    stage = _stage_score(_BEFORE, _AFTER, _SCORE)
    assert stage == (F(1, 3), F(1, 3), F(-2, 3), F(-4, 3), F(-4, 3), F(8, 3))
    # A stage whose two histories agree contributes nothing, either way round.
    assert _stage_score(_AFTER, _AFTER, _SCORE) == (F(0),) * 6
    assert _stage_score(_BEFORE, _BEFORE, _SCORE) == (F(0),) * 6

    # --- the rate, by two independent routes -------------------------------
    rate = _rate(stage)
    base = _source(F(0))
    assert base == F(11, 6)
    assert rate == F(1, 6)
    assert rate != 0, "a zero rate would make every discriminator vacuous"
    series_rate, series_second = _series()
    assert series_rate == rate

    # --- NONDEGENERACY: the curve is not affine in the path time -----------
    terms = _second_order_terms()
    assert terms == (F(2, 9), F(1, 9), F(0), F(4, 9), F(8, 9), F(0))
    assert all(c >= 0 for c in terms), "the derived decade window needs one sign"
    assert sum(terms, F(0)) == F(5, 3)
    assert _second_order(F(0)) == F(5, 3) == series_second
    assert _second_order(F(0)) != 0, "the second-order term must not vanish"
    # On the atoms that carry second-order mass the after-action score is at
    # most one in absolute value. With that bound and |t| <= 1/10 the factor
    # sum(c / (1 + t a)) stays inside [S / (1 + |t|), S / (1 - |t|)], which is
    # what makes the decade window below a derivation and not a guess.
    assert max(abs(fine[w]) for w in _ATOMS if terms[w] != 0) == 1

    # --- the remainder is of exact order two -------------------------------
    remainders = []
    for k in (1, 2, 3, 4):
        t = F(1, 10 ** k)
        assert 1 + t * min(min(_SCORE), min(fine)) > 0
        assert sum((p * (1 + t * sc) for p, sc in zip(_LAW, _SCORE)), F(0)) == 1
        remainder = _source(t) - base - t * rate
        # The closed form, by a route that never calls the source at all.
        assert remainder == t ** 2 * _second_order(t)
        assert remainder > 0
        # Equivalently: the secant exceeds the rate by exactly t times the tail.
        assert (_source(t) - base) / t - rate == t * _second_order(t)
        remainders.append(remainder)
    # rem(t) / rem(t/10) = 100 * g(t) / g(t/10) with g(t) = sum(c / (1 + t a)),
    # every c >= 0 and every |a| <= 1 on the support, so for t <= 1/10 the
    # ratio lies in 100 * [(1 - 1/100) / (1 + 1/10), (1 + 1/100) / (1 - 1/10)],
    # i.e. strictly inside (89, 113): a hundredfold fall per decade, as a
    # second-order remainder must have.
    for j in range(len(remainders) - 1):
        ratio = remainders[j] / remainders[j + 1]
        assert F(89) < ratio < F(113), (j, ratio)

    # --- every wrong mechanism moves the rate ------------------------------
    frozen = _rate(_stage_score(_AFTER, _AFTER, _SCORE))
    assert frozen == F(-1, 3) and frozen != rate
    dropped = _rate(stage, tilt=False)
    assert dropped == F(1, 2) and dropped != rate
    reversed_stage = _rate(tuple(-c for c in stage))
    assert reversed_stage == F(-5, 6) and reversed_stage != rate
    swapped = _rate(_stage_score(_AFTER, _BEFORE, _SCORE))
    assert swapped != rate
    # For ONE moving stage, exchanging the two histories IS the sign reversal.
    # They are separate kernel controls because they are separate written
    # statements; a numerical oracle cannot tell those two apart, and this
    # assertion records that.
    assert swapped == reversed_stage
    assert frozen != dropped and frozen != reversed_stage and dropped != reversed_stage
    # Negating the whole rate moves it, because the rate is not zero.
    assert -rate != rate
    # The uncentred integrand -- the stage weight without the reward.
    assert _rate(stage, reward=(F(1),) * 6) == F(-1, 18) != rate
    # Integrating the correct rate against a tilted law instead of the baseline.
    tilted = tuple(p * (1 + F(1, 10) * sc) for p, sc in zip(_LAW, _SCORE))
    assert sum(tilted, F(0)) == 1
    assert _rate(stage, law=tilted) == F(31, 90) != rate
    # Freezing the outer law leaves a different functional, whose own secant is
    # near the dropped-tilt-score rate and far from the correct one.
    step = F(1, 1000)
    frozen_secant = (_source(step, outer_moves=False)
                     - _source(F(0), outer_moves=False)) / step
    assert abs(frozen_secant - dropped) * 10 < abs(frozen_secant - rate)


@pytest.fixture(scope="module")
def trajectory_source_kernel(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("trajectory_source").resolve()
    report = {"scope": "FINITE_HORIZON_TRAJECTORY_SOURCE_DERIVATIVE_ONLY",
              "original_source_cases_accepted": [], "complete": False,
              "compiled_external_dependencies_authenticated": False,
              "stages": {}}
    _save(root, report)
    dest = create_artifact_dir(__file__)
    if dest is not None:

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
    assert _digest(sources[-1]) == _PIN, "trajectory source drift"
    contract = root / f"{_H}Contract.lean"
    contract.write_text(_CONTRACT, encoding="utf-8")
    audit = root / f"{_H}Audit.lean"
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
        _compile(root, source, label=source.stem, timeout=1800, **opts)
    _compile(root, contract, label="contract", timeout=1200, **opts)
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
                    reason="REQUIRE_LEAN=1 is not set: the Lean kernel check is opt-in and needs the pinned Lean environment")
@pytest.mark.parametrize("mutation", (None, *_MUTATIONS))
def test_real_lean_trajectory_source_contract(trajectory_source_kernel, mutation):
    root, positive, original_opts = trajectory_source_kernel
    assert positive["complete"] and positive["positive_passed"]
    if mutation is None:
        return
    before, after = _MUTATIONS[mutation]
    assert _CONTRACT.count(before) == 1
    assert after != before
    text = _CONTRACT.replace(before, after).replace(_N, f"{_N}_{mutation}")
    source = root / f"{_H}Mutation_{mutation}.lean"
    source.write_text(text, encoding="utf-8")
    report = copy.deepcopy(positive)
    opts = {**original_opts, "report": report}
    label = f"mutation_{mutation}"
    report.update(complete=False, mutation=mutation)
    try:
        with pytest.raises(AssertionError, match=f"{label}: Lean exit 1"):
            _compile(root, source, label=label, timeout=1200, **opts)
        stage = report["stages"][label]
        assert stage["returncode"] == 1 and stage["olean_sha256"] is None
        transcript = "".join((root / f"{label}.{s}.txt").read_text()
                             for s in ("stdout", "stderr")).lower()
        assert "type mismatch" in transcript
        assert not any(s in transcript for s in (
            "unknown identifier", "unknown constant", "unknown module",
            "does not exist", "unexpected token", "unsolved goals", "sorryax"))
        report.update(complete=True, mutation_status="REJECTED_TYPE_MISMATCH")
        _save(root, report)
    finally:
        shutil.copyfile(root / "receipt.json", root / f"{label}.receipt.json")
