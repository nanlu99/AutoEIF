"""One-stage rendered-source to compiled-representer headline only; needs the pinned Lean environment.

The module under test composes the whole one-stage chain: the derivative of the
source an ENGINE RENDERS, along an affine tilt of the baseline, is the integral
of the engine's COMPILED representer `hRepr` against the tilt score. Its two
theorems are the rate identity (the source integrand against the corrected
score IS the representer pairing) and the headline conjunct (the rendered
source's pathwise derivative at zero IS that pairing).

Nothing here asserts that any rendered TEXT is the rendered source, binds a
candidate or a compiled derivative, claims efficiency, or reaches a verdict on
any corpus row. This file accepts the headline's mathematical content and
nothing else; it accepts no benchmark case, so the report's
`original_source_cases_accepted` list stays empty.

The Lean half runs only with REQUIRE_LEAN=1 with the pinned Lean environment. The exact-arithmetic half is rational arithmetic with no AutoEIF
code in it at all, and runs anywhere.
"""
from __future__ import annotations

import copy
import json
import os
import re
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
_H = "PolicyCertificateHeadline"
_N = "AutoEIF.PolicyCertificateHeadlineContract"
#: SHA-256 of lean/proofs/PolicyCertificateHeadline.lean. A change to the module must
#: change this pin; an unexplained move means drift.
_PIN = "61984066efb8af1cd2b45b9d5b6848e05702f1712b7343b5763431b66ea81ebb"
#: Compiled in this order, so that every module's imports precede it. This is
#: the module's whole import closure in dependency order, derived by following
#: the `import AutoEIF.*` lines transitively:
#:
#:   PolicyCertificateHeadline      -> PolicySourceEquivalence,
#:                                     TrajectoryRepresenterIdentity
#:   PolicySourceEquivalence        -> PolicyBaselineDensityMatch
#:   PolicyBaselineDensityMatch     -> PolicyValue,
#:                                     TrajectoryReferenceDensityBridge
#:   TrajectoryReferenceDensityBridge -> TrajectoryCoordinateSource
#:   TrajectoryCoordinateSource     -> FinitePolicySourcePath,
#:                                     CoordinateDensityBridge
#:   TrajectoryRepresenterIdentity  -> PolicyValue, TrajectorySourceDerivative
#:   TrajectorySourceDerivative     -> FinitePolicySourcePath,
#:                                     SelectedRatioIntegral,
#:                                     SelectedProductRatioIntegral
#:   SelectedProductRatioIntegral   -> SelectedRatioIntegral
#:   SelectedRatioIntegral          -> CondExpPath
#:   FinitePolicySourcePath         -> CondExpPath
#:   CoordinateDensityBridge        -> CondExpPath
#:   PolicyValue                    -> (no AutoEIF import; StatLean + Mathlib)
#:   CondExpPath                    -> (Mathlib only)
#:
#: `StatLean.AsymptoticStatistics.Core.EIF`, which `PolicyValue` imports, is
#: supplied by the pinned external environment and is NOT an AutoEIF module, so
#: it is not compiled here and does not appear below;
#: `test_mutation_table_and_statement_independence` re-derives the closure from
#: the sources and checks that it is the only such external import. The module
#: under test is last, which is the one the pin covers.
_MODULES = ("PolicyValue", "CondExpPath", "FinitePolicySourcePath",
            "CoordinateDensityBridge", "TrajectoryCoordinateSource",
            "TrajectoryReferenceDensityBridge", "PolicyBaselineDensityMatch",
            "PolicySourceEquivalence", "SelectedRatioIntegral",
            "SelectedProductRatioIntegral", "TrajectorySourceDerivative",
            "TrajectoryRepresenterIdentity", _H)
#: The one external, non-Mathlib import of the closure, carried as data so the
#: table test can check that nothing else has crept in.
_EXTERNAL = {"PolicyValue": ("StatLean.AsymptoticStatistics.Core.EIF",)}

# ---------------------------------------------------------------------------
# The headline, spelled out INDEPENDENTLY of the proof file's own definitions:
# the rendered reference densities, the affine tilt, the importance weight, the
# compiled representer and the stage's conditional-score difference are all
# written out in full, so a mutation of either text must be rejected by the
# kernel on a type mismatch rather than absorbed by an alias. The rate identity
# uses the bound variable `ω` and the score `s`; the headline uses `e` inside
# the curve, `v` inside the rate and the score `z`, so every mutation target
# occurs exactly once in the contract text -- which
# `test_mutation_table_and_statement_independence` checks without Lean.
#
# Six names of imported modules appear in theorem SIGNATURES and nowhere else:
# `PolicyValueLaw` (the engine's own hypothesis bundle, i.e. the thing the
# headline is derived FROM), `weight` and `referenceDensity` and
# `coordinateDensity` (inside the engine's envelope and positivity
# hypotheses), `affinePath` (inside the path-time-indexed finiteness
# hypotheses) and `comap_le` (the proof that a coordinate sigma algebra sits
# inside the ambient one, which is what `Measure.trim` requires). None occurs
# inside a written proposition, so no mutation of a proposition can be absorbed
# by unfolding one. `PolicyValueLaw` is passed EXPLICITLY to both theorems
# rather than left to a section `variable`: a section hypothesis is included
# only in declarations whose STATEMENT mentions it, and neither statement does.
#
# Two spare parameters are carried by the headline theorem and are unused in
# the accepted statement: `u`, a spare path time, so that the dropped-tilt
# control can freeze the curve at a time the derivative does not move, and `θ`,
# a spare constant, so that the candidate control can centre the representer.
# ---------------------------------------------------------------------------

# --- the rate identity, at the bound variable `ω` and the score `s` --------
#: The engine's importance weight, written out: the evaluation policy times the
#: before-action state marginal over the after-action joint density.
_W_OMEGA = "pe (A ω) (S ω) * fS (S ω) / fSA (S ω) (A ω)"
#: The tilt score corrected by the ONE moving stage: the score itself plus the
#: score on the before-action history minus the score on the after-action one.
_SCORE_OMEGA = "(s ω + ((P[s | sS]) ω - (P[s | sSA]) ω))"
#: The left-hand side: the source integrand, in the order the derivative
#: produces it (`R * W`), against that corrected score.
_LHS = ("∫ ω, R ω * (" + _W_OMEGA + ") *\n        " + _SCORE_OMEGA + " ∂P")
#: The compiled representer, written out: the policy-weighted residual plus the
#: initial-value term, exactly as the engine renders it.
_RESIDUAL_OMEGA = _W_OMEGA + " * (R ω - q (S ω) (A ω))"
_VALUE_OMEGA = "fS (S ω) * g (S ω)"
_HREPR_OMEGA = "(" + _RESIDUAL_OMEGA + "\n        + " + _VALUE_OMEGA + ")"
#: The right-hand side: that representer paired with the score.
_RHS = "∫ ω, " + _HREPR_OMEGA + " * s ω ∂P"
_RATE_IDENTITY = _LHS + "\n      = " + _RHS

# --- the headline, at the bound variables `e` (curve) and `v` (rate) ------
#: The affine tilt of the baseline, written out as a weighted baseline. The
#: path time is `t`; `u` below is the spare time the dropped-tilt control uses.
_QT = "(P.withDensity (fun y => ENNReal.ofReal (1 + t * z y)))"
#: The BEFORE-action density an engine renders: the argument law's state
#: pushforward density against the state's OWN reference measure `ν`, read at
#: the state's value.
_REF_B = ("((" + _QT + ".map S).rnDeriv ν (S e)).toReal")
#: The AFTER-action density: the pair's pushforward density against the product
#: reference measure, read at the pair's value.
_REF_A = ("((" + _QT + ".map (fun ω' => (S ω', A ω'))).rnDeriv\n"
          "            (ν.prod μA) (S e, A e)).toReal")
#: Their ratio, and the ratio with the two densities exchanged.
_RATIO = _REF_B + " /\n          " + _REF_A
_RATIO_SWAPPED = _REF_A + " /\n          " + _REF_B
#: The baseline-RELATIVE before-action density: the argument law's state
#: pushforward against the BASELINE's state pushforward, not against `ν`.
_REF_B_BASELINE = "((" + _QT + ".map S).rnDeriv (P.map S) (S e)).toReal"
#: The rendered source's integrand factor: the evaluation policy times the
#: before-over-after reference-density ratio.
_FACTOR = "(pe (A e) (S e) *\n          " + _RATIO + ")"
#: The whole curve: the rendered source at the tilted law, with the tilted law
#: as the outer integrating measure as well.
_CURVE = "∫ e, R e * " + _FACTOR + "\n          ∂" + _QT
#: The rate: the compiled representer paired with the tilt score, against the
#: FIXED baseline. Its own bound variable, so it shares no mutation target with
#: the rate identity above.
_W_V = "pe (A v) (S v) * fS (S v) / fSA (S v) (A v)"
_HREPR_V = ("(" + _W_V + " * (R v - q (S v) (A v))\n"
            "        + fS (S v) * g (S v))")
#: The CENTRED candidate in its place: the representer minus a constant, which
#: is what a derivation prints as the candidate rather than the representer.
_CANDIDATE_V = ("(" + _W_V + " * (R v - q (S v) (A v))\n"
                "        + fS (S v) * g (S v) - θ)")
_RATE2 = "∫ v, " + _HREPR_V + " * z v ∂P"

_CONTRACT = (r"""import AutoEIF.PolicyCertificateHeadline

open MeasureTheory
open scoped ENNReal
open AutoEIF.CondExpPath
open AutoEIF.PolicyValue
open AutoEIF.FinitePolicySourcePath
open AutoEIF.CoordinateDensityBridge
open AutoEIF.TrajectoryCoordinateSource
open AutoEIF.TrajectoryReferenceDensityBridge
open AutoEIF.TrajectorySourceDerivative
open AutoEIF.TrajectoryRepresenterIdentity
open AutoEIF.PolicySourceEquivalence
open AutoEIF.PolicyCertificateHeadline

namespace AutoEIF.PolicyCertificateHeadlineContract

variable {Ω σ α : Type*} {sSA sS m₀ : MeasurableSpace Ω} {P : Measure[m₀] Ω}
  [MeasurableSpace σ] {ν : Measure σ} [MeasurableSpace α] {μA : Measure α}
  {S : Ω → σ} {A : Ω → α} {R : Ω → ℝ} {fSA : σ → α → ℝ} {fS : σ → ℝ}
  {pe : α → σ → ℝ} {q : σ → α → ℝ} {g : σ → ℝ}

/-- **The rate IS the compiled representer's pairing, stated independently.**
The source integrand -- the reward times the engine's importance weight, in the
order the derivative produces it -- against the tilt score corrected by the one
moving stage, equals the engine's compiled representer paired with the score.
Both the weight and the representer are written out, so neither can be absorbed
by a definition. The engine's hypothesis bundle is an EXPLICIT parameter: the
statement itself does not mention it, so a section hypothesis would not be
included here. -/
theorem rate_is_compiled_representer_pairing
    (hl : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g)
    [IsProbabilityMeasure P]
    (hSsig : sS = MeasurableSpace.comap S inferInstance)
    (hSAsig : sSA = MeasurableSpace.comap (fun ω => (S ω, A ω)) inferInstance)
    (s : Ω → ℝ) {M : ℝ} (hM : 0 ≤ M)
    (hsm : AEStronglyMeasurable[m₀] s P) (hsb : ∀ ω, |s ω| ≤ M) :
    @@RATE_IDENTITY@@ := by
  have h := rate_eq_integral_hRepr_mul hl (s := s) hM hsm hsb
  simp only [weight, stageScore, hRepr] at h
  exact h

/-- **The headline conjunct, stated independently.** The derivative at zero of
the source an ENGINE RENDERS -- the reward against the evaluation policy times
the before-over-after ratio of pushforward densities taken against each
coordinate's OWN reference measure, integrated against the same tilted law --
is the engine's COMPILED representer paired with the tilt score against the
fixed baseline. The tilt, both rendered densities and the representer are
written out; `u` is a spare path time and `θ` a spare constant, carried only
for the controls named in this file's mutation table. -/
theorem headline_rendered_source_derivative
    (hl : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g)
    (hS : Measurable[m₀] S) (hSA : Measurable[m₀] (fun ω => (S ω, A ω)))
    [IsProbabilityMeasure P] [SigmaFinite ν] [SigmaFinite μA]
    [SigmaFinite (P.map S)] [SigmaFinite (P.trim (comap_le hS))]
    [SigmaFinite (P.map (fun ω => (S ω, A ω)))]
    [SigmaFinite (P.trim (comap_le hSA))]
    (hSsig : sS = MeasurableSpace.comap S inferInstance)
    (hSAsig : sSA = MeasurableSpace.comap (fun ω => (S ω, A ω)) inferInstance)
    (z H : Ω → ℝ) (u θ : ℝ) {M : ℝ} (hM : 0 < M)
    (hzmeas : Measurable[m₀] z) (hzb : ∀ ω, |z ω| ≤ M)
    (hH : Integrable H P)
    (hRW : ∀ᵐ ω ∂P, |R ω * weight pe fS fSA S A ω| ≤ H ω)
    (hint : ∀ s, Integrable (fun a => fSA s a) μA)
    (hPrefB : P.map S ≪ ν)
    (hPrefA : P.map (fun ω => (S ω, A ω)) ≪ ν.prod μA)
    -- RESTRICTED to the admissible window, matching the headline. A global
    -- `∀ r : ℝ` form is UNSATISFIABLE for any score measurable w.r.t. σ(S, A)
    -- and not a.e. zero, because `affinePath` tilts by `ENNReal.ofReal (1 + r·z)`
    -- and that clips negatives to zero; the headline conjunct would then be
    -- vacuous for exactly the σ(S) directions generating the `fS · g` term. This
    -- contract is an INDEPENDENT restatement of the headline's shape, so it
    -- tracks the window; a mismatch is a Lean type error ("… but is expected to
    -- have type ∀ (u : ℝ), |u| < 1 / M → …").
    (hQBs : ∀ r : ℝ, |r| < 1 / M → SigmaFinite ((affinePath P z r).map S))
    (hQAs : ∀ r : ℝ, |r| < 1 / M →
      SigmaFinite ((affinePath P z r).map (fun ω => (S ω, A ω))))
    (hQBsf : ∀ r : ℝ, |r| < 1 / M → SFinite ((affinePath P z r).map S))
    (hQAsf : ∀ r : ℝ, |r| < 1 / M →
      SFinite ((affinePath P z r).map (fun ω => (S ω, A ω))))
    (hposA : ∀ᵐ ω ∂P,
      referenceDensity (fun ω' => (S ω', A ω')) (ν.prod μA) P ω ≠ 0)
    (hposQA : ∀ r : ℝ, |r| < 1 / M → ∀ᵐ ω ∂P,
      coordinateDensity (fun ω' => (S ω', A ω')) P (affinePath P z r) ω ≠ 0) :
    HasDerivAt (fun t : ℝ =>
        @@CURVE@@)
      (@@RATE2@@) 0 := by
  have h := hasDerivAt_renderedSource_eq_hRepr_pairing hl hS hSA hSsig hSAsig
    z H hM hzmeas hzb hH hRW hint hPrefB hPrefA hQBs hQAs hQBsf hQAsf hposA
    hposQA
  simp only [renderedSource, referenceDensity, hRepr, weight, affinePath] at h
  exact h

end AutoEIF.PolicyCertificateHeadlineContract
""".replace("@@RATE_IDENTITY@@", _RATE_IDENTITY).replace("@@CURVE@@", _CURVE)
   .replace("@@RATE2@@", _RATE2))

_THEOREMS = tuple(f"AutoEIF.{_H}.{x}" for x in (
    "rate_eq_integral_hRepr_mul",
    "hasDerivAt_renderedSource_eq_hRepr_pairing",
)) + tuple(f"{_N}.{x}" for x in (
    "rate_is_compiled_representer_pairing",
    "headline_rendered_source_derivative",
))

_AUDIT = f"import {_H}Contract\n" + "\n".join(
    f"#print axioms {x}" for x in _THEOREMS) + "\n"

# Each control changes the intended MECHANISM and stays well formed, so the
# kernel must reject it on a type mismatch rather than on a name or a parse
# error. Every identifier a control introduces is already in scope in the
# contract, and every target is a single minimal edit of the expected
# statement, so the kernel path is always `exact h` against a proposition that
# differs from the accepted theorem's. Every control below is a genuinely FALSE
# proposition on the finite data of the oracle further down -- not a
# weaker-but-true variant, which would test proof-term binding and not
# correctness. The comment above each one names what it discriminates.
_MUTATIONS = {
    # frozen_argument_law -- the two rendered densities read at the BASELINE
    # instead of the tilted law, with the outer law still moving: the curve
    # keeps the tilt but loses both moving marginal ratios.
    "frozen_argument_law": (_FACTOR, _FACTOR.replace(_QT, "P")),
    # dropped_tilt -- the path time replaced throughout by the spare time, so
    # the curve is CONSTANT in `t` and its derivative at zero is zero.
    "dropped_tilt": (_CURVE, _CURVE.replace("1 + t * z y", "1 + u * z y")),
    # candidate_for_representer -- the score paired with the CENTRED candidate
    # instead of with the representer the engine compiles.
    "candidate_for_representer": (_HREPR_V, _CANDIDATE_V),
    # dropped_value_term -- the initial-value term dropped from the
    # representer, leaving the policy-weighted residual alone.
    "dropped_value_term": ("\n        + " + _VALUE_OMEGA + ")", ")"),
    # dropped_residual_term -- the policy-weighted residual dropped, leaving
    # the initial-value term alone.
    "dropped_residual_term": (_RESIDUAL_OMEGA + "\n        + ", ""),
    # uncentred_pairing -- the representer paired with the raw reward instead
    # of with the tilt score.
    "uncentred_pairing": (" * s ω ∂P", " * R ω ∂P"),
    # swapped_reference_measures -- the before- and after-action
    # reference-relative densities exchanged in the rendered ratio.
    "swapped_reference_measures": (_RATIO, _RATIO_SWAPPED),
    # baseline_relative_density -- the BASELINE-relative density used where the
    # REFERENCE-relative one belongs, in the before-action numerator.
    "baseline_relative_density": (_REF_B, _REF_B_BASELINE),
    # wrong_outer_law -- the rendered source integrated against the baseline
    # instead of against the argument law the densities are taken at.
    "wrong_outer_law": ("∂" + _QT, "∂P"),
    # sign_reversed_rate -- the rate negated.
    "sign_reversed_rate": (_RATE2, "-(" + _RATE2 + ")"),
}


def _autoeif_imports(name):
    """The `import AutoEIF.*` lines of one proof module, in file order."""
    text = (_REPO / "lean/proofs" / f"{name}.lean").read_text(encoding="utf-8")
    return re.findall(r"^import AutoEIF\.(\S+)", text, re.M)


def _foreign_imports(name):
    """Every import of one proof module that is neither AutoEIF nor Mathlib."""
    text = (_REPO / "lean/proofs" / f"{name}.lean").read_text(encoding="utf-8")
    return tuple(line for line in re.findall(r"^import (\S+)", text, re.M)
                 if not line.startswith(("AutoEIF.", "Mathlib")))


def test_mutation_table_and_statement_independence():
    """Checked without Lean, so a malformed control table, an incomplete import
    closure or a statement that leans on the module's own definitions is
    reported here rather than after a long Lean compile."""
    assert len(_MUTATIONS) == 10
    for name, (before, after) in _MUTATIONS.items():
        assert _CONTRACT.count(before) == 1, f"{name}: target not unique"
        assert after != before, f"{name}: no-op mutation"
        assert _CONTRACT.replace(before, after) != _CONTRACT, f"{name}: inert"
    # No two controls may produce the SAME mutant file: a duplicate would be
    # counted twice as evidence.
    mutants = {name: _CONTRACT.replace(before, after)
               for name, (before, after) in _MUTATIONS.items()}
    assert len(set(mutants.values())) == len(_MUTATIONS)
    # The two edits that freeze the densities act on both of them and leave the
    # outer law alone; the outer-law edit acts on the outer law alone.
    assert _FACTOR.count(_QT) == 2 and _CURVE.count(_QT) == 3
    assert _CURVE.count("1 + t * z y") == 3
    # The namespace is opened and closed exactly once, so renaming it for a
    # control cannot leave a mutant sharing the accepted file's declarations.
    assert _CONTRACT.count(_N) == 2
    # No written proposition may name a DEFINITION of the module under test or
    # of the modules it imports: an alias could otherwise absorb a control. The
    # six signature-only names are exempt by the note above the fragments, and
    # none of them occurs in a fragment.
    for fragment in (_RATE_IDENTITY, _CURVE, _RATE2, _CANDIDATE_V,
                     _RATIO_SWAPPED, _REF_B_BASELINE):
        for alias in ("renderedSource", "oneStepSource", "twoStepSource",
                      "updatedWeight", "marginalDensity", "coordinateDensity",
                      "referenceDensity", "weight", "hRepr", "sourceIntegrand",
                      "stageRepresenter", "stageScore", "horizonRate",
                      "affinePath", "candidateRaw", "printedCandidate",
                      "PolicyValueLaw", "comap_le", "target"):
            assert alias not in fragment, f"statement leans on {alias}"
    # The pin covers the module under test, which is compiled last.
    assert _MODULES[-1] == _H and len(set(_MODULES)) == len(_MODULES)
    for name in _MODULES:
        assert (_REPO / "lean/proofs" / f"{name}.lean").is_file(), name
    # The closure is COMPLETE and ORDERED: every AutoEIF import of every module
    # listed is itself listed, and listed earlier. This re-derives the table
    # from the sources rather than trusting the comment above it.
    position = {name: index for index, name in enumerate(_MODULES)}
    for name in _MODULES:
        for dependency in _autoeif_imports(name):
            assert dependency in position, f"{name} imports {dependency}"
            assert position[dependency] < position[name], (name, dependency)
    # And the only non-Mathlib external import in the closure is the pinned
    # StatLean module, which is supplied by the environment, not compiled here.
    for name in _MODULES:
        assert _foreign_imports(name) == _EXTERNAL.get(name, ()), name


# ---------------------------------------------------------------------------
# Independent finite oracle. Exact rational arithmetic, no AutoEIF code, no
# floats, and no helper shared with the compiler or with the Lean proof.
#
# The sample space has EIGHT atoms, indexed by (state, action, reward coin).
# Two atoms share every (state, action) cell, so neither the reward nor the
# tilt score is measurable for the after-action history. The two history sigma
# algebras are the explicit partitions
#
#   before-action history  sigma(S)    = the two STATE blocks
#   after-action history   sigma(S, A) = the four (STATE, ACTION) cells
#
# and the state partition is coarser, which is checked rather than assumed.
#
# Each coordinate carries its OWN reference measure -- `nu` on the two states,
# `muA` on the two actions, both deliberately non-uniform -- and the joint
# density is the engine's: `fSA(s, a) = P(S = s, A = a) / (nu(s) muA(a))`, with
# `fS(s) = sum_a fSA(s, a) muA(a)` its marginal, so that
# `P.map (S, A) = (nu x muA).withDensity fSA` holds atom by atom. The engine's
# nuisances are block conditional expectations: `q` is the cell average of the
# reward and `fS g` is the state-block average of the weighted reward.
#
# What is checked:
#
#   * the representer identity, atom by atom:
#         hRepr = weight (R - q) + fS g
#               = W R + (E[W R | sigma(S)] - E[W R | sigma(S, A)]);
#   * the rendered source equals the library form at the baseline AND at every
#     tilt used, atom by atom and as an integral, because
#         pe fS (1 + t b) / (fSA (1 + t a)) = W (1 + t b) / (1 + t a);
#   * the rate, by two independent routes;
#   * the second-order remainder of the tilted source, in closed form, falling
#     a hundredfold per decade inside a window DERIVED from the data;
#   * every wrong mechanism, against the right one.
#
# Every mechanism's curve has the shape
#
#     mech(t) = sum_atoms k (1 + t u) (1 + t v) / (1 + t w)
#
# whose first-order coefficient is sum k (u + v - w) and whose remainder is
# exactly t^2 sum k (u - w) (v - w) / (1 + t w). Both routes are computed for
# every mechanism, which is the second way each number is cross-checked.
# ---------------------------------------------------------------------------

_ATOMS = range(8)
#: The state of each atom: two atoms per (state, action) cell.
_STATE = (0, 0, 0, 0, 1, 1, 1, 1)
#: The action of each atom.
_ACTION = (0, 0, 1, 1, 0, 0, 1, 1)
#: The baseline table, in twenty-fourths. Every atom carries mass, so every
#: conditioning block is non-degenerate; the cells are deliberately unequal, so
#: the behaviour policy is not uniform and the weight is not constant.
_P = (F(3, 24), F(1, 24), F(2, 24), F(2, 24),
      F(1, 24), F(5, 24), F(4, 24), F(6, 24))
#: The state's own reference measure, non-uniform, so that the state marginal
#: density `fS` is NOT the state's probability and the baseline-relative
#: density is a different function from the reference-relative one.
_NU = {0: F(1), 1: F(3)}
#: The action's own reference measure, also non-uniform.
_MU = {0: F(1), 1: F(3)}
#: The reward. Nonnegative, as the engine's bounded-reward hypothesis has it,
#: and different across the two atoms of EVERY cell, so the regression is a
#: strict average and `R - q` is nonzero on every atom.
_R = (F(2), F(6), F(1), F(3), F(4), F(1), F(5), F(2))
#: The evaluation policy density `pe(action, state)` with respect to `muA`. A
#: proper policy at each state, and different from the behaviour policy at both.
_PE = {(0, 0): F(1, 4), (1, 0): F(1, 4), (0, 1): F(3, 4), (1, 1): F(1, 12)}
#: The bounded tilt score. Mean zero under the baseline, so the affine tilt is
#: a probability path, and |z| <= 2, so every step size used below keeps the
#: tilt density and both conditional denominators strictly positive. It is NOT
#: measurable for the cell partition, which is what makes the stage correction
#: and the second-order term non-degenerate.
_Z = (F(2), F(2), F(-2), F(2), F(-1), F(-1), F(-2), F(1))
#: The two history partitions, written out. The after-action one refines the
#: before-action one, which is the filtration ordering.
_BEFORE = (frozenset({0, 1, 2, 3}), frozenset({4, 5, 6, 7}))
_AFTER = (frozenset({0, 1}), frozenset({2, 3}), frozenset({4, 5}),
          frozenset({6, 7}))
#: The path times the remainder is measured at: one per decade.
_TIMES = (F(1, 10), F(1, 100), F(1, 1000), F(1, 10000))


def _covers(partition):
    """A partition of the sample space: every atom in exactly one block."""
    return sorted(w for block in partition for w in block) == list(_ATOMS)


def _mass(block):
    return sum((_P[w] for w in block), F(0))


def _cond(partition, values):
    """Exact conditional expectation: the block average, atom by atom."""
    out = [None] * len(_P)
    for block in partition:
        weight = _mass(block)
        assert weight > 0, "a conditioning block must carry baseline mass"
        mean = sum((_P[w] * values[w] for w in block), F(0)) / weight
        for w in block:
            out[w] = mean
    return tuple(out)


def _cell_mass():
    """`P(S = s, A = a)`: the pushforward of the baseline along the pair."""
    out = {}
    for w in _ATOMS:
        key = (_STATE[w], _ACTION[w])
        out[key] = out.get(key, F(0)) + _P[w]
    return out


def _joint_density():
    """`fSA(s, a)`: the pair's pushforward density against `nu x muA`."""
    return {key: value / (_NU[key[0]] * _MU[key[1]])
            for key, value in _cell_mass().items()}


def _state_marginal():
    """`fS(s) = integral of fSA(s, .) against muA`: the engine's own binding."""
    joint = _joint_density()
    return {s: sum((joint[(s, a)] * _MU[a] for a in (0, 1)), F(0))
            for s in (0, 1)}


def _state_mass():
    """`P(S = s)`, the route the state reference density is cross-checked by."""
    out = {}
    for w in _ATOMS:
        out[_STATE[w]] = out.get(_STATE[w], F(0)) + _P[w]
    return out


def _weight():
    """`pe(A, S) fS(S) / fSA(S, A)`: the engine's importance weight."""
    joint, marginal = _joint_density(), _state_marginal()
    return tuple(_PE[(_ACTION[w], _STATE[w])] * marginal[_STATE[w]]
                 / joint[(_STATE[w], _ACTION[w])] for w in _ATOMS)


def _regression():
    """`q(s, a) = E[R | S = s, A = a]`, as a cell average."""
    fine = _cond(_AFTER, _R)
    return {(_STATE[w], _ACTION[w]): fine[w] for w in _ATOMS}


def _source_integrand():
    """`J = W R`, the source integrand of the one-stage policy value."""
    weight = _weight()
    return tuple(weight[w] * _R[w] for w in _ATOMS)


def _value_term():
    """`fS(S) g(S) = E[W R | sigma(S)]`, the engine's `nuis_g`."""
    return _cond(_BEFORE, _source_integrand())


def _normalised_value():
    """`g(s)`: the value term over the state marginal density."""
    marginal, value = _state_marginal(), _value_term()
    return {s: value[w] / marginal[s] for w in _ATOMS for s in (_STATE[w],)}


def _compiled_representer(*, drop_value=False, drop_residual=False):
    """`hRepr = W (R - q) + fS g`, with the two drop mechanisms available."""
    weight, q, value = _weight(), _regression(), _value_term()
    out = []
    for w in _ATOMS:
        total = F(0)
        if not drop_residual:
            total += weight[w] * (_R[w] - q[(_STATE[w], _ACTION[w])])
        if not drop_value:
            total += value[w]
        out.append(total)
    return tuple(out)


def _stage_representer():
    """`E[J | sigma(S)] - E[J | sigma(S, A)]`, the one stage's contribution."""
    integrand = _source_integrand()
    coarse, fine = _cond(_BEFORE, integrand), _cond(_AFTER, integrand)
    return tuple(x - y for x, y in zip(coarse, fine))


def _stage_score():
    """`E[z | sigma(S)] - E[z | sigma(S, A)]`, the stage's score correction."""
    coarse, fine = _cond(_BEFORE, _Z), _cond(_AFTER, _Z)
    return tuple(x - y for x, y in zip(coarse, fine))


def _pairing(values, probe=None):
    """`integral of values * probe against the baseline`. The probe is the tilt
    score unless a control replaces it."""
    probe = _Z if probe is None else probe
    return sum((_P[w] * values[w] * probe[w] for w in _ATOMS), F(0))


def _rendered_integrand(t):
    """The integrand an ENGINE RENDERS at the tilted law, atom by atom: the
    reward times the evaluation policy times the before-over-after ratio of
    REFERENCE-relative pushforward densities. At the tilted law the state
    pushforward density is `fS(s) (1 + t E[z | S = s])` and the pair's is
    `fSA(s, a) (1 + t E[z | S = s, A = a])`, each computed here from the atoms
    rather than taken from the formula."""
    joint, marginal = _joint_density(), _state_marginal()
    coarse, fine = _cond(_BEFORE, _Z), _cond(_AFTER, _Z)
    out = []
    for w in _ATOMS:
        ref_before = marginal[_STATE[w]] * (1 + t * coarse[w])
        ref_after = joint[(_STATE[w], _ACTION[w])] * (1 + t * fine[w])
        out.append(_R[w] * (_PE[(_ACTION[w], _STATE[w])] * ref_before
                            / ref_after))
    return tuple(out)


def _library_integrand(t):
    """The library's integrand at the same law: the engine's FIXED weight times
    the ratio of BASELINE-relative coordinate densities, which are `1 + t b`
    and `1 + t a`. A different expression for the same number."""
    weight = _weight()
    coarse, fine = _cond(_BEFORE, _Z), _cond(_AFTER, _Z)
    return tuple(_R[w] * (weight[w] * (1 + t * coarse[w])
                          / (1 + t * fine[w])) for w in _ATOMS)


def _tilted_mass(t):
    """The tilted law, atom by atom: `(1 + t z) P`."""
    return tuple(_P[w] * (1 + t * _Z[w]) for w in _ATOMS)


def _kernels():
    """Every mechanism's curve as a quadruple `(k, u, v, w)` standing for

        mech(t) = sum_atoms k (1 + t u) (1 + t v) / (1 + t w)

    with `k` the atom's fixed factor, `u` the outer law's tilt, `v` the
    numerator density's tilt and `w` the denominator's."""
    joint, marginal = _joint_density(), _state_marginal()
    weight = _weight()
    coarse, fine = _cond(_BEFORE, _Z), _cond(_AFTER, _Z)
    zero = (F(0),) * len(_P)
    integrand = tuple(_P[w] * _R[w] * weight[w] for w in _ATOMS)
    swapped = tuple(_P[w] * _R[w] * _PE[(_ACTION[w], _STATE[w])]
                    * joint[(_STATE[w], _ACTION[w])] / marginal[_STATE[w]]
                    for w in _ATOMS)
    relative = tuple(_P[w] * _R[w] * _PE[(_ACTION[w], _STATE[w])]
                     / joint[(_STATE[w], _ACTION[w])] for w in _ATOMS)
    return {
        # The headline's own curve: the outer law and both densities move.
        "correct": (integrand, _Z, coarse, fine),
        # Both densities frozen at the baseline, the outer law still moving.
        "frozen_argument_law": (integrand, _Z, zero, zero),
        # Nothing moves: the curve is constant.
        "dropped_tilt": (integrand, zero, zero, zero),
        # The two reference-relative densities exchanged.
        "swapped_reference_measures": (swapped, _Z, fine, coarse),
        # The baseline-relative density in the before-action numerator: the
        # state marginal density `fS` disappears from the atom's fixed factor.
        "baseline_relative_density": (relative, _Z, coarse, fine),
        # The outer law frozen at the baseline while both densities move.
        "wrong_outer_law": (integrand, zero, coarse, fine),
    }


def _curve(kernel, t):
    """The mechanism's value at path time `t`, from the quadruple."""
    k, u, v, w = kernel
    return sum((k[i] * (1 + t * u[i]) * (1 + t * v[i]) / (1 + t * w[i])
                for i in _ATOMS), F(0))


def _first_order(kernel):
    """`sum k (u + v - w)`: the quadruple's first-order coefficient."""
    k, u, v, w = kernel
    return sum((k[i] * (u[i] + v[i] - w[i]) for i in _ATOMS), F(0))


def _second_order_terms(kernel):
    """`k (u - w) (v - w)`, atom by atom: expanding

        (1 + t u)(1 + t v) - (1 + t (u + v - w))(1 + t w) = t^2 (u - w)(v - w)

    identifies these as the per-atom second-order coefficients."""
    k, u, v, w = kernel
    return tuple(k[i] * (u[i] - w[i]) * (v[i] - w[i]) for i in _ATOMS)


def _second_order(kernel, t):
    """The EXACT remainder factor: dividing the identity above by `1 + t w`
    gives `mech(t) - mech(0) - t first = t^2 * this sum`, at every `t`."""
    _, _, _, w = kernel
    return sum((c / (1 + t * w[i])
                for i, c in enumerate(_second_order_terms(kernel))), F(0))


def test_exact_policy_certificate_headline_discriminators():
    """The headline's two identities and every wrong mechanism against the right
    one, in exact rational arithmetic.

    ONE mechanism is recorded here as not discriminable at a MEAN-ZERO score
    -- the centred candidate, whose pairing differs
    from the representer's by the constant times the score's mean -- and it is
    discriminated instead at a non-centred bounded probe, which is just as
    admissible in the identity it falsifies. Every other mechanism is
    discriminated against the correct number at the score itself.

    The data must not make the functional exactly AFFINE in the path time: the
    secant would then be exact, the remainder identically zero, and a
    shrinking-error assertion unsatisfiable. The second-order coefficient is asserted to be
    non-degenerate, and the remainder's fall per decade is asserted inside a
    window derived from the data rather than guessed.
    """
    assert sum(_P, F(0)) == 1 and all(p > 0 for p in _P)
    assert _covers(_BEFORE) and _covers(_AFTER)
    # The filtration ordering: the after-action history REFINES the
    # before-action one, and is not equal to it.
    for block in _AFTER:
        assert any(block <= whole for whole in _BEFORE), "histories not nested"
    assert set(_AFTER) != set(_BEFORE)
    assert all(whole not in set(_AFTER) for whole in _BEFORE)
    # Two atoms per cell, with DIFFERENT rewards and DIFFERENT scores on at
    # least one cell, so neither is cell-measurable.
    for block in _AFTER:
        assert len(block) == 2
        assert len({_R[w] for w in block}) == 2
    assert any(len({_Z[w] for w in block}) == 2 for block in _AFTER)
    # The score is bounded by two and has mean zero, so the affine tilt is a
    # probability path on the window used below.
    assert max(abs(x) for x in _Z) == 2
    assert sum((_P[w] * _Z[w] for w in _ATOMS), F(0)) == 0

    # --- the law's own bindings, derived from the table --------------------
    cells, joint, marginal = _cell_mass(), _joint_density(), _state_marginal()
    # Cell masses in twenty-fourths: 4, 4, 6, 10.
    assert cells == {(0, 0): F(1, 6), (0, 1): F(1, 6),
                     (1, 0): F(1, 4), (1, 1): F(5, 12)}
    assert sum(cells.values(), F(0)) == 1
    # fSA = cell mass / (nu muA): (1/6)/1, (1/6)/3, (1/4)/3, (5/12)/9.
    assert joint == {(0, 0): F(1, 6), (0, 1): F(1, 18),
                     (1, 0): F(1, 12), (1, 1): F(5, 108)}
    assert all(value > 0 for value in joint.values())
    # fS(0) = 1/6 + 3/18 = 1/3;  fS(1) = 1/12 + 15/108 = 2/9.
    assert marginal == {0: F(1, 3), 1: F(2, 9)}
    # The state marginal density is NOT the state's probability: it is the
    # density against `nu`, which is the second route to the same number.
    assert _state_mass() == {0: F(1, 3), 1: F(2, 3)}
    for s in (0, 1):
        assert _state_mass()[s] == marginal[s] * _NU[s]
        assert cells[(s, 0)] == joint[(s, 0)] * _NU[s] * _MU[0]
        assert cells[(s, 1)] == joint[(s, 1)] * _NU[s] * _MU[1]
    # The evaluation policy is a proper policy against `muA` at each state.
    for s in (0, 1):
        assert sum((_PE[(a, s)] * _MU[a] for a in (0, 1)), F(0)) == 1

    q = _regression()
    # q(0,0) = (3*2 + 1*6)/4 = 3;  q(0,1) = (2*1 + 2*3)/4 = 2;
    # q(1,0) = (1*4 + 5*1)/6 = 3/2; q(1,1) = (4*5 + 6*2)/10 = 16/5.
    assert q == {(0, 0): F(3), (0, 1): F(2), (1, 0): F(3, 2), (1, 1): F(16, 5)}

    weight = _weight()
    # W = pe fS / fSA, cell by cell:
    #   (0,0): (1/4)(1/3)/(1/6)    = 1/2
    #   (0,1): (1/4)(1/3)/(1/18)   = 3/2
    #   (1,0): (3/4)(2/9)/(1/12)   = 2
    #   (1,1): (1/12)(2/9)/(5/108) = 2/5
    assert weight == (F(1, 2), F(1, 2), F(3, 2), F(3, 2),
                      F(2), F(2), F(2, 5), F(2, 5))
    # Cross-check by the other route: the weight is the evaluation policy over
    # the BEHAVIOUR policy, and the behaviour policy is fSA/fS.
    for w in _ATOMS:
        behaviour = joint[(_STATE[w], _ACTION[w])] / marginal[_STATE[w]]
        assert weight[w] == _PE[(_ACTION[w], _STATE[w])] / behaviour
    # The weight is not constant, so no discriminator below is vacuous.
    assert len(set(weight)) == 4

    integrand = _source_integrand()
    assert integrand == (F(1), F(3), F(3, 2), F(9, 2),
                         F(8), F(2), F(2), F(4, 5))
    value = _value_term()
    # E[W R | S = 0] = (3*1 + 1*3 + 2*(3/2) + 2*(9/2))/8 = 18/8 = 9/4.
    # E[W R | S = 1] = (1*8 + 5*2 + 4*2 + 6*(4/5))/16 = (154/5)/16 = 77/40.
    assert value == (F(9, 4),) * 4 + (F(77, 40),) * 4
    # Cross-check, second route: the value is the evaluation policy's average
    # of the regression against `muA`, sum_a pe(a, s) q(s, a) muA(a).
    for s, expected in ((0, F(9, 4)), (1, F(77, 40))):
        assert expected == sum(
            (_PE[(a, s)] * q[(s, a)] * _MU[a] for a in (0, 1)), F(0))
    # And the normalised value the engine renders: g = (fS g)/fS.
    normalised = _normalised_value()
    assert normalised == {0: F(27, 4), 1: F(693, 80)}
    for s, expected in ((0, F(9, 4)), (1, F(77, 40))):
        assert marginal[s] * normalised[s] == expected

    # --- the representer identity, atom by atom ---------------------------
    representer = _compiled_representer()
    # W(R - q) + fS g, atom by atom:
    #   -1/2 + 9/4, 3/2 + 9/4, -3/2 + 9/4, 3/2 + 9/4,
    #   5 + 77/40, -1 + 77/40, 18/25 + 77/40, -12/25 + 77/40.
    assert representer == (F(7, 4), F(15, 4), F(3, 4), F(15, 4),
                           F(277, 40), F(37, 40), F(529, 200), F(289, 200))
    stage_representer = _stage_representer()
    assert stage_representer == (F(3, 4), F(3, 4), F(-3, 4), F(-3, 4),
                                 F(-43, 40), F(-43, 40), F(129, 200),
                                 F(129, 200))
    # THE REPRESENTER IDENTITY, independently of Lean: the engine's compiled
    # representer IS the source integrand plus the stage representer.
    for w in _ATOMS:
        assert representer[w] == integrand[w] + stage_representer[w]
    # Why: the after-action conditional mean of the integrand is W q, because
    # the weight is cell-measurable; the before-action one is the value term.
    fine_integrand = _cond(_AFTER, integrand)
    assert fine_integrand == (F(3, 2), F(3, 2), F(3), F(3),
                              F(3), F(3), F(32, 25), F(32, 25))
    for w in _ATOMS:
        assert fine_integrand[w] == weight[w] * q[(_STATE[w], _ACTION[w])]
    assert _cond(_BEFORE, integrand) == value
    # The identity is not a tautology: the stage genuinely moves the integrand.
    assert all(s != 0 for s in stage_representer)
    assert representer != integrand
    # The tower property, as an independent check that the two means are nested.
    assert _cond(_BEFORE, fine_integrand) == value
    # And the engine's own centring: the representer integrates to the estimand.
    estimand = sum((_P[w] * integrand[w] for w in _ATOMS), F(0))
    assert estimand == F(61, 30)
    assert sum((_P[w] * representer[w] for w in _ATOMS), F(0)) == estimand

    # --- the rendered source IS the library form --------------------------
    kernels = _kernels()
    correct = kernels["correct"]
    # At the baseline the two moving ratios are one and both presentations are
    # the estimand itself.
    assert _rendered_integrand(F(0)) == _library_integrand(F(0))
    assert sum((_P[w] * _rendered_integrand(F(0))[w] for w in _ATOMS),
               F(0)) == estimand
    assert _curve(correct, F(0)) == estimand
    # And at every tilt used: atom by atom, and as an integral against the
    # tilted law, which is what the equivalence step claims.
    for t in _TIMES:
        rendered, library = _rendered_integrand(t), _library_integrand(t)
        assert rendered == library
        tilted = _tilted_mass(t)
        assert sum(tilted, F(0)) == 1
        assert all(mass > 0 for mass in tilted)
        assert sum((tilted[w] * rendered[w] for w in _ATOMS), F(0)) == _curve(
            correct, t)

    # --- the rate, by two independent routes -------------------------------
    stage_score = _stage_score()
    assert stage_score == (F(-1), F(-1), F(1), F(1),
                           F(1, 2), F(1, 2), F(-3, 10), F(-3, 10))
    rate = _pairing(representer)
    assert rate == F(149, 600)
    assert rate != 0, "a zero rate would make every discriminator vacuous"
    # Route two: the source integrand against the corrected score, which is the
    # left-hand side of the rate identity.
    assert rate == sum((_P[w] * _R[w] * weight[w]
                        * (_Z[w] + stage_score[w]) for w in _ATOMS), F(0))
    # Route three: the quadruple's first-order coefficient.
    assert rate == _first_order(correct)
    # Route four: the rate splits into the tilt pairing plus the stage pairing,
    # which are the frozen-density and frozen-outer-law numbers below.
    assert rate == _first_order(kernels["frozen_argument_law"]) + _first_order(
        kernels["wrong_outer_law"])

    # --- NONDEGENERACY: the curve is not affine in the path time -----------
    terms = _second_order_terms(correct)
    assert terms == (F(0), F(0), F(-1, 4), F(3, 4),
                     F(0), F(0), F(9, 50), F(-9, 125))
    total = sum(terms, F(0))
    assert total == F(76, 125)
    assert total != 0, "the second-order term must not vanish"
    assert _second_order(correct, F(0)) == total
    # The atoms carrying no second-order mass are exactly those whose cell
    # score is constant: there the tilt cannot move the ratio at second order.
    fine_score = _cond(_AFTER, _Z)
    for w in _ATOMS:
        if terms[w] == 0:
            assert _Z[w] == fine_score[w]

    # --- the remainder is of exact order two, with a DERIVED window --------
    # g(t) = sum c / (1 + t a) with a the after-action score. On the support of
    # c every |a| is at most A, so each factor sits within tA/(1 - tA) of one
    # and |g(t) - S| <= T tA/(1 - tA) =: delta(t), with S = sum c and
    # T = sum |c|. delta is increasing, so for 0 < t <= 1/10 the decade ratio
    # rem(t)/rem(t/10) = 100 g(t)/g(t/10) lies between
    # 100 (S - delta)/(S + delta) and 100 (S + delta)/(S - delta) at
    # delta = delta(1/10). Nothing here assumes the ratio is exactly 100.
    spread = sum((abs(c) for c in terms), F(0))
    assert spread == F(313, 250)
    bound = max(abs(fine_score[w]) for w in _ATOMS if terms[w] != 0)
    assert bound == F(1, 5)
    delta = spread * (bound / 10) / (1 - bound / 10)
    assert delta == F(313, 12250)
    assert delta < total, "the window is only informative below the signal"
    low = 100 * (total - delta) / (total + delta)
    high = 100 * (total + delta) / (total - delta)
    assert low == F(713500, 7761) and high == F(155220, 1427)
    # The window is tight enough for "a hundredfold fall per decade" to mean
    # something: it is strictly inside (80, 125).
    assert F(80) < low < F(100) < high < F(125)
    # The per-atom bound the window rests on, checked rather than assumed.
    for t in _TIMES:
        for w in _ATOMS:
            if terms[w] != 0:
                assert abs(1 / (1 + t * fine_score[w]) - 1) <= (
                    t * bound / (1 - t * bound))
    remainders = []
    for t in _TIMES:
        assert 1 + t * min(min(_Z), min(fine_score)) > 0
        remainder = _curve(correct, t) - estimand - t * rate
        # The closed form, by a route that never calls the curve at all.
        assert remainder == t ** 2 * _second_order(correct, t)
        assert remainder > 0
        # Equivalently: the secant exceeds the rate by exactly t times the tail,
        # so the secant is NOT exact and the data is not affine in the tilt.
        assert (_curve(correct, t) - estimand) / t - rate == (
            t * _second_order(correct, t))
        assert (_curve(correct, t) - estimand) / t != rate
        remainders.append(remainder)
    for j in range(len(remainders) - 1):
        ratio = remainders[j] / remainders[j + 1]
        assert low < ratio < high, (j, ratio)

    # --- every wrong curve, against the right one --------------------------
    derivatives = {name: _first_order(kernel)
                   for name, kernel in kernels.items()}
    # Both densities frozen at the baseline: the rate loses the stage entirely
    # and is the bare tilt pairing of the source integrand.
    assert derivatives["frozen_argument_law"] == F(-13, 60)
    assert derivatives["frozen_argument_law"] == sum(
        (_P[w] * integrand[w] * _Z[w] for w in _ATOMS), F(0))
    # A constant curve has derivative zero, whatever constant it is. The
    # control freezes the curve at the SPARE path time, which is universally
    # quantified, so the oracle reads it at the spare time zero, where the
    # constant is the estimand itself; the derivative is zero either way.
    assert derivatives["dropped_tilt"] == 0
    for t in _TIMES:
        assert _curve(kernels["dropped_tilt"], t) == estimand
    # The two reference densities exchanged.
    assert derivatives["swapped_reference_measures"] == F(221, 13824)
    # The baseline-relative density in the numerator: the state marginal
    # density is gone, so even the value at the baseline moves.
    assert derivatives["baseline_relative_density"] == F(-303, 400)
    assert _curve(kernels["baseline_relative_density"], F(0)) == F(321, 40)
    assert _curve(kernels["swapped_reference_measures"], F(0)) == F(1417, 6912)
    # The outer law frozen: the rate is the stage pairing alone.
    assert derivatives["wrong_outer_law"] == F(93, 200)
    assert derivatives["wrong_outer_law"] == sum(
        (_P[w] * integrand[w] * stage_score[w] for w in _ATOMS), F(0))
    # Each wrong curve's remainder is its own closed form too, which is the
    # second route to each of the numbers above.
    for name, kernel in kernels.items():
        for t in _TIMES:
            assert (_curve(kernel, t) - _curve(kernel, F(0))
                    - t * derivatives[name]) == t ** 2 * _second_order(
                        kernel, t)

    # --- every wrong pairing, against the right one ------------------------
    dropped_value = _pairing(_compiled_representer(drop_value=True))
    assert dropped_value == F(7, 50)
    dropped_residual = _pairing(_compiled_representer(drop_residual=True))
    assert dropped_residual == F(13, 120)
    # The two drops partition the rate, which is a second route to both.
    assert dropped_value + dropped_residual == rate
    uncentred = _pairing(representer, probe=_R)
    assert uncentred == F(31913, 4800)
    reversed_rate = -rate
    assert reversed_rate == F(-149, 600)

    # --- every mechanism gives a DIFFERENT number -------------------------
    numbers = {"correct": rate, **{name: derivatives[name] for name in
                                   kernels if name != "correct"},
               "dropped_value_term": dropped_value,
               "dropped_residual_term": dropped_residual,
               "uncentred_pairing": uncentred,
               "sign_reversed_rate": reversed_rate}
    assert len(numbers) == 10
    assert len(set(numbers.values())) == 10, numbers
    for name, number in numbers.items():
        if name != "correct":
            assert number != rate, name

    # --- NOT discriminable at a mean-zero score: the CENTRED candidate. Its pairing differs from the
    # representer's by the constant times the score's mean, and the score is
    # mean zero here, so at the score itself the two numbers coincide.
    for constant in (F(1), F(-3, 7)):
        centred = tuple(h - constant for h in representer)
        assert _pairing(centred) == rate
    # It is discriminated at a NON-centred bounded probe, which the identity it
    # falsifies admits just as readily: there the candidate pairing is the
    # representer pairing minus the constant, and the estimand is what the
    # representer integrates to.
    probe = (F(1),) * 8
    assert _pairing(representer, probe=probe) == estimand == F(61, 30)
    for constant in (F(1), F(-3, 7)):
        centred = tuple(h - constant for h in representer)
        assert _pairing(centred, probe=probe) == estimand - constant
        assert _pairing(centred, probe=probe) != estimand


@pytest.fixture(scope="module")
def policy_certificate_kernel(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("policy_certificate").resolve()
    report = {"scope":
              "ONE_STAGE_RENDERED_SOURCE_TO_COMPILED_REPRESENTER_HEADLINE_ONLY",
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
    assert _digest(sources[-1]) == _PIN, "policy certificate headline drift"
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
        # Neither the module under test nor any module it imports may be
        # shadowed by an external olean: the dependencies are compiled here.
        for name in _MODULES:
            assert not (entry / "AutoEIF" / f"{name}.olean").exists()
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
                    reason="REQUIRE_LEAN=1 not set: the kernel check compiles Lean modules and needs the pinned Lean environment")
@pytest.mark.parametrize("mutation", (None, *_MUTATIONS))
def test_real_lean_policy_certificate_headline_contract(
        policy_certificate_kernel, mutation):
    root, positive, original_opts = policy_certificate_kernel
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
