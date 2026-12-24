"""Baseline reference-density to engine-density match only; needs the pinned Lean environment.

The module under test identifies the BASELINE's reference-relative coordinate
densities with the densities `AutoEIF.PolicyValue` actually names. Its five
theorems are: the pair's pushforward density against the product reference
measure IS `fSA` (unconditional, from the engine's own `law` field); the same
read at the pair's value; the before-action marginal law, which needs the
integrability that makes the engine's `marginal` field mean what its name says;
the same read at the state's value; and the consequence that the engine's own
importance weight IS the evaluation policy times the before-over-after
reference-density ratio.

Nothing here asserts that any engine's rendered source equals a library source,
binds a candidate or a compiled derivative, claims a derivative or an
efficiency bound, or reaches a verdict on any corpus row. This file accepts a
density-identification component and nothing else; it accepts no benchmark
case, so the report's `original_source_cases_accepted` list stays empty.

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
_H = "PolicyBaselineDensityMatch"
_N = "AutoEIF.PolicyBaselineDensityMatchContract"
#: SHA-256 of lean/proofs/PolicyBaselineDensityMatch.lean (the module under test). A change to the
#: module must change this pin; an unexplained move means drift.
_PIN = "5e6ce737f292a57c229f433c468598e18ecd1d7b1c91af64b4d0ee2cb548a5bb"
#: Compiled in this order, so that every module's imports precede it. This is
#: the module's whole import closure in dependency order, derived by following
#: the `import AutoEIF.*` lines transitively:
#:
#:   PolicyBaselineDensityMatch       -> PolicyValue,
#:                                       TrajectoryReferenceDensityBridge
#:   TrajectoryReferenceDensityBridge -> TrajectoryCoordinateSource
#:   TrajectoryCoordinateSource       -> FinitePolicySourcePath,
#:                                       CoordinateDensityBridge
#:   FinitePolicySourcePath           -> CondExpPath
#:   CoordinateDensityBridge          -> CondExpPath
#:   PolicyValue                      -> (no AutoEIF import; StatLean + Mathlib)
#:   CondExpPath                      -> (Mathlib only)
#:
#: `StatLean.AsymptoticStatistics.Core.EIF`, which `PolicyValue` imports, is
#: supplied by the pinned external environment and is NOT an AutoEIF module, so
#: it is not compiled here and does not appear below;
#: `test_mutation_table_and_statement_independence` re-derives the closure from
#: the sources and checks that it is the only such external import. The module
#: under test is last, which is the one the pin covers.
_MODULES = ("PolicyValue", "CondExpPath", "FinitePolicySourcePath",
            "CoordinateDensityBridge", "TrajectoryCoordinateSource",
            "TrajectoryReferenceDensityBridge", _H)
#: The one external, non-Mathlib import of the closure, carried as data so the
#: table test can check that nothing else has crept in.
_EXTERNAL = {"PolicyValue": ("StatLean.AsymptoticStatistics.Core.EIF",)}

# ---------------------------------------------------------------------------
# The five identifications, spelled out INDEPENDENTLY of the proof file's own
# definitions: every pushforward density, every coordinate read and the
# engine's importance weight are written out in full, so a mutation of either
# side must be rejected by the kernel on a type mismatch rather than absorbed
# by an alias. Each theorem below uses its OWN bound variables and its own name
# for the integrability hypothesis, so every mutation target occurs exactly
# once in the contract text -- which
# `test_mutation_table_and_statement_independence` checks without Lean.
#
# `PolicyValueLaw` is the ONE name of an imported module that the contract
# uses. It is deliberate and unavoidable: it is the engine's own hypothesis
# bundle, i.e. the thing the identifications are derived FROM, and it appears
# only in theorem SIGNATURES, never inside a written proposition, so no
# mutation of a proposition can be absorbed by unfolding it. It is also passed
# EXPLICITLY to every theorem rather than left to a section `variable`: a
# section hypothesis is included only in declarations whose STATEMENT mentions
# it, and none of these statements does.
#
# The LAST theorem is the same before-action identification at a state
# coordinate whose CODOMAIN is the sample space itself. Nothing about the
# mathematics changes; the point is that `(E y)` and `y` then have the same
# type, so DROPPING the coordinate read is a well-formed statement and the
# kernel -- not the elaborator -- is what rejects it. With a coordinate into a
# separate codomain that control could only ever fail to typecheck, which tests
# the elaborator and nothing about the proof.
# ---------------------------------------------------------------------------

# --- the pair's density against the product reference, at `p` and `z` ------
_PAIR_DERIV = "(P.map (fun p => (S p, A p))).rnDeriv (ν.prod μA)"
_PAIR_SELF = ("(P.map (fun p => (S p, A p))).rnDeriv\n"
              "        (P.map (fun p => (S p, A p)))")
_PAIR_DENSITY = "fun z => ENNReal.ofReal (fSA z.1 z.2)"
_PAIR_STATE_DENSITY = "fun z => ENNReal.ofReal (fS z.1)"
_RNDERIV = _PAIR_DERIV + "\n      =ᵐ[ν.prod μA] " + _PAIR_DENSITY

# --- the after-action reference density, at `b` (read) and `c` (coordinate) -
_AFTER_DERIV = ("(P.map (fun c => (S c, A c))).rnDeriv\n"
                "        (ν.prod μA) (S b, A b)")
_AFTER_DERIV_REVERSED = ("(ν.prod μA).rnDeriv\n"
                         "        (P.map (fun c => (S c, A c))) (S b, A b)")
_AFTER = ("(fun b => (" + _AFTER_DERIV + ").toReal)\n"
          "      =ᵐ[P] fun b => fSA (S b) (A b)")

# --- the before-action marginal law, at `t`, with its side condition -------
_MARGINAL_SIDE = "(hintB : ∀ u, Integrable (fun b => fSA u b) μA)"
_MARGINAL_DENSITY = "ν.withDensity (fun t => ENNReal.ofReal (fS t))"
_MARGINAL = "P.map S = " + _MARGINAL_DENSITY

# --- the before-action reference density, at `d` ---------------------------
_BEFORE_VALUE = "fun d => fS (S d)"
_BEFORE = ("(fun d => ((P.map S).rnDeriv ν (S d)).toReal)\n"
           "      =ᵐ[P] " + _BEFORE_VALUE)

# --- the weight identity, at `x` ------------------------------------------
_WEIGHT = "pe (A x) (S x) * fS (S x) / fSA (S x) (A x)"
_WEIGHT_NO_POLICY = "fS (S x) / fSA (S x) (A x)"
_REF_B = "((P.map S).rnDeriv ν (S x)).toReal"
_REF_A = ("((P.map (fun x' => (S x', A x'))).rnDeriv\n"
          "            (ν.prod μA) (S x, A x)).toReal")
_RATIO = _REF_B + "\n        / " + _REF_A
_RATIO_SWAPPED = _REF_A + "\n        / " + _REF_B
_WEIGHT_RHS = "pe (A x) (S x)\n        * " + _RATIO
_WEIGHT_IDENTITY = ("(fun x => " + _WEIGHT + ")\n      =ᵐ[P] fun x => "
                    + _WEIGHT_RHS)

# --- the same before-action identification at a self coordinate, at `y` ---
_SELF_READ = "((N.map E).rnDeriv ν' (E y)).toReal"
_SELF_UNREAD = "((N.map E).rnDeriv ν' y).toReal"
_SELF = "(fun y => " + _SELF_READ + ") =ᵐ[N] fun y => fE (E y)"

_CONTRACT = (r"""import AutoEIF.PolicyBaselineDensityMatch

open MeasureTheory
open scoped ENNReal
open AutoEIF.PolicyValue
open AutoEIF.TrajectoryReferenceDensityBridge
open AutoEIF.PolicyBaselineDensityMatch

namespace AutoEIF.PolicyBaselineDensityMatchContract

variable {Ω σ α : Type*} {sSA sS m₀ : MeasurableSpace Ω} {P : Measure[m₀] Ω}
  [MeasurableSpace σ] {ν : Measure σ} [MeasurableSpace α] {μA : Measure α}
  {S : Ω → σ} {A : Ω → α} {R : Ω → ℝ} {fSA : σ → α → ℝ} {fS : σ → ℝ}
  {pe : α → σ → ℝ} {q : σ → α → ℝ} {g : σ → ℝ}

/-- **The after-action density, stated independently and unconditionally.** The
pushforward density of the state-action pair against the PRODUCT reference
measure is the engine's own joint density `fSA`, almost everywhere for that
product reference measure. This is the engine's `law` field plus uniqueness of
a Radon--Nikodym derivative; no integrability is needed and none is assumed. -/
theorem pair_density_against_product_reference
    (hl : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g)
    [SigmaFinite ν] [SigmaFinite μA] :
    @@RNDERIV@@ := by
  exact rnDeriv_pair_eq_fSA hl

/-- **The after-action reference density read at the coordinate.** The same
density, read at the pair's value, is `fSA` read at the pair's value, almost
everywhere for the baseline. -/
theorem after_action_reference_density
    (hl : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g)
    [SigmaFinite ν] [SigmaFinite μA] :
    @@AFTER@@ := by
  have h := referenceDensity_pair_eq hl
  simp only [referenceDensity] at h
  exact h

/-- **The before-action marginal law, with the side condition it needs.** The
state's pushforward is the state reference measure weighted by the engine's own
marginal density `fS`. The integrability of the joint density along the action
reference measure is part of the statement's hypotheses and is LOAD BEARING: a
Bochner integral of a non-integrable function is zero by convention, so the
engine's `marginal` field alone does not determine the lower Lebesgue integral
the marginal pushforward density is computed from. The control that replaces
that hypothesis by one which is automatic for a finite action reference measure
must therefore be rejected. -/
theorem before_action_marginal_law
    (hl : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g)
    [SigmaFinite ν] [SigmaFinite μA]
    @@MARGINAL_SIDE@@ :
    @@MARGINAL@@ := by
  exact map_fst_law_of_integrable hl hintB

/-- **The before-action reference density read at the coordinate.** The state's
pushforward density against the state's OWN reference measure, read at the
state's value, is the engine's `fS` read at the state's value. -/
theorem before_action_reference_density
    (hl : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g)
    [SigmaFinite ν] [SigmaFinite μA]
    (hintC : ∀ v, Integrable (fun e => fSA v e) μA) :
    @@BEFORE@@ := by
  have h := referenceDensity_fst_eq hl hintC
  simp only [referenceDensity] at h
  exact h

/-- **The engine's weight IS the policy times the reference-density ratio.**
The left-hand side is the engine's importance weight with its two densities
written out; the right-hand side is the evaluation policy times the baseline's
own before-over-after reference-density ratio, also written out. Neither side
names a definition of the module under test or of the modules it imports. -/
theorem weight_is_policy_times_reference_ratio
    (hl : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g)
    [SigmaFinite ν] [SigmaFinite μA]
    (hintD : ∀ w, Integrable (fun k => fSA w k) μA) :
    @@WEIGHT_IDENTITY@@ := by
  have h := weight_eq_policy_times_referenceRatio hl hintD
  simp only [weight, referenceDensity] at h
  exact h

/-- **The before-action identification, where dropping the coordinate read is
type correct.** A state coordinate whose codomain is the sample space itself.
The identification is the same statement at a different instance; the reason
this instance is carried is that the bare pushforward density and the density
read at the coordinate's value then have the same type, so the control that
drops the read is well formed and the kernel is what refuses it. -/
theorem self_coordinate_before_density {Θ β : Type*}
    {tSB tS : MeasurableSpace Θ} [mΘ : MeasurableSpace Θ] [MeasurableSpace β]
    {N : Measure[mΘ] Θ} {ν' : Measure Θ}
    {μB : Measure β} {E : Θ → Θ} {B : Θ → β} {RE : Θ → ℝ}
    {fEB : Θ → β → ℝ} {fE : Θ → ℝ} {peE : β → Θ → ℝ} {qE : Θ → β → ℝ}
    {gE : Θ → ℝ}
    (hle : PolicyValueLaw tSB tS N ν' μB E B RE fEB fE peE qE gE)
    [SigmaFinite ν'] [SigmaFinite μB]
    (hintE : ∀ n, Integrable (fun m => fEB n m) μB) :
    @@SELF@@ := by
  have h := referenceDensity_fst_eq hle hintE
  exact h

end AutoEIF.PolicyBaselineDensityMatchContract
""".replace("@@RNDERIV@@", _RNDERIV).replace("@@AFTER@@", _AFTER)
   .replace("@@MARGINAL_SIDE@@", _MARGINAL_SIDE).replace("@@MARGINAL@@", _MARGINAL)
   .replace("@@BEFORE@@", _BEFORE)
   .replace("@@WEIGHT_IDENTITY@@", _WEIGHT_IDENTITY).replace("@@SELF@@", _SELF))

_THEOREMS = tuple(f"AutoEIF.{_H}.{x}" for x in (
    "rnDeriv_pair_eq_fSA",
    "referenceDensity_pair_eq",
    "map_fst_law_of_integrable",
    "referenceDensity_fst_eq",
    "weight_eq_policy_times_referenceRatio",
)) + tuple(f"{_N}.{x}" for x in (
    "pair_density_against_product_reference",
    "after_action_reference_density",
    "before_action_marginal_law",
    "before_action_reference_density",
    "weight_is_policy_times_reference_ratio",
    "self_coordinate_before_density",
))

_AUDIT = f"import {_H}Contract\n" + "\n".join(
    f"#print axioms {x}" for x in _THEOREMS) + "\n"

# Each control changes the intended MECHANISM and stays well formed, so the
# kernel must reject it on a type mismatch rather than on a name or a parse
# error. Every identifier a control introduces is already in scope in the
# contract, and every target is a single minimal edit of the expected
# statement, so the kernel path is always `exact` against a proposition that
# differs from the accepted theorem's. Every control below is a genuinely FALSE
# proposition -- not a weaker-but-true variant, which would test proof-term
# binding and not correctness. All nine are refuted by the finite data of the
# oracle further down.
_MUTATIONS = {
    # pair_density_against_state_reference -- the pair's density against the
    # product reference identified with the BEFORE-action state marginal
    # density read at the pair's first coordinate. Exchanging the two
    # REFERENCE MEASURES is not available here: the state reference is a
    # measure on the state codomain, not on the pair's, so the literal
    # exchange is ill typed and would test the elaborator rather than a
    # proposition. Reading the state density where the joint one belongs is the
    # same confusion, well typed, and false.
    "pair_density_against_state_reference": (_PAIR_DENSITY,
                                             _PAIR_STATE_DENSITY),
    # self_reference_measure -- the pair's density taken against its OWN
    # pushforward instead of the product reference, which is one wherever the
    # pushforward lives and carries no reference content.
    "self_reference_measure": (_PAIR_DERIV, _PAIR_SELF),
    # wrong_law_in_rnDeriv -- the two laws exchanged INSIDE the Radon--Nikodym
    # derivative, which is the reciprocal density, not the density.
    "wrong_law_in_rnDeriv": (_AFTER_DERIV, _AFTER_DERIV_REVERSED),
    # dropped_state_marginal_density -- the state's pushforward identified with
    # the state REFERENCE MEASURE itself, i.e. the marginal density dropped.
    "dropped_state_marginal_density": (" = " + _MARGINAL_DENSITY, " = ν"),
    # The integrability SIDE CONDITION is not mutated: on a finite action
    # reference measure every function is integrable, so the weakened
    # proposition is true on every finite table and would test only that the
    # proof term is bound to its statement, not that the statement is
    # correct. The module's own docstring already records why the side
    # condition is needed in general.
    # before_density_is_joint_density -- the BEFORE-action reference density
    # identified with the engine's JOINT density instead of its state marginal.
    "before_density_is_joint_density": (_BEFORE_VALUE,
                                        "fun d => fSA (S d) (A d)"),
    # dropped_coordinate_read -- the pushforward density is a function on the
    # CODOMAIN and must be composed with the coordinate; the bare density read
    # at the sample point is a different function.
    "dropped_coordinate_read": (_SELF_READ, _SELF_UNREAD),
    # swapped_before_after -- the before- and after-action reference densities
    # exchanged in the weight's ratio.
    "swapped_before_after": (_RATIO, _RATIO_SWAPPED),
    # inverted_weight_ratio -- the whole right-hand factor, policy and ratio
    # together, inverted.
    "inverted_weight_ratio": (_WEIGHT_RHS, "(" + _WEIGHT_RHS + ")⁻¹"),
    # dropped_policy_factor_in_weight -- the evaluation policy dropped from the
    # engine's weight on the left, leaving the bare density ratio.
    "dropped_policy_factor_in_weight": ("(fun x => " + _WEIGHT + ")",
                                        "(fun x => " + _WEIGHT_NO_POLICY + ")"),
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
    assert len(_MUTATIONS) == 9
    for name, (before, after) in _MUTATIONS.items():
        assert _CONTRACT.count(before) == 1, f"{name}: target not unique"
        assert after != before, f"{name}: no-op mutation"
        assert _CONTRACT.replace(before, after) != _CONTRACT, f"{name}: inert"
    # No two controls may produce the SAME mutant file: a duplicate would be
    # counted twice as evidence.
    mutants = {name: _CONTRACT.replace(before, after)
               for name, (before, after) in _MUTATIONS.items()}
    assert len(set(mutants.values())) == len(_MUTATIONS)
    # Each theorem's statement carries its own bound variables, which is what
    # makes every target above unique without extra context.
    assert all(_CONTRACT.count(f"fun {v} =>") >= 1
               for v in ("p", "z", "b", "c", "t", "d", "x", "y"))
    # The side condition the marginal law needs is named once and nowhere else,
    # so the control that weakens it touches exactly that theorem.
    assert _CONTRACT.count("hintB") == 2
    assert _CONTRACT.count(_MARGINAL_SIDE) == 1
    # The namespace is opened and closed exactly once, so renaming it for a
    # control cannot leave a mutant sharing the accepted file's declarations.
    assert _CONTRACT.count(_N) == 2
    # No written proposition may name a DEFINITION of the module under test or
    # of the modules it imports: an alias could otherwise absorb a control.
    # `PolicyValueLaw` is exempt by the note above the fragments, and it occurs
    # only in signatures, never in a fragment.
    for fragment in (_RNDERIV, _AFTER, _MARGINAL, _BEFORE, _WEIGHT_IDENTITY,
                     _SELF, _PAIR_SELF, _PAIR_STATE_DENSITY,
                     _AFTER_DERIV_REVERSED, _RATIO_SWAPPED, _SELF_UNREAD):
        for alias in ("referenceDensity", "coordinateDensity",
                      "marginalDensity", "updatedWeight", "oneStepSource",
                      "twoStepSource", "weight", "hRepr", "sourceIntegrand",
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
# Two atoms share every realised (state, action) cell. The two history sigma
# algebras are the explicit partitions
#
#   before-action history  sigma(S)    = the two STATE blocks
#   after-action history   sigma(S, A) = the four realised cells
#
# and the state partition is coarser, which is checked rather than assumed.
#
# The ACTION reference measure carries a THIRD value, `2`, which no atom takes.
# That point is where the joint density VANISHES, and it is carried on purpose:
#
#   * the marginal binding `fS(s) = sum_a fSA(s, a) muA(a)` genuinely ranges
#     over the whole action reference measure, including the vanishing point,
#     which is what the engine's `marginal` field says and what the
#     before-action identification is proved from;
#   * the engine's overlap condition `0 <= pe fS <= C fSA` FORCES the
#     evaluation policy to vanish there too, so the weight at that point is
#     `0 / 0`, which Lean's division convention makes `0` on both sides of the
#     weight identity. That coincidence is asserted explicitly below rather
#     than hidden, together with the fact that no control is discriminated
#     there;
#   * a positive-mass ATOM cannot have a vanishing joint density -- its own
#     mass is a lower bound on the cell's -- so the vanishing point is
#     necessarily a reference point carrying no atom. The oracle says so
#     instead of pretending otherwise.
#
# The baseline's densities are the engine's,
#
#   fSA(s, a) = P(S = s, A = a) / (nu(s) muA(a)),
#   fS(s)     = sum_a fSA(s, a) muA(a) = P(S = s) / nu(s),
#
# so `P.map (S, A) = (nu x muA).withDensity fSA` and
# `P.map S = nu.withDensity fS` hold point by point, and the weight
# `W = pe fS / fSA` is the policy times the before-over-after reference ratio.
# Every wrong mechanism is evaluated on the same data and asserted to give a
# different function.
# ---------------------------------------------------------------------------

_ATOMS = range(8)
#: The state of each atom: two atoms per realised (state, action) cell.
_STATE = (0, 0, 0, 0, 1, 1, 1, 1)
#: The action of each atom. The reference value `2` is taken by no atom.
_ACTION = (0, 0, 1, 1, 0, 0, 1, 1)
#: Every value the action reference measure charges.
_ACTIONS = (0, 1, 2)
#: The baseline table, in twenty-fourths. Every atom carries mass, so every
#: conditioning block is non-degenerate; the cells are deliberately unequal, so
#: the behaviour policy is not uniform and the weight is not constant.
_P = (F(3, 24), F(1, 24), F(2, 24), F(2, 24),
      F(1, 24), F(5, 24), F(4, 24), F(6, 24))
#: The state's own reference measure, non-uniform, so that the marginal density
#: `fS` is NOT the state's probability.
_NU = {0: F(1), 1: F(3)}
#: The action's own reference measure, non-uniform, and charging the vanishing
#: third value.
_MU = {0: F(1), 1: F(3), 2: F(2)}
#: The reward. Carried only so the law is a complete engine instance; no
#: identification in this module mentions it.
_R = (F(2), F(6), F(1), F(3), F(4), F(1), F(5), F(2))
#: The evaluation policy density `pe(action, state)` with respect to `muA`. A
#: proper policy at each state, different from the behaviour policy at both,
#: and forced to vanish at the vanishing density's action value.
_PE = {(0, 0): F(1, 4), (1, 0): F(1, 4), (2, 0): F(0),
       (0, 1): F(3, 4), (1, 1): F(1, 12), (2, 1): F(0)}
#: The two history partitions, written out. The after-action one refines the
#: before-action one, which is the filtration ordering.
_BEFORE = (frozenset({0, 1, 2, 3}), frozenset({4, 5, 6, 7}))
_AFTER = (frozenset({0, 1}), frozenset({2, 3}), frozenset({4, 5}),
          frozenset({6, 7}))
#: The self-coordinate model's state coordinate: each atom is mapped to the
#: FIRST atom of its state block, so the coordinate is not injective and
#: reading a density at `E y` is not reading it at `y`.
_E = (0, 0, 0, 0, 4, 4, 4, 4)
#: That model's state reference measure: unit mass on every atom, so every
#: density below is a plain ratio.
_NU_SELF = {w: F(1) for w in _ATOMS}


def _covers(partition):
    """A partition of the sample space: every atom in exactly one block."""
    return sorted(w for block in partition for w in block) == list(_ATOMS)


def _lean_div(numerator, denominator):
    """Lean's real division, including its `x / 0 = 0` convention. Used only at
    the vanishing reference point, and named so that the convention is visible
    rather than silently assumed."""
    return F(0) if denominator == 0 else numerator / denominator


def _cell_mass():
    """`P(S = s, A = a)` on every reference cell, vanishing ones included."""
    out = {(s, a): F(0) for s in (0, 1) for a in _ACTIONS}
    for w in _ATOMS:
        out[(_STATE[w], _ACTION[w])] += _P[w]
    return out


def _state_mass():
    """`P(S = s)`: the pushforward of the baseline along the state."""
    out = {}
    for w in _ATOMS:
        out[_STATE[w]] = out.get(_STATE[w], F(0)) + _P[w]
    return out


def _joint_density():
    """`fSA(s, a)`: the pair's pushforward density against `nu x muA`."""
    return {key: value / (_NU[key[0]] * _MU[key[1]])
            for key, value in _cell_mass().items()}


def _state_marginal():
    """`fS(s) = integral of fSA(s, .) against muA`: the engine's own binding,
    taken over the WHOLE action reference measure."""
    joint = _joint_density()
    return {s: sum((joint[(s, a)] * _MU[a] for a in _ACTIONS), F(0))
            for s in (0, 1)}


def _weight_on(key):
    """`pe(a, s) fS(s) / fSA(s, a)` at one reference cell, with Lean's
    division convention at a vanishing density."""
    joint, marginal = _joint_density(), _state_marginal()
    return _lean_div(_PE[(key[1], key[0])] * marginal[key[0]], joint[key])


def _reference_before():
    """The before-action reference density `P(S) / nu(S)`, atom by atom."""
    mass = _state_mass()
    return tuple(mass[_STATE[w]] / _NU[_STATE[w]] for w in _ATOMS)


def _reference_after():
    """The after-action reference density `P(S, A) / (nu(S) muA(A))`."""
    mass = _cell_mass()
    return tuple(mass[(_STATE[w], _ACTION[w])]
                 / (_NU[_STATE[w]] * _MU[_ACTION[w]]) for w in _ATOMS)


def _self_push():
    """`N.map E` of the self-coordinate model, as a mass per atom."""
    out = {w: F(0) for w in _ATOMS}
    for w in _ATOMS:
        out[_E[w]] += _P[w]
    return out


def _self_density():
    """The self-coordinate model's state density `N.map E / nu'`, per atom."""
    push = _self_push()
    return tuple(push[w] / _NU_SELF[w] for w in _ATOMS)


def test_exact_baseline_density_match_discriminators():
    """The five identifications point by point, and every wrong mechanism
    against the right one, in exact rational arithmetic.

    The integrability side condition is not mutated. On a finite action
    reference measure every function is integrable,
    so the weakened hypothesis and the real one are satisfied by exactly the
    same finite laws AND the conclusion holds: the weakened proposition is
    TRUE here. A mutant that is true tests only that the proof term is bound to
    its statement, not that the statement is correct, so it is not a control.
    The module's own note already records why the side condition is needed in
    general, for an infinite action reference measure where a Bochner integral
    of a non-integrable function is zero by convention.

    Every other control is numerically discriminated, and every constant is
    derived from the tables above and cross-checked a second way.
    """
    assert sum(_P, F(0)) == 1 and all(p > 0 for p in _P)
    assert _covers(_BEFORE) and _covers(_AFTER)
    # The filtration ordering: the after-action history REFINES the
    # before-action one, and is not equal to it.
    for block in _AFTER:
        assert any(block <= whole for whole in _BEFORE), "histories not nested"
    assert set(_AFTER) != set(_BEFORE)
    assert all(whole not in set(_AFTER) for whole in _BEFORE)
    for block in _AFTER:
        assert len(block) == 2
    # The third action value is charged by the reference measure and taken by
    # no atom, which is the only way a density can vanish on a space whose
    # every atom carries mass.
    assert _MU[2] > 0 and 2 not in set(_ACTION)

    # --- the law's own bindings, derived from the table --------------------
    cells, states = _cell_mass(), _state_mass()
    joint, marginal = _joint_density(), _state_marginal()
    # Realised cell masses in twenty-fourths: 4, 4, 6, 10; the two cells at the
    # third action value are empty.
    assert cells == {(0, 0): F(1, 6), (0, 1): F(1, 6), (0, 2): F(0),
                     (1, 0): F(1, 4), (1, 1): F(5, 12), (1, 2): F(0)}
    assert sum(cells.values(), F(0)) == 1
    assert states == {0: F(1, 3), 1: F(2, 3)}
    # fSA = cell mass / (nu muA): (1/6)/1, (1/6)/3, 0, (1/4)/3, (5/12)/9, 0.
    assert joint == {(0, 0): F(1, 6), (0, 1): F(1, 18), (0, 2): F(0),
                     (1, 0): F(1, 12), (1, 1): F(5, 108), (1, 2): F(0)}
    # THE VANISHING DENSITY, named: at the third action value the joint density
    # is zero at both states, and the overlap condition forces the evaluation
    # policy to vanish with it.
    for s in (0, 1):
        assert joint[(s, 2)] == 0 and _PE[(2, s)] == 0
    # fS(0) = 1/6 + 3/18 + 2*0 = 1/3;  fS(1) = 1/12 + 15/108 + 2*0 = 2/9. The
    # vanishing point contributes nothing, which is why the marginal binding is
    # unaffected by its presence -- but the sum genuinely ranges over it.
    assert marginal == {0: F(1, 3), 1: F(2, 9)}
    for s in (0, 1):
        assert marginal[s] == sum(
            (joint[(s, a)] * _MU[a] for a in (0, 1)), F(0))
    # THE BEFORE-ACTION MARGINAL LAW, point by point: P.map S = nu.withDensity fS.
    for s in (0, 1):
        assert states[s] == marginal[s] * _NU[s]
    # And the after-action law: P.map (S, A) = (nu x muA).withDensity fSA.
    for key, value in cells.items():
        assert value == joint[key] * _NU[key[0]] * _MU[key[1]]
    # The evaluation policy is a proper policy against `muA` at each state,
    # the sum taken over the whole reference measure.
    for s in (0, 1):
        assert sum((_PE[(a, s)] * _MU[a] for a in _ACTIONS), F(0)) == 1

    # --- the two reference densities, read at the coordinates -------------
    ref_b, ref_a = _reference_before(), _reference_after()
    assert ref_b == (F(1, 3),) * 4 + (F(2, 9),) * 4
    assert ref_a == (F(1, 6), F(1, 6), F(1, 18), F(1, 18),
                     F(1, 12), F(1, 12), F(5, 108), F(5, 108))
    # THE TWO IDENTIFICATIONS, atom by atom.
    for w in _ATOMS:
        assert ref_b[w] == marginal[_STATE[w]]
        assert ref_a[w] == joint[(_STATE[w], _ACTION[w])]
    # They are different functions, so neither identification is the other.
    assert all(ref_b[w] != ref_a[w] for w in _ATOMS)

    # --- THE WEIGHT IDENTITY, cell by cell --------------------------------
    weight = {key: _weight_on(key) for key in cells}
    # W = pe fS / fSA, cell by cell:
    #   (0,0): (1/4)(1/3)/(1/6)    = 1/2
    #   (0,1): (1/4)(1/3)/(1/18)   = 3/2
    #   (1,0): (3/4)(2/9)/(1/12)   = 2
    #   (1,1): (1/12)(2/9)/(5/108) = 2/5
    #   (s,2): 0 * fS(s) / 0       = 0 by Lean's division convention
    assert weight == {(0, 0): F(1, 2), (0, 1): F(3, 2), (0, 2): F(0),
                      (1, 0): F(2), (1, 1): F(2, 5), (1, 2): F(0)}
    # The right-hand side, written as the policy times the reference ratio, is
    # the same function on every reference cell, vanishing one included.
    for key in cells:
        right = _lean_div(_PE[(key[1], key[0])] * marginal[key[0]],
                          joint[key])
        assert weight[key] == right
    # Cross-check on the realised cells by the other route: the weight is the
    # evaluation policy over the BEHAVIOUR policy density, which is fSA/fS.
    for key in cells:
        if cells[key] > 0:
            behaviour = joint[key] / marginal[key[0]]
            assert weight[key] == _PE[(key[1], key[0])] / behaviour
    assert len({weight[k] for k in cells if cells[k] > 0}) == 4

    # --- every wrong mechanism, against the right one ---------------------
    # pair_density_against_state_reference: the state marginal density read at
    # the pair's first coordinate, against the joint density. The VANISHING
    # point is where this control is most plainly wrong: there the joint
    # density is zero and the state marginal is not.
    for key, value in joint.items():
        assert value != marginal[key[0]], key
    assert joint[(0, 2)] == 0 and marginal[0] == F(1, 3)
    assert joint[(1, 2)] == 0 and marginal[1] == F(2, 9)
    # self_reference_measure: a law's density against ITSELF is one wherever
    # that law lives, and the joint density is one at no realised cell.
    for key in cells:
        if cells[key] > 0:
            assert joint[key] != F(1), key
    # wrong_law_in_rnDeriv: the reciprocal density, on the realised cells where
    # both laws charge mass.
    for key in cells:
        if cells[key] > 0:
            assert joint[key] != 1 / joint[key], key
    assert {k: 1 / v for k, v in joint.items() if cells[k] > 0} == {
        (0, 0): F(6), (0, 1): F(18), (1, 0): F(12), (1, 1): F(108, 5)}
    # dropped_state_marginal_density: the state's pushforward against the state
    # reference measure itself.
    for s in (0, 1):
        assert states[s] != _NU[s], s
    # WHY the weakened side condition is not a control. On this table BOTH integrability demands are satisfied -- the
    # joint density's integral along the action reference measure is the state
    # marginal itself, and the constant's integral is that marginal times the
    # reference measure's finite total mass -- and the conclusion holds too. The
    # weakened proposition is therefore TRUE here, so it discriminates nothing
    # and is not a control.
    assert sum((_MU[a] for a in _ACTIONS), F(0)) == F(6)
    for s in (0, 1):
        assert sum((abs(joint[(s, a)]) * _MU[a] for a in _ACTIONS),
                   F(0)) == marginal[s]
        assert abs(marginal[s]) * F(6) == marginal[s] * 6
        assert states[s] == marginal[s] * _NU[s]
    # before_density_is_joint_density: the state marginal against the joint
    # density, atom by atom.
    for w in _ATOMS:
        assert marginal[_STATE[w]] != joint[(_STATE[w], _ACTION[w])], w
    # swapped_before_after: the policy times the AFTER-over-BEFORE ratio.
    swapped = {key: _lean_div(_PE[(key[1], key[0])] * joint[key],
                              marginal[key[0]]) for key in cells}
    assert {k: swapped[k] for k in cells if cells[k] > 0} == {
        (0, 0): F(1, 8), (0, 1): F(1, 24), (1, 0): F(9, 32), (1, 1): F(5, 288)}
    for key in cells:
        if cells[key] > 0:
            assert swapped[key] != weight[key], key
    # inverted_weight_ratio: the whole right-hand factor inverted.
    inverted = {key: _lean_div(joint[key],
                               _PE[(key[1], key[0])] * marginal[key[0]])
                for key in cells}
    assert {k: inverted[k] for k in cells if cells[k] > 0} == {
        (0, 0): F(2), (0, 1): F(2, 3), (1, 0): F(1, 2), (1, 1): F(5, 2)}
    for key in cells:
        if cells[key] > 0:
            assert inverted[key] != weight[key], key
    # dropped_policy_factor_in_weight: the bare density ratio.
    bare = {key: _lean_div(marginal[key[0]], joint[key]) for key in cells}
    assert {k: bare[k] for k in cells if cells[k] > 0} == {
        (0, 0): F(2), (0, 1): F(6), (1, 0): F(8, 3), (1, 1): F(24, 5)}
    for key in cells:
        if cells[key] > 0:
            assert bare[key] != weight[key], key
    # AND THE VANISHING POINT: there the weight and all three of the
    # ratio controls are zero together, because Lean's division convention
    # sends every one of them to `x / 0 = 0`. No control is discriminated
    # there; each is discriminated on the four realised cells above.
    for s in (0, 1):
        assert weight[(s, 2)] == 0
        assert swapped[(s, 2)] == 0 and inverted[(s, 2)] == 0
        assert bare[(s, 2)] == 0

    # --- the self-coordinate model, for the dropped coordinate read -------
    push, density = _self_push(), _self_density()
    # N.map E puts the whole state block's mass on that block's first atom.
    assert push == {0: F(1, 3), 1: F(0), 2: F(0), 3: F(0),
                    4: F(2, 3), 5: F(0), 6: F(0), 7: F(0)}
    assert sum(push.values(), F(0)) == 1
    assert density == (F(1, 3), F(0), F(0), F(0), F(2, 3), F(0), F(0), F(0))
    # The model is a consistent engine instance: its own marginal binding holds,
    # with the action coordinate and the action reference measure reused.
    for u in (0, 4):
        pair = {b: sum((_P[w] for w in _ATOMS
                        if _E[w] == u and _ACTION[w] == b), F(0))
                for b in _ACTIONS}
        fEB = {b: pair[b] / (_NU_SELF[u] * _MU[b]) for b in _ACTIONS}
        assert density[u] == sum((fEB[b] * _MU[b] for b in _ACTIONS), F(0))
    # THE ACCEPTED READING: the density read at the coordinate's value.
    read = tuple(density[_E[w]] for w in _ATOMS)
    assert read == (F(1, 3),) * 4 + (F(2, 3),) * 4
    # dropped_coordinate_read: the density read at the sample point instead. It
    # differs at six of the eight atoms, every one of which carries baseline
    # mass; it agrees exactly at the two atoms the coordinate fixes, which is
    # recorded explicitly.
    assert [w for w in _ATOMS if read[w] != density[w]] == [1, 2, 3, 5, 6, 7]
    assert [w for w in _ATOMS if read[w] == density[w]] == [0, 4]
    for w in (0, 4):
        assert _E[w] == w
    # 1 + 2 + 2 + 5 + 4 + 6 = 20 of twenty-four.
    assert sum((_P[w] for w in _ATOMS if read[w] != density[w]), F(0)) == F(
        5, 6), "the control fails on a set of baseline mass five sixths"


@pytest.fixture(scope="module")
def baseline_density_match_kernel(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("baseline_density_match").resolve()
    report = {"scope":
              "BASELINE_REFERENCE_DENSITY_TO_ENGINE_DENSITY_MATCH_ONLY",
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
    assert _digest(sources[-1]) == _PIN, "policy baseline density match drift"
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
def test_real_lean_policy_baseline_density_match_contract(
        baseline_density_match_kernel, mutation):
    root, positive, original_opts = baseline_density_match_kernel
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
