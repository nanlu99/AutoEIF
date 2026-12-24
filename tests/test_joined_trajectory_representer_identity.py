"""One-stage compiled-representer identity only; needs the pinned Lean environment.

The module under test proves that the ONE-STAGE engine's rendered representer

    hRepr = weight * (R - q) + fS * g,   weight = pe * fS / fSA

is, almost everywhere, the trajectory source integrand `weight * R` plus the
single `stageRepresenter` of the history pair (before-action sigma algebra,
after-action sigma algebra). Nothing about the representer is assumed: the
identity is derived from the engine's own two nuisance identities and the
pull-out property of conditional expectation.

Nothing here binds a candidate, asserts that any engine's rendered source
equals a library source, claims a derivative or an efficiency bound, or reaches
a verdict on any corpus row. This file accepts a representer-identity component
and nothing else; it accepts no benchmark case, so the report's
`original_source_cases_accepted` list stays empty.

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
from _artifact_dir import artifact_dir
from test_joined_condexp_integrable_path import _compile, _digest, _save

from autoeif.formal import containment
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.runner import STANDARD_AXIOMS, parse_axioms

_REPO = Path(__file__).resolve().parents[1]
_H = "TrajectoryRepresenterIdentity"
_N = "AutoEIF.TrajectoryRepresenterIdentityContract"
#: SHA-256 of lean/proofs/TrajectoryRepresenterIdentity.lean. A change to the module must change this pin;
#: the test fails when the module digest differs from it.
_PIN = "96e539095e80e2b99e0a27387d36c3c31692fdf7e0bda789e603df4d5de1d141"
#: Compiled in this order, so that every module's imports precede it. This is
#: the module's whole import closure in dependency order, derived by following
#: the `import AutoEIF.*` lines transitively:
#:
#:   TrajectoryRepresenterIdentity -> PolicyValue, TrajectorySourceDerivative
#:   PolicyValue                   -> (no AutoEIF import; StatLean + Mathlib)
#:   TrajectorySourceDerivative    -> FinitePolicySourcePath, SelectedRatioIntegral,
#:                                    SelectedProductRatioIntegral
#:   FinitePolicySourcePath        -> CondExpPath
#:   SelectedRatioIntegral         -> CondExpPath
#:   SelectedProductRatioIntegral  -> SelectedRatioIntegral
#:   CondExpPath                   -> (Mathlib only)
#:
#: `StatLean.AsymptoticStatistics.Core.EIF`, which `PolicyValue` imports, is
#: supplied by the pinned external environment and is NOT an AutoEIF module, so
#: it is not compiled here and does not appear below. The module under test is
#: last, which is the one the pin covers.
_MODULES = ("PolicyValue", "CondExpPath", "FinitePolicySourcePath",
            "SelectedRatioIntegral", "SelectedProductRatioIntegral",
            "TrajectorySourceDerivative", _H)

# ---------------------------------------------------------------------------
# The identity, spelled out INDEPENDENTLY of the proof file's own definitions:
# the compiled representer, the source integrand, the two conditional means and
# the stage representer are all written out in full, so a mutation of either
# text must be rejected by the kernel on a type mismatch rather than absorbed by
# an alias. Every theorem below uses its own bound variables, so each mutation
# target occurs exactly once in the contract text -- which
# `test_mutation_table_and_statement_independence` checks without Lean.
#
# `PolicyValueLaw` is the ONE name of an imported module that the contract uses.
# It is deliberate and unavoidable: it is the engine's own hypothesis bundle,
# i.e. the thing the derived identity is derived FROM, and it appears only in
# theorem SIGNATURES, never inside a written proposition, so no mutation of a
# proposition can be absorbed by unfolding it. It is also passed EXPLICITLY to
# every theorem rather than left to a section `variable`: a section hypothesis
# is included only in declarations whose statement mentions it, and these
# statements use the law in their proofs alone.
# ---------------------------------------------------------------------------

#: The source integrand under the after-action conditional mean: the importance
#: weight written out, times the reward. Its own bound variable.
_J_Y = "fun y => pe (A y) (S y) * fS (S y) / fSA (S y) (A y) * R y"
#: **The after-action conditional mean.** The engine's weighted reward
#: regression, with the weight written out.
_REGRESSION = ("P[" + _J_Y + " | sSA]\n"
               "      =ᵐ[P] fun b =>\n"
               "        pe (A b) (S b) * fS (S b) / fSA (S b) (A b) * q (S b) (A b)")

#: The same integrand under the before-action conditional mean, with its own
#: bound variable so the two statements share no mutation target.
_J_Z = "fun z => pe (A z) (S z) * fS (S z) / fSA (S z) (A z) * R z"
#: The engine's value term: the state marginal TIMES the normalised value, which
#: is what makes it the conditional mean rather than the value alone.
_VALUE_RHS = "fun c => fS (S c) * g (S c)"
_VALUE = "P[" + _J_Z + " | sS]\n      =ᵐ[P] " + _VALUE_RHS

#: **The compiled representer, written out.** The policy-weighted residual plus
#: the value term, exactly as the engine renders it.
_RESIDUAL = ("pe (A ω) (S ω) * fS (S ω) / fSA (S ω) (A ω)\n"
             "        * (R ω - q (S ω) (A ω))")
_VALUE_TERM = "fS (S ω) * g (S ω)"
_HREPR = "(fun ω => " + _RESIDUAL + " + " + _VALUE_TERM + ")"

#: The stage representer of the one moving history pair, written out: the source
#: integrand on the BEFORE-action history minus the same integrand on the
#: AFTER-action history.
_J_X = "fun x => pe (A x) (S x) * fS (S x) / fSA (S x) (A x) * R x"
_STAGE = ("((P[" + _J_X + " | sS]) ω\n"
          "          - (P[" + _J_X + " | sSA]) ω)")
#: The source integrand itself, at the identity's own bound variable.
_INTEGRAND = "pe (A ω) (S ω) * fS (S ω) / fSA (S ω) (A ω) * R ω"
_SUM = "(fun ω => " + _INTEGRAND + "\n        + " + _STAGE + ")"
_IDENTITY = _HREPR + "\n      =ᵐ[P] " + _SUM

_CONTRACT = (r"""import AutoEIF.TrajectoryRepresenterIdentity

open MeasureTheory
open AutoEIF.PolicyValue
open AutoEIF.TrajectorySourceDerivative
open AutoEIF.TrajectoryRepresenterIdentity

namespace AutoEIF.TrajectoryRepresenterIdentityContract

variable {Ω : Type*} {sSA sS m₀ : MeasurableSpace Ω}
  {σ : Type*} [MeasurableSpace σ] {ν : Measure σ}
  {α : Type*} [MeasurableSpace α] {μA : Measure α}
  {S : Ω → σ} {A : Ω → α} {R : Ω → ℝ} {fSA : σ → α → ℝ} {fS : σ → ℝ}
  {pe : α → σ → ℝ} {q : σ → α → ℝ} {g : σ → ℝ}

/-- **The after-action conditional mean of the source integrand, stated
independently.** The conditional mean of the weighted reward on the
after-action history is the weight times the reward regression. Both the weight
and the integrand are written out, so neither can be absorbed by a definition.
The engine's hypothesis bundle is an EXPLICIT parameter: the statement itself
does not mention it, so a section hypothesis would not be included here. -/
theorem after_action_conditional_mean (P : Measure[m₀] Ω)
    [IsProbabilityMeasure P]
    (hl : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g) :
    @@REGRESSION@@ := by
  have h := condExp_sourceIntegrand_sSA hl
  simp only [sourceIntegrand, weight] at h
  exact h

/-- **The before-action conditional mean, stated independently.** The
conditional mean of the same weighted reward on the before-action history is
the state marginal times the normalised value. The marginal factor is part of
the claim: it is what makes this a conditional MEAN. -/
theorem before_action_conditional_mean (P : Measure[m₀] Ω)
    (hl : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g) :
    @@VALUE@@ := by
  have h := condExp_sourceIntegrand_sS hl
  simp only [sourceIntegrand, weight] at h
  exact h

/-- **The compiled representer IS the source integrand plus the stage
representer, stated independently.** The left-hand side is the engine's
rendered representer with its weight written out; the right-hand side is the
source integrand plus the one stage representer of the pair (before-action
history, after-action history), also written out. Neither side names a
definition of the module under test or of the modules it imports. -/
theorem compiled_representer_is_stage_representer (P : Measure[m₀] Ω)
    [IsProbabilityMeasure P]
    (hl : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g) :
    @@IDENTITY@@ := by
  have h := hRepr_eq_sourceIntegrand_add_stageRepresenter hl
  simp only [hRepr, weight, sourceIntegrand, stageRepresenter] at h
  exact h

/-- **A stage whose two histories coincide contributes nothing.** Carried so
that the degenerate reading the `self_history` control produces is on the
record as a THEOREM about a coincident pair, and therefore cannot be mistaken
for the moving-stage claim above. Its own type, measure and bound variables, so
it shares no mutation target with the statements above. -/
theorem coincident_histories_contribute_nothing {Θ : Type*}
    {mΘ : MeasurableSpace Θ} (N : Measure[mΘ] Θ) (k : MeasurableSpace Θ)
    (u : Θ → ℝ) (e : Θ) :
    (N[u | k]) e - (N[u | k]) e = 0 := by
  have h := stageRepresenter_self k N u
  exact congrFun h e

end AutoEIF.TrajectoryRepresenterIdentityContract
""".replace("@@REGRESSION@@", _REGRESSION).replace("@@VALUE@@", _VALUE)
   .replace("@@IDENTITY@@", _IDENTITY))

_THEOREMS = tuple(f"AutoEIF.{_H}.{x}" for x in (
    "condExp_sourceIntegrand_sSA",
    "condExp_sourceIntegrand_sS",
    "hRepr_eq_sourceIntegrand_add_stageRepresenter",
    "hRepr_eq_explicit",
)) + tuple(f"{_N}.{x}" for x in (
    "after_action_conditional_mean",
    "before_action_conditional_mean",
    "compiled_representer_is_stage_representer",
    "coincident_histories_contribute_nothing",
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
# correctness.
_MUTATIONS = {
    # Which history is before and which is after: the stage's two conditional
    # means exchanged, which reverses the sign of the whole stage.
    "swapped_histories": (
        _STAGE,
        "((P[" + _J_X + " | sSA]) ω\n"
        "          - (P[" + _J_X + " | sS]) ω)"),
    # The orientation of the stage contribution itself, negated in place.
    "sign_reversed_stage_contribution": (
        _STAGE,
        "(-((P[" + _J_X + " | sS]) ω\n"
        "          - (P[" + _J_X + " | sSA]) ω))"),
    # The representer's value term, dropped: the weighted residual alone is not
    # the representer, because the stage representer's before-action mean is
    # exactly that term.
    "dropped_value_term": (" + " + _VALUE_TERM, ""),
    # The residual's regression, dropped: the representer would then be the
    # uncentred weighted reward plus the value term.
    "dropped_regression_term": (
        _RESIDUAL,
        "pe (A ω) (S ω) * fS (S ω) / fSA (S ω) (A ω)\n        * R ω"),
    # The residual's weight with the before-action state marginal FROZEN at the
    # after-action joint density, so the weight collapses to the evaluation
    # policy and the behaviour-policy correction is lost.
    "frozen_weight_in_residual": (
        _RESIDUAL,
        "pe (A ω) (S ω) * fSA (S ω) (A ω) / fSA (S ω) (A ω)\n"
        "        * (R ω - q (S ω) (A ω))"),
    # The source integrand is the WEIGHTED reward; the bare reward is the
    # uncentred integrand and carries no importance weighting.
    "uncentred_source_integrand": (_INTEGRAND, "R ω"),
    # The reward regression is the AFTER-action conditional mean; conditioning
    # it on the before-action history instead is the standard tower error.
    "wrong_conditioning_for_regression": (
        _J_Y + " | sSA]", _J_Y + " | sS]"),
    # And the value term is the BEFORE-action conditional mean.
    "wrong_conditioning_for_value": (_J_Z + " | sS]", _J_Z + " | sSA]"),
    # The value term carries the state marginal as a factor; the normalised
    # value alone is a different function.
    "unweighted_value_term": (_VALUE_RHS, "fun c => g (S c)"),
    # Both histories the same: the stage then contributes nothing and the
    # representer would be the source integrand itself.
    "self_history": (
        _STAGE,
        "((P[" + _J_X + " | sSA]) ω\n"
        "          - (P[" + _J_X + " | sSA]) ω)"),
}


def test_mutation_table_and_statement_independence():
    """Checked without Lean, so a malformed control table or a statement that
    leans on the module's own definitions is reported here rather than after a
    long Lean compile."""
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
    # The namespace is opened and closed exactly once, so renaming it for a
    # control cannot leave a mutant sharing the accepted file's declarations.
    assert _CONTRACT.count(_N) == 2
    # No written proposition may name a DEFINITION of the module under test or
    # of the modules it imports: an alias could otherwise absorb a control.
    # `PolicyValueLaw` is exempt by the note above the fragments, and it occurs
    # only in signatures, never in a fragment.
    for fragment in (_REGRESSION, _VALUE, _IDENTITY):
        for alias in ("weight", "hRepr", "sourceIntegrand", "stageRepresenter",
                      "stageScore", "horizonRate", "target", "candidateRaw",
                      "printedCandidate", "oneStepSource", "twoStepSource",
                      "updatedWeight", "marginalDensity", "PolicyValueLaw"):
            assert alias not in fragment, f"statement leans on {alias}"
    # The pin covers the module under test, which is compiled last.
    assert _MODULES[-1] == _H and len(set(_MODULES)) == len(_MODULES)
    for name in _MODULES:
        assert (_REPO / "lean/proofs" / f"{name}.lean").is_file(), name


# ---------------------------------------------------------------------------
# Independent finite oracle. Exact rational arithmetic, no AutoEIF code, no
# floats, and no helper shared with the compiler or with the Lean proof.
#
# The sample space has EIGHT atoms, indexed by (state, action, reward coin).
# Two atoms share every (state, action) cell, so the reward is NOT measurable
# for the after-action history and the regression is a genuine block average
# rather than the reward itself. The two history sigma algebras are given as
# explicit partitions and respect the filtration ordering:
#
#   before-action history  sigma(S)      = the two STATE blocks
#   after-action history   sigma(S, A)   = the four (STATE, ACTION) cells
#
# and the state partition is coarser, which is checked rather than assumed.
#
# Everything else is DERIVED from the baseline table: the joint density `fSA`
# is the cell mass, the state marginal `fS` is the row mass, the regression `q`
# is the cell average of the reward, the weight is `pe * fS / fSA`, and the
# value term is the row average of the weighted reward. The identity under test
#
#   hRepr = weight * (R - q) + fS * g
#         = weight * R + (E[weight * R | sigma(S)] - E[weight * R | sigma(S,A)])
#
# is then checked ATOM BY ATOM, and every wrong mechanism is evaluated on the
# same data and asserted to give a different number.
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
#: The reward. It differs across the two atoms of EVERY cell, so the regression
#: is a strict average and `R - q` is nonzero on every atom.
_R = (F(2), F(6), F(1), F(3), F(4), F(1), F(5), F(2))
#: The evaluation policy density `pe(action, state)`, with respect to counting
#: measure on the two actions. A proper policy at each state, and different
#: from the behaviour policy at both.
_PE = {(0, 0): F(1, 4), (1, 0): F(3, 4), (0, 1): F(2, 3), (1, 1): F(1, 3)}
#: The two history partitions, written out. The after-action one refines the
#: before-action one, which is the filtration ordering.
_BEFORE = (frozenset({0, 1, 2, 3}), frozenset({4, 5, 6, 7}))
_AFTER = (frozenset({0, 1}), frozenset({2, 3}), frozenset({4, 5}),
          frozenset({6, 7}))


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


def _joint_density():
    """`fSA(s, a)`: the cell mass, i.e. the density of (S, A) against counting
    measure on the product of the two finite codomains."""
    out = {}
    for w in _ATOMS:
        key = (_STATE[w], _ACTION[w])
        out[key] = out.get(key, F(0)) + _P[w]
    return out


def _state_marginal():
    """`fS(s) = sum over actions of fSA(s, a)`: the engine's own binding."""
    joint = _joint_density()
    out = {}
    for (state, _action), value in joint.items():
        out[state] = out.get(state, F(0)) + value
    return out


def _regression():
    """`q(s, a) = E[R | S = s, A = a]`, as a cell average."""
    fine = _cond(_AFTER, _R)
    return {(_STATE[w], _ACTION[w]): fine[w] for w in _ATOMS}


def _weight(*, freeze_marginal=False):
    """`pe(A, S) * fS(S) / fSA(S, A)`. With `freeze_marginal` the before-action
    state marginal is frozen at the after-action joint density, which is the
    `frozen_weight_in_residual` mechanism and collapses the weight to `pe`."""
    joint, marginal = _joint_density(), _state_marginal()
    out = []
    for w in _ATOMS:
        key = (_STATE[w], _ACTION[w])
        numerator = joint[key] if freeze_marginal else marginal[_STATE[w]]
        out.append(_PE[(_ACTION[w], _STATE[w])] * numerator / joint[key])
    return tuple(out)


def _integrand(weight):
    return tuple(weight[w] * _R[w] for w in _ATOMS)


def _value_term():
    """`fS(S) * g(S) = E[weight * R | sigma(S)]`, the engine's `nuis_g`."""
    return _cond(_BEFORE, _integrand(_weight()))


def _normalised_value():
    """`g(s)`: the value term divided by the state marginal, which is the
    function the engine actually renders."""
    marginal, value = _state_marginal(), _value_term()
    return {state: value[w] / marginal[state]
            for w in _ATOMS for state in (_STATE[w],)}


def _compiled_representer(*, weight=None, drop_value=False,
                          drop_regression=False):
    """`weight * (R - q) + fS * g`, with the two drop mechanisms available."""
    weight = _weight() if weight is None else weight
    q, value = _regression(), _value_term()
    out = []
    for w in _ATOMS:
        residual = _R[w] if drop_regression else (
            _R[w] - q[(_STATE[w], _ACTION[w])])
        total = weight[w] * residual
        if not drop_value:
            total += value[w]
        out.append(total)
    return tuple(out)


def _stage(before=_BEFORE, after=_AFTER, *, values=None):
    """`stageRepresenter`: the integrand's conditional mean on the
    before-action history minus its mean on the after-action history."""
    values = _integrand(_weight()) if values is None else values
    coarse, fine = _cond(before, values), _cond(after, values)
    return tuple(x - y for x, y in zip(coarse, fine))


def _integrand_plus_stage(stage, *, integrand=None):
    integrand = _integrand(_weight()) if integrand is None else integrand
    return tuple(a + b for a, b in zip(integrand, stage))


def test_exact_representer_identity_discriminators():
    """The identity atom by atom, and every wrong mechanism against the right
    one, in exact rational arithmetic.

    One PAIR of mechanisms is recorded here as not numerically distinguishable
    FROM EACH OTHER rather than asserted away; the comment says which and why.
    Every mechanism is numerically distinguishable from the CORRECT identity,
    which is what the discriminator exists to establish. Every constant is
    derived from the tables above and cross-checked a second way, not guessed.
    """
    assert sum(_P, F(0)) == 1 and all(p > 0 for p in _P)
    assert _covers(_BEFORE) and _covers(_AFTER)
    # The filtration ordering: the after-action history REFINES the
    # before-action one, and is not equal to it.
    for block in _AFTER:
        assert any(block <= whole for whole in _BEFORE), "histories not nested"
    assert set(_AFTER) != set(_BEFORE)
    assert all(whole not in set(_AFTER) for whole in _BEFORE)
    # Two atoms per cell, with DIFFERENT rewards, so the regression is a strict
    # average and the residual is nowhere zero.
    for block in _AFTER:
        assert len(block) == 2
        assert len({_R[w] for w in block}) == 2

    # --- the law's own bindings, derived from the table --------------------
    joint, marginal = _joint_density(), _state_marginal()
    # Cell masses in twenty-fourths: 4, 4, 6, 10.
    assert joint == {(0, 0): F(1, 6), (0, 1): F(1, 6),
                     (1, 0): F(1, 4), (1, 1): F(5, 12)}
    assert sum(joint.values(), F(0)) == 1
    # Row masses: 8 and 16 of twenty-four.
    assert marginal == {0: F(1, 3), 1: F(2, 3)}
    for state in (0, 1):
        assert marginal[state] == sum(
            (joint[(state, a)] for a in (0, 1)), F(0))
    # The evaluation policy is a proper policy at each state.
    for state in (0, 1):
        assert sum((_PE[(a, state)] for a in (0, 1)), F(0)) == 1

    q = _regression()
    # q(0,0) = (3*2 + 1*6)/4 = 3;  q(0,1) = (2*1 + 2*3)/4 = 2;
    # q(1,0) = (1*4 + 5*1)/6 = 3/2; q(1,1) = (4*5 + 6*2)/10 = 16/5.
    assert q == {(0, 0): F(3), (0, 1): F(2), (1, 0): F(3, 2), (1, 1): F(16, 5)}

    weight = _weight()
    # W = pe * fS / fSA, cell by cell:
    #   (0,0): (1/4)(1/3)/(1/6)   = 1/2
    #   (0,1): (3/4)(1/3)/(1/6)   = 3/2
    #   (1,0): (2/3)(2/3)/(1/4)   = 16/9
    #   (1,1): (1/3)(2/3)/(5/12)  = 8/15
    assert weight == (F(1, 2), F(1, 2), F(3, 2), F(3, 2),
                      F(16, 9), F(16, 9), F(8, 15), F(8, 15))
    # Cross-check by the other route: the weight is the evaluation policy over
    # the BEHAVIOUR policy, and the behaviour policy is fSA/fS.
    for w in _ATOMS:
        behaviour = joint[(_STATE[w], _ACTION[w])] / marginal[_STATE[w]]
        assert weight[w] == _PE[(_ACTION[w], _STATE[w])] / behaviour
    # The weight is not constant, so no discriminator below is vacuous.
    assert len(set(weight)) == 4

    integrand = _integrand(weight)
    assert integrand == (F(1), F(3), F(3, 2), F(9, 2),
                         F(64, 9), F(16, 9), F(8, 3), F(16, 15))

    value = _value_term()
    # E[W R | S = 0] = (3*1 + 1*3 + 2*(3/2) + 2*(9/2))/8 = 18/8 = 9/4.
    # E[W R | S = 1] = (1*(64/9) + 5*(16/9) + 4*(8/3) + 6*(16/15))/16 = 31/15.
    assert value == (F(9, 4),) * 4 + (F(31, 15),) * 4
    # Cross-check, second route: the value is the evaluation policy's average
    # of the regression, sum over actions of pe(a | s) q(s, a).
    for state, expected in ((0, F(9, 4)), (1, F(31, 15))):
        assert expected == sum(
            (_PE[(a, state)] * q[(state, a)] for a in (0, 1)), F(0))
    # And the normalised value the engine renders: g = (fS g)/fS.
    normalised = _normalised_value()
    assert normalised == {0: F(27, 4), 1: F(31, 10)}
    for state in (0, 1):
        assert marginal[state] * normalised[state] == (
            F(9, 4) if state == 0 else F(31, 15))

    # --- the identity, atom by atom ----------------------------------------
    stage = _stage()
    # E[W R | sigma(S, A)] is W q on each cell: 3/2, 3, 8/3, 128/75.
    fine = _cond(_AFTER, integrand)
    assert fine == (F(3, 2), F(3, 2), F(3), F(3),
                    F(8, 3), F(8, 3), F(128, 75), F(128, 75))
    for w in _ATOMS:
        assert fine[w] == weight[w] * q[(_STATE[w], _ACTION[w])]
    # stage = 9/4 - 3/2, 9/4 - 3, 31/15 - 8/3, 31/15 - 128/75.
    assert stage == (F(3, 4), F(3, 4), F(-3, 4), F(-3, 4),
                     F(-3, 5), F(-3, 5), F(9, 25), F(9, 25))
    representer = _compiled_representer()
    # W(R - q) + fS g, atom by atom:
    #   -1/2 + 9/4, 3/2 + 9/4, -3/2 + 9/4, 3/2 + 9/4,
    #   40/9 + 31/15, -8/9 + 31/15, 72/75 + 155/75, -48/75 + 155/75.
    assert representer == (F(7, 4), F(15, 4), F(3, 4), F(15, 4),
                           F(293, 45), F(53, 45), F(227, 75), F(107, 75))
    assert representer == _integrand_plus_stage(stage)
    # The identity is not a tautology: the stage genuinely moves the integrand.
    assert all(s != 0 for s in stage)
    assert representer != integrand
    # A stage whose two histories agree contributes nothing, either way round.
    assert _stage(_AFTER, _AFTER) == (F(0),) * 8
    assert _stage(_BEFORE, _BEFORE) == (F(0),) * 8

    # --- every wrong mechanism against the right one -----------------------
    # Swapped histories, and the stage negated in place.
    swapped = _integrand_plus_stage(_stage(_AFTER, _BEFORE))
    assert swapped == (F(1, 4), F(9, 4), F(9, 4), F(21, 4),
                       F(347, 45), F(107, 45), F(173, 75), F(53, 75))
    assert all(a != b for a, b in zip(swapped, representer))
    reversed_stage = _integrand_plus_stage(tuple(-s for s in stage))
    assert all(a != b for a, b in zip(reversed_stage, representer))
    # For ONE moving stage, exchanging the two histories IS the sign reversal
    # of the stage, so no numerical oracle can tell those two controls apart.
    # They are separate kernel controls because they are separate written
    # statements, and both are false.
    assert reversed_stage == swapped

    # The value term dropped from the representer.
    dropped_value = _compiled_representer(drop_value=True)
    assert dropped_value == (F(-1, 2), F(3, 2), F(-3, 2), F(3, 2),
                             F(40, 9), F(-8, 9), F(24, 25), F(-16, 25))
    assert all(a != b for a, b in zip(dropped_value, representer))

    # The regression dropped from the residual.
    dropped_regression = _compiled_representer(drop_regression=True)
    assert dropped_regression == (F(13, 4), F(21, 4), F(15, 4), F(27, 4),
                                  F(413, 45), F(173, 45), F(71, 15), F(47, 15))
    assert all(a != b for a, b in zip(dropped_regression, representer))

    # The residual's weight frozen: the state marginal replaced by the joint
    # density, so the weight collapses to the evaluation policy itself.
    frozen = _weight(freeze_marginal=True)
    assert frozen == (F(1, 4), F(1, 4), F(3, 4), F(3, 4),
                      F(2, 3), F(2, 3), F(1, 3), F(1, 3))
    for w in _ATOMS:
        assert frozen[w] == _PE[(_ACTION[w], _STATE[w])]
    frozen_representer = _compiled_representer(weight=frozen)
    assert frozen_representer == (F(2), F(3), F(3, 2), F(3),
                                  F(56, 15), F(26, 15), F(8, 3), F(5, 3))
    assert all(a != b for a, b in zip(frozen_representer, representer))

    # The uncentred integrand: the bare reward in place of the weighted reward,
    # on the integrand term of the sum only.
    uncentred = _integrand_plus_stage(stage, integrand=_R)
    assert uncentred == (F(11, 4), F(27, 4), F(1, 4), F(9, 4),
                         F(17, 5), F(2, 5), F(134, 25), F(59, 25))
    assert all(a != b for a, b in zip(uncentred, representer))

    # Both histories the same: the stage vanishes and the representer would be
    # the source integrand itself.
    self_history = _integrand_plus_stage(_stage(_AFTER, _AFTER))
    assert self_history == integrand
    assert all(a != b for a, b in zip(self_history, representer))
    # And it is not any of the other mutants either.
    assert self_history != swapped and self_history != uncentred

    # --- the two conditional means, and their conditioning ----------------
    coarse = _cond(_BEFORE, integrand)
    assert coarse == value
    # The regression claim conditioned on the BEFORE-action history instead of
    # the after-action one: a different function at every atom.
    assert all(a != b for a, b in zip(coarse, fine))
    # The value claim conditioned on the AFTER-action history: the same
    # exchange seen from the other side.
    assert all(a != b for a, b in zip(fine, value))
    # The value term without its state-marginal factor.
    unweighted = tuple(normalised[_STATE[w]] for w in _ATOMS)
    assert unweighted == (F(27, 4),) * 4 + (F(31, 10),) * 4
    assert all(a != b for a, b in zip(unweighted, value))
    # The tower property, as an independent check that the two means are
    # genuinely nested: averaging the after-action mean over a before-action
    # block returns the before-action mean.
    assert _cond(_BEFORE, fine) == value


@pytest.fixture(scope="module")
def representer_identity_kernel(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("representer_identity").resolve()
    report = {"scope": "ONE_STAGE_COMPILED_REPRESENTER_IDENTITY_ONLY",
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
    assert _digest(sources[-1]) == _PIN, "representer identity drift"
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
                    reason="REQUIRE_LEAN=1 is not set: the Lean kernel check is opt-in and needs the pinned Lean environment")
@pytest.mark.parametrize("mutation", (None, *_MUTATIONS))
def test_real_lean_representer_identity_contract(representer_identity_kernel,
                                                 mutation):
    root, positive, original_opts = representer_identity_kernel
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
