"""One-stage rendered-source to library-source equivalence only; needs the pinned Lean environment.

The module under test proves that the source an ENGINE RENDERS at an argument
law -- the reward against the evaluation policy times the before-over-after
ratio of pushforward densities taken against each coordinate's OWN reference
measure, integrated against that same argument law -- IS the library's
`oneStepSource` taken at the engine's own importance weight. It is a
functional-equivalence statement about two presentations of one number, proved
by composing the chain rule for reference densities, the engine's own
weight identification and the coordinate-density reading of the updated weight.

Nothing here asserts that any rendered TEXT is the rendered source, binds a
candidate or a compiled derivative, claims a derivative or an efficiency bound,
or reaches a verdict on any corpus row. This file accepts a
source-representation component and nothing else; it accepts no benchmark case,
so the report's `original_source_cases_accepted` list stays empty.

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
_H = "PolicySourceEquivalence"
_N = "AutoEIF.PolicySourceEquivalenceContract"
#: SHA-256 of lean/proofs/PolicySourceEquivalence.lean (the module under test). A change to the
#: module must change this pin; an unexplained move means drift.
_PIN = "62985906e0ba9a684347a6823f7d28a15e95a7a398cce160c1837fed26cad8fa"
#: Compiled in this order, so that every module's imports precede it. This is
#: the module's whole import closure in dependency order, derived by following
#: the `import AutoEIF.*` lines transitively:
#:
#:   PolicySourceEquivalence          -> PolicyBaselineDensityMatch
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
            "TrajectoryReferenceDensityBridge", "PolicyBaselineDensityMatch",
            _H)
#: The one external, non-Mathlib import of the closure, carried as data so the
#: table test can check that nothing else has crept in.
_EXTERNAL = {"PolicyValue": ("StatLean.AsymptoticStatistics.Core.EIF",)}

# ---------------------------------------------------------------------------
# The equivalence, spelled out INDEPENDENTLY of the proof file's own
# definitions: the two rendered reference densities, the engine's importance
# weight and the library source's two restricted-law marginal densities are all
# written out in full, so a mutation of either side must be rejected by the
# kernel on a type mismatch rather than absorbed by an alias. The RENDERED side
# uses the bound variable `ω` and the LIBRARY side the bound variable `y`, so
# every mutation target occurs exactly once in the contract text -- which
# `test_mutation_table_and_statement_independence` checks without Lean.
#
# Four names of imported modules appear in the theorem's SIGNATURE, and one of
# those also in its statement:
#
#   * `PolicyValueLaw` -- the engine's own hypothesis bundle, i.e. the thing
#     the equivalence is derived FROM. It is passed EXPLICITLY rather than left
#     to a section `variable`: a section hypothesis is included only in
#     declarations whose STATEMENT mentions it, and this statement does not.
#   * `referenceDensity` and `coordinateDensity` -- inside the engine's two
#     positivity hypotheses, which a caller discharges.
#   * `comap_le` -- the proof that a coordinate sigma algebra sits inside the
#     ambient one, which is what `Measure.trim` requires. It is a THEOREM, not
#     a definition, so no mutation can be absorbed by unfolding it; it has to
#     appear in the statement because the library source is indexed by it, and
#     it carries its own accepted test.
#
# No DEFINITION of the module under test or of the modules it imports occurs
# inside a written proposition, so no mutation of a proposition can be absorbed
# by unfolding one.
# ---------------------------------------------------------------------------

# --- the RENDERED side, at the bound variable `ω` --------------------------
#: The BEFORE-action density an engine renders: the argument law's state
#: pushforward density against the state's OWN reference measure `ν`, read at
#: the state's value.
_REF_B = "((Q.map S).rnDeriv ν (S ω)).toReal"
#: The AFTER-action density: the pair's pushforward density against the product
#: reference measure, read at the pair's value.
_REF_A = ("((Q.map (fun ω' => (S ω', A ω'))).rnDeriv\n"
          "            (ν.prod μA) (S ω, A ω)).toReal")
#: Their ratio, the ratio with the two densities exchanged, and the degenerate
#: ratio of the before-action density with ITSELF.
_RATIO = _REF_B + " /\n          " + _REF_A
_RATIO_SWAPPED = _REF_A + " /\n          " + _REF_B
_RATIO_SELF = _REF_B + " /\n          " + _REF_B
#: The baseline-RELATIVE before-action density: the argument law's state
#: pushforward against the BASELINE's state pushforward, not against `ν`.
_REF_B_BASELINE = "((Q.map S).rnDeriv (P.map S) (S ω)).toReal"
#: The rendered integrand's factor: the evaluation policy times that ratio.
_FACTOR = "(pe (A ω) (S ω) *\n          " + _RATIO + ")"
#: The same factor with both densities read at the BASELINE: the argument law
#: is then frozen out of the ratio entirely.
_FACTOR_FROZEN = _FACTOR.replace("Q.map", "P.map")
#: The whole rendered source: the reward against that factor, integrated
#: against the argument law the densities are taken at.
_RENDERED = "∫ ω, R ω * " + _FACTOR + "\n          ∂Q"

# --- the LIBRARY side, at the bound variable `y` ---------------------------
#: The engine's importance weight, written out: the evaluation policy times the
#: before-action state marginal over the after-action joint density.
_W_Y = "pe (A y) (S y) * fS (S y) / fSA (S y) (A y)"
#: The library source's two moving factors: restricted-law densities of the
#: argument law against the BASELINE, on the two coordinate history sigma
#: algebras.
_D_B = "((Q.trim (comap_le hS)).rnDeriv (P.trim (comap_le hS)) y).toReal"
_D_A = "((Q.trim (comap_le hSA)).rnDeriv (P.trim (comap_le hSA)) y).toReal"
#: The library integrand's factor, and the same factor with its two
#: baseline-relative densities exchanged.
_LIB_FACTOR = "(" + _W_Y + " *\n          " + _D_B + " /\n          " + _D_A + ")"
_LIB_FACTOR_SWAPPED = ("(" + _W_Y + " *\n          " + _D_A + " /\n          "
                       + _D_B + ")")
#: The whole library source, with the same outer argument law.
_LIBRARY = "∫ y, R y * " + _LIB_FACTOR + " ∂Q"

_EQUIVALENCE = _RENDERED + "\n      = " + _LIBRARY

_CONTRACT = (r"""import AutoEIF.PolicySourceEquivalence

open MeasureTheory
open scoped ENNReal
open AutoEIF.CondExpPath
open AutoEIF.PolicyValue
open AutoEIF.FinitePolicySourcePath
open AutoEIF.CoordinateDensityBridge
open AutoEIF.TrajectoryCoordinateSource
open AutoEIF.TrajectoryReferenceDensityBridge
open AutoEIF.PolicyBaselineDensityMatch
open AutoEIF.PolicySourceEquivalence

namespace AutoEIF.PolicySourceEquivalenceContract

variable {Ω σ α : Type*} {sSA sS m₀ : MeasurableSpace Ω} {P : Measure[m₀] Ω}
  [MeasurableSpace σ] {ν : Measure σ} [MeasurableSpace α] {μA : Measure α}
  {S : Ω → σ} {A : Ω → α} {R : Ω → ℝ} {fSA : σ → α → ℝ} {fS : σ → ℝ}
  {pe : α → σ → ℝ} {q : σ → α → ℝ} {g : σ → ℝ}

/-- **The source-representation equivalence, stated independently.** The source
an engine renders at the argument law `Q` -- the reward times the evaluation
policy times the before-over-after ratio of `Q`'s pushforward densities taken
against each coordinate's OWN reference measure, integrated against `Q` -- is
the library's one-step relative-marginal source at the engine's own importance
weight, with the same outer law. Both presentations are written out in full, so
neither can be absorbed by a definition: the rendered side names only `Q`, the
reference measures and the coordinates, and the library side names only the
engine's weight and the two restricted-law marginal densities. The engine's
hypothesis bundle is an EXPLICIT parameter, because the statement itself does
not mention it and a section hypothesis would therefore not be included. -/
theorem rendered_source_is_library_one_step_source
    (hl : PolicyValueLaw sSA sS P ν μA S A R fSA fS pe q g)
    (hS : Measurable[m₀] S) (hSA : Measurable[m₀] (fun ω => (S ω, A ω)))
    (Q : Measure[m₀] Ω) [SigmaFinite ν] [SigmaFinite μA]
    [SigmaFinite (Q.map S)] [SigmaFinite (P.map S)]
    [SigmaFinite (P.trim (comap_le hS))]
    [SigmaFinite (Q.map (fun ω => (S ω, A ω)))]
    [SigmaFinite (P.map (fun ω => (S ω, A ω)))]
    [SigmaFinite (P.trim (comap_le hSA))]
    [SFinite (Q.map S)] [SFinite (Q.map (fun ω => (S ω, A ω)))]
    (hint : ∀ s, Integrable (fun a => fSA s a) μA)
    (hQP : Q ≪ P)
    (hPrefB : P.map S ≪ ν)
    (hPrefA : P.map (fun ω => (S ω, A ω)) ≪ ν.prod μA)
    (hposA : ∀ᵐ ω ∂P,
      referenceDensity (fun ω' => (S ω', A ω')) (ν.prod μA) P ω ≠ 0)
    (hposQA : ∀ᵐ ω ∂P,
      coordinateDensity (fun ω' => (S ω', A ω')) P Q ω ≠ 0) :
    @@EQUIVALENCE@@ := by
  have h := renderedSource_eq_oneStepSource hl hS hSA Q hint hQP hPrefB hPrefA
    hposA hposQA
  simp only [renderedSource, oneStepSource, updatedWeight, marginalDensity,
    referenceDensity, weight] at h
  exact h

end AutoEIF.PolicySourceEquivalenceContract
""".replace("@@EQUIVALENCE@@", _EQUIVALENCE))

_THEOREMS = (f"AutoEIF.{_H}.renderedSource_eq_oneStepSource",
             f"{_N}.rendered_source_is_library_one_step_source")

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
    # swapped_reference_densities -- the before- and after-action
    # reference-relative densities exchanged in the rendered ratio.
    "swapped_reference_densities": (_RATIO, _RATIO_SWAPPED),
    # self_coordinate_ratio -- the after-action density replaced by the
    # before-action one, so the rendered ratio is identically one and the
    # rendered source carries no moving-density content at all.
    "self_coordinate_ratio": (_RATIO, _RATIO_SELF),
    # inverted_density_ratio -- the whole rendered factor, policy and ratio
    # together, inverted. Inverting the ratio ALONE would be the same number as
    # exchanging the two densities, so the control takes the factor.
    "inverted_density_ratio": (_FACTOR, _FACTOR + "⁻¹"),
    # frozen_argument_law -- both rendered densities read at the BASELINE
    # instead of the argument law, with the outer law still the argument law:
    # the rendered ratio collapses to the baseline's own reference ratio.
    "frozen_argument_law": (_FACTOR, _FACTOR_FROZEN),
    # baseline_relative_density -- the BASELINE-relative density used where the
    # REFERENCE-relative one belongs, in the before-action numerator, so the
    # state marginal density disappears from the rendered factor.
    "baseline_relative_density": (_REF_B, _REF_B_BASELINE),
    # dropped_policy_factor -- the evaluation policy dropped from the rendered
    # factor, leaving the bare density ratio.
    "dropped_policy_factor": ("(pe (A ω) (S ω) *\n          ", "("),
    # dropped_reward_factor -- the reward dropped from the rendered source,
    # leaving the policy-weighted density ratio alone.
    "dropped_reward_factor": ("∫ ω, R ω * ", "∫ ω, "),
    # wrong_outer_law -- the rendered source integrated against the baseline
    # instead of against the argument law its densities are taken at.
    "wrong_outer_law": (_RENDERED, _RENDERED.replace("∂Q", "∂P")),
    # library_weight_replaced -- the library source taken at the engine's
    # initial-VALUE term instead of at the engine's own importance weight.
    "library_weight_replaced": (_W_Y, "fS (S y) * g (S y)"),
    # swapped_library_densities -- the library source's two baseline-relative
    # restricted-law densities exchanged, which reverses its moving ratio.
    "swapped_library_densities": (_LIB_FACTOR, _LIB_FACTOR_SWAPPED),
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
    # The frozen-law edit acts on BOTH rendered densities and leaves the outer
    # law alone; the outer-law edit acts on the outer law alone.
    assert _FACTOR.count("Q.map") == 2 and _FACTOR_FROZEN.count("Q.map") == 0
    assert _RENDERED.count("∂Q") == 1 and _LIBRARY.count("∂Q") == 1
    # The two sides share no bound variable, which is what makes every target
    # above unique without extra context.
    assert "ω" not in _LIBRARY and " y " not in _RENDERED
    # The namespace is opened and closed exactly once, so renaming it for a
    # control cannot leave a mutant sharing the accepted file's declarations.
    assert _CONTRACT.count(_N) == 2
    # No written proposition may name a DEFINITION of the module under test or
    # of the modules it imports: an alias could otherwise absorb a control.
    # `comap_le` is a theorem, not a definition, and is exempt by the note
    # above the fragments; `PolicyValueLaw`, `referenceDensity` and
    # `coordinateDensity` occur only in the signature and in no fragment.
    for fragment in (_EQUIVALENCE, _RATIO_SWAPPED, _RATIO_SELF,
                     _FACTOR_FROZEN, _REF_B_BASELINE, _LIB_FACTOR_SWAPPED):
        for alias in ("renderedSource", "oneStepSource", "twoStepSource",
                      "updatedWeight", "marginalDensity", "coordinateDensity",
                      "referenceDensity", "weight", "hRepr", "sourceIntegrand",
                      "stageRepresenter", "stageScore", "horizonRate",
                      "affinePath", "candidateRaw", "printedCandidate",
                      "PolicyValueLaw", "target"):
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
# Two atoms share every (state, action) cell, so the reward is not measurable
# for the after-action history. The two history sigma algebras are the explicit
# partitions
#
#   before-action history  sigma(S)    = the two STATE blocks
#   after-action history   sigma(S, A) = the four (STATE, ACTION) cells
#
# and the state partition is coarser, which is checked rather than assumed.
#
# There are TWO laws on that space: the BASELINE `P`, which the engine's
# densities are taken at, and the ARGUMENT LAW `Q`, which the rendered source
# is rendered at. `Q` gives every atom positive mass, so `Q << P` and `P << Q`
# both hold and no density below is zero. The two state marginals differ, so
# the baseline-relative state density is not identically one and the controls
# that freeze a law are not vacuous.
#
# Each coordinate carries its OWN reference measure -- `nu` on the two states,
# `muA` on the two actions, both deliberately non-uniform -- and the baseline's
# joint density is the engine's,
#
#   fSA(s, a) = P(S = s, A = a) / (nu(s) muA(a)),
#   fS(s)     = sum_a fSA(s, a) muA(a) = P(S = s) / nu(s),
#
# so `P.map (S, A) = (nu x muA).withDensity fSA` holds cell by cell.
#
# The RENDERED integrand at `Q` is, atom by atom,
#
#   R * (pe(A, S) * [Q(S) / nu(S)] / [Q(S, A) / (nu(S) muA(A))])
#
# and the LIBRARY integrand is
#
#   R * (W * [Q(S) / P(S)] / [Q(S, A) / P(S, A)]),   W = pe fS / fSA,
#
# and both reduce to `R pe muA(A) Q(S) / Q(S, A)`, which is the equivalence
# under test. It is checked ATOM BY ATOM and as an integral, and every wrong
# mechanism is evaluated on the same data and asserted to give a different
# number.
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
#: The ARGUMENT LAW, also in twenty-fourths. Mutually absolutely continuous
#: with the baseline, and with DIFFERENT state masses (9/24 and 15/24 against
#: the baseline's 8/24 and 16/24), so neither moving density is constant.
_Q = (F(3, 24), F(2, 24), F(3, 24), F(1, 24),
      F(4, 24), F(3, 24), F(2, 24), F(6, 24))
#: The state's own reference measure, non-uniform, so that the state marginal
#: density `fS` is NOT the state's probability and the baseline-relative
#: density is a different function from the reference-relative one.
_NU = {0: F(1), 1: F(3)}
#: The action's own reference measure, also non-uniform.
_MU = {0: F(1), 1: F(3)}
#: The reward. Nonnegative, as the engine's bounded-reward hypothesis has it,
#: and different across the two atoms of EVERY cell.
_R = (F(2), F(6), F(1), F(3), F(4), F(1), F(5), F(2))
#: The evaluation policy density `pe(action, state)` with respect to `muA`. A
#: proper policy at each state, and different from the behaviour policy at both.
_PE = {(0, 0): F(1, 4), (1, 0): F(1, 4), (0, 1): F(3, 4), (1, 1): F(1, 12)}
#: The two history partitions, written out. The after-action one refines the
#: before-action one, which is the filtration ordering.
_BEFORE = (frozenset({0, 1, 2, 3}), frozenset({4, 5, 6, 7}))
_AFTER = (frozenset({0, 1}), frozenset({2, 3}), frozenset({4, 5}),
          frozenset({6, 7}))


def _covers(partition):
    """A partition of the sample space: every atom in exactly one block."""
    return sorted(w for block in partition for w in block) == list(_ATOMS)


def _cell_mass(law):
    """`law(S = s, A = a)`: the pushforward of a law along the pair."""
    out = {}
    for w in _ATOMS:
        key = (_STATE[w], _ACTION[w])
        out[key] = out.get(key, F(0)) + law[w]
    return out


def _state_mass(law):
    """`law(S = s)`: the pushforward of a law along the state."""
    out = {}
    for w in _ATOMS:
        out[_STATE[w]] = out.get(_STATE[w], F(0)) + law[w]
    return out


def _cond(partition, values):
    """Exact BASELINE conditional expectation: the block average, atom by atom."""
    out = [None] * len(_P)
    for block in partition:
        weight = sum((_P[w] for w in block), F(0))
        assert weight > 0, "a conditioning block must carry baseline mass"
        mean = sum((_P[w] * values[w] for w in block), F(0)) / weight
        for w in block:
            out[w] = mean
    return tuple(out)


def _joint_density():
    """`fSA(s, a)`: the baseline pair density against `nu x muA`."""
    return {key: value / (_NU[key[0]] * _MU[key[1]])
            for key, value in _cell_mass(_P).items()}


def _state_marginal():
    """`fS(s) = integral of fSA(s, .) against muA`: the engine's own binding."""
    joint = _joint_density()
    return {s: sum((joint[(s, a)] * _MU[a] for a in (0, 1)), F(0))
            for s in (0, 1)}


def _weight():
    """`pe(A, S) fS(S) / fSA(S, A)`: the engine's importance weight."""
    joint, marginal = _joint_density(), _state_marginal()
    return tuple(_PE[(_ACTION[w], _STATE[w])] * marginal[_STATE[w]]
                 / joint[(_STATE[w], _ACTION[w])] for w in _ATOMS)


def _reference_before(law):
    """The before-action REFERENCE density of a law: `law(S) / nu(S)`."""
    mass = _state_mass(law)
    return tuple(mass[_STATE[w]] / _NU[_STATE[w]] for w in _ATOMS)


def _reference_after(law):
    """The after-action REFERENCE density: `law(S, A) / (nu(S) muA(A))`."""
    mass = _cell_mass(law)
    return tuple(mass[(_STATE[w], _ACTION[w])]
                 / (_NU[_STATE[w]] * _MU[_ACTION[w]]) for w in _ATOMS)


def _relative_before():
    """The before-action BASELINE-relative density: `Q(S) / P(S)`."""
    q, p = _state_mass(_Q), _state_mass(_P)
    return tuple(q[_STATE[w]] / p[_STATE[w]] for w in _ATOMS)


def _relative_after():
    """The after-action BASELINE-relative density: `Q(S, A) / P(S, A)`."""
    q, p = _cell_mass(_Q), _cell_mass(_P)
    return tuple(q[(_STATE[w], _ACTION[w])] / p[(_STATE[w], _ACTION[w])]
                 for w in _ATOMS)


def _value_term():
    """`fS(S) g(S) = E_P[W R | sigma(S)]`, the engine's `nuis_g`."""
    weight = _weight()
    return _cond(_BEFORE, tuple(weight[w] * _R[w] for w in _ATOMS))


def _integral(values, law):
    """`integral of values against a law`, exactly."""
    return sum((law[w] * values[w] for w in _ATOMS), F(0))


def test_exact_source_equivalence_discriminators():
    """The equivalence atom by atom, and every wrong mechanism against the
    right one, in exact rational arithmetic.

    Every mechanism here IS numerically discriminable from the correct number,
    and every constant is derived from the tables above and cross-checked a
    second way rather than guessed. Two near-coincidences were designed out
    and the comments say which: inverting the
    rendered RATIO alone would be the same number as exchanging the two
    rendered densities, so that control inverts the whole factor; and freezing
    the LIBRARY side's two baseline-relative densities would be the same number
    as freezing the RENDERED side's two reference densities, so the library
    control exchanges them instead.
    """
    assert sum(_P, F(0)) == 1 and all(p > 0 for p in _P)
    assert sum(_Q, F(0)) == 1 and all(x > 0 for x in _Q)
    assert _covers(_BEFORE) and _covers(_AFTER)
    # The filtration ordering: the after-action history REFINES the
    # before-action one, and is not equal to it.
    for block in _AFTER:
        assert any(block <= whole for whole in _BEFORE), "histories not nested"
    assert set(_AFTER) != set(_BEFORE)
    assert all(whole not in set(_AFTER) for whole in _BEFORE)
    # Two atoms per cell, with DIFFERENT rewards, so the regression is a strict
    # average and no discriminator below is vacuous.
    for block in _AFTER:
        assert len(block) == 2
        assert len({_R[w] for w in block}) == 2
    # The argument law is not the baseline, and differs from it already at the
    # STATE marginal, which is what makes the moving ratios non-trivial.
    assert _Q != _P
    assert _state_mass(_Q) == {0: F(3, 8), 1: F(5, 8)}
    assert _state_mass(_P) == {0: F(1, 3), 1: F(2, 3)}

    # --- the baseline's own bindings, derived from the table ---------------
    cells, joint, marginal = _cell_mass(_P), _joint_density(), _state_marginal()
    # Baseline cell masses in twenty-fourths: 4, 4, 6, 10.
    assert cells == {(0, 0): F(1, 6), (0, 1): F(1, 6),
                     (1, 0): F(1, 4), (1, 1): F(5, 12)}
    assert sum(cells.values(), F(0)) == 1
    # fSA = cell mass / (nu muA): (1/6)/1, (1/6)/3, (1/4)/3, (5/12)/9.
    assert joint == {(0, 0): F(1, 6), (0, 1): F(1, 18),
                     (1, 0): F(1, 12), (1, 1): F(5, 108)}
    assert all(value > 0 for value in joint.values())
    # fS(0) = 1/6 + 3/18 = 1/3;  fS(1) = 1/12 + 15/108 = 2/9.
    assert marginal == {0: F(1, 3), 1: F(2, 9)}
    # Second route to the same two numbers: the density against `nu`.
    for s in (0, 1):
        assert marginal[s] == _state_mass(_P)[s] / _NU[s]
        assert cells[(s, 0)] == joint[(s, 0)] * _NU[s] * _MU[0]
        assert cells[(s, 1)] == joint[(s, 1)] * _NU[s] * _MU[1]
    # The evaluation policy is a proper policy against `muA` at each state.
    for s in (0, 1):
        assert sum((_PE[(a, s)] * _MU[a] for a in (0, 1)), F(0)) == 1

    weight = _weight()
    # W = pe fS / fSA, cell by cell:
    #   (0,0): (1/4)(1/3)/(1/6)    = 1/2
    #   (0,1): (1/4)(1/3)/(1/18)   = 3/2
    #   (1,0): (3/4)(2/9)/(1/12)   = 2
    #   (1,1): (1/12)(2/9)/(5/108) = 2/5
    assert weight == (F(1, 2), F(1, 2), F(3, 2), F(3, 2),
                      F(2), F(2), F(2, 5), F(2, 5))
    # Cross-check by the other route: the weight is the evaluation policy over
    # the BEHAVIOUR policy, and the behaviour policy density is fSA/fS.
    for w in _ATOMS:
        behaviour = joint[(_STATE[w], _ACTION[w])] / marginal[_STATE[w]]
        assert weight[w] == _PE[(_ACTION[w], _STATE[w])] / behaviour
    assert len(set(weight)) == 4, "a constant weight would be vacuous"

    # --- the four densities, at the baseline and at the argument law -------
    ref_b_q, ref_a_q = _reference_before(_Q), _reference_after(_Q)
    ref_b_p, ref_a_p = _reference_before(_P), _reference_after(_P)
    rel_b, rel_a = _relative_before(), _relative_after()
    # Q(S)/nu(S): (3/8)/1 and (5/8)/3.
    assert ref_b_q == (F(3, 8),) * 4 + (F(5, 24),) * 4
    # Q(S,A)/(nu muA): (5/24)/1, (1/6)/3, (7/24)/3, (1/3)/9.
    assert ref_a_q == (F(5, 24), F(5, 24), F(1, 18), F(1, 18),
                       F(7, 72), F(7, 72), F(1, 27), F(1, 27))
    # The BASELINE's reference densities are exactly the engine's fS and fSA,
    # which is what the module's weight identification says.
    for w in _ATOMS:
        assert ref_b_p[w] == marginal[_STATE[w]]
        assert ref_a_p[w] == joint[(_STATE[w], _ACTION[w])]
    # Q(S)/P(S): (3/8)/(1/3) = 9/8 and (5/8)/(2/3) = 15/16.
    assert rel_b == (F(9, 8),) * 4 + (F(15, 16),) * 4
    # Q(S,A)/P(S,A): (5/24)/(1/6) = 5/4, 1, (7/24)/(1/4) = 7/6, (1/3)/(5/12) = 4/5.
    assert rel_a == (F(5, 4), F(5, 4), F(1), F(1),
                     F(7, 6), F(7, 6), F(4, 5), F(4, 5))
    # The chain rule, atom by atom: a reference density factors as the
    # baseline-relative density times the baseline's own reference density.
    for w in _ATOMS:
        assert ref_b_q[w] == rel_b[w] * ref_b_p[w]
        assert ref_a_q[w] == rel_a[w] * ref_a_p[w]
    assert rel_b != (F(1),) * 8 and rel_a != (F(1),) * 8

    # --- THE EQUIVALENCE, atom by atom and as an integral ------------------
    rendered = tuple(_R[w] * (_PE[(_ACTION[w], _STATE[w])] * ref_b_q[w]
                              / ref_a_q[w]) for w in _ATOMS)
    library = tuple(_R[w] * (weight[w] * rel_b[w] / rel_a[w]) for w in _ATOMS)
    assert rendered == library
    # Both presentations are R pe muA(A) Q(S)/Q(S, A), which is the third route.
    cells_q, states_q = _cell_mass(_Q), _state_mass(_Q)
    for w in _ATOMS:
        assert rendered[w] == (_R[w] * _PE[(_ACTION[w], _STATE[w])]
                               * _MU[_ACTION[w]] * states_q[_STATE[w]]
                               / cells_q[(_STATE[w], _ACTION[w])])
    assert rendered == (F(9, 10), F(27, 10), F(27, 16), F(81, 16),
                        F(45, 7), F(45, 28), F(75, 32), F(15, 16))
    correct = _integral(rendered, _Q)
    assert correct == F(11027, 4480)
    assert correct == _integral(library, _Q)
    assert correct != 0, "a zero source would make every discriminator vacuous"

    # --- every wrong mechanism, against the right one ----------------------
    numbers = {"correct": correct}
    # The two reference densities exchanged.
    numbers["swapped_reference_densities"] = _integral(
        tuple(_R[w] * (_PE[(_ACTION[w], _STATE[w])] * ref_a_q[w] / ref_b_q[w])
              for w in _ATOMS), _Q)
    assert numbers["swapped_reference_densities"] == F(5237, 12960)
    # The after-action density replaced by the before-action one: the ratio is
    # one and the rendered source is the policy-weighted reward.
    numbers["self_coordinate_ratio"] = _integral(
        tuple(_R[w] * _PE[(_ACTION[w], _STATE[w])] for w in _ATOMS), _Q)
    assert numbers["self_coordinate_ratio"] == F(265, 288)
    assert numbers["self_coordinate_ratio"] == _integral(
        tuple(_R[w] * (_PE[(_ACTION[w], _STATE[w])] * ref_b_q[w] / ref_b_q[w])
              for w in _ATOMS), _Q)
    # The whole rendered factor inverted. Inverting the RATIO alone would give
    # the swapped number above, which is why the control takes the factor; the
    # two numbers are asserted distinct below.
    numbers["inverted_density_ratio"] = _integral(
        tuple(_R[w] / (_PE[(_ACTION[w], _STATE[w])] * ref_b_q[w] / ref_a_q[w])
              for w in _ATOMS), _Q)
    assert numbers["inverted_density_ratio"] == F(1151, 270)
    # Both rendered densities frozen at the baseline: the rendered factor is
    # then the engine's own weight, so the source is the weight's pairing with
    # the reward against the argument law. That is the second route to it.
    numbers["frozen_argument_law"] = _integral(
        tuple(_R[w] * (_PE[(_ACTION[w], _STATE[w])] * ref_b_p[w] / ref_a_p[w])
              for w in _ATOMS), _Q)
    assert numbers["frozen_argument_law"] == F(27, 10)
    assert numbers["frozen_argument_law"] == _integral(
        tuple(_R[w] * weight[w] for w in _ATOMS), _Q)
    # NOTE: freezing the LIBRARY side's two baseline-relative
    # densities would give exactly this same number, because the library factor
    # is then the weight itself. That is why the library-side control exchanges
    # the two densities instead of freezing them -- a duplicate number would
    # make one of the two controls carry no discriminating content.
    assert _integral(tuple(_R[w] * weight[w] for w in _ATOMS),
                     _Q) == numbers["frozen_argument_law"]
    # The baseline-relative density in the before-action numerator: the state
    # marginal density is gone from the rendered factor.
    numbers["baseline_relative_density"] = _integral(
        tuple(_R[w] * (_PE[(_ACTION[w], _STATE[w])] * rel_b[w] / ref_a_q[w])
              for w in _ATOMS), _Q)
    assert numbers["baseline_relative_density"] == F(89037, 8960)
    # The evaluation policy dropped from the rendered factor.
    numbers["dropped_policy_factor"] = _integral(
        tuple(_R[w] * (ref_b_q[w] / ref_a_q[w]) for w in _ATOMS), _Q)
    assert numbers["dropped_policy_factor"] == F(11077, 1120)
    # The reward dropped. Second route: the policy-weighted density ratio
    # integrates to one against the argument law, because `pe` is a proper
    # policy density at each state -- the rendered source of the CONSTANT
    # reward one is the total mass.
    numbers["dropped_reward_factor"] = _integral(
        tuple(_PE[(_ACTION[w], _STATE[w])] * ref_b_q[w] / ref_a_q[w]
              for w in _ATOMS), _Q)
    assert numbers["dropped_reward_factor"] == F(1)
    assert numbers["dropped_reward_factor"] == sum(
        (states_q[s] * sum((_PE[(a, s)] * _MU[a] for a in (0, 1)), F(0))
         for s in (0, 1)), F(0))
    # The rendered source integrated against the BASELINE instead.
    numbers["wrong_outer_law"] = _integral(rendered, _P)
    assert numbers["wrong_outer_law"] == F(2257, 1120)
    # The library source at the engine's initial-value term instead of its
    # weight.
    value = _value_term()
    # E_P[W R | S = 0] = (3*1 + 1*3 + 2*(3/2) + 2*(9/2))/8 = 18/8 = 9/4.
    # E_P[W R | S = 1] = (1*8 + 5*2 + 4*2 + 6*(4/5))/16 = (154/5)/16 = 77/40.
    assert value == (F(9, 4),) * 4 + (F(77, 40),) * 4
    # Cross-check, second route: the value term is the evaluation policy's
    # average of the reward regression against `muA`.
    regression = {(_STATE[w], _ACTION[w]): _cond(_AFTER, _R)[w]
                  for w in _ATOMS}
    assert regression == {(0, 0): F(3), (0, 1): F(2),
                          (1, 0): F(3, 2), (1, 1): F(16, 5)}
    for s, expected in ((0, F(9, 4)), (1, F(77, 40))):
        assert expected == sum(
            (_PE[(a, s)] * regression[(s, a)] * _MU[a] for a in (0, 1)), F(0))
    numbers["library_weight_replaced"] = _integral(
        tuple(_R[w] * (value[w] * rel_b[w] / rel_a[w]) for w in _ATOMS), _Q)
    assert numbers["library_weight_replaced"] == F(55747, 10240)
    # The library source's two baseline-relative densities exchanged.
    numbers["swapped_library_densities"] = _integral(
        tuple(_R[w] * (weight[w] * rel_a[w] / rel_b[w]) for w in _ATOMS), _Q)
    assert numbers["swapped_library_densities"] == F(40949, 13500)

    # --- every mechanism gives a DIFFERENT number -------------------------
    assert set(numbers) == {"correct", *_MUTATIONS}
    assert len(numbers) == 11
    assert len(set(numbers.values())) == 11, numbers
    for name, number in numbers.items():
        if name != "correct":
            assert number != correct, name


@pytest.fixture(scope="module")
def source_equivalence_kernel(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("source_equivalence").resolve()
    report = {"scope":
              "ONE_STAGE_RENDERED_SOURCE_TO_LIBRARY_FUNCTIONAL_EQUIVALENCE_ONLY",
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
    assert _digest(sources[-1]) == _PIN, "policy source equivalence drift"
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
def test_real_lean_policy_source_equivalence_contract(
        source_equivalence_kernel, mutation):
    root, positive, original_opts = source_equivalence_kernel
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
