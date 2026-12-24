"""Two-stage compiled-representer identity only; needs the pinned Lean environment.

The module under test proves that the TWO-STAGE, non-Markov engine's rendered
representer

    hRepr = W0 W1 (R - q1) + W0 (v1 - q0) + v0

is, almost everywhere, the two-stage source integrand `W0 W1 R` plus ONE
`stageRepresenter` per moving stage, with the stage pairs taken in the
filtration's own order:

    sigma(S0) <= sigma(S0,A0) <= sigma(S0,A0,S1) <= sigma(S0,A0,S1,A1).

Nothing about the representer is assumed: the identity is derived from the
engine's own four nuisance identities, its own measurability lemmas, the
pull-out property and the tower property.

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
_H = "TwoStageRepresenterIdentity"
_N = "AutoEIF.TwoStageRepresenterIdentityContract"
#: SHA-256 of lean/proofs/TwoStageRepresenterIdentity.lean. A change to the module must
#: change this pin; the test fails when the module digest differs from it.
_PIN = "06dfce9c7e3e86f447253226c5e3e57c410f6f5706802fc34ef36353e64d7a9a"
#: Compiled in this order, so that every module's imports precede it. This is
#: the module's whole import closure in dependency order, derived by following
#: the `import AutoEIF.*` lines transitively:
#:
#:   TwoStageRepresenterIdentity  -> NMDP2Value, TrajectorySourceDerivative
#:   NMDP2Value                   -> (no AutoEIF import; StatLean + Mathlib)
#:   TrajectorySourceDerivative   -> FinitePolicySourcePath,
#:                                   SelectedRatioIntegral,
#:                                   SelectedProductRatioIntegral
#:   SelectedProductRatioIntegral -> SelectedRatioIntegral
#:   SelectedRatioIntegral        -> CondExpPath
#:   FinitePolicySourcePath       -> CondExpPath
#:   CondExpPath                  -> (Mathlib only)
#:
#: `StatLean.AsymptoticStatistics.Core.EIF`, which `NMDP2Value` imports, is
#: supplied by the pinned external environment and is NOT an AutoEIF module, so
#: it is not compiled here and does not appear below;
#: `test_mutation_table_and_statement_independence` re-derives the closure from
#: the sources and checks that it is the only such external import. The module
#: under test is last, which is the one the pin covers.
_MODULES = ("NMDP2Value", "CondExpPath", "FinitePolicySourcePath",
            "SelectedRatioIntegral", "SelectedProductRatioIntegral",
            "TrajectorySourceDerivative", _H)
#: The one external, non-Mathlib import of the closure, carried as data so the
#: table test can check that nothing else has crept in.
_EXTERNAL = {"NMDP2Value": ("StatLean.AsymptoticStatistics.Core.EIF",)}

# ---------------------------------------------------------------------------
# The identity and its four conditional means, spelled out INDEPENDENTLY of
# the proof file's own definitions: both importance weights, the two stage
# values, the source integrand, the compiled representer and the two stage
# representers are all written out in full, so a mutation of either side must
# be rejected by the kernel on a type mismatch rather than absorbed by an
# alias. Every theorem below uses its OWN bound variables, and inside the
# headline identity each of the four conditional expectations carries its own
# lambda variable, so every mutation target occurs exactly once in the contract
# text -- which `test_mutation_table_and_statement_independence` checks without
# Lean.
#
# `NMDP2Law` is the ONE name of an imported module that the contract uses. It
# is deliberate and unavoidable: it is the engine's own hypothesis bundle, i.e.
# the thing the identity is derived FROM, and it appears only in theorem
# SIGNATURES, never inside a written proposition, so no mutation of a
# proposition can be absorbed by unfolding it. It is also passed EXPLICITLY to
# every theorem rather than left to a section `variable`: a section hypothesis
# is included only in declarations whose STATEMENT mentions it, and none of
# these statements does.
#
# Every lambda that is followed by more syntax is PARENTHESISED, because `fun`
# binds loosest of all and would otherwise swallow the `=ᵐ[P]` that follows it.
# ---------------------------------------------------------------------------


def _w0(v):
    """The stage-0 importance weight `W0`, written out at the variable `v`."""
    return (f"pe0 (A0 {v}) (S0 {v}) * f0 (S0 {v})"
            f" / f01 (S0 {v}) (A0 {v})")


def _w1(v, pad):
    """The stage-1 importance weight `W1`, written out and parenthesised so it
    is ONE factor of the product rather than two."""
    return (f"(pe1 (A1 {v}) (S0 {v}) (A0 {v}) (S1 {v})\n"
            f"{pad}  * f012 (S0 {v}) (A0 {v}) (S1 {v})\n"
            f"{pad}  / f0123 (S0 {v}) (A0 {v}) (S1 {v}) (A1 {v}))")


def _v1(v):
    """The stage-1 value `v1`, written out and parenthesised."""
    return (f"(f012 (S0 {v}) (A0 {v}) (S1 {v})"
            f" * g1 (S0 {v}) (A0 {v}) (S1 {v}))")


def _integrand(v, pad):
    """The two-stage source integrand `W0 W1 R`, written out at `v`."""
    return (_w0(v) + "\n" + pad + "* " + _w1(v, pad)
            + "\n" + pad + "* R " + v)


# --- the four conditional means, each at its own pair of variables ---------
#: After the SECOND action: both weights pull out and the stage-1 regression
#: closes the conditional mean.
_SH1_MEAN = ("P[fun j => " + _integrand("j", "          ") + " | sH1]\n"
             "      =ᵐ[P] fun b => " + _w0("b") + "\n        * "
             + _w1("b", "        ")
             + "\n        * q1 (S0 b) (A0 b) (S1 b) (A1 b)")
#: Before the SECOND action: the stage-0 weight pulls out because the
#: after-first-action history sits inside the before-second-action one, and the
#: stage-1 VALUE closes the conditional mean.
_SS1_MEAN = ("P[fun k => " + _integrand("k", "          ") + " | sS1]\n"
             "      =ᵐ[P] fun c => " + _w0("c") + "\n        * " + _v1("c"))
#: After the FIRST action: the tower through the before-second-action history,
#: then the stage-0 weight pulls out and the stage-0 regression closes it.
_SH0_VALUE = "* q0 (S0 d) (A0 d)"
_SH0_MEAN = ("P[fun m => " + _integrand("m", "          ") + " | sH0]\n"
             "      =ᵐ[P] fun d => " + _w0("d") + "\n        " + _SH0_VALUE)
#: Before the FIRST action: the same tower, then the initial-value identity.
_SS0_MEAN = ("P[fun n => " + _integrand("n", "          ") + " | sS0]\n"
             "      =ᵐ[P] fun e => f0 (S0 e) * g0 (S0 e)")

# --- the headline identity, at the bound variable `ω` ---------------------
#: The compiled representer, written out exactly as the engine renders it: the
#: two-stage weighted residual, the stage-0 weighted value residual and the
#: initial value.
_INITIAL_VALUE = "\n      + f0 (S0 ω) * g0 (S0 ω)"
_HREPR = ("(fun ω => " + _w0("ω") + "\n        * " + _w1("ω", "        ")
          + "\n        * (R ω - q1 (S0 ω) (A0 ω) (S1 ω) (A1 ω))\n"
          "      + " + _w0("ω") + "\n        * (f012 (S0 ω) (A0 ω) (S1 ω)"
          " * g1 (S0 ω) (A0 ω) (S1 ω)\n"
          "          - q0 (S0 ω) (A0 ω))" + _INITIAL_VALUE + ")")
#: The source integrand itself, at the identity's own bound variable.
_BARE = _integrand("ω", "          ")
#: The two stage representers, one per moving stage, each the integrand's
#: conditional mean on the stage's BEFORE-action history minus its mean on the
#: stage's AFTER-action history.
_STAGE0 = ("((P[fun x => " + _integrand("x", "              ") + " | sS0]) ω\n"
           "          - (P[fun y => " + _integrand("y", "              ")
           + " | sH0]) ω)")
_STAGE1 = ("((P[fun z => " + _integrand("z", "              ") + " | sS1]) ω\n"
           "          - (P[fun w => " + _integrand("w", "              ")
           + " | sH1]) ω)")
#: Both stages, in the filtration's own order. The controls that regroup, drop
#: or duplicate a stage act on this one contiguous fragment.
_STAGES = "        + " + _STAGE0 + "\n        + " + _STAGE1
#: The same two differences regrouped BEFORE-against-BEFORE and
#: AFTER-against-AFTER, which is the wrong way to split the filtration.
_STAGES_REGROUPED = (
    "        + ((P[fun x => " + _integrand("x", "              ") + " | sS0]) ω\n"
    "          - (P[fun y => " + _integrand("y", "              ") + " | sS1]) ω)\n"
    "        + ((P[fun z => " + _integrand("z", "              ") + " | sH0]) ω\n"
    "          - (P[fun w => " + _integrand("w", "              ") + " | sH1]) ω)")
_SUM = "(fun ω => " + _BARE + "\n" + _STAGES + ")"
_IDENTITY = _HREPR + "\n      =ᵐ[P] " + _SUM

_CONTRACT = (r"""import AutoEIF.TwoStageRepresenterIdentity

open MeasureTheory
open AutoEIF.NMDP2Value
open AutoEIF.TrajectorySourceDerivative
open AutoEIF.TwoStageRepresenterIdentity

namespace AutoEIF.TwoStageRepresenterIdentityContract

variable {Ω σ α : Type*} {sS0 sH0 sS1 sH1 m₀ : MeasurableSpace Ω}
  {P : Measure[m₀] Ω} [MeasurableSpace σ] {ν : Measure σ}
  [MeasurableSpace α] {μA : Measure α}
  {S0 : Ω → σ} {A0 : Ω → α} {S1 : Ω → σ} {A1 : Ω → α} {R : Ω → ℝ}
  {f0 : σ → ℝ} {f01 : σ → α → ℝ} {f012 : σ → α → σ → ℝ}
  {f0123 : σ → α → σ → α → ℝ} {pe0 : α → σ → ℝ} {pe1 : α → σ → α → σ → ℝ}
  {q1 : σ → α → σ → α → ℝ} {g1 : σ → α → σ → ℝ} {q0 : σ → α → ℝ} {g0 : σ → ℝ}

/-- **After the second action, stated independently.** The conditional mean of
the two-stage source integrand on the after-second-action history is both
importance weights times the stage-1 reward regression. Both weights and the
integrand are written out, so none can be absorbed by a definition. The
engine's hypothesis bundle is an EXPLICIT parameter: the statement itself does
not mention it, so a section hypothesis would not be included here. -/
theorem conditional_mean_after_second_action
    (hl : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
      pe0 pe1 q1 g1 q0 g0) [IsProbabilityMeasure P] :
    @@SH1_MEAN@@ := by
  have h := condExp_sH1 hl
  simp only [sourceIntegrand, W0, W1] at h
  exact h

/-- **Before the second action, stated independently.** The conditional mean on
the before-second-action history is the stage-0 weight times the stage-1 value.
The stage-0 weight pulls out because the after-first-action history sits inside
this one, which is the filtration's own ordering. -/
theorem conditional_mean_before_second_action
    (hl : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
      pe0 pe1 q1 g1 q0 g0) [IsProbabilityMeasure P] :
    @@SS1_MEAN@@ := by
  have h := condExp_sS1 hl
  simp only [sourceIntegrand, W0, W1, v1] at h
  exact h

/-- **After the first action, stated independently.** The conditional mean on
the after-first-action history is the stage-0 weight times the stage-0
regression. It is the TOWER through the before-second-action history followed by
the pull-out, and it is NOT the stage-1 value: a control below stops the tower
one step early and must be rejected. -/
theorem conditional_mean_after_first_action
    (hl : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
      pe0 pe1 q1 g1 q0 g0) [IsProbabilityMeasure P] :
    @@SH0_MEAN@@ := by
  have h := condExp_sH0 hl
  simp only [sourceIntegrand, W0, W1] at h
  exact h

/-- **Before the first action, stated independently.** The conditional mean on
the initial-state history is the engine's initial value, state density times
normalised value. The density factor is part of the claim: it is what makes
this a conditional MEAN. -/
theorem conditional_mean_before_first_action
    (hl : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
      pe0 pe1 q1 g1 q0 g0) [IsProbabilityMeasure P] :
    @@SS0_MEAN@@ := by
  have h := condExp_sS0 hl
  simp only [sourceIntegrand, W0, W1, v0] at h
  exact h

/-- **The two-stage compiled representer IS the source integrand plus one stage
representer per moving stage, stated independently.** The left-hand side is the
engine's rendered representer with both weights and both values written out;
the right-hand side is the source integrand plus the stage representer of the
pair (initial-state history, after-first-action history) plus the stage
representer of the pair (before-second-action history, after-second-action
history), also written out. The stage pairs are taken in the filtration's own
order. Neither side names a definition of the module under test or of the
modules it imports. -/
theorem compiled_representer_is_sum_of_stage_representers
    (hl : NMDP2Law sS0 sH0 sS1 sH1 P ν μA S0 A0 S1 A1 R f0 f01 f012 f0123
      pe0 pe1 q1 g1 q0 g0) [IsProbabilityMeasure P] :
    @@IDENTITY@@ := by
  have h := hRepr_eq_sum_stageRepresenters hl
  simp only [hRepr, sourceIntegrand, stageRepresenter, W0, W1, v0, v1] at h
  exact h

end AutoEIF.TwoStageRepresenterIdentityContract
""".replace("@@SH1_MEAN@@", _SH1_MEAN).replace("@@SS1_MEAN@@", _SS1_MEAN)
   .replace("@@SH0_MEAN@@", _SH0_MEAN).replace("@@SS0_MEAN@@", _SS0_MEAN)
   .replace("@@IDENTITY@@", _IDENTITY))

_THEOREMS = tuple(f"AutoEIF.{_H}.{x}" for x in (
    "sourceIntegrand_integrable",
    "condExp_sH1",
    "condExp_sS1",
    "condExp_sH0",
    "condExp_sS0",
    "hRepr_eq_sum_stageRepresenters",
)) + tuple(f"{_N}.{x}" for x in (
    "conditional_mean_after_second_action",
    "conditional_mean_before_second_action",
    "conditional_mean_after_first_action",
    "conditional_mean_before_first_action",
    "compiled_representer_is_sum_of_stage_representers",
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
#
# One shape was deliberately AVOIDED: simply exchanging the two stage
# representers' positions in the sum is a TRUE statement, because addition
# commutes, and the four conditional means would be unchanged. The
# `swapped_stage_pairs` control therefore regroups the four means
# BEFORE-against-BEFORE and AFTER-against-AFTER, which is the wrong way to
# split the filtration and is false; the oracle shows by how much.
_MUTATIONS = {
    # dropped_stage0_representer -- the first moving stage's contribution
    # dropped, leaving the integrand plus the second stage alone.
    "dropped_stage0_representer": ("\n        + " + _STAGE0, ""),
    # dropped_stage1_representer -- the second moving stage's contribution
    # dropped.
    "dropped_stage1_representer": ("\n        + " + _STAGE1, ""),
    # swapped_stage_pairs -- the four conditional means regrouped by
    # before/after rather than by stage, which is not the filtration's own
    # pairing.
    "swapped_stage_pairs": (_STAGES, _STAGES_REGROUPED),
    # sign_reversed_stage0 -- the first stage's difference negated in place.
    "sign_reversed_stage0": (_STAGE0, "(-" + _STAGE0 + ")"),
    # sign_reversed_stage1 -- the second stage's difference negated in place.
    "sign_reversed_stage1": (_STAGE1, "(-" + _STAGE1 + ")"),
    # single_stage_sum_for_two -- the second stage's pair replaced by the
    # first's, so a two-stage representer is claimed to be the integrand plus
    # twice ONE stage.
    "single_stage_sum_for_two": (
        _STAGE1,
        _STAGE1.replace(" | sS1]", " | sS0]").replace(" | sH1]", " | sH0]")),
    # uncentred_two_stage_integrand -- the bare reward in place of the
    # doubly-weighted reward on the integrand term of the sum.
    "uncentred_two_stage_integrand": (_BARE, "R ω"),
    # dropped_initial_value -- the initial-value term dropped from the
    # compiled representer, leaving the two weighted residuals alone.
    "dropped_initial_value": (_INITIAL_VALUE, ""),
    # frozen_stage1_weight -- the stage-1 weight's BEFORE-action history
    # density frozen at its AFTER-action history density, so the weight
    # collapses to the evaluation policy and the stage-1 behaviour-policy
    # correction is lost.
    "frozen_stage1_weight": (
        _w1("ω", "        "),
        _w1("ω", "        ").replace("f012 (S0 ω) (A0 ω) (S1 ω)",
                                     "f0123 (S0 ω) (A0 ω) (S1 ω) (A1 ω)")),
    # wrong_tower_order -- the after-first-action conditional mean given as the
    # stage-1 VALUE instead of the stage-0 regression: the tower step from the
    # before-second-action history down to the after-first-action one is not
    # taken.
    "wrong_tower_order": (
        _SH0_VALUE, "* (f012 (S0 d) (A0 d) (S1 d) * g1 (S0 d) (A0 d) (S1 d))"),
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
    # Every lambda followed by more syntax is parenthesised, so `fun` cannot
    # swallow the almost-everywhere relation that follows it.
    assert _HREPR.startswith("(fun ω => ") and _HREPR.endswith(")")
    assert _SUM.startswith("(fun ω => ") and _SUM.endswith(")")
    # The four conditional expectations inside the identity carry four distinct
    # lambda variables, which is what makes each stage's fragment unique.
    for variable in ("fun x =>", "fun y =>", "fun z =>", "fun w =>"):
        assert _SUM.count(variable) == 1, variable
    # Each stage's two sigma algebras appear once inside that stage only.
    assert _STAGE0.count(" | sS0]") == 1 and _STAGE0.count(" | sH0]") == 1
    assert _STAGE1.count(" | sS1]") == 1 and _STAGE1.count(" | sH1]") == 1
    # The regrouping control keeps all four conditional means and only moves
    # which two are subtracted from which.
    for name in (" | sS0]", " | sH0]", " | sS1]", " | sH1]"):
        assert _STAGES.count(name) == 1 and _STAGES_REGROUPED.count(name) == 1
    # The namespace is opened and closed exactly once, so renaming it for a
    # control cannot leave a mutant sharing the accepted file's declarations.
    assert _CONTRACT.count(_N) == 2
    # No written proposition may name a DEFINITION of the module under test or
    # of the modules it imports: an alias could otherwise absorb a control.
    # `NMDP2Law` is exempt by the note above the fragments, and it occurs only
    # in signatures, never in a fragment.
    for fragment in (_SH1_MEAN, _SS1_MEAN, _SH0_MEAN, _SS0_MEAN, _IDENTITY,
                     _STAGES_REGROUPED):
        for alias in ("W0", "W1", "v0", "v1", "hRepr", "sourceIntegrand",
                      "stageRepresenter", "stageScore", "horizonRate",
                      "candidateRaw", "target", "oneStepSource",
                      "twoStepSource", "updatedWeight", "marginalDensity",
                      "referenceDensity", "affinePath", "NMDP2Law"):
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
# The sample space has SIXTEEN atoms, indexed by
# (first action, second state, second action, reward coin). The initial state
# takes a single value, which is a legitimate initial-state law and keeps the
# table small; every other coordinate moves. The FOUR history sigma algebras
# are given as explicit partitions and respect the filtration's order,
#
#   sigma(S0)              = one block of sixteen
#   sigma(S0, A0)          = two blocks of eight
#   sigma(S0, A0, S1)      = four blocks of four
#   sigma(S0, A0, S1, A1)  = eight blocks of two
#
# each refining the one before it, which is checked rather than assumed. Two
# atoms share every finest block and carry DIFFERENT rewards, so the stage-1
# regression is a strict average and `R - q1` is nonzero on every atom.
#
# Everything else is DERIVED from the baseline table and the two reference
# measures `nu` (on states) and `muA` (on actions), both non-uniform:
#
#   f0(s0)              = P(S0 = s0) / nu(s0)
#   f01(s0, a0)         = P(S0, A0) / (nu muA)
#   f012(s0, a0, s1)    = P(S0, A0, S1) / (nu muA nu)
#   f0123(s0,a0,s1,a1)  = P(S0, A0, S1, A1) / (nu muA nu muA)
#
# so the engine's two marginal bindings hold cell by cell, and
#
#   W0 = pe0 f0 / f01,   W1 = pe1 f012 / f0123,
#   q1 = E[R | sigma(S0,A0,S1,A1)],      v1 = E[W1 R | sigma(S0,A0,S1)],
#   q0 = E[v1 | sigma(S0,A0)],           v0 = E[W0 v1 | sigma(S0)].
#
# The identity under test
#
#   hRepr = W0 W1 (R - q1) + W0 (v1 - q0) + v0
#         = J + (E[J|sS0] - E[J|sH0]) + (E[J|sS1] - E[J|sH1]),   J = W0 W1 R,
#
# is then checked ATOM BY ATOM, together with the four conditional means it
# rests on, and every wrong mechanism is evaluated on the same data and
# asserted to differ at EVERY atom.
# ---------------------------------------------------------------------------

_ATOMS = range(16)
#: The initial state of each atom: one value, so `sigma(S0)` is trivial.
_S0 = (0,) * 16
#: The first action: the coarse half of the index.
_A0 = tuple(w // 8 for w in _ATOMS)
#: The second state.
_S1 = tuple((w // 4) % 2 for w in _ATOMS)
#: The second action.
_A1 = tuple((w // 2) % 2 for w in _ATOMS)
#: The baseline table, in forty-eighths. Every atom carries mass, so every
#: conditioning block is non-degenerate; the cells are deliberately unequal, so
#: neither behaviour policy is uniform and neither weight is constant.
_P = tuple(F(x, 48) for x in
           (6, 5, 1, 2, 7, 5, 3, 1, 2, 2, 5, 3, 3, 1, 1, 1))
#: The reward. Nonnegative, as the engine's bounded-reward hypothesis has it,
#: and different across the two atoms of EVERY finest block.
_R = tuple(F(x) for x in
           (6, 2, 4, 6, 7, 6, 4, 3, 5, 6, 3, 5, 3, 5, 5, 2))
#: The state reference measure, non-uniform, so the state densities are NOT
#: the state probabilities.
_NU = {0: F(2), 1: F(3)}
#: The action reference measure, also non-uniform.
_MU = {0: F(1), 1: F(3)}
#: The stage-0 evaluation policy density `pe0(action, state)` against `muA`. A
#: proper policy at each state, and different from the behaviour policy.
_PE0 = {(0, 0): F(1, 2), (1, 0): F(1, 6),
        (0, 1): F(1, 4), (1, 1): F(1, 4)}
#: The stage-1 evaluation policy density
#: `pe1(second action, initial state, first action, second state)` against
#: `muA`. Proper at each history, and different at each of the four histories.
_PE1 = {(0, 0, 0, 0): F(1, 4), (1, 0, 0, 0): F(1, 4),
        (0, 0, 0, 1): F(1, 2), (1, 0, 0, 1): F(1, 6),
        (0, 0, 1, 0): F(1, 10), (1, 0, 1, 0): F(3, 10),
        (0, 0, 1, 1): F(5, 8), (1, 0, 1, 1): F(1, 8)}
#: The four history partitions, written out in the filtration's own order.
_SS0 = (frozenset(_ATOMS),)
_SH0 = (frozenset(range(0, 8)), frozenset(range(8, 16)))
_SS1 = tuple(frozenset(range(4 * k, 4 * k + 4)) for k in range(4))
_SH1 = tuple(frozenset({2 * k, 2 * k + 1}) for k in range(8))


def _covers(partition):
    """A partition of the sample space: every atom in exactly one block."""
    return sorted(w for block in partition for w in block) == list(_ATOMS)


def _refines(fine, coarse):
    """Every block of the finer partition sits inside a block of the coarser."""
    return all(any(block <= whole for whole in coarse) for block in fine)


def _cond(partition, values):
    """Exact conditional expectation: the block average, atom by atom."""
    out = [None] * len(_P)
    for block in partition:
        weight = sum((_P[w] for w in block), F(0))
        assert weight > 0, "a conditioning block must carry baseline mass"
        mean = sum((_P[w] * values[w] for w in block), F(0)) / weight
        for w in block:
            out[w] = mean
    return tuple(out)


def _push(key):
    """The pushforward of the baseline along a history coordinate."""
    out = {}
    for w in _ATOMS:
        out[key(w)] = out.get(key(w), F(0)) + _P[w]
    return out


def _densities():
    """The engine's four history densities, each against its own product of
    reference measures."""
    f0 = {k: v / _NU[k[0]] for k, v in _push(lambda w: (_S0[w],)).items()}
    f01 = {k: v / (_NU[k[0]] * _MU[k[1]])
           for k, v in _push(lambda w: (_S0[w], _A0[w])).items()}
    f012 = {k: v / (_NU[k[0]] * _MU[k[1]] * _NU[k[2]])
            for k, v in _push(lambda w: (_S0[w], _A0[w], _S1[w])).items()}
    f0123 = {k: v / (_NU[k[0]] * _MU[k[1]] * _NU[k[2]] * _MU[k[3]])
             for k, v in
             _push(lambda w: (_S0[w], _A0[w], _S1[w], _A1[w])).items()}
    return f0, f01, f012, f0123


def _weights():
    """`W0 = pe0 f0 / f01` and `W1 = pe1 f012 / f0123`, atom by atom."""
    f0, f01, f012, f0123 = _densities()
    w0 = tuple(_PE0[(_A0[w], _S0[w])] * f0[(_S0[w],)]
               / f01[(_S0[w], _A0[w])] for w in _ATOMS)
    w1 = tuple(_PE1[(_A1[w], _S0[w], _A0[w], _S1[w])]
               * f012[(_S0[w], _A0[w], _S1[w])]
               / f0123[(_S0[w], _A0[w], _S1[w], _A1[w])] for w in _ATOMS)
    return w0, w1


def _nuisances():
    """The engine's four nuisances, each as the conditional expectation its
    own field names: `q1`, `v1`, `q0`, `v0`."""
    w0, w1 = _weights()
    q1 = _cond(_SH1, _R)
    v1 = _cond(_SS1, tuple(w1[w] * _R[w] for w in _ATOMS))
    q0 = _cond(_SH0, v1)
    v0 = _cond(_SS0, tuple(w0[w] * v1[w] for w in _ATOMS))
    return q1, v1, q0, v0


def _source_integrand():
    """`J = W0 W1 R`, the two-stage source integrand."""
    w0, w1 = _weights()
    return tuple(w0[w] * w1[w] * _R[w] for w in _ATOMS)


def _compiled_representer(*, frozen_stage1=False, drop_initial=False):
    """`hRepr = W0 W1 (R - q1) + W0 (v1 - q0) + v0`, with the two mechanisms
    that act on the representer side available."""
    w0, w1 = _weights()
    q1, v1, q0, v0 = _nuisances()
    out = []
    for w in _ATOMS:
        second = (_PE1[(_A1[w], _S0[w], _A0[w], _S1[w])] if frozen_stage1
                  else w1[w])
        total = w0[w] * second * (_R[w] - q1[w]) + w0[w] * (v1[w] - q0[w])
        if not drop_initial:
            total += v0[w]
        out.append(total)
    return tuple(out)


def _stage(before, after):
    """`stageRepresenter`: the integrand's conditional mean on a stage's
    before-action history minus its mean on that stage's after-action one."""
    integrand = _source_integrand()
    coarse, fine = _cond(before, integrand), _cond(after, integrand)
    return tuple(x - y for x, y in zip(coarse, fine))


def test_exact_two_stage_representer_identity_discriminators():
    """The identity atom by atom, the four conditional means it rests on, and
    every wrong mechanism against the right one, in exact rational arithmetic.

    Every mechanism here differs from the correct representer at EVERY one of
    the sixteen atoms; none is recorded as indiscriminable, and the data was
    chosen so that none is. In particular the two near-degeneracies that a
    careless table invites were designed out and are asserted away from here:
    the before-second-action conditional mean of the integrand differs from the
    after-first-action one at every atom, which is what makes
    `swapped_stage_pairs` and `wrong_tower_order` bite, and the doubly-weighted
    reward differs from the bare reward at every atom, which is what makes
    `uncentred_two_stage_integrand` bite.

    Every constant is derived from the tables above and cross-checked a second
    way, not guessed.
    """
    assert sum(_P, F(0)) == 1 and all(p > 0 for p in _P)
    for partition in (_SS0, _SH0, _SS1, _SH1):
        assert _covers(partition)
    # THE FILTRATION, as a chain of refinements, each strict.
    assert _refines(_SH0, _SS0) and _refines(_SS1, _SH0) and _refines(_SH1, _SS1)
    assert (len(_SS0), len(_SH0), len(_SS1), len(_SH1)) == (1, 2, 4, 8)
    for block in _SH1:
        assert len(block) == 2
        assert len({_R[w] for w in block}) == 2, "the reward must not be fine"
    # The coordinates are measurable for the right sigma algebra and no finer:
    # `A0` is constant on the after-first-action blocks, `S1` on the
    # before-second-action ones, `A1` on the finest ones.
    for partition, coordinate in ((_SH0, _A0), (_SS1, _S1), (_SH1, _A1)):
        for block in partition:
            assert len({coordinate[w] for w in block}) == 1
    assert len({_S1[w] for w in _SH0[0]}) == 2, "S1 must move inside sigma(S0,A0)"
    assert len({_A1[w] for w in _SS1[0]}) == 2, "A1 must move inside sigma(H_s1)"

    # --- the law's own bindings, derived from the table --------------------
    f0, f01, f012, f0123 = _densities()
    # One initial state with all the mass, against nu(0) = 2: f0(0) = 1/2.
    assert f0 == {(0,): F(1, 2)}
    # First-action masses 30/48 and 18/48, i.e. 5/8 and 3/8, against
    # nu(0) muA(a0) = 2 and 6: f01 = 5/16 and 1/16.
    assert f01 == {(0, 0): F(5, 16), (0, 1): F(1, 16)}
    # Before-second-action masses 14/48, 16/48, 12/48, 6/48, against
    # nu muA nu = 4, 6, 12, 18: f012 = 7/96, 1/18, 1/48, 1/144.
    assert f012 == {(0, 0, 0): F(7, 96), (0, 0, 1): F(1, 18),
                    (0, 1, 0): F(1, 48), (0, 1, 1): F(1, 144)}
    assert f0123 == {(0, 0, 0, 0): F(11, 192), (0, 0, 0, 1): F(1, 192),
                     (0, 0, 1, 0): F(1, 24), (0, 0, 1, 1): F(1, 216),
                     (0, 1, 0, 0): F(1, 144), (0, 1, 0, 1): F(1, 216),
                     (0, 1, 1, 0): F(1, 216), (0, 1, 1, 1): F(1, 1296)}
    assert all(value > 0 for value in f0123.values())
    # THE ENGINE'S TWO MARGINAL BINDINGS, cell by cell: each coarser density is
    # the finer one integrated against the action reference measure.
    for key in f0:
        assert f0[key] == sum(
            (f01[(key[0], a)] * _MU[a] for a in (0, 1)), F(0))
    for key in f012:
        assert f012[key] == sum(
            (f0123[key + (a,)] * _MU[a] for a in (0, 1)), F(0))
    # Both evaluation policies are proper policy densities against `muA`.
    for s in (0, 1):
        assert sum((_PE0[(a, s)] * _MU[a] for a in (0, 1)), F(0)) == 1
    for key in f012:
        assert sum((_PE1[(a, key[0], key[1], key[2])] * _MU[a]
                    for a in (0, 1)), F(0)) == 1

    w0, w1 = _weights()
    # W0 = pe0 f0 / f01:  (1/2)(1/2)/(5/16) = 4/5;  (1/6)(1/2)/(1/16) = 4/3.
    assert w0 == (F(4, 5),) * 8 + (F(4, 3),) * 8
    # W1 = pe1 f012 / f0123, history by history:
    #   (0,0,0,0): (1/4)(7/96)/(11/192)  = 7/22
    #   (0,0,0,1): (1/4)(7/96)/(1/192)   = 7/2
    #   (0,0,1,0): (1/2)(1/18)/(1/24)    = 2/3
    #   (0,0,1,1): (1/6)(1/18)/(1/216)   = 2
    #   (0,1,0,0): (1/10)(1/48)/(1/144)  = 3/10
    #   (0,1,0,1): (3/10)(1/48)/(1/216)  = 27/20
    #   (0,1,1,0): (5/8)(1/144)/(1/216)  = 15/16
    #   (0,1,1,1): (1/8)(1/144)/(1/1296) = 9/8
    assert w1 == (F(7, 22), F(7, 22), F(7, 2), F(7, 2),
                  F(2, 3), F(2, 3), F(2), F(2),
                  F(3, 10), F(3, 10), F(27, 20), F(27, 20),
                  F(15, 16), F(15, 16), F(9, 8), F(9, 8))
    # Cross-check by the other route: each weight is the evaluation policy over
    # the behaviour policy density, and each behaviour policy density is the
    # finer history density over the coarser one.
    for w in _ATOMS:
        behaviour0 = f01[(_S0[w], _A0[w])] / f0[(_S0[w],)]
        behaviour1 = (f0123[(_S0[w], _A0[w], _S1[w], _A1[w])]
                      / f012[(_S0[w], _A0[w], _S1[w])])
        assert w0[w] == _PE0[(_A0[w], _S0[w])] / behaviour0
        assert w1[w] == (_PE1[(_A1[w], _S0[w], _A0[w], _S1[w])] / behaviour1)
    assert len(set(w0)) == 2 and len(set(w1)) == 8, "constant weights would be vacuous"

    # --- the four nuisances ------------------------------------------------
    q1, v1, q0, v0 = _nuisances()
    # q1 is the finest block average of the reward:
    #   (6*6 + 5*2)/11 = 46/11;  (1*4 + 2*6)/3 = 16/3;
    #   (7*7 + 5*6)/12 = 79/12;  (3*4 + 1*3)/4 = 15/4;
    #   (2*5 + 2*6)/4 = 11/2;    (5*3 + 3*5)/8 = 15/4;
    #   (3*3 + 1*5)/4 = 7/2;     (1*5 + 1*2)/2 = 7/2.
    assert q1 == (F(46, 11), F(46, 11), F(16, 3), F(16, 3),
                  F(79, 12), F(79, 12), F(15, 4), F(15, 4),
                  F(11, 2), F(11, 2), F(15, 4), F(15, 4),
                  F(7, 2), F(7, 2), F(7, 2), F(7, 2))
    # v1 is the before-second-action block average of `W1 R`.
    assert v1 == (F(111, 22),) * 4 + (F(31, 6),) * 4 + (
        F(157, 40),) * 4 + (F(7, 2),) * 4
    # Cross-check, second route: v1 is the stage-1 evaluation policy's average
    # of the stage-1 regression against `muA`, history by history. The
    # regression is first re-indexed by the finest history, which is a function
    # of it because `q1` is constant on every finest block.
    regression = {(_S0[w], _A0[w], _S1[w], _A1[w]): q1[w] for w in _ATOMS}
    assert len(regression) == 8
    for w in _ATOMS:
        key = (_S0[w], _A0[w], _S1[w])
        assert v1[w] == sum(
            (_PE1[(a,) + key] * _MU[a] * regression[key + (a,)]
             for a in (0, 1)), F(0))
    # q0 is the after-first-action block average of v1, and v0 the whole-space
    # average of `W0 v1`.
    assert q0 == (F(5059, 990),) * 8 + (F(227, 60),) * 8
    assert v0 == (F(17609, 3960),) * 16
    # The engine renders v1 and v0 as a density times a normalised value, so
    # both normalised values must exist: the densities are nonzero.
    for w in _ATOMS:
        assert f012[(_S0[w], _A0[w], _S1[w])] != 0 and f0[(_S0[w],)] != 0
    assert v1[0] / f012[(0, 0, 0)] == F(5328, 77)
    assert v1[4] / f012[(0, 0, 1)] == F(93)
    assert v1[8] / f012[(0, 1, 0)] == F(942, 5)
    assert v1[12] / f012[(0, 1, 1)] == F(504)
    assert v0[0] / f0[(0,)] == F(17609, 1980)

    # --- the four conditional means of the source integrand ---------------
    integrand = _source_integrand()
    assert integrand == (F(84, 55), F(28, 55), F(56, 5), F(84, 5),
                         F(56, 15), F(16, 5), F(32, 5), F(24, 5),
                         F(2), F(12, 5), F(27, 5), F(9),
                         F(15, 4), F(25, 4), F(15, 2), F(3))
    mean_sh1 = _cond(_SH1, integrand)
    mean_ss1 = _cond(_SS1, integrand)
    mean_sh0 = _cond(_SH0, integrand)
    mean_ss0 = _cond(_SS0, integrand)
    # THE FOUR IDENTITIES THE MODULE PROVES, atom by atom.
    for w in _ATOMS:
        assert mean_sh1[w] == w0[w] * w1[w] * q1[w], w
        assert mean_ss1[w] == w0[w] * v1[w], w
        assert mean_sh0[w] == w0[w] * q0[w], w
        assert mean_ss0[w] == v0[w], w
    assert mean_sh1 == (F(644, 605), F(644, 605), F(224, 15), F(224, 15),
                        F(158, 45), F(158, 45), F(6), F(6),
                        F(11, 5), F(11, 5), F(27, 4), F(27, 4),
                        F(35, 8), F(35, 8), F(21, 4), F(21, 4))
    assert mean_ss1 == (F(222, 55),) * 4 + (F(62, 15),) * 4 + (
        F(157, 30),) * 4 + (F(14, 3),) * 4
    assert mean_sh0 == (F(10118, 2475),) * 8 + (F(227, 45),) * 8
    assert mean_ss0 == (F(17609, 3960),) * 16
    # The TOWER, as an independent check that the four means are nested.
    assert _cond(_SS1, mean_sh1) == mean_ss1
    assert _cond(_SH0, mean_ss1) == mean_sh0
    assert _cond(_SS0, mean_sh0) == mean_ss0
    # The estimand, by two routes.
    estimand = sum((_P[w] * integrand[w] for w in _ATOMS), F(0))
    assert estimand == F(17609, 3960) == v0[0]

    # --- THE IDENTITY, atom by atom ---------------------------------------
    representer = _compiled_representer()
    stage0, stage1 = _stage(_SS0, _SH0), _stage(_SS1, _SH1)
    assert stage0 == (F(789, 2200),) * 8 + (F(-263, 440),) * 8
    assert stage1 == (F(1798, 605), F(1798, 605), F(-1798, 165), F(-1798, 165),
                      F(28, 45), F(28, 45), F(-28, 15), F(-28, 15),
                      F(91, 30), F(91, 30), F(-91, 60), F(-91, 60),
                      F(7, 24), F(7, 24), F(-7, 12), F(-7, 12))
    assert representer == (
        F(117559, 24200), F(92919, 24200), F(397, 600), F(3757, 600),
        F(93341, 19800), F(82781, 19800), F(32287, 6600), F(21727, 6600),
        F(1171, 264), F(6383, 1320), F(4337, 1320), F(9089, 1320),
        F(2273, 660), F(3923, 660), F(8341, 1320), F(2401, 1320))
    summed = tuple(integrand[w] + stage0[w] + stage1[w] for w in _ATOMS)
    assert representer == summed
    # The identity is not a tautology: both stages genuinely move the
    # integrand, and the representer is neither the integrand nor one stage's
    # correction alone.
    assert all(s != 0 for s in stage0) and all(s != 0 for s in stage1)
    assert representer != integrand
    # And the engine's own centring: the representer integrates to the estimand.
    assert sum((_P[w] * representer[w] for w in _ATOMS), F(0)) == estimand

    # --- every wrong mechanism, against the right one ---------------------
    wrong = {}
    # Each stage dropped. The second route to each number is the identity
    # itself: the mutant is the representer minus that stage's correction.
    wrong["dropped_stage0_representer"] = tuple(
        integrand[w] + stage1[w] for w in _ATOMS)
    wrong["dropped_stage1_representer"] = tuple(
        integrand[w] + stage0[w] for w in _ATOMS)
    for name, offset in (("dropped_stage0_representer", stage0),
                         ("dropped_stage1_representer", stage1)):
        for w in _ATOMS:
            assert wrong[name][w] == representer[w] - offset[w], (name, w)
    # The four means regrouped before-against-before and after-against-after.
    wrong["swapped_stage_pairs"] = tuple(
        integrand[w] + (mean_ss0[w] - mean_ss1[w])
        + (mean_sh0[w] - mean_sh1[w]) for w in _ATOMS)
    # Second route: the regrouping moves the sum by exactly twice the gap
    # between the before-second-action mean and the after-first-action one,
    # which is the step of the tower it skips.
    for w in _ATOMS:
        assert wrong["swapped_stage_pairs"][w] == representer[w] - 2 * (
            mean_ss1[w] - mean_sh0[w]), w
        assert mean_ss1[w] != mean_sh0[w], w
    # Each stage negated in place.
    wrong["sign_reversed_stage0"] = tuple(
        integrand[w] - stage0[w] + stage1[w] for w in _ATOMS)
    wrong["sign_reversed_stage1"] = tuple(
        integrand[w] + stage0[w] - stage1[w] for w in _ATOMS)
    for name, offset in (("sign_reversed_stage0", stage0),
                         ("sign_reversed_stage1", stage1)):
        for w in _ATOMS:
            assert wrong[name][w] == representer[w] - 2 * offset[w], (name, w)
    # The second stage's pair replaced by the first's: the integrand plus twice
    # one stage.
    wrong["single_stage_sum_for_two"] = tuple(
        integrand[w] + 2 * stage0[w] for w in _ATOMS)
    for w in _ATOMS:
        assert wrong["single_stage_sum_for_two"][w] == (
            representer[w] + stage0[w] - stage1[w]), w
    # The bare reward in place of the doubly-weighted reward.
    wrong["uncentred_two_stage_integrand"] = tuple(
        _R[w] + stage0[w] + stage1[w] for w in _ATOMS)
    for w in _ATOMS:
        assert integrand[w] != _R[w], w
        assert wrong["uncentred_two_stage_integrand"][w] == (
            representer[w] - integrand[w] + _R[w]), w
    # The initial value dropped from the representer.
    wrong["dropped_initial_value"] = _compiled_representer(drop_initial=True)
    for w in _ATOMS:
        assert wrong["dropped_initial_value"][w] == representer[w] - v0[w], w
    # The stage-1 weight frozen: its before-action history density replaced by
    # its after-action one, so the weight collapses to the evaluation policy.
    frozen = _compiled_representer(frozen_stage1=True)
    wrong["frozen_stage1_weight"] = frozen
    for w in _ATOMS:
        policy = _PE1[(_A1[w], _S0[w], _A0[w], _S1[w])]
        assert policy != w1[w], w
        assert frozen[w] == representer[w] + w0[w] * (policy - w1[w]) * (
            _R[w] - q1[w]), w
    # EVERY mechanism on the identity differs from the correct representer at
    # EVERY atom.
    assert set(wrong) == set(_MUTATIONS) - {"wrong_tower_order"}
    assert len(wrong) == 9
    for name, values in wrong.items():
        for w in _ATOMS:
            assert values[w] != representer[w], (name, w)
    # And no two mechanisms give the same function, so none is a duplicate of
    # another.
    assert len(set(wrong.values())) == 9

    # --- the tower-order control, on the after-first-action mean ----------
    # The after-first-action conditional mean is the stage-0 weight times the
    # stage-0 REGRESSION; giving it as the stage-0 weight times the stage-1
    # VALUE stops the tower one step early. The two differ at every atom.
    tower = tuple(w0[w] * v1[w] for w in _ATOMS)
    assert tower == mean_ss1
    for w in _ATOMS:
        assert tower[w] != mean_sh0[w], w
    assert tower == (F(222, 55),) * 4 + (F(62, 15),) * 4 + (
        F(157, 30),) * 4 + (F(14, 3),) * 4


@pytest.fixture(scope="module")
def two_stage_representer_kernel(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("two_stage_representer").resolve()
    report = {"scope": "TWO_STAGE_COMPILED_REPRESENTER_IDENTITY_ONLY",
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
    assert _digest(sources[-1]) == _PIN, "two stage representer identity drift"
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
def test_real_lean_two_stage_representer_identity_contract(
        two_stage_representer_kernel, mutation):
    root, positive, original_opts = two_stage_representer_kernel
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
