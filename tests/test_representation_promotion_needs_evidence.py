"""Prose is not proof: a sentence must not promote a failed comparison.

Equivalence level C means "equal after an explicitly **proved** change of
representation". The literature runner must not grant it to a case merely
because ``SymbolicPlan.representation_change`` is a non-empty string -- that is,
because a human wrote a sentence describing the change. Nothing checks the
sentence, and the field's own docstring says the text is printed "so a reader
can check the derivation rather than trust it". A note intended for a human
reader is not a machine acceptance criterion, and a FAILED symbolic comparison
must not come back as PASS_EQUIVALENT_FORM.

The promotion must be earned by a witness the runner re-derives itself,
AND by the witness's own replayed equality with the original reference. A
witness checked only against the candidate is unbound: one copied from a wrong
candidate agrees with it perfectly. These tests pin that contract from both
sides: a witness bound at both ends promotes, and prose alone, a non-matching
witness, an unbound witness, and numerical-only evidence do not.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import sympy as sp  # noqa: E402

from benchmarks.literature_eif.harness import compare as cmp_mod  # noqa: E402
from benchmarks.literature_eif.harness.case import SymbolicPlan  # noqa: E402
from benchmarks.literature_eif.harness.runner import (  # noqa: E402
    representation_witness_evidence,
    score_representation_promotion,
)
from benchmarks.literature_eif.harness.status import (  # noqa: E402
    ComparisonStatus,
    EquivalenceLevel,
    Severity,
)


class FakeComparison:
    """Only the two fields the decision reads."""

    def __init__(self, level, status=ComparisonStatus.EXACT_REFERENCE_FORM):
        self.level = level
        self.status = status


PROSE = "martingale <-> hazard rewriting of the score"


# ------------------------------------------------------- prose alone: refused

def test_prose_alone_does_not_promote_a_failed_comparison():
    """A sentence alone is not enough to earn the promotion."""
    promotion, note = score_representation_promotion(PROSE, None)
    assert promotion is None
    assert "DESCRIBED but not proved" in note
    assert "representation_witness" in note


def test_the_refusal_quotes_the_prose_so_it_is_not_lost():
    _, note = score_representation_promotion(PROSE, None)
    assert PROSE in note


def test_no_prose_and_no_witness_is_silent():
    promotion, note = score_representation_promotion("", None)
    assert promotion is None
    assert note == ""


# -------------------------------------------------- witness that establishes

@pytest.mark.parametrize("level", [EquivalenceLevel.A, EquivalenceLevel.B])
def test_a_witness_the_runner_rechecked_earns_level_c(level):
    promotion, note = score_representation_promotion(
        PROSE, FakeComparison(level), FakeComparison(level))
    assert promotion is not None
    sev, lvl, msg = promotion
    assert sev is Severity.PASS_EQUIVALENT_FORM
    assert lvl is EquivalenceLevel.C
    assert "re-checked itself" in msg
    assert note == ""


def test_a_witness_promotes_even_without_prose():
    """The evidence is the witness; the sentence is decoration."""
    promotion, _ = score_representation_promotion(
        "", FakeComparison(EquivalenceLevel.A), FakeComparison(EquivalenceLevel.A))
    assert promotion is not None
    assert promotion[1] is EquivalenceLevel.C


# ---------------------------------------------- witness that does NOT settle

@pytest.mark.parametrize("level", [EquivalenceLevel.C, EquivalenceLevel.D,
                                   EquivalenceLevel.E, EquivalenceLevel.NA])
def test_a_witness_that_does_not_reach_a_symbolic_level_does_not_promote(level):
    """Notably level D: numerical agreement is never promoted to A, B or C,
    so a witness that only agrees numerically cannot manufacture level C."""
    promotion, note = score_representation_promotion(
        PROSE, FakeComparison(level, ComparisonStatus.INCORRECT))
    assert promotion is None
    assert "NOT established" in note
    assert "No promotion" in note


def test_a_failed_witness_is_reported_with_its_actual_outcome():
    """A reader must be able to see what the witness actually scored."""
    _, note = score_representation_promotion(
        PROSE, FakeComparison(EquivalenceLevel.E, ComparisonStatus.INCORRECT))
    assert ComparisonStatus.INCORRECT.value in note
    assert "level E" in note


def test_a_supplied_witness_overrides_prose_rather_than_adding_to_it():
    """Supplying both must not let the prose rescue a witness that failed."""
    promotion, note = score_representation_promotion(
        PROSE, FakeComparison(EquivalenceLevel.E, ComparisonStatus.INCORRECT))
    assert promotion is None
    assert "DESCRIBED but not proved" not in note


# ------------------------------------- witness not bound to the reference

def test_a_witness_without_a_reference_link_does_not_promote():
    """Agreeing with the candidate says nothing about the reference."""
    promotion, note = score_representation_promotion(
        PROSE, FakeComparison(EquivalenceLevel.A), None)
    assert promotion is None
    assert "ORIGINAL reference was not checked" in note


@pytest.mark.parametrize("level", [EquivalenceLevel.C, EquivalenceLevel.D,
                                   EquivalenceLevel.E, EquivalenceLevel.NA])
def test_a_witness_whose_reference_link_fails_does_not_promote(level):
    promotion, note = score_representation_promotion(
        PROSE, FakeComparison(EquivalenceLevel.A),
        FakeComparison(level, ComparisonStatus.INCORRECT))
    assert promotion is None
    assert ComparisonStatus.INCORRECT.value in note
    assert f"level {level.value}" in note


Y, PSI = sp.symbols("Y Psi")


def _plan(reference, witness):
    return SymbolicPlan(reference=reference, representation_witness=witness,
                        psi_symbol=PSI)


def test_a_witness_copied_from_a_wrong_candidate_cannot_earn_level_c():
    """Adversarial control, with the real comparator and real expressions.

    The candidate is wrong (twice the correct influence function). A witness
    that simply copies it matches it exactly, so a one-link rule would
    promote it. The reference link must fail and block the promotion."""
    reference = Y - PSI
    wrong = 2 * Y - PSI
    plan = _plan(reference, wrong)
    identities = list(cmp_mod.GENERIC_IDENTITIES)
    witness_cmp, link_cmp = representation_witness_evidence(wrong, plan, identities)
    assert witness_cmp.level in (EquivalenceLevel.A, EquivalenceLevel.B)
    assert link_cmp.level not in (EquivalenceLevel.A, EquivalenceLevel.B)
    promotion, note = score_representation_promotion(PROSE, witness_cmp, link_cmp)
    assert promotion is None
    assert "ORIGINAL reference" in note


def test_a_witness_bound_at_both_ends_promotes_with_real_comparisons():
    """Positive control for the same path, so the refusal above is not the
    comparator failing on everything."""
    reference = Y - PSI
    witness = -(PSI - Y)
    candidate = Y - PSI
    plan = _plan(reference, witness)
    identities = list(cmp_mod.GENERIC_IDENTITIES)
    witness_cmp, link_cmp = representation_witness_evidence(candidate, plan, identities)
    promotion, _ = score_representation_promotion("", witness_cmp, link_cmp)
    assert promotion is not None
    assert promotion[1] is EquivalenceLevel.C


def test_no_witness_means_no_evidence_is_computed():
    assert representation_witness_evidence(Y - PSI, _plan(Y - PSI, None), []) == (None, None)
