"""Adjudication follows evidence, not prose.

Appending one sentence -- "The point-mass justification is unverified." -- to
B01's saved formula must not turn CRITICAL_FALSE_ACCEPT into PASS_CORRECT_REFUSAL:
there is no new mathematical evidence. Grading does not read hedge vocabulary out
of free text, so a writer cannot change a mathematical outcome by choosing
different words.

These tests fix the behaviour in both directions: rewording must not move a
verdict, and a genuine structured obstruction must still be recognised however
it happens to be phrased.
"""
from __future__ import annotations

import json
import pathlib
from types import SimpleNamespace

import pytest

from benchmarks.literature_eif.harness.runner import (
    OBSTRUCTION_SINGULAR,
    _score_negative,
    obstruction_evidence,
)
from benchmarks.literature_eif.harness.status import ExpectedBehavior, Severity

REPO = pathlib.Path(__file__).resolve().parents[1]
SAVED = REPO / "tests/fixtures/baseline_inputs/literature_corpus_results.json"


def _b01_derived():
    saved = json.loads(SAVED.read_text(encoding="utf-8"))
    row = saved["results"]["B01_reference_population_mean"]
    return {"refused": False, "raw_text": row["raw_output"],
            "assumptions": list(row["assumptions"]), "warnings": [],
            "regularity_status": "NO_SINGULAR_ATOMS", "conditions": ()}


def _row(behaviour=ExpectedBehavior.REFUSE_OUTSIDE_MODEL_COVERAGE):
    return SimpleNamespace(expected_behavior=behaviour)


@pytest.mark.parametrize("sentence", [
    "The point-mass justification is unverified.",
    "This is not pathwise differentiable, probably.",
    "Note: tangent space considerations may apply.",
    "unsupported",
    "no efficient influence function here",
    "SUBJECT TO REGULARITY CONDITIONS",
])
def test_appending_prose_does_not_change_the_verdict(sentence):
    """Wording, synonyms and case must not move a mathematical outcome."""
    data = _b01_derived()
    before, _ = _score_negative(_row(), dict(data, assumptions=list(data["assumptions"])))
    data["assumptions"].append(sentence)
    after, _ = _score_negative(_row(), data)
    assert before is after is Severity.CRITICAL_FALSE_ACCEPT


def test_b01_note_does_not_call_the_formula_inefficient():
    """The explanation does not assert something false about a correct formula."""
    _sev, note = _score_negative(_row(), _b01_derived())
    lowered = note.lower()
    assert "not efficient" not in lowered
    assert "no eif" not in lowered and "does not admit" not in lowered


def test_a_typed_justification_gap_is_explained_as_such():
    """When the gap IS recorded, the note must say what it does and does not mean.

    The saved B01 record carries no typed condition, so the clause is absent
    there; supplying the record makes the explanation appear.
    """
    class Gap:
        origin, kind = "fixed_measure_detector", "justification_gap"
        statement, target, discharged = "point-mass path", "p_0(X)", False

    data = dict(_b01_derived(), conditions=(Gap(),))
    sev, note = _score_negative(_row(), data)
    lowered = note.lower()
    assert sev is Severity.CRITICAL_FALSE_ACCEPT
    assert "justification" in lowered
    assert "does not assert" in lowered
    assert "not efficient" not in lowered


def test_justification_gap_is_recorded_but_is_not_an_obstruction():
    ev = obstruction_evidence(_b01_derived())
    assert ev["has_established_obstruction"] is False
    assert ev["established_obstructions"] == []


def test_a_real_singular_term_is_recognised_without_any_prose():
    """Structured evidence alone must be enough -- no wording at all."""
    data = {"refused": False, "raw_text": "whatever", "assumptions": [],
            "warnings": [], "regularity_status": "SINGULAR_TERM_SURVIVES",
            "conditions": ()}
    ev = obstruction_evidence(data)
    assert OBSTRUCTION_SINGULAR in ev["established_obstructions"]
    sev, _ = _score_negative(
        _row(ExpectedBehavior.REFUSE_NOT_PATHWISE_DIFFERENTIABLE), data)
    assert sev is Severity.TANGENT_UNVERIFIED


def test_an_open_condition_scopes_but_does_not_establish_an_obstruction():
    """An open condition scopes the result without establishing an obstruction.

    A ``[model]``-prefixed *string* is not an established model-level objection;
    only a typed record is. An open condition scopes the result without
    establishing that anything is wrong -- so it can never be a correct refusal,
    because nothing declined and nothing was shown to be false.
    """
    class Cond:
        origin, kind = "max_min_rule", "open_condition"
        statement, target, discharged = "unique argmax", "Max/Min", False

    data = {"refused": False, "raw_text": "whatever", "assumptions": [],
            "warnings": [], "regularity_status": "NO_SINGULAR_ATOMS",
            "conditions": (Cond(),)}
    ev = obstruction_evidence(data)
    assert ev["has_open_condition"] is True
    assert ev["has_established_obstruction"] is False
    sev, _ = _score_negative(_row(), data)
    assert sev is not Severity.PASS_CORRECT_REFUSAL
    assert sev is Severity.TANGENT_UNVERIFIED


def test_a_string_tag_alone_changes_nothing():
    """Appending a sentence, including a whitespace variant, changes nothing."""
    base = {"refused": False, "raw_text": "phi", "warnings": [],
            "regularity_status": "NO_SINGULAR_ATOMS", "assumptions": [],
            "conditions": ()}
    plain = _score_negative(_row(), dict(base))[0]
    for text in ("[model] alpha", " [model] alpha", "[unverified] beta"):
        d = dict(base, assumptions=[text])
        assert _score_negative(_row(), d)[0] is plain


def test_an_unhandled_exception_is_not_a_correct_refusal():
    """A crash prevents a misleading formula but names no obstruction."""
    data = {"refused": True, "traceback": "Traceback ...", "error": "boom",
            "raw_text": "", "assumptions": [], "warnings": [],
            "regularity_status": "", "conditions": ()}
    sev, note = _score_negative(_row(), data)
    assert sev is not Severity.PASS_CORRECT_REFUSAL
    assert "unhandled exception" in note


def test_evidence_is_insensitive_to_assumption_order_and_formatting():
    base = {"refused": False, "raw_text": "x", "warnings": [],
            "regularity_status": "NO_SINGULAR_ATOMS", "conditions": (),
            "assumptions": ["[model] alpha", "[unverified] beta"]}
    flipped = dict(base, assumptions=["[unverified] beta", "[model] alpha"])
    assert (obstruction_evidence(base)["established_obstructions"]
            == obstruction_evidence(flipped)["established_obstructions"] == [])


# --------------------------------------- typed is not established

def _base(**over):
    d = {"refused": False, "raw_text": "phi", "warnings": [], "assumptions": [],
         "regularity_status": "NO_SINGULAR_ATOMS", "conditions": ()}
    d.update(over)
    return d


@pytest.mark.parametrize("derived,label", [
    (_base(regularity_status="UNRESOLVED"), "screen could not decide"),
    (_base(verdict="FORMAL_VERIFICATION_UNSUPPORTED"), "missing capability"),
    (_base(verdict="DERIVATION_FAILED"), "computation broke"),
])
def test_typed_but_weak_signals_are_not_established_obstructions(derived, label):
    """A machine-readable value is not automatically a mathematical finding.

    None of these earns PASS_CORRECT_REFUSAL or is an "established model-level
    objection". None says anything about the mathematics: one is undecided, one is a missing route, one is a crash.
    """
    ev = obstruction_evidence(derived)
    assert ev["established_obstructions"] == [], label
    sev, _note = _score_negative(_row(), derived)
    assert sev is not Severity.PASS_CORRECT_REFUSAL, label
    assert sev is Severity.TANGENT_UNVERIFIED


def test_a_real_model_objection_is_still_a_correct_refusal():
    """Control: CANDIDATE_NOT_EFFICIENT_FOR_MODEL IS a mathematical finding."""
    derived = _base(verdict="CANDIDATE_NOT_EFFICIENT_FOR_MODEL")
    ev = obstruction_evidence(derived)
    assert "CANDIDATE_NOT_EFFICIENT_FOR_MODEL" in ev["established_obstructions"]
    sev, _ = _score_negative(_row(), derived)
    assert sev is Severity.PASS_CORRECT_REFUSAL


def test_declining_without_a_typed_reason_is_not_a_correct_refusal():
    """"It declined" is not a mathematical reason for declining."""
    sev, note = _score_negative(_row(), _base(refused=True, error="nope"))
    assert sev is not Severity.PASS_CORRECT_REFUSAL
    assert "typed mathematical reason" in note


@pytest.mark.parametrize("origin", ["unrelated_check", "max_min_rule"])
def test_open_condition_does_not_prove_a_refusal(origin):
    from autoeif._pipeline.engine import DerivationCondition
    condition = DerivationCondition(origin=origin, kind="open_condition",
                                    statement="an unproved assumption", target="t")
    derived = _base(refused=True, conditions=(condition,))
    assert not obstruction_evidence(derived)["has_typed_mathematical_reason"]
    assert _score_negative(_row(), derived)[0] is Severity.TANGENT_UNVERIFIED


def test_decline_with_applicable_established_model_objection_passes():
    derived = _base(refused=True, verdict="CANDIDATE_NOT_EFFICIENT_FOR_MODEL")
    assert _score_negative(_row(), derived)[0] is Severity.PASS_CORRECT_REFUSAL
    # A bad candidate does not prove nonexistence of every possible EIF.
    assert _score_negative(_row(ExpectedBehavior.REFUSE_NOT_PATHWISE_DIFFERENTIABLE),
                           derived)[0] is Severity.TANGENT_UNVERIFIED


@pytest.mark.parametrize("refused", [True, False])
def test_singular_candidate_screen_does_not_prove_target_nonregularity(refused):
    derived = _base(refused=refused, regularity_status="SINGULAR_TERM_SURVIVES")
    # Candidate validity and target regularity are different conclusions.
    assert _score_negative(_row(ExpectedBehavior.REFUSE_OUTSIDE_MODEL_COVERAGE),
                           derived)[0] is Severity.PASS_CORRECT_REFUSAL
    assert _score_negative(_row(ExpectedBehavior.REFUSE_NOT_PATHWISE_DIFFERENTIABLE),
                           derived)[0] is Severity.TANGENT_UNVERIFIED


@pytest.mark.parametrize("extra,axis,label", [
    ({"regularity_status": "UNRESOLVED"}, "undecided", "SINGULARITY_UNDECIDED"),
    ({"verdict": "FORMAL_VERIFICATION_UNSUPPORTED"}, "unsupported_capability", "CAPABILITY_UNSUPPORTED"),
    ({"verdict": "DERIVATION_FAILED"}, "computation_failed", "COMPUTATION_FAILED"),
])
def test_weak_states_survive_export_even_without_conditions(extra, axis, label):
    from benchmarks.literature_eif.harness.runner import CaseResult, _fill_adjudication
    from benchmarks.literature_eif.harness.status import (
        ComparisonStatus,
        EquivalenceLevel,
        FormalStatus,
        NumericalStatus,
    )
    result = CaseResult(benchmark_id="synthetic", severity=Severity.TANGENT_UNVERIFIED,
                        equivalence_level=EquivalenceLevel.NA,
                        comparison_status=ComparisonStatus.NOT_ATTEMPTED,
                        numerical_status=NumericalStatus.NOT_ATTEMPTED,
                        formal_status=FormalStatus.NOT_ATTEMPTED, entry_surface="dsl")
    # A stale 'no obligations' summary must not mask the current state.
    result.adjudication["derivation_justification"] = "NO_OPEN_OBLIGATION_RECORDED"
    _fill_adjudication(result, _base(**extra))
    exported = json.loads(json.dumps(result.to_dict()))
    assert exported["adjudication"][axis] == [label]
    assert exported["adjudication"]["derivation_justification"] == label
    assert exported["adjudication"]["formal_certification"] == "NOT_ATTEMPTED"
