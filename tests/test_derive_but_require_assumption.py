"""B01's expectation, exercised through real `run_case`.

The expectation is a derivation that requires an assumption, not a refusal. The
corpus asks of this row whether the formula matches the independent reference
and whether the open justification is recorded. Luedtke, Carone and van der Laan's
point is that the point-mass *justification* fails for this functional — not
that the candidate is wrong, and the candidate is in fact the published phi*_F.

The route is generic: it keys on `ExpectedBehavior.DERIVE_BUT_REQUIRE_ASSUMPTION`
and any case may declare it. Passing requires **both** halves — the formula must
match *and* the required assumption must be recorded in typed form — so an
enum-only change routing straight to an unconditional pass would not satisfy
these tests.
"""
from __future__ import annotations

import pytest
import sympy as sp

from benchmarks.literature_eif.harness.paths import MANIFEST, REPO_ROOT
from benchmarks.literature_eif.harness.runner import run_case
from benchmarks.literature_eif.harness.schema import Manifest
from benchmarks.literature_eif.harness.status import ComparisonStatus, ExpectedBehavior, Severity


@pytest.fixture(scope="module")
def b01_row():
    return Manifest.load(MANIFEST).by_id("B01_reference_population_mean")


@pytest.fixture(scope="module")
def b01_result(b01_row):
    return run_case(b01_row, REPO_ROOT)


def test_the_expectation_is_to_derive_but_require_the_assumption(b01_row):
    assert b01_row.expected_behavior is ExpectedBehavior.DERIVE_BUT_REQUIRE_ASSUMPTION
    assert not b01_row.is_negative


def test_formula_matches_the_published_reference(b01_result):
    """The formula is the published phi*_F; the question asked of it is the assumption."""
    assert b01_result.comparison_status is ComparisonStatus.EXACT_REFERENCE_FORM
    assert b01_result.adjudication["formula_agreement"] == "EXACT_REFERENCE_FORM"


def test_the_justification_gap_is_not_erased_by_a_green_formula(b01_result):
    """A matching formula must not wipe out the typed open justification."""
    assert b01_result.adjudication["derivation_justification"] == "JUSTIFICATION_GAP_RECORDED"


def test_passing_does_not_imply_numerical_or_formal_evidence(b01_result):
    """Separate axes stay separate; nothing here is certified."""
    assert b01_result.adjudication["numerical_evidence"] == "NOT_ATTEMPTED"
    assert b01_result.adjudication["formal_certification"] == "NOT_ATTEMPTED"


def test_the_note_claims_neither_refusal_nor_inefficiency(b01_result):
    note = " ".join(b01_result.notes).lower()
    assert "not a refusal" in note
    assert "not formal certification" in note
    assert "inefficient" in note        # as a denial, checked below
    assert "not a claim that the formula is" in note or "not a claim" in note


def test_a_match_without_the_stated_assumption_is_a_false_accept():
    """The half that makes this more than an enum edit.

    Same comparison result, same expectation; only the typed assumption record
    is removed. A correct formula offered with no stated condition is exactly
    the silent acceptance this class exists to catch.
    """
    from benchmarks.literature_eif.harness.runner import _apply_assumption_requirement

    class _Result:
        comparison_status = ComparisonStatus.EXACT_REFERENCE_FORM

    derived_without = {"conditions": (), "regularity_status": "NO_SINGULAR_ATOMS",
                       "assumptions": [], "refused": False}
    sev, level, note = _apply_assumption_requirement(
        None, _Result(), derived_without,
        Severity.PASS_REFERENCE_MATCH, "A", "symbolic equality")
    assert sev is Severity.CRITICAL_FALSE_ACCEPT
    assert "not recorded" in note


def test_the_route_is_generic_and_not_keyed_on_a_benchmark_id():
    """No case identifier may appear in the scorer."""
    import inspect

    from benchmarks.literature_eif.harness import runner

    src = inspect.getsource(runner._apply_assumption_requirement)
    for token in ("B01", "B05", "E05", "E07", "reference_population"):
        assert token not in src


# ------------------------------- the requirement must be APPLICABLE

class _Cond:
    """A typed condition record, shaped like `DerivationCondition`."""

    def __init__(self, origin, kind, discharged=False):
        self.origin, self.kind, self.discharged = origin, kind, discharged
        self.statement, self.target = "s", "t"
        self.target_expression = sp.Function("p_0")(sp.Symbol("X", real=True))


def _row_with_requirement():
    return Manifest.load(MANIFEST).by_id("B01_reference_population_mean")


class _Matched:
    comparison_status = ComparisonStatus.EXACT_REFERENCE_FORM


@pytest.mark.parametrize("cond,why", [
    (_Cond("unrelated_check", "open_condition"), "wrong origin"),
    (_Cond("unrelated_check", "justification_gap"), "wrong origin"),
    (_Cond("fixed_measure_detector", "justification_gap"), "origin not produced by the derivation"),
    (_Cond("fixed_measure_provenance", "open_condition"), "wrong kind"),
])
def test_an_unrelated_condition_does_not_satisfy_the_requirement(cond, why):
    """The requirement names WHICH record it needs, not "some record".

    `_apply_assumption_requirement` reads its `row`: an open condition of another
    origin or kind does not satisfy the requirement.
    """
    from benchmarks.literature_eif.harness.runner import _apply_assumption_requirement

    derived = {"conditions": (cond,), "regularity_status": "NO_SINGULAR_ATOMS",
               "assumptions": [], "refused": False}
    sev, _level, note = _apply_assumption_requirement(
        _row_with_requirement(), _Matched(), derived,
        Severity.PASS_REFERENCE_MATCH, "A", "symbolic equality")
    assert sev is Severity.CRITICAL_FALSE_ACCEPT, why
    assert "fixed_reference_measure" in note


def test_the_declared_requirement_is_satisfied_by_the_matching_record():
    from benchmarks.literature_eif.harness.runner import _apply_assumption_requirement

    # The producer uses declared Fixed provenance, not a shape detector.
    # Origin, kind, structural subject and open/discharged state still matter.
    derived = {"conditions": (_Cond("fixed_measure_provenance", "justification_gap"),),
               "regularity_status": "NO_SINGULAR_ATOMS",
               "assumptions": [], "refused": False}
    sev, _level, note = _apply_assumption_requirement(
        _row_with_requirement(), _Matched(), derived,
        Severity.PASS_REFERENCE_MATCH, "A", "symbolic equality")
    assert sev is Severity.PASS_REFERENCE_MATCH
    assert "fixed_reference_measure" in note


def test_a_discharged_record_is_not_an_open_assumption():
    """Discharged evidence is preserved as discharged, never relabelled open."""
    from benchmarks.literature_eif.harness.runner import _apply_assumption_requirement

    derived = {"conditions": (_Cond("fixed_measure_provenance", "justification_gap",
                                    discharged=True),),
               "regularity_status": "NO_SINGULAR_ATOMS",
               "assumptions": [], "refused": False}
    sev, _level, note = _apply_assumption_requirement(
        _row_with_requirement(), _Matched(), derived,
        Severity.PASS_REFERENCE_MATCH, "A", "symbolic equality")
    assert sev is Severity.CRITICAL_FALSE_ACCEPT
    assert "DISCHARGED" in note


def test_the_manifest_declares_which_assumption_b01_requires(b01_row):
    specs = b01_row.required_assumptions
    assert specs and specs[0]["id"] == "fixed_reference_measure"
    assert specs[0]["origin"] == "fixed_measure_provenance"
    assert specs[0]["kind"] == "justification_gap"
    assert specs[0]["target_srepr"] == sp.srepr(
        sp.Function("p_0")(sp.Symbol("X", real=True)))


# Exercise the real input/derivation/comparison route, mutating only the
# structured evidence after derive. The raw candidate/reference stay identical.
@pytest.mark.parametrize("mutation,expected", [
    ("valid", Severity.PASS_REFERENCE_MATCH),
    ("absent", Severity.CRITICAL_FALSE_ACCEPT),
    ("wrong_origin", Severity.CRITICAL_FALSE_ACCEPT),
    ("wrong_kind", Severity.CRITICAL_FALSE_ACCEPT),
    ("wrong_target", Severity.CRITICAL_FALSE_ACCEPT),
    ("missing_target", Severity.CRITICAL_FALSE_ACCEPT),
    ("display_only", Severity.PASS_REFERENCE_MATCH),
    ("discharged", Severity.CRITICAL_FALSE_ACCEPT),
])
def test_real_run_case_binds_condition_to_semantic_target(b01_row, monkeypatch,
                                                       mutation, expected):
    from dataclasses import replace

    from autoeif.symbols import reset_registry
    from benchmarks.literature_eif.harness import runner

    reset_registry()
    original = runner._derive
    captured = {}

    def change_evidence(case, root):
        derived = original(case, root)
        captured["raw"] = derived["raw_text"]
        conditions = derived["conditions"]
        assert len(conditions) == 1
        condition = conditions[0]
        assert condition.target_srepr == b01_row.required_assumptions[0]["target_srepr"]
        changes = {
            "wrong_origin": {"origin": "unrelated_check"},
            "wrong_kind": {"kind": "open_condition"},
            "wrong_target": {"target_expression": sp.Function("unrelated_target")(
                sp.Symbol("X", real=True))},
            "missing_target": {"target_expression": None},
            "display_only": {"target": "unrelated display label", "statement": "rewritten statement"},
            "discharged": {"discharged": True},
        }
        derived["conditions"] = (() if mutation == "absent" else
                                 (replace(condition, **changes.get(mutation, {})),))
        return derived

    monkeypatch.setattr(runner, "_derive", change_evidence)
    result = runner.run_case(b01_row, REPO_ROOT, with_profile=False)
    assert result.raw_output == captured["raw"]
    assert result.comparison_status is ComparisonStatus.EXACT_REFERENCE_FORM
    assert result.severity is expected
    assert result.adjudication["formal_certification"] == "NOT_ATTEMPTED"
    if mutation == "display_only":
        assert result.adjudication["justification_gaps"][0]["target"] == "p_0(X)"
    if mutation == "discharged":
        assert result.adjudication["justification_gaps"] == []
        assert result.adjudication["discharged_conditions"]
        assert "not a verified proof" in " ".join(result.notes)


def test_missing_manifest_subject_is_not_a_wildcard(b01_row):
    from benchmarks.literature_eif.harness.schema import ManifestError, _required_assumptions
    spec = dict(b01_row.required_assumptions[0])
    spec.pop("target_srepr")
    with pytest.raises(ManifestError, match="target_srepr"):
        _required_assumptions([spec], b01_row.expected_behavior, "requirements")
