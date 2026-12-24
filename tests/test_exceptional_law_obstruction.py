"""the B05/B06 exceptional-law obstruction, bound to target and model.

AutoEIF's derivation still returns the derivative at laws
with a unique optimum, scoped by its open ``max_min_rule`` condition; a
SEPARATE axis (``autoeif.exceptional_law``) states, about the TARGET in the
DSL's unrestricted model, that at an exhibited law the one-sided derivatives
violate linearity, so no gradient exists there. These tests pin the exact
witness values, the two controls (a tie is not by itself a theorem), the
binding to the lowered target, what is NOT recognised, and that the harness
reads the statement only for the label it answers.
"""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest
import sympy as sp

import autoeif
from autoeif import RV, E, Estimand, Nuisance
from autoeif.exceptional_law import (
    EXPECTED_EXTREMUM_OF_ARM_REGRESSIONS,
    EXTREMUM_OF_TWO_ARM_MEANS,
    OBSTRUCTION_KIND,
    UNIQUE_ARGMAX,
    _alpha_sha,
    assess,
    one_sided,
    recognise,
)
from autoeif.symbols import reset_registry


@pytest.fixture(autouse=True)
def clean_registry():
    reset_registry()
    yield
    reset_registry()


def _case(cid):
    mod = __import__(f"benchmarks.literature_eif.specs.{cid}", fromlist=["CASE"])
    return mod.CASE.build().estimand


def _b06():
    return _case("B06_max_of_two_means_exceptional")


def _b05():
    return _case("B05_optimal_rule_value_exceptional")


def _arms(*, outcome_continuous=True, covariate=False, cov_continuous=True):
    R = RV("R", continuous=False)
    Y = RV("Y", continuous=outcome_continuous)
    if covariate:
        X = RV("X", continuous=cov_continuous)
        m1 = Nuisance("m1", E(Y | (sp.Eq(R.symbol(), 1), X.symbol())))
        m0 = Nuisance("m0", E(Y | (sp.Eq(R.symbol(), 0), X.symbol())))
        return R, Y, X, m1, m0
    m1 = Nuisance("m1", E(Y | sp.Eq(R.symbol(), 1)))
    m0 = Nuisance("m0", E(Y | sp.Eq(R.symbol(), 0)))
    return R, Y, None, m1, m0


# ---------------------------------------------------------------------------
# the statement on the two manifest cases
# ---------------------------------------------------------------------------
def test_b06_statement_is_established_with_exact_witness_values():
    res = autoeif.derive(_b06())
    ob = res.target_obstruction
    assert ob is not None and ob.established and ob.kind == OBSTRUCTION_KIND
    assert ob.shape.shape == EXTREMUM_OF_TWO_ARM_MEANS and ob.shape.covariate is None
    w = ob.witness
    # Tie at mean 1; the tilted arm is U[0, 2] (variance 1/3): Psi(P_t) =
    # max(1 + t/3, 1), so D+(s) = 1/3 and D+(-s) = 0 -- not linear.
    assert (w["tie_probability"], w["tilted_arm_variance"]) == ("1", "1/3")
    assert (w["D_plus_s"], w["D_plus_minus_s"], w["linearity_defect"]) == ("1/3", "0", "1/3")
    assert ob.certified is False
    assert "not a Lean certificate" in ob.to_dict()["method"]


def test_b05_statement_is_established_with_exact_witness_values():
    res = autoeif.derive(_b05())
    ob = res.target_obstruction
    assert ob is not None and ob.established
    assert ob.shape.shape == EXPECTED_EXTREMUM_OF_ARM_REGRESSIONS
    assert ob.shape.covariate == "X" and ob.shape.covariate_continuous is True
    w = ob.witness
    # The tie holds on X in [0, 1/2) (mass 1/2), so D+(s) = 1/2 · 1/3.
    assert (w["tie_probability"], w["D_plus_s"], w["D_plus_minus_s"]) == ("1/2", "1/6", "0")
    # A continuous outcome's witness has a Lebesgue density in every arm.
    for cell in w["law"]:
        for arm in cell["arms"]:
            assert all(piece.startswith("U[") for piece in arm["outcome_law"])


@pytest.mark.parametrize("build", [_b05, _b06])
def test_the_controls_are_regular(build):
    """A tie is not by itself a theorem: a unique optimum and a degenerate tie
    give a two-sided derivative along the very same path family."""
    ob = autoeif.derive(build()).target_obstruction
    unique, degenerate = ob.controls["unique_optimum"], ob.controls["degenerate_tie"]
    assert unique["linearity_defect"] == "0" and unique["in_declared_model"] is True
    assert degenerate["linearity_defect"] == "0"
    # A degenerate outcome has an atom, which a declared-continuous Y excludes;
    # the control is shown, and labelled outside the model, not hidden.
    assert degenerate["in_declared_model"] is False


def test_a_discrete_outcome_puts_the_degenerate_tie_inside_the_model():
    _R, _Y, _X, m1, m0 = _arms(outcome_continuous=False)
    ob = assess(Estimand(sp.Max(m1(), m0())))
    assert ob is not None and ob.established
    assert ob.controls["degenerate_tie"]["in_declared_model"] is True
    for arm in ob.witness["law"][0]["arms"]:
        assert all(piece.startswith("point ") for piece in arm["outcome_law"])


@pytest.mark.parametrize("build", [_b05, _b06])
def test_the_statement_is_bound_to_the_differentiated_lowering(build):
    res = autoeif.derive(build())
    assert res.target_obstruction.shape.target_sha256 == _alpha_sha(res.lowered)


@pytest.mark.parametrize("build", [_b05, _b06])
def test_the_statement_never_reads_the_candidate(build):
    est = build()
    via_derive = autoeif.derive(est).target_obstruction.to_dict()
    direct = assess(est).to_dict()          # no derivation at all
    assert via_derive == direct


@pytest.mark.parametrize("build", [_b05, _b06])
def test_the_existing_claim_axes_are_untouched(build):
    res = autoeif.derive(build())
    assert res.eif_claim == res.CONDITIONAL
    assert res.is_efficient_influence_function is None
    joined = " ".join(res.assumptions).lower()
    for overclaim in ("no eif exists", "does not admit",
                      "is not pathwise differentiable at every",
                      "never pathwise differentiable"):
        assert overclaim not in joined
    assert "[nonregular target]" in res.to_latex()


# ---------------------------------------------------------------------------
# variants: what is, and is not, recognised
# ---------------------------------------------------------------------------
def test_min_and_a_negative_multiple_are_recognised_with_their_own_signs():
    _R, _Y, _X, m1, m0 = _arms()
    ob_min = assess(Estimand(sp.Min(m1(), m0())))
    assert ob_min.established and ob_min.witness["linearity_defect"] != "0"
    ob_neg = assess(Estimand(-3 * sp.Max(m1(), m0())))
    assert ob_neg.established and ob_neg.shape.scale == Fraction(-3)
    assert ob_neg.witness["D_plus_s"] == "-1" and ob_neg.witness["D_plus_minus_s"] == "0"


def test_declared_uniqueness_excludes_the_witness():
    _R, _Y, _X, m1, m0 = _arms()
    assert assess(Estimand(sp.Max(m1(), m0())),
                  declared_hypotheses=(UNIQUE_ARGMAX,)) is None


def test_unrecognised_targets_get_no_statement():
    R, Y, _X, m1, m0 = _arms()
    W = RV("W", continuous=True)
    m_w = Nuisance("mW", E(W | sp.Eq(R.symbol(), 1)))
    for expr in (sp.Max(m1(), sp.Integer(0)),          # one operand is not an arm mean
                 sp.Max(m1(), m_w()),                  # two different outcomes
                 sp.Max(m1(), m1()),                   # one arm twice
                 m1() + m0()):                         # no selector at all
        assert recognise(Estimand(expr)) is None, expr


def test_a_continuous_treatment_is_not_an_arm_index():
    A = RV("A", continuous=True)
    Y = RV("Y", continuous=True)
    m1 = Nuisance("m1", E(Y | sp.Eq(A.symbol(), 1)))
    m0 = Nuisance("m0", E(Y | sp.Eq(A.symbol(), 0)))
    assert recognise(Estimand(sp.Max(m1(), m0()))) is None


def test_the_covariate_must_be_the_one_both_regressions_condition_on():
    R = RV("R", continuous=False)
    Y = RV("Y", continuous=True)
    X = RV("X", continuous=True)
    m1 = Nuisance("m1", E(Y | sp.Eq(R.symbol(), 1)))        # no covariate
    m0 = Nuisance("m0", E(Y | (sp.Eq(R.symbol(), 0), X.symbol())))
    assert recognise(Estimand(E(sp.Max(m1(), m0(X.symbol())), over=[X]))) is None


def test_extra_registered_coordinates_withhold_the_statement():
    """The observation is the registry; a witness on (R, Y) is not a law of a
    model that also observes W. Conservative: no statement."""
    _R, _Y, _X, m1, m0 = _arms()
    RV("W", continuous=True)
    assert recognise(Estimand(sp.Max(m1(), m0()))) is None


# ---------------------------------------------------------------------------
# the exact one-sided reading
# ---------------------------------------------------------------------------
def test_one_sided_reading_on_known_kinks():
    from autoeif.exceptional_law import T

    assert one_sided(sp.Max(1 + T, sp.Integer(1))) == (1, 0)
    assert one_sided(sp.Min(1 + T, 1 - T)) == (-1, 1)
    assert one_sided(-2 * sp.Max(T, 2 * T)) == (-4, -2)
    assert one_sided(sp.Max(2 + T, sp.Integer(1))) == (1, 1)       # no tie: smooth


# ---------------------------------------------------------------------------
# scoring: statement-bound, and not interchangeable with the non-regularity and projection kinds
# ---------------------------------------------------------------------------
def _row(label):
    from benchmarks.literature_eif.harness.status import ExpectedBehavior

    return SimpleNamespace(expected_behavior=ExpectedBehavior(label))


def _cond(origin="max_min_rule"):
    return SimpleNamespace(origin=origin, kind="open_condition", discharged=False,
                           target_expression=None, target="")


def _derived(**target):
    rec = {"kind": OBSTRUCTION_KIND, "established": True,
           "bound_to_run_target": True, "certified": False}
    rec.update(target)
    return {"refused": False, "conditions": (_cond(),), "target_obstruction": rec,
            "regularity_status": "NO_SINGULAR_ATOMS"}


def _score(label, derived):
    from benchmarks.literature_eif.harness.runner import _score_negative
    from benchmarks.literature_eif.harness.status import EntrySurface

    return _score_negative(_row(label), derived, EntrySurface.DSL)[0].value


def test_the_statement_passes_a_nonregularity_refusal():
    assert _score("REFUSE_NOT_PATHWISE_DIFFERENTIABLE", _derived()) == "PASS_CORRECT_REFUSAL"


def test_the_statement_does_not_pass_an_outside_coverage_refusal():
    assert _score("REFUSE_OUTSIDE_MODEL_COVERAGE", _derived()) != "PASS_CORRECT_REFUSAL"


@pytest.mark.parametrize("bad", [{"established": False}, {"bound_to_run_target": False},
                                 {"certified": True}, {"kind": "SOMETHING_ELSE"}])
def test_an_unestablished_unbound_or_mislabelled_statement_does_not_pass(bad):
    assert _score("REFUSE_NOT_PATHWISE_DIFFERENTIABLE", _derived(**bad)) != "PASS_CORRECT_REFUSAL"


def test_a_formula_not_scoped_by_the_excluding_condition_does_not_pass():
    d = _derived()
    d["conditions"] = (_cond("extremum_domain"),)
    assert _score("REFUSE_NOT_PATHWISE_DIFFERENTIABLE", d) != "PASS_CORRECT_REFUSAL"


@pytest.mark.parametrize("cid", ["B05_optimal_rule_value_exceptional",
                                 "B06_max_of_two_means_exceptional"])
def test_the_manifest_case_is_a_correct_refusal_through_the_real_harness(cid):
    """Expected label unchanged (REFUSE_NOT_PATHWISE_DIFFERENTIABLE)."""
    from benchmarks.literature_eif.harness.paths import MANIFEST, REPO_ROOT
    from benchmarks.literature_eif.harness.runner import run_case
    from benchmarks.literature_eif.harness.schema import Manifest

    row = Manifest.load(Path(MANIFEST)).by_id(cid)
    assert row.expected_behavior.value == "REFUSE_NOT_PATHWISE_DIFFERENTIABLE"
    result = run_case(row, REPO_ROOT, with_profile=False)
    assert result.severity.value == "PASS_CORRECT_REFUSAL", result.notes
    rec = result.adjudication["target_obstruction"]
    assert rec["kind"] == OBSTRUCTION_KIND and rec["bound_to_run_target"] is True
    assert not result.traceback
