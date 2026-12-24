"""Does the benchmark have teeth?

A benchmark that cannot fail measures nothing. These tests feed the harness
deliberately wrong formulas, uncentred scores, unmapped atoms and unsupported
hedges, and assert that it catches each one. They are the reason a green row
elsewhere in the corpus is worth reading.
"""
from __future__ import annotations

import pathlib
import sys
from fractions import Fraction

import pytest
import sympy as sp

HERE = pathlib.Path(__file__).resolve()
REPO = HERE.parents[3]
for _p in (str(REPO), str(REPO / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmarks.literature_eif.harness import compare as cmp_mod  # noqa: E402
from benchmarks.literature_eif.harness import dgp  # noqa: E402
from benchmarks.literature_eif.harness.schema import BenchmarkRow  # noqa: E402
from benchmarks.literature_eif.harness.status import (  # noqa: E402
    ComparisonStatus,
    EquivalenceLevel,
    ExpectedBehavior,
    NumericalStatus,
    Severity,
)

pytestmark = [pytest.mark.literature_eif, pytest.mark.literature_eif_fast]


# ----------------------------------------------------------------- the oracle


@pytest.fixture
def mean_law():
    return dgp.random_laws(["Y"], {"Y": [0, 1, 2, 3]}, n_laws=1, seed=7)[0]


def test_oracle_accepts_the_correct_influence_function(mean_law):
    def psi(L):
        return L.expect(lambda o: o["Y"])
    def phi(o):
        return o["Y"] - psi(mean_law)
    assert dgp.mean_zero_residual(mean_law, phi) == 0
    report = dgp.von_mises_point_mass(psi, mean_law, phi)
    assert report["converging"]
    assert report["final_error"] == 0.0


@pytest.mark.parametrize("wrong", [
    pytest.param(lambda o, m: o["Y"] - m + Fraction(1, 3), id="offset"),
    pytest.param(lambda o, m: 2 * (o["Y"] - m), id="scaled"),
    pytest.param(lambda o, m: (o["Y"] - m) ** 2 - Fraction(1, 2), id="wrong_shape"),
])
def test_oracle_rejects_a_wrong_influence_function(mean_law, wrong):
    """The error must PLATEAU, not shrink — that is what distinguishes a
    genuinely different derivative from finite-difference truncation."""
    def psi(L):
        return L.expect(lambda o: o["Y"])
    m = psi(mean_law)
    report = dgp.von_mises_point_mass(psi, mean_law, lambda o: wrong(o, m))
    assert not report["converging"], "a wrong EIF was accepted by the oracle"
    errs = [d["max_abs_error"] for d in report["per_step"]]
    assert max(errs) > 1e-9


def test_tilt_refuses_an_uncentred_score(mean_law):
    """An uncentred 'score' perturbs total mass; the path is not a family of
    probability measures and must be refused rather than silently centred."""
    with pytest.raises(ValueError, match="centred"):
        mean_law.tilt(lambda o: Fraction(o["Y"]), Fraction(1, 10))


def test_centred_helper_produces_a_legal_direction(mean_law):
    s = dgp.centred(mean_law, lambda o: Fraction(o["Y"]))
    assert mean_law.expect(s) == 0
    mean_law.tilt(s, Fraction(1, 100))  # must not raise


def test_masses_are_exact(mean_law):
    assert sum(mean_law.masses, Fraction(0)) == Fraction(1)
    assert all(isinstance(m, Fraction) for m in mean_law.masses)


def test_point_mass_off_support_is_refused(mean_law):
    with pytest.raises(ValueError, match="off the declared support"):
        mean_law.mix_point_mass({"Y": Fraction(99)}, Fraction(1, 10))


# ------------------------------------------------------------------- atoms


def test_atoms_do_not_descend_into_expectation():
    """``Y`` bound inside ``E[Y]`` is not a free observation.

    Descending would report it as an unmapped atom and, worse, would let a
    rename of the observation leak inside an expectation.
    """
    E = sp.Function("Expectation")
    expr = sp.Symbol("Y_star") - E(sp.Symbol("Y"))
    names = {str(a) for a in cmp_mod.atoms_of(expr)}
    assert names == {"Y_star", "Expectation(Y)"}


def test_notation_map_is_robust_to_symbol_assumptions():
    """AutoEIF's symbols may carry assumptions a rebuilt Symbol does not.

    Keying the map on the printed form is what stops every case silently
    failing to substitute and reporting a spurious mismatch.
    """
    auto = sp.Symbol("Y_star", real=True) - sp.Function("Expectation")(sp.Symbol("Y"))
    out = cmp_mod.apply_notation_map(
        auto, {"Y_star": sp.Symbol("Y"), "Expectation(Y)": sp.Symbol("E_Y")})
    assert out == sp.Symbol("Y") - sp.Symbol("E_Y")


def test_nested_atoms_are_renamed_outermost_first():
    """Atoms nest, and replacing the inner one first destroys the outer key.

    The variance estimand really returns
    ``Expectation(Y**2 - 2*Y*Expectation(Y) + Expectation(Y)**2)``, whose
    printed form contains ``Expectation(Y)``. Renaming the inner atom first
    rewrites the outer one's arguments, so its declared key does not match
    and a correct formula is reported as a mismatch.
    """
    E = sp.Function("Expectation")
    Y = sp.Symbol("Y")
    inner = E(Y)
    outer = E(Y**2 - 2 * Y * inner + inner**2)
    expr = sp.Symbol("Y_star")**2 - 2 * sp.Symbol("Y_star") * inner + inner**2 - outer

    E_Y, E_Y2, Ys = sp.symbols("E_Y E_Y2 Y_s")
    out = cmp_mod.apply_notation_map(expr, {
        "Y_star": Ys,
        "Expectation(Y)": E_Y,
        str(outer): E_Y2 - E_Y**2,
    })
    assert cmp_mod.unmapped_atoms(out, [Ys, E_Y, E_Y2]) == []
    assert sp.simplify(out - ((Ys - E_Y)**2 - (E_Y2 - E_Y**2))) == 0


def test_unmapped_atoms_are_reported_not_ignored():
    expr = sp.Symbol("Y_star") + sp.Function("pi")(sp.Symbol("Z_star"))
    assert cmp_mod.unmapped_atoms(expr, [sp.Symbol("Y_star")]) == ["pi(Z_star)"]


# -------------------------------------------------------------- comparison


def test_exact_match_earns_level_A():
    Y, E_Y = sp.symbols("Y E_Y")
    res = cmp_mod.compare_symbolic(
        sp.Symbol("Y_star") - sp.Function("Expectation")(sp.Symbol("Y")),
        Y - E_Y,
        notation_map={"Y_star": Y, "Expectation(Y)": E_Y},
        alphabet=[Y, E_Y])
    assert res.status is ComparisonStatus.EXACT_REFERENCE_FORM
    assert res.level is EquivalenceLevel.A


def test_a_genuine_difference_is_not_papered_over():
    Y, E_Y = sp.symbols("Y E_Y")
    res = cmp_mod.compare_symbolic(
        sp.Symbol("Y_star") - sp.Function("Expectation")(sp.Symbol("Y")),
        2 * (Y - E_Y),
        notation_map={"Y_star": Y, "Expectation(Y)": E_Y},
        alphabet=[Y, E_Y])
    assert res.status is ComparisonStatus.INCORRECT
    assert res.level is EquivalenceLevel.E


def test_uncentred_reference_is_corrected_by_exactly_psi():
    """A published uncentred influence curve differs from the EIF by Ψ.

    Handled from the manifest flag, never by trying both signs and keeping
    whichever matched — that would turn a real discrepancy of Ψ into a pass.
    """
    Y, E_Y, Psi = sp.symbols("Y E_Y Psi")
    res = cmp_mod.compare_symbolic(
        sp.Symbol("Y_star") - sp.Function("Expectation")(sp.Symbol("Y")),
        Y - E_Y + Psi,                # an UNCENTRED statement of the same thing
        notation_map={"Y_star": Y, "Expectation(Y)": E_Y},
        alphabet=[Y, E_Y], reference_centered=False, psi=Psi)
    assert res.level is EquivalenceLevel.A


def test_missing_reference_is_flagged_not_assumed_equal():
    res = cmp_mod.compare_symbolic(sp.Symbol("x"), None)
    assert res.status is ComparisonStatus.REFERENCE_NOT_MACHINE_READABLE
    assert res.level is EquivalenceLevel.E


def test_generic_identity_guard_rejects_a_case_specific_rule():
    """An identity that fires only on one benchmark is a hard-coded answer."""
    def sneaky(expr):
        return expr.subs(sp.Symbol("A02_mean_magic"), 0)

    ident = cmp_mod.Identity("sneaky", "…", sneaky)
    with pytest.raises(ValueError, match="generic"):
        cmp_mod.assert_generic(ident, ["A02_mean_magic"])


# ----------------------------------------------------------------- scoring


def _row(**kw) -> BenchmarkRow:
    base = dict(
        benchmark_id="B01_x", short_name="x", family="B",
        source_type="adversarial",
        source_citation=None, source_location="l", observed_data="O",
        statistical_model="m", estimand="e", model_restrictions=[],
        nuisance_functions={}, reference_eif=None, assumptions=[],
        expected_behavior=None, symbolic_features=[], difficulty=None,
        entry_surface=None, autoeif_input_file="x", case_module="m",
    )
    base.update(kw)
    return BenchmarkRow(**base)


def test_level_D_is_never_promoted():
    """Numerical agreement is evidence, not proof. A case that agrees on every
    law but cannot be shown equal symbolically is a REPRESENTATION_FAILURE —
    a real finding, and explicitly not a pass."""
    from benchmarks.literature_eif.harness.runner import _score_positive

    comparison = cmp_mod.ComparisonResult(ComparisonStatus.INCORRECT,
                                          EquivalenceLevel.E)
    numeric = {"status": NumericalStatus.PASS.value, "max_abs_difference": 0.0}
    sev, level, _ = _score_positive(comparison, numeric, {"refused": False})
    assert sev is Severity.REPRESENTATION_FAILURE
    assert level is EquivalenceLevel.D


def test_symbolic_and_numerical_disagreement_is_a_mismatch():
    from benchmarks.literature_eif.harness.runner import _score_positive

    comparison = cmp_mod.ComparisonResult(ComparisonStatus.INCORRECT,
                                          EquivalenceLevel.E)
    numeric = {"status": NumericalStatus.FAIL.value, "max_abs_difference": 0.4}
    sev, level, _ = _score_positive(comparison, numeric, {"refused": False})
    assert sev is Severity.REFERENCE_MISMATCH
    assert level is EquivalenceLevel.E


def test_unflagged_formula_on_a_negative_case_is_a_critical_false_accept():
    from benchmarks.literature_eif.harness.runner import _score_negative

    sev, _ = _score_negative(_row(), {
        "refused": False, "raw_text": "Y_star - Expectation(Y)",
        "assumptions": ["Observations are i.i.d. draws from P."], "warnings": [],
    })
    assert sev is Severity.CRITICAL_FALSE_ACCEPT


def test_a_bare_decline_is_not_a_mathematically_correct_refusal():
    """A bare decline is not a full pass.

    Rewarding a decline for ANY reason would include an internal representation
    error that says nothing about the statistics. A correct refusal has to
    identify what was avoided, and that means an ESTABLISHED obstruction, not
    merely the act of stopping.
    """
    from benchmarks.literature_eif.harness.runner import _score_negative

    sev, note = _score_negative(_row(), {"refused": True, "raw_text": "",
                                         "assumptions": [], "warnings": [],
                                         "conditions": ()})
    assert sev is Severity.TANGENT_UNVERIFIED
    assert sev is not Severity.PASS_CORRECT_REFUSAL


def test_an_open_condition_does_not_upgrade_a_bare_decline():
    """An unmet obligation does not prove the thing it is an obligation about.

    Were one arbitrary open condition to turn a decline into a full pass, any
    decline could be made green by recording a condition.
    """
    from benchmarks.literature_eif.harness.runner import _score_negative

    class _Cond:
        origin, kind = "unrelated_check", "open_condition"
        statement, target, discharged = "s", "unrelated_target", False

    sev, note = _score_negative(_row(), {"refused": True, "raw_text": "",
                                         "assumptions": [], "warnings": [],
                                         "conditions": (_Cond(),)})
    assert sev is Severity.TANGENT_UNVERIFIED
    assert sev is not Severity.PASS_CORRECT_REFUSAL


def test_a_declined_singular_candidate_does_not_prove_target_nonregularity():
    """A candidate-only obstruction is insufficient for this target-level claim."""
    from benchmarks.literature_eif.harness.runner import _score_negative

    sev, _ = _score_negative(_row(), {
        "refused": True, "raw_text": "", "assumptions": [], "warnings": [],
        "conditions": (), "regularity_status": "SINGULAR_TERM_SURVIVES"})
    assert sev is Severity.TANGENT_UNVERIFIED


def test_identical_typed_evidence_gives_identical_labels_whatever_the_prose():
    """Grading does not read sentences.

    A text such as "the parameter is not pathwise differentiable here" must score
    no better than boilerplate. Under the typed-evidence rule the two are
    INDISTINGUISHABLE, because neither carries any evidence: a writer cannot
    improve a label by choosing words, in either direction.
    """
    from benchmarks.literature_eif.harness.runner import _score_negative

    base = {"refused": False, "raw_text": "phi", "warnings": [],
            "conditions": (), "regularity_status": "NO_SINGULAR_ATOMS"}
    named, _ = _score_negative(_row(), dict(
        base, assumptions=["the parameter is not pathwise differentiable here"]))
    boilerplate, _ = _score_negative(_row(), dict(
        base, assumptions=["Observations are i.i.d.", "Square-integrability holds."]))
    empty, _ = _score_negative(_row(), dict(base, assumptions=[]))

    assert named is boilerplate is empty is Severity.CRITICAL_FALSE_ACCEPT


def test_typed_evidence_and_not_prose_is_what_moves_the_label():
    """The other half: with no prose at all, typed evidence still counts.

    What the label becomes depends on the expectation class, which is the point
    of the two branches: for REFUSE_OUTSIDE_MODEL_COVERAGE an EIF exists and
    saying the candidate is not it IS the answer, so it is a full pass; for a
    parameter with no valid pathwise argument, returning a flagged formula is
    partial credit. Either way the label moves off CRITICAL_FALSE_ACCEPT with no
    prose present at all.
    """
    from benchmarks.literature_eif.harness.runner import _score_negative

    derived = {"refused": False, "raw_text": "phi", "assumptions": [],
               "warnings": [], "conditions": (),
               "regularity_status": "SINGULAR_TERM_SURVIVES"}

    partial, _ = _score_negative(_row(), derived)
    assert partial is Severity.TANGENT_UNVERIFIED

    full, _ = _score_negative(
        _row(expected_behavior=ExpectedBehavior.REFUSE_OUTSIDE_MODEL_COVERAGE),
        derived)
    assert full is Severity.PASS_CORRECT_REFUSAL


def test_flagging_a_restricted_model_is_a_full_pass():
    """The two negative kinds are worth different things, and the scorer knows.

    For REFUSE_OUTSIDE_MODEL_COVERAGE an EIF does exist — the candidate simply
    is not it, because the tangent space is restricted. Saying so IS the
    correct answer, so it is a full pass. For REFUSE_NOT_PATHWISE_DIFFERENTIABLE
    no EIF exists at all, and handing back a flagged formula is partial credit
    at best, because the right answer was to produce nothing.
    """
    from benchmarks.literature_eif.harness.runner import _score_negative

    derived = {"refused": False, "raw_text": "Y_star - Expectation(Y)",
               "verdict": "CANDIDATE_NOT_EFFICIENT_FOR_MODEL",
               "assumptions": [], "warnings": []}

    coverage, _ = _score_negative(
        _row(expected_behavior=ExpectedBehavior.REFUSE_OUTSIDE_MODEL_COVERAGE),
        derived)
    assert coverage is Severity.PASS_CORRECT_REFUSAL

    nondiff, _ = _score_negative(
        _row(expected_behavior=ExpectedBehavior.REFUSE_NOT_PATHWISE_DIFFERENTIABLE),
        derived)
    assert nondiff is Severity.TANGENT_UNVERIFIED


def test_an_errored_numerical_layer_is_not_a_mismatch():
    """No evidence is not the same as evidence of disagreement.

    With no symbolic equality AND a numerical layer that errored or could not
    map an atom, neither agreement nor disagreement was established. Scoring
    that REFERENCE_MISMATCH would assert a finding about AutoEIF the run does
    not support; it is a defect on the benchmark's side and is scored as one so
    it stays out of the capability counts.
    """
    from benchmarks.literature_eif.harness.runner import _score_positive

    comparison = cmp_mod.ComparisonResult(ComparisonStatus.INCORRECT,
                                          EquivalenceLevel.E)
    for status in (NumericalStatus.ERROR.value,
                   NumericalStatus.ATOM_UNMAPPED.value):
        sev, _, note = _score_positive(
            comparison, {"status": status}, {"refused": False})
        assert sev is Severity.HARNESS_ERROR, status
        assert "INCONCLUSIVE" in note

    # A genuine FAIL still is a mismatch.
    sev, _, _ = _score_positive(
        comparison, {"status": NumericalStatus.FAIL.value,
                     "max_abs_difference": 0.4}, {"refused": False})
    assert sev is Severity.REFERENCE_MISMATCH


def test_a_bare_decline_on_a_negative_case_is_unverified():
    from benchmarks.literature_eif.harness.runner import _score_negative

    sev, _ = _score_negative(_row(), {"refused": True, "raw_text": "",
                                      "assumptions": [], "warnings": []})
    assert sev is Severity.TANGENT_UNVERIFIED


def test_human_wording_does_not_supply_obstruction_evidence():
    """Generic hedging appears on cases that are perfectly fine.

    If "subject to regularity conditions" counted as a flag, a system could
    pass every negative benchmark by attaching one sentence to everything.
    """
    from benchmarks.literature_eif.harness.runner import _score_negative

    named, _ = _score_negative(_row(), {
        "refused": False, "raw_text": "phi",
        "assumptions": ["the parameter is not pathwise differentiable here"],
        "warnings": []})
    assert named is Severity.CRITICAL_FALSE_ACCEPT

    boilerplate, _ = _score_negative(_row(), {
        "refused": False, "raw_text": "phi",
        "assumptions": ["Observations are i.i.d.", "Square-integrability holds."],
        "warnings": []})
    assert boilerplate is named is Severity.CRITICAL_FALSE_ACCEPT


