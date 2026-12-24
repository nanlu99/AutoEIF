"""Pins for the nonregularity STATEMENT axis (``autoeif.nonregularity``).

Its companion ``tests/test_nonregularity_witness_binding.py`` pins the other
direction: that the singular screen says S3 and refuses S2. This file pins the
route that is allowed to say S2 -- and pins, harder, everything that must not
make it say S2.

The one rule these tests exist to enforce: the statement comes from the
DECLARED model plus either a RECOGNISED target shape (the template route) or a
compiled derivative of the form Theorem C requires (the general route). Never
from a surviving Dirac alone, never from a derivative whose singular part is
not of that form, and never from a target that has been smoothed or
discretised into a different shape. See ``docs/nonregularity.md`` §1 for the
S1/S2/S3 separation, §6 for Theorems A and B and §12 for Theorem C.
"""
from __future__ import annotations

import importlib
import json

import pytest
import sympy as sp

from autoeif import nonregularity as nr
from autoeif.dsl_report import (
    NONPARAMETRIC_JOINT,
    REGRESSION_VERSION_CONTINUOUS,
    RESTRICTED,
    UNDECLARED_REGRESSION_VERSION,
    DSLModelDeclaration,
    DSLScalarParameter,
    DSLVariable,
    _fresh_registry,
)

#: Every case in this family registers (Y, A, L) in this order; the exposure's
#: modality is the discriminator between E01 and the rest.
_CONTINUOUS_EXPOSURE = (DSLVariable("Y", True), DSLVariable("A", True),
                        DSLVariable("L", False))
_DISCRETE_EXPOSURE = (DSLVariable("Y", True), DSLVariable("A", False),
                      DSLVariable("L", False))

_DOSE = (DSLScalarParameter("c", "the level at which the target evaluates the "
                                 "outcome regression"),)


def _model(observation=_CONTINUOUS_EXPOSURE, *, version=REGRESSION_VERSION_CONTINUOUS,
           tangent=NONPARAMETRIC_JOINT, scalars=_DOSE):
    return DSLModelDeclaration(
        observation=observation,
        description="declared for the purposes of this test only",
        tangent=tangent, regression_version=version, scalar_parameters=scalars)


_A_STAR = sp.Symbol("A_star", real=True)
_Y_STAR = sp.Symbol("Y_star", real=True)
_LEVEL = sp.Symbol("c", real=True)


def _singular_report(expr=None):
    """The singular screen's report on ``expr``; by default the exact shape
    the E05/E07 derivations return: a Dirac over ``A``.

    The exposure must be a registered CONTINUOUS random variable, or the screen
    cannot tell an unsifted Dirac from an indicator and answers ``UNRESOLVED``.
    """
    from autoeif import RV, regularity
    if expr is None:
        expr = sp.DiracDelta(_A_STAR - _LEVEL) * _Y_STAR
    with _fresh_registry():
        RV("A", continuous=True)
        RV("Y", continuous=True)
        return regularity.analyse(expr)


def _lower(case: str):
    """Lower a committed case input in a registry that is restored afterwards."""
    from autoeif._pipeline.compiler import lower
    with _fresh_registry():
        mod = importlib.import_module("benchmarks.literature_eif.specs." + case)
        bundle = mod.CASE.build()
        return lower(bundle.estimand.expr)


@pytest.fixture(scope="module")
def e05():
    return _lower("E05_lmtp_threshold_negative")


@pytest.fixture(scope="module")
def e07():
    return _lower("E07_dose_response_point_negative")


class TestE07PointEvaluation:
    """E07: coefficient identically 1, so the theorem is unconditional."""

    def test_declared_continuous_version_yields_s2(self, e07):
        st = nr.recognise(model=_model(), lowered=e07)
        assert st is not None
        assert st.statement == nr.S2_NONREGULARITY
        assert st.shape == nr.POINT_EVALUATION
        assert st.coordinate == "A" and st.level_parameter == "c"
        assert st.claims_target_has_no_eif is True

    def test_the_coefficient_is_one_and_carries_no_condition(self, e07):
        st = nr.recognise(model=_model(), lowered=e07)
        # Remark A1: sum_l p_L(l) = 1 cannot vanish, so unlike E05 there is no
        # cancelling law inside the declared model and no hypothesis on kappa.
        assert st.coefficient == "1"
        assert st.coefficient_condition is None
        assert "Theorem A" in st.theorem_reference

    def test_undeclared_regression_version_yields_s1_only(self, e07):
        st = nr.recognise(model=_model(version=None), lowered=e07)
        assert st is not None
        assert st.statement == nr.S1_NON_IDENTIFICATION
        assert st.claims_target_has_no_eif is False
        assert "Proposition 1" in st.theorem_reference
        # S1 must not be dressed up as S2 by the surrounding prose.
        blob = " ".join((st.scope, *st.notes)).lower()
        assert "non-identification is not nonregularity" in blob
        assert st.numerical_corroboration is None

    def test_a_restricted_tangent_withholds_both_s1_and_s2(self, e07):
        # Missing the full-tangent hypothesis does not imply non-identification.
        # The exact regular counterexample below pins why S1 is also withheld.
        st = nr.recognise(model=_model(tangent=RESTRICTED), lowered=e07)
        assert st.statement != nr.S1_NON_IDENTIFICATION
        assert st.statement == nr.UNDECIDED_MODEL_GEOMETRY
        assert st.claims_target_has_no_eif is False
        assert st.numerical_corroboration is None
        assert "neither S1 nor S2" in st.scope

    def test_restricted_gaussian_location_point_target_is_identified_and_regular(self, e07):
        """A concrete counterexample to inferring S1 from a restricted tangent.

        Let A be uniform on (-1, 1), L be Bernoulli(1/2), and Y ~ N(theta, 1),
        mutually independent. For any c in (-1, 1), the continuous regression
        m(c, l) = theta is identified by E[Y]. Thus the E07-shaped point target
        is theta, with score and influence function Y - theta. The exact
        normal moments below check centring and derivative representation.
        They are a mathematical counterexample, not a certificate for a run.
        """
        z, y, theta = sp.symbols("z y theta", real=True)
        density = sp.exp(-z**2 / 2) / sp.sqrt(2 * sp.pi)
        moments = tuple(sp.integrate(z**k * density, (z, -sp.oo, sp.oo))
                        for k in range(3))
        assert moments == (1, 0, 1)
        regression = theta * moments[0] + moments[1]
        target = sum(sp.Rational(1, 2) * regression for _ in (0, 1))
        assert target == theta
        location_density = sp.exp(-(y - theta)**2 / 2) / sp.sqrt(2 * sp.pi)
        score = sp.diff(sp.log(location_density), theta).subs(y, theta + z)
        assert sp.simplify(score - z) == 0
        assert moments[1] == 0                         # E[Y - theta] = 0
        assert moments[2] == sp.diff(target, theta)     # E[phi * score] = 1

        # The unrestricted model is a genuine positive control: same target
        # shape, different tangent class. Its bump directions are absent from
        # the one-dimensional location model above.
        full = nr.recognise(model=_model(), lowered=e07)
        assert full.statement == nr.S2_NONREGULARITY
        restricted = nr.recognise(model=_model(tangent=RESTRICTED), lowered=e07)
        assert restricted.statement != nr.S1_NON_IDENTIFICATION
        assert restricted.statement == nr.UNDECIDED_MODEL_GEOMETRY
        assert restricted.claims_target_has_no_eif is False

    @pytest.mark.parametrize("tangent", [RESTRICTED, None])
    @pytest.mark.parametrize("version", [REGRESSION_VERSION_CONTINUOUS, None])
    @pytest.mark.parametrize("shape_fixture", ["e05", "e07"])
    def test_incomplete_geometry_is_undecided_for_both_templates(
            self, tangent, version, shape_fixture, request):
        st = nr.recognise(
            model=_model(tangent=tangent, version=version),
            lowered=request.getfixturevalue(shape_fixture))
        assert st is not None
        assert st.statement == nr.UNDECIDED_MODEL_GEOMETRY
        assert st.claims_target_has_no_eif is False
        assert st.numerical_corroboration is None
        assert st.to_json()["declared_tangent"] == _model(tangent=tangent).tangent_geometry()

    @pytest.mark.parametrize("tangent", [RESTRICTED, None])
    @pytest.mark.parametrize("version", [REGRESSION_VERSION_CONTINUOUS, None])
    def test_general_singular_derivative_does_not_infer_nonidentification(
            self, tangent, version):
        # Exercise the non-template route through the public recogniser too:
        # a generic candidate's singular term does not restore the missing
        # full-tangent premise or disprove identification in a restricted model.
        candidate = (
            sp.DiracDelta(sp.Symbol("A_star", real=True) - sp.Symbol("c", real=True))
            * sp.Symbol("Y_star", real=True))
        st = nr.recognise(
            model=_model(tangent=tangent, version=version),
            lowered=sp.Symbol("unrecognised_target"),
            candidate=candidate, regularity=_singular_report())
        assert st is not None
        assert st.shape == nr.SINGULAR_DERIVATIVE
        assert st.statement != nr.S1_NON_IDENTIFICATION
        assert st.statement == nr.UNDECIDED_MODEL_GEOMETRY
        assert st.claims_target_has_no_eif is False
        assert st.numerical_corroboration is None

    def test_numerical_corroboration_is_labelled_and_agrees(self, e07):
        st = nr.recognise(model=_model(), lowered=e07)
        n = st.numerical_corroboration
        assert n["label"] == "NUMERICAL_CORROBORATION_NOT_PROOF"
        assert n["derivative_in_h"] == "1/sqrt(h)"
        assert n["score_norm_squared"] == "256/315"
        assert n["limit_as_h_to_zero"] == "oo"
        # It is a re-run, not a quotation: it must match the committed evidence.
        assert n["agrees_with_committed_evidence"] is True


class TestE05ThresholdDecomposition:
    """E05: coefficient kappa = P(A > c), so the theorem is conditional."""

    def test_declared_continuous_version_yields_conditional_s2(self, e05):
        st = nr.recognise(model=_model(), lowered=e05)
        assert st is not None
        assert st.statement == nr.S2_NONREGULARITY
        assert st.shape == nr.THRESHOLD_DECOMPOSITION
        assert st.claims_target_has_no_eif is True
        assert st.coefficient_condition == "kappa = P(A > c) > 0"
        assert "Theorem B" in st.theorem_reference

    def test_the_kappa_zero_exception_is_stated_not_hidden(self, e05):
        st = nr.recognise(model=_model(), lowered=e05)
        conditions = " ".join(st.open_conditions)
        assert "kappa = P(A > c) > 0" in conditions
        assert "At kappa = 0 the target is REGULAR" in conditions
        assert "Proposition 2" in conditions
        assert "not a universal nonexistence claim" in conditions

    def test_the_recomputed_table_replays_the_committed_evidence(self, e05):
        n = nr.recognise(model=_model(), lowered=e05).numerical_corroboration
        assert n["agrees_with_committed_evidence"] is True
        assert n["derivative_in_h"] == "8*sqrt(h)/15 + 1/(2*sqrt(h))"
        # The witness-02 table, recomputed here rather than quoted.
        assert [r["derivative"] for r in n["rows"]] == [
            "19/15", "32/15", "61/15", "241/30", "961/60"]
        assert n["limit_as_h_to_zero"] == "oo"

    def test_the_negative_control_law_travels_with_the_statement(self, e05):
        control = nr.recognise(model=_model(),
                               lowered=e05).numerical_corroboration["negative_control"]
        h = sp.Symbol("h", positive=True)
        assert control["derivative_in_h"] == str(16 * sp.sqrt(h) / 15)
        assert control["limit_as_h_to_zero"] == "0"
        assert "kappa = 0" in control["law"]

    def test_e05_and_e07_differ_only_in_the_coefficient(self, e05, e07):
        a = nr.recognise(model=_model(), lowered=e05)
        b = nr.recognise(model=_model(), lowered=e07)
        assert a.statement == b.statement == nr.S2_NONREGULARITY
        assert a.shape != b.shape
        assert (a.coefficient_condition is not None) and (b.coefficient_condition is None)


class TestNegativeControls:
    """Everything that must NOT produce a statement."""

    def test_a_singular_candidate_with_an_unrecognised_shape_says_nothing(self, e05):
        # Failure mode: a surviving-Dirac verdict on its own must never be what
        # selects a theorem. Hand the recogniser a genuinely singular screen
        # report, without the compiled derivative it was made from, next to a
        # target whose shape is NOT one of the two templates.
        from autoeif import regularity
        rep = _singular_report()
        assert rep.status == regularity.SINGULAR_TERM_SURVIVES
        unrecognised = _lower("E06_lmtp_shift_continuous")
        model = _model(scalars=(DSLScalarParameter("delta", "additive shift"),))
        assert nr.recognise(model=model, lowered=unrecognised,
                            regularity=rep) is None

    def test_the_screen_is_recorded_but_is_not_the_input(self, e07):
        from autoeif import regularity
        with_screen = nr.recognise(model=_model(), lowered=e07,
                                   regularity=regularity.analyse(sp.Integer(0)))
        without = nr.recognise(model=_model(), lowered=e07, regularity=None)
        # Same statement either way: the screen changes only what is recorded.
        assert with_screen.statement == without.statement
        assert with_screen.claims_target_has_no_eif is True
        assert with_screen.candidate_screen["is_an_input_to_this_statement"] is False
        assert "S3" in with_screen.selected_by or "S3" in with_screen.scope

    def test_a_smoothed_target_is_not_recognised(self):
        # E08 is E07 with the Dirac at c replaced by a draw from the exposure
        # density. That smoothing is exactly what restores an EIF, so the shape
        # must stop being recognised.
        smoothed = _lower("E08_stochastic_dose_response")
        assert nr.recognise(model=_model(), lowered=smoothed) is None

    def test_a_discretised_exposure_is_not_recognised(self):
        # E01 is the same intervention family over a DISCRETE exposure, where
        # the collapsing map is admissible and the target is regular.
        discretised = _lower("E01_lmtp_single_time")
        assert nr.recognise(model=_model(_DISCRETE_EXPOSURE, scalars=()),
                            lowered=discretised) is None
        # Even if a caller wrongly declared a dose level on it.
        assert nr.recognise(model=_model(_DISCRETE_EXPOSURE),
                            lowered=discretised) is None

    def test_an_undeclared_level_is_not_recognised(self, e07):
        # No declared scalar parameter means no declared level. "Which free
        # symbols index the target" is not readable from the expression.
        assert nr.recognise(model=_model(scalars=()), lowered=e07) is None

    def test_a_numeric_dose_removes_the_declaration_and_the_statement(self, e07):
        # A numeric dose (the level c replaced by 1/2 before deriving) leaves no
        # declared scalar to be the level. Conservative by
        # design: the statement follows the declaration, not the arithmetic.
        c = next(s for s in e07.free_symbols if s.name == "c")
        numeric = e07.xreplace({c: sp.Rational(1, 2)})
        assert nr.recognise(model=_model(scalars=()), lowered=numeric) is None

    def test_no_lowered_target_says_nothing(self):
        assert nr.recognise(model=_model(), lowered=None) is None


def _general(candidate, **model_kw):
    """The general route (§12, Theorem C): no template shape is recognised."""
    return nr.recognise(model=_model(**model_kw),
                        lowered=sp.Symbol("unrecognised_target"),
                        candidate=candidate,
                        regularity=_singular_report(candidate))


class TestGeneralRouteFailsClosed:
    """Theorem C is applied only to a derivative of its form; otherwise the
    route WITHHOLDS and claims nothing about the target."""

    WELL_FORMED = sp.DiracDelta(_A_STAR - _LEVEL) * _Y_STAR

    NOT_OF_THE_FORM = {
        # the Dirac is not a plain linear factor: gamma cannot be isolated
        "squared": sp.DiracDelta(_A_STAR - _LEVEL) ** 2 * _Y_STAR,
        # two point-mass terms: not the single term phi + gamma * delta
        "two_levels": (sp.DiracDelta(_A_STAR - _LEVEL) * _Y_STAR
                       + sp.DiracDelta(_A_STAR - sp.Symbol("d", real=True))),
        # a further uncleared singular term: phi is not shown to be in L2(P)
        "diagonal": (sp.DiracDelta(_A_STAR - _LEVEL) * _Y_STAR
                     + sp.DiracDelta(_A_STAR - _Y_STAR)),
    }

    @pytest.mark.parametrize("name", sorted(NOT_OF_THE_FORM))
    def test_a_derivative_not_of_the_form_withholds(self, name):
        from autoeif import regularity
        candidate = self.NOT_OF_THE_FORM[name]
        assert _singular_report(candidate).status == regularity.SINGULAR_TERM_SURVIVES
        st = _general(candidate)
        assert st is not None
        assert st.shape == nr.SINGULAR_DERIVATIVE
        assert st.statement == nr.UNDECIDED_DERIVATIVE_FORM
        assert st.statement not in (nr.S1_NON_IDENTIFICATION, nr.S2_NONREGULARITY)
        assert st.claims_target_has_no_eif is False
        assert "not applied" in st.theorem_reference
        assert "neither S1 nor S2" in st.scope
        assert any("not established" in n or "cannot be isolated" in n
                   for n in st.notes)

    def test_a_non_linear_dirac_reports_no_coefficient(self):
        st = _general(self.NOT_OF_THE_FORM["squared"])
        assert st.coefficient == "not isolated"
        assert any("plain linear factor" in n for n in st.notes)

    def test_every_point_mass_hit_is_examined(self):
        st = _general(self.NOT_OF_THE_FORM["two_levels"])
        blob = " ".join(st.notes)
        assert "more than one point-mass Dirac" in blob
        assert "DiracDelta(A_star - c)" in blob and "DiracDelta(A_star - d)" in blob

    @pytest.mark.parametrize("tangent", [NONPARAMETRIC_JOINT, RESTRICTED, None])
    @pytest.mark.parametrize("version", [REGRESSION_VERSION_CONTINUOUS, None])
    def test_no_declaration_turns_a_malformed_derivative_into_a_claim(
            self, tangent, version):
        for candidate in self.NOT_OF_THE_FORM.values():
            st = _general(candidate, tangent=tangent, version=version)
            assert st.statement == nr.UNDECIDED_DERIVATIVE_FORM
            assert st.claims_target_has_no_eif is False

    def test_the_well_formed_route_lists_every_hypothesis_of_theorem_c(self):
        st = _general(self.WELL_FORMED)
        assert st.statement == nr.S2_NONREGULARITY
        assert st.claims_target_has_no_eif is True
        assert st.coefficient == "Y_star"
        assert "§12, Theorem C" in st.theorem_reference
        conditions = " ".join(st.open_conditions)
        for needed in ("hypothesis (D)", "phi in L2(P)",
                       "int |gamma| p(c, .) < infinity",
                       "not zero p(c, .)-almost everywhere",
                       "contains the paths", "an open hypothesis of the statement"):
            assert needed in conditions, needed
        # The route reads the screen, and says so; S3 alone is not the input.
        assert st.candidate_screen["is_an_input_to_this_statement"] is True
        assert "S3" in st.selected_by
        assert "not derived from the returned candidate" not in st.scope
        assert "hypothesis (D)" in st.scope


class TestWordingInvariance:
    """The singular screen's warning text is unchanged by this new axis."""

    QUALIFICATION = (
        "This expression contains a Dirac delta in a continuous coordinate "
        "that is not integrated out, so it is not an element of L2(P) and must "
        "NOT be presented as an efficient influence function. Whether the "
        "target parameter admits an EIF at all is a separate question this "
        "check does not decide."
    )

    def test_the_screen_qualification_is_byte_for_byte_unchanged(self):
        assert _singular_report().qualification == self.QUALIFICATION

    def test_the_statement_does_not_leak_into_the_screen_record(self, e07):
        st = nr.recognise(model=_model(), lowered=e07)
        blob = json.dumps(st.candidate_screen).lower()
        for forbidden in ("no eif exists", "not pathwise differentiable",
                          "proves", "proof that"):
            assert forbidden not in blob

    def test_the_statement_never_claims_a_proof_or_a_certificate(self, e07):
        st = nr.recognise(model=_model(), lowered=e07)
        blob = json.dumps(st.to_json()).lower()
        for forbidden in ("formally_verified", "is certified", "is proved",
                          "has been proved", "kernel-checked", "qed"):
            assert forbidden not in blob
        # What it says instead, in its own words.
        assert "not_proof" in blob            # the corroboration's own label
        assert "open conditions" in blob
        assert "it is not a lean certificate" in blob
        assert ("does not upgrade eif_claim, outcome, formal_status or "
                "certified_eif") in blob


class TestDeclarationVocabulary:
    """``regression_version`` is a closed vocabulary, declared not inferred."""

    def test_the_default_is_undeclared(self):
        model = DSLModelDeclaration(observation=_CONTINUOUS_EXPOSURE,
                                    description="x")
        assert model.regression_version is None
        assert model.declared_regression_version() == UNDECLARED_REGRESSION_VERSION

    def test_an_unknown_word_is_refused(self):
        with pytest.raises(ValueError, match="regression-version"):
            DSLModelDeclaration(observation=_CONTINUOUS_EXPOSURE, description="x",
                                regression_version="smooth")

    def test_it_is_carried_into_the_declared_model_record(self):
        from dataclasses import asdict
        model = _model()
        assert asdict(model)["regression_version"] == REGRESSION_VERSION_CONTINUOUS


@pytest.fixture(scope="module")
def report():
    from pathlib import Path

    from autoeif import derive_report
    from autoeif.dsl_report import DSLReproduction
    case = importlib.import_module(
        "benchmarks.literature_eif.specs.E07_dose_response_point_negative").CASE
    return derive_report(
        lambda: case.build().estimand, model=_model(),
        reproduction=DSLReproduction(("python", "-c", "pass"), str(Path.cwd())))


class TestReportAttachment:
    """``derive_report`` attaches the statement without moving any other axis."""

    def test_the_statement_is_attached_as_its_own_axis(self, report):
        p = report.to_dict()
        st = p["nonregularity_statement"]
        assert st["statement"] == nr.S2_NONREGULARITY
        assert st["claims_target_has_no_eif"] is True

    def test_the_other_axes_are_untouched(self, report):
        p = report.to_dict()
        assert p["eif_claim"] == "NOT_AN_L2_FUNCTION"
        assert p["outcome"] == "DERIVED_UNVERIFIED"
        assert p["formal_status"] == "NOT_ATTEMPTED"
        assert p["numerical_status"] == "NOT_ATTEMPTED"
        assert p["certified_eif"] is False
        assert p["proof_scope"] == report.to_dict()["proof_scope"]

    def test_a_case_without_the_shape_carries_a_null_field(self):
        from pathlib import Path

        from autoeif import derive_report
        from autoeif.dsl_report import DSLReproduction
        case = importlib.import_module(
            "benchmarks.literature_eif.specs.E01_lmtp_single_time").CASE
        rep = derive_report(
            lambda: case.build().estimand,
            model=_model(_DISCRETE_EXPOSURE, version=None, scalars=()),
            reproduction=DSLReproduction(("python", "-c", "pass"), str(Path.cwd())))
        p = rep.to_dict()
        assert "nonregularity_statement" in p
        assert p["nonregularity_statement"] is None
        # And the markdown gains no section when there is nothing to say.
        assert "Nonregularity statement about the TARGET" not in rep.to_markdown()

    def test_the_markdown_states_it_is_not_a_certificate(self, report):
        md = report.to_markdown()
        assert "## Nonregularity statement about the TARGET" in md
        assert "it is not a Lean certificate" in md
        assert "a singular candidate alone never selects it" in md
