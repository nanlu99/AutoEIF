"""Pins for the nonregularity BINDING of the threshold-policy and point
dose-response targets.

Three things are pinned, and they are three different claims (see
``docs/nonregularity.md`` §1):

S1  non-identification of the target in an unrestricted a.e. model;
S2  nonregularity in a model where the target IS well defined;
S3  a particular derived expression is singular, hence not in L2(P).

The tests below exist mostly to stop S3 from drifting into S2.

* ``TestWitnessLawBinding`` recomputes the witness constants from scratch and
  requires the committed evidence JSON to agree, so the recorded law/model
  binding cannot silently change under the proof text that cites it.
* ``TestSingularScreenIsNotANonexistenceProof`` requires the shipped singular
  screen to say S3 and refuse S2 -- the failure mode stated in
  ``docs/nonregularity.md`` §1 (a singular expression alone does not prove that no
  other EIF exists).
* ``TestCancellingLawNegativeControl`` pins the negative control: at a law where
  the threshold target's point-evaluation coefficient vanishes the obstruction
  disappears, so Theorem B is conditional and must never be stated universally.
  The same law leaves the point dose-response obstructed, which is the
  discriminating half of the control. (The evidence files key the two targets
  by their corpus ids, E05 for the threshold policy and E07 for the point
  dose-response.)
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import sympy as sp

REPO = Path(__file__).resolve().parents[1]
EVIDENCE = REPO / "results" / "evidence" / "nonregularity-witness-02" / "exact-constants.json"
WITNESS_01 = REPO / "results" / "evidence" / "nonregularity-witness-01" / "exact-constants.json"
BINDING_DOC = REPO / "docs" / "nonregularity.md"

u = sp.Symbol("u", real=True)
a = sp.Symbol("a", real=True)
h = sp.Symbol("h", positive=True)
K = (1 - u**2) ** 2                       # the C^1 bump kernel of the witness
C = sp.Rational(1, 2)                     # the threshold / dose level


@pytest.fixture(scope="module")
def evidence() -> dict:
    if not EVIDENCE.exists():                       # pragma: no cover - guard
        pytest.skip(f"{EVIDENCE.relative_to(REPO)} is not present in this checkout")
    return json.loads(EVIDENCE.read_text())


class TestWitnessLawBinding:
    """The witness is bound to ONE explicit law and ONE explicit model."""

    def test_kernel_is_c1_so_perturbed_regressions_stay_in_the_model(self):
        # Model membership (binding §5(i)) rests on b_h being C^1 with the
        # bump entirely inside the neighbourhood N. Both K and K' must vanish
        # at the ends, or the perturbed regression is not continuous and the
        # path leaves the declared model.
        for end in (1, -1):
            assert sp.simplify(K.subs(u, end)) == 0
            assert sp.simplify(sp.diff(K, u).subs(u, end)) == 0
        assert K.subs(u, 0) == 1                     # b_h(c) = h^{-1/2}

    def test_score_normalisation_is_independent_of_h(self, evidence):
        # The whole Cauchy-Schwarz argument needs UNIFORMLY bounded score
        # norms. At the witness law the norm is exactly constant.
        norm_sq = sp.integrate(K * K, (u, -1, 1))
        assert norm_sq == sp.Rational(256, 315)
        assert evidence["witness_law_P0"]["score_norm_squared"] == "256/315"
        rows = evidence["witness_law_P0"]["rows"]
        assert {r["score_norm_squared"] for r in rows} == {"256/315"}

    def test_targets_at_the_stated_law(self, evidence):
        # A ~ U[0,1], m(a) = a, c = 1/2 -> the two committed targets.
        psi05 = sp.integrate(a, (a, 0, C)) + (1 - C) * C
        psi07 = C
        assert psi05 == sp.Rational(3, 8)
        assert psi07 == sp.Rational(1, 2)
        assert evidence["witness_law_P0"]["psi05"] == "3/8"
        assert evidence["witness_law_P0"]["psi07"] == "1/2"

    def test_both_derivatives_diverge_at_the_witness_law(self, evidence):
        left_mass = sp.integrate(K, (u, -1, 0))
        assert left_mass == sp.Rational(8, 15)
        d05 = sp.sqrt(h) * left_mass + (1 - C) / sp.sqrt(h)
        d07 = 1 / sp.sqrt(h)
        assert sp.limit(d05, h, 0, dir="+") is sp.oo
        assert sp.limit(d07, h, 0, dir="+") is sp.oo
        assert evidence["witness_law_P0"]["threshold_policy_derivative_in_h"] == str(d05)
        assert evidence["witness_law_P0"]["point_evaluation_derivative_in_h"] == str(d07)

    def test_qmd_remainder_is_quartic_not_quadratic(self, evidence):
        # QMD is exactly the cancellation of the beta^2 term. If this ever
        # became O(beta^2) the submodels would not be QMD and the theorems'
        # hypotheses would fail.
        b = sp.Symbol("b", real=True)
        G = 2 + b**2 / 4 - 2 * sp.exp(-b**2 / 8) - (b**2 / 2) * sp.exp(-b**2 / 8)
        assert sp.simplify(sp.limit(G / b**2, b, 0)) == 0
        assert sp.simplify(sp.limit(G / b**4, b, 0)) == sp.Rational(3, 64)
        assert evidence["qmd_remainder"]["leading_coefficient_G_over_b4"] == "3/64"

    def test_it_replays_the_witness_01_constants(self, evidence):
        if not WITNESS_01.exists():                  # pragma: no cover - guard
            pytest.skip(f"{WITNESS_01.relative_to(REPO)} is not present in this checkout")
        old = json.loads(WITNESS_01.read_text())
        new = evidence["witness_law_P0"]
        assert old["score_norm_squared"] == new["score_norm_squared"]
        assert old["below_half_integral"] == "8/15"
        assert old["baseline_targets"] == {"E05": new["psi05"], "E07": new["psi07"]}
        assert old["derivatives"]["E05"] == new["threshold_policy_derivative_in_h"]
        assert old["derivatives"]["E07"] == new["point_evaluation_derivative_in_h"]
        # And the inputs the two witnesses speak about are the same files.
        assert old["input_fixture_sha256"] == evidence["input_fixture_sha256"]

    def test_binding_document_declares_model_law_and_scope(self):
        text = BINDING_DOC.read_text(encoding="utf-8")
        for needed in (
            "Non-identification",                # S1 named
            "Nonregularity",                     # S2 named
            "invalid singular candidate",        # S3 named
            r"\mathcal{M}_{\mathrm{ae}}",        # the unrestricted model
            r"\mathcal{M}_{\mathrm{cont}}",      # the version-restricted model
            "What remains unproved",             # the section on what remains unproved
            "coefficient condition",             # Theorem B's hypothesis
        ):
            assert needed in text, f"binding document no longer states: {needed}"


class TestSingularScreenIsNotANonexistenceProof:
    """S3 must never be rendered as S2."""

    @staticmethod
    def _singular_report():
        from autoeif import RV, regularity

        A = RV("A", continuous=True)
        c = sp.Symbol("c", real=True)
        A_star = sp.Symbol("A_star", real=True)
        # A Dirac in a continuous coordinate, not bound by any integral: the
        # exact shape the two corpus derivations return.
        expr = sp.DiracDelta(A_star - c) * sp.Symbol("Y_star", real=True)
        assert A is not None
        return regularity.analyse(expr)

    def test_a_surviving_dirac_is_flagged_as_not_l2(self):
        from autoeif import regularity

        rep = self._singular_report()
        assert rep.status == regularity.SINGULAR_TERM_SURVIVES
        assert rep.is_l2_candidate is False

    def test_the_verdict_disclaims_any_claim_about_the_target(self):
        rep = self._singular_report()
        q = rep.qualification.lower()
        assert "not an element of l2" in q
        # The load-bearing sentence. Without it the status reads as S2.
        assert "separate question this check does not decide" in q

    def test_no_nonexistence_language_anywhere_in_the_report(self):
        rep = self._singular_report()
        blob = " ".join([rep.status, rep.qualification, *rep.obligations]).lower()
        for forbidden in (
            "no eif exists",
            "does not admit",
            "not pathwise differentiable",
            "no influence function exists",
            "proves",
            "proof that",
        ):
            assert forbidden not in blob, (
                f"the singular screen claims {forbidden!r}; a detected Dirac is a "
                "statement about the candidate (S3), not about the target (S2)"
            )

    def test_recorded_screen_for_the_actual_inputs_stays_scoped(self, evidence):
        screen = evidence["engine_singular_screen"]
        assert set(screen) == {
            "E05_lmtp_threshold_negative",
            "E07_dose_response_point_negative",
        }
        for name, row in screen.items():
            assert row["regularity_status"] == "SINGULAR_TERM_SURVIVES", name
            assert row["is_efficient_influence_function"] is False, name
            assert row["is_l2_candidate"] is False, name
            assert row["claims_target_has_no_eif"] is False, name
            assert "separate question this check does not decide" in row["qualification"]


class TestCancellingLawNegativeControl:
    """Not every law is nonregular: Theorem B has a real hypothesis."""

    # P1: A | L ~ Uniform[0, 1/2] (density 2), c = 1/2 -> kappa = P(A>c) = 0.
    G1 = sp.Integer(2)

    def test_the_coefficient_actually_vanishes(self, evidence):
        row = evidence["negative_control_law_P1"]
        assert "kappa = P(A>c) = 0" in row["description"]
        assert evidence["general_law_coefficient"]["limit_if_kappa_zero"] == "0"

    def test_e05_derivative_stays_bounded_and_vanishes(self, evidence):
        left_mass = sp.integrate(K, (u, -1, 0))
        d05 = self.G1 * sp.sqrt(h) * left_mass          # = 16 sqrt(h) / 15
        assert sp.limit(d05, h, 0, dir="+") == 0
        assert evidence["negative_control_law_P1"]["threshold_policy_derivative_in_h"] == str(d05)

    def test_score_norms_are_the_same_so_the_difference_is_the_coefficient(self, evidence):
        # Same paths, same score norms as at the witness law. The only thing
        # that changed is kappa -- which is the point of the control.
        norm_sq = self.G1 * sp.integrate(K * K, (u, -1, 0))
        assert norm_sq == sp.Rational(256, 315)
        assert evidence["negative_control_law_P1"]["score_norm_squared"] == "256/315"
        assert evidence["witness_law_P0"]["score_norm_squared"] == "256/315"

    def test_cauchy_schwarz_ratio_is_decreasing_not_divergent(self, evidence):
        rows = evidence["negative_control_law_P1"]["rows"]
        ratios = [sp.sympify(r["E05_ratio_to_score_norm"]) for r in rows]
        assert len(ratios) >= 4
        assert all(ratios[i] > ratios[i + 1] for i in range(len(ratios) - 1)), (
            "the E05 ratio must DECREASE at the cancelling law; a divergent "
            "ratio here would mean the negative control is not one"
        )

    def test_the_e05_target_at_this_law_is_just_the_mean(self, evidence):
        # supp A subset (-oo, c] => the point-evaluation term is 0 and the
        # smooth term is E[Y]. E[Y] is regular, with influence function Y - Psi.
        psi05 = sp.integrate(a * self.G1, (a, 0, C)) + C * 0
        assert psi05 == sp.integrate(a * self.G1, (a, 0, C)) == sp.Rational(1, 4)
        assert evidence["negative_control_law_P1"]["psi05"] == "1/4"
        assert evidence["negative_control_law_P1"]["psi05_equals_EY"] is True

    def test_e07_is_still_obstructed_at_the_same_law(self, evidence):
        # The discriminating half: E07's point-evaluation coefficient is
        # identically 1, so no law of this model cancels it.
        d07 = 1 / sp.sqrt(h)
        assert sp.limit(d07, h, 0, dir="+") is sp.oo
        assert evidence["negative_control_law_P1"]["point_evaluation_derivative_in_h"] == str(d07)
