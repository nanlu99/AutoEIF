"""Exact target/reference checks, independent identities, and wrong-EIF controls."""
from __future__ import annotations

from dataclasses import replace
from fractions import Fraction as F

import pytest
import sympy as sp

from benchmarks.generalisation.dev import H12_late_wald_ratio as h12
from benchmarks.generalisation.dev import H21_treatment_specific_survival_discrete as h21
from benchmarks.literature_eif.harness.dgp import (
    FiniteLaw,
    centred,
    von_mises_point_mass,
)
from benchmarks.literature_eif.harness.first_variation import (
    UnsupportedArithmetic,
    first_variation,
    reference_affine,
    reference_point_mass,
)
from benchmarks.literature_eif.harness.runner import _numeric_layer


def test_h12_correct_reference_and_original_coarse_failure():
    plan = h12.CASE.resolved_numeric()
    report = _numeric_layer(plan, None)
    assert report["reference_selfcheck"] == "PASS", report
    assert [von_mises_point_mass(plan.psi, law, lambda o: plan.phi_ref(law, o))
            ["converging"] for law in plan.laws] == [True, False, True]
    for entry in report["laws"]:
        assert entry["reference_E_phi"] == "0"
        for key, count in (("reference_von_mises", 16),
                           ("reference_von_mises_affine", 3)):
            check = entry[key]
            assert check["exact"] and check["passed"]
            assert len(check["checks"]) == count
            assert all(c["residual"] == "0" for c in check["checks"])


def _dropped_denominator_term(plan, law, obs):
    # Quotient gradient = (phi_N - Psi * phi_D) / D. Drop its centered
    # denominator-gradient contribution: a wrong, still mean-zero candidate.
    def r(z, x):
        return law.cond_expect(lambda o: o["A"],
                               lambda o: o["Z"] == z and o["X"] == x)
    den = sum(law.marginal_prob({"X": x}) * (r(1, x) - r(0, x))
              for x in law.values("X"))
    z, x = obs["Z"], obs["X"]
    mz = law.marginal_prob({"Z": z, "X": x}) / law.marginal_prob({"X": x})
    phi_d = (2*z-1)/mz * (obs["A"] - r(z, x)) + r(1, x) - r(0, x) - den
    return plan.phi_ref(law, obs) + plan.psi(law) * phi_d / den


@pytest.mark.parametrize("kind", ["perturbed", "2phi", "dropped_term"])
@pytest.mark.parametrize("law_index", range(3))
def test_h12_wrong_eifs_rejected_on_every_law(kind, law_index):
    plan = h12.CASE.resolved_numeric()
    law = plan.laws[law_index]
    mean_y = law.expect(lambda o: o["Y"])

    def wrong(law, obs):
        phi = plan.phi_ref(law, obs)
        if kind == "perturbed":
            return phi + (obs["Y"] - mean_y) / 7
        if kind == "2phi":
            return 2 * phi
        return _dropped_denominator_term(plan, law, obs)

    assert law.expect(lambda o: wrong(law, o)) == 0
    pm = reference_point_mass(plan.psi, law, lambda o: wrong(law, o))
    af = reference_affine(plan.psi, law, lambda o: wrong(law, o), plan.tangent_scores(law))
    assert pm["exact"] and not pm["passed"], pm
    assert af["exact"] and not af["passed"], af
    result = _numeric_layer(replace(plan, laws=[law], phi_ref=wrong), None)
    assert result["reference_selfcheck"].startswith("FAIL_VON_MISES")


def test_h21_reference_independently_of_derivation_budget():
    report = _numeric_layer(h21.CASE.resolved_numeric(), None)
    assert report["reference_selfcheck"] == "PASS", report
    for entry in report["laws"]:
        for key in ("reference_von_mises", "reference_von_mises_affine"):
            assert entry[key]["exact"] and entry[key]["passed"]


@pytest.fixture
def law():
    return FiniteLaw.from_mapping(("Y", "X"),
        {(0, 0): F(1, 10), (1, 0): F(2, 10), (0, 1): F(3, 10), (1, 1): F(4, 10)})


def test_rational_composition_matches_independent_symbolic_path(law):
    direction = (F(1, 5), F(-1, 10), F(-3, 10), F(1, 5))

    def psi(law):
        u = law.cond_expect(lambda o: o["Y"], lambda o: o["X"] == 1)
        v = law.expect(lambda o: o["Y"])
        return (2 - u**2) / (1 + v) + 1 / (u + 2) - 3*u + v**-2

    t = sp.Symbol("t")
    masses = [sp.Rational(p) + t * sp.Rational(d)
              for p, d in zip(law.masses, direction)]
    u = masses[3] / (masses[2] + masses[3])
    v = masses[1] + masses[3]
    target = (2-u**2)/(1+v) + 1/(u+2) - 3*u + v**-2
    base, derivative = first_variation(psi, law, direction)
    assert base == F(target.subs(t, 0))
    assert derivative == F(sp.diff(target, t).subs(t, 0))


def test_tiny_mean_zero_error_is_rejected_exactly(law):
    psi = lambda L: L.expect(lambda o: o["Y"])
    phi = lambda o: (o["Y"] - psi(law)) * (1 + F(1, 10**80))
    check = reference_point_mass(psi, law, phi)
    assert check["exact"] and not check["passed"]


@pytest.mark.parametrize("psi", [
    lambda L: F(float(L.expect(lambda o: o["Y"]))),
    lambda L: abs(L.expect(lambda o: o["Y"])),
    lambda L: L.expect(lambda o: o["Y"]) if L.masses[0] > 0 else F(0),
    lambda L: F(1) if L.masses[0] == F(1, 10) else F(0),
])
def test_unsupported_target_is_explicitly_fallback(law, psi):
    check = reference_point_mass(psi, law, lambda o: o["Y"] - F(3, 5))
    assert check["method"] == "finite_step_fallback"
    assert not check["exact"] and check["fallback_reason"]
    assert "heuristic" in check["scope"]


def test_singular_target_is_an_error_not_fallback(law):
    with pytest.raises(ZeroDivisionError):
        reference_point_mass(lambda L: 1 / (L.expect(lambda o: o["Y"]) - F(3, 5)),
                             law, lambda o: F(0))


def test_noninteger_power_is_not_claimed_exact(law):
    with pytest.raises(UnsupportedArithmetic):
        first_variation(lambda L: L.expect(lambda o: o["Y"]) ** F(1, 2), law,
                        (F(0),) * 4)


def test_zero_mass_face_and_noncentered_directions():
    law = FiniteLaw.from_mapping(("Y",), {(0,): F(1, 3), (1,): F(2, 3), (2,): 0})
    psi = lambda L: L.expect(lambda o: o["Y"])
    phi = lambda o: o["Y"] - F(2, 3)
    check = reference_point_mass(psi, law, phi)
    assert check["exact"] and check["passed"] and len(check["checks"]) == 2
    with pytest.raises(ValueError, match="support face"):
        first_variation(psi, law, (F(-1), F(0), F(1)))
    with pytest.raises(ValueError, match="centred"):
        reference_affine(psi, law, phi, [lambda o: F(1)])


def test_restricted_plan_never_uses_point_mass(monkeypatch, law):
    from benchmarks.literature_eif.harness import runner
    from benchmarks.literature_eif.harness.case import NumericPlan

    def illegal(*args):
        raise AssertionError("point-mass path leaves this model")

    monkeypatch.setattr(runner, "reference_point_mass", illegal)
    plan = NumericPlan(laws=[law], psi=lambda L: L.expect(lambda o: o["Y"]),
                       phi_ref=lambda L, o: o["Y"] - L.expect(lambda o: o["Y"]),
                       point_mass_path_legal=False,
                       tangent_scores=lambda L: [centred(L, lambda o: o["X"])])
    report = _numeric_layer(plan, None)
    assert report["reference_selfcheck"] == "PASS"
    assert "reference_von_mises" not in report["laws"][0]
    assert report["laws"][0]["reference_von_mises_affine"]["exact"]
