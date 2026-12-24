"""A derived expression with a surviving Dirac is not an influence function.

E05 (threshold LMTP, arXiv:2006.01366v4) and E07 (point dose-response,
arXiv:1507.00747v3) both return expressions carrying a Dirac delta at a point of
a *continuous* exposure. Such an object is a distribution, not an element of
L2(P), and handing it back labelled "EIF" is the corpus's worst outcome.

The check must be discriminating, not a blanket refusal of deltas:

* an intermediate delta sifted by an enclosing integral is fine;
* a delta in a *discrete* coordinate is an indicator and is fine;
* a delta whose coefficient reduces to zero is fine;
* and when the modality cannot be determined the answer is UNRESOLVED with an
  obligation -- never a claim that no EIF exists, which would be a theorem about
  the parameter that this check has no way to establish.

The E05/E06 and E07/E08 pairs are what make that discrimination testable: each
pair differs only in the condition the source says decides the matter.
"""
from __future__ import annotations

import importlib

import pytest
import sympy as sp

import autoeif
from autoeif import regularity
from autoeif.symbols import reset_registry


@pytest.fixture(autouse=True)
def _clean_registry():
    reset_registry()
    yield
    reset_registry()


def _derive(benchmark_id: str):
    mod = importlib.import_module(
        f"benchmarks.literature_eif.specs.{benchmark_id}")
    bundle = mod.CASE.build()
    return autoeif.derive(bundle.estimand,
                          nuisances=bundle.nuisances or None,
                          identities=bundle.identities or None)


# ----------------------------------------------------------------- negatives

@pytest.mark.parametrize("benchmark_id", [
    "E05_lmtp_threshold_negative",
    "E07_dose_response_point_negative",
])
def test_surviving_dirac_blocks_the_eif_claim(benchmark_id):
    res = _derive(benchmark_id)
    assert res.regularity.status == regularity.SINGULAR_TERM_SURVIVES
    assert res.is_efficient_influence_function is False
    assert res.regularity.obligations
    survivors = [t for t in res.regularity.terms if t.survives]
    assert survivors, "status says singular but no term survives"
    assert any(t.continuous_coordinate for t in survivors)


@pytest.mark.parametrize("benchmark_id", [
    "E05_lmtp_threshold_negative",
    "E07_dose_response_point_negative",
])
def test_qualification_does_not_claim_nonexistence(benchmark_id):
    """A failed derivation is not a proof that no EIF exists."""
    res = _derive(benchmark_id)
    text = " ".join([res.regularity.qualification, *res.regularity.obligations]).lower()
    assert "not an element of l2" in text or "not in l2" in text
    for forbidden in ("no eif exists", "does not admit", "no efficient influence "
                      "function exists", "proves that no"):
        assert forbidden not in text, f"over-claim in qualification: {forbidden!r}"
    assert "separate question" in res.regularity.qualification.lower()


@pytest.mark.parametrize("benchmark_id", [
    "E05_lmtp_threshold_negative",
    "E07_dose_response_point_negative",
])
def test_qualification_survives_the_public_render_paths(benchmark_id):
    """No public path may hand back the formula without the caveat.

    Two outcomes are safe, and both are accepted: the renderer emits the
    formula *with* the qualification attached, or it refuses to emit anything.
    ``to_python`` currently takes the second route for these two cases, for an
    unrelated reason -- it cannot lambdify their residual ``Expectation`` atoms
    -- so it hands back no formula at all.
    """
    res = _derive(benchmark_id)
    assert "NOT an EIF" in res.to_latex()

    try:
        rendered = res.to_python()
    except NotImplementedError:
        pass                      # emitted nothing: the caveat cannot be lost
    else:
        assert rendered.lstrip().startswith("#"), (
            "to_python returned a formula with no qualification attached")

    joined = " ".join(res.assumptions)
    assert "L2(P)" in joined


# ----------------------------------------------------------------- positives

@pytest.mark.parametrize("benchmark_id", [
    "E06_lmtp_shift_continuous",      # invertible shift: E05's twin
    "E08_stochastic_dose_response",   # smoothed target: E07's twin
    "E01_lmtp_single_time",           # discrete exposure
])
def test_regular_cases_are_not_flagged(benchmark_id):
    """The paired controls must stay clean, or the check is just a delta filter."""
    res = _derive(benchmark_id)
    assert res.regularity.is_l2_candidate is True
    assert res.regularity.obligations == []
    assert res.regularity.qualification == ""
    assert "NOT an EIF" not in res.to_latex()
    # The screen finding nothing is NOT an affirmative EIF claim. `True` is not
    # an available answer here: a syntactic search for one obstruction cannot
    # certify square integrability, the derivative representation, tangent
    # membership or efficiency.
    assert res.is_efficient_influence_function is not True
    assert res.eif_claim == res.NO_OBSTRUCTION


# ------------------------------------------------------------- unit coverage

def test_delta_sifted_by_an_enclosing_integral_is_not_singular():
    from autoeif import RV

    RV("A", continuous=True)
    a, g = sp.Symbol("A"), sp.Function("g")
    c = sp.Symbol("c")
    expr = sp.Integral(g(a) * sp.DiracDelta(a - c), (a, -sp.oo, sp.oo))
    rep = regularity.analyse(expr)
    assert rep.terms and rep.terms[0].sifted_by_integral
    assert rep.status == regularity.REGULAR
    assert rep.is_l2_candidate


def test_delta_in_a_discrete_coordinate_is_an_indicator():
    from autoeif import RV

    RV("L", continuous=False)
    L_star = sp.Symbol("L_star")
    expr = sp.DiracDelta(L_star - 1) * sp.Symbol("Y_star")
    rep = regularity.analyse(expr)
    assert rep.terms[0].continuous_coordinate is False
    assert rep.status == regularity.REGULAR
    assert rep.is_l2_candidate


def test_delta_with_vanishing_coefficient_is_not_an_obstruction():
    from autoeif import RV

    RV("A", continuous=True)
    A_star, c = sp.Symbol("A_star"), sp.Symbol("c")
    d = sp.DiracDelta(A_star - c)
    expr = d * sp.Symbol("k") - d * sp.Symbol("k")      # cancels
    rep = regularity.analyse(expr)
    assert rep.status in (regularity.NO_SINGULAR_ATOMS, regularity.REGULAR)
    assert rep.is_l2_candidate


def test_unknown_modality_is_unresolved_not_nonexistence():
    reset_registry()                                   # nothing registered
    z, c = sp.Symbol("Zfree"), sp.Symbol("c")
    expr = sp.DiracDelta(z - c) * sp.Symbol("k")
    rep = regularity.analyse(expr)
    assert rep.status == regularity.UNRESOLVED
    assert not rep.is_l2_candidate
    assert rep.obligations
    assert "undecided" in " ".join(rep.obligations).lower()


def test_no_deltas_at_all_is_clean():
    rep = regularity.analyse(sp.Symbol("Y_star") - sp.Symbol("psi"))
    assert rep.status == regularity.NO_SINGULAR_ATOMS
    assert rep.is_l2_candidate
    assert rep.qualification == ""
