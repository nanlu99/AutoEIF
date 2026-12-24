"""Numeric point doses must not erase a continuous Dirac before regularity runs."""
import importlib

import pytest
import sympy as sp

import autoeif
from autoeif import RV, Estimand, regularity
from autoeif._pipeline.sifter import sift
from autoeif.symbols import reset_registry


@pytest.mark.parametrize("benchmark", [
    "E05_lmtp_threshold_negative", "E07_dose_response_point_negative",
])
@pytest.mark.parametrize("dose", [sp.S.Zero, sp.Rational(1, 2)])
def test_actual_continuous_fixture_keeps_singular_evidence_at_numeric_dose(benchmark, dose):
    build = importlib.import_module(f"benchmarks.literature_eif.specs.{benchmark}").CASE.build
    bundle = build()
    symbolic = autoeif.derive(bundle.estimand)
    assert symbolic.regularity.status == regularity.SINGULAR_TERM_SURVIVES
    c = next(s for s in bundle.estimand.expr.free_symbols if s.name == "c")
    numeric_input = Estimand(bundle.estimand.expr.subs(c, dose))
    for _ in range(2):                    # cold and warm derivative/sifter caches
        numeric = autoeif.derive(numeric_input)
        assert numeric.regularity.status == regularity.SINGULAR_TERM_SURVIVES
        assert numeric.is_efficient_influence_function is False
        assert any(d.has(RV("A", continuous=True).star()) for d in numeric.raw.atoms(sp.DiracDelta))
        assert not any(k.has(RV("A", continuous=True).star())
                       for k in numeric.raw.atoms(sp.KroneckerDelta))


@pytest.mark.parametrize("star", [False, True])
def test_only_registered_discrete_coordinates_fold(star):
    discrete = RV("D", continuous=False)
    coordinate = discrete.star() if star else discrete.symbol()
    delta = sp.DiracDelta(sp.Rational(1, 2) - coordinate)
    assert sift(delta) == sp.KroneckerDelta(sp.Rational(1, 2), coordinate)
    assert sift(delta) == sp.KroneckerDelta(sp.Rational(1, 2), coordinate)


@pytest.mark.parametrize("continuous", [False, True])
@pytest.mark.parametrize("kind", ["derivative", "scaled", "nonlinear"])
def test_unsupported_delta_forms_are_not_silently_indicators(continuous, kind):
    variable = RV("A", continuous=continuous).star()
    delta = {
        "derivative": sp.DiracDelta(variable - 1, 1),
        "scaled": sp.DiracDelta(2 * variable - 1),
        "nonlinear": sp.DiracDelta(variable**2 - 1),
    }[kind]
    assert sift(delta).has(sp.DiracDelta)
    assert not sift(delta).has(sp.KroneckerDelta)
    if not continuous:
        report = regularity.analyse(sift(delta))
        assert report.status == regularity.UNRESOLVED
        assert report.is_l2_candidate is False
        assert report.obligations


def test_unknown_coordinate_and_same_name_dummy_do_not_borrow_modality():
    unknown = sp.Symbol("Unregistered_star", real=True)
    delta = sp.DiracDelta(unknown - sp.Rational(1, 2))
    assert sift(delta) == delta
    assert regularity.analyse(sift(delta)).status == regularity.UNRESOLVED
    RV("D", continuous=False)
    impostor = sp.Dummy("D_star", real=True)
    impostor_delta = sp.DiracDelta(impostor - 1)
    assert sift(impostor_delta) == impostor_delta


def test_registration_after_unknown_cache_entry_changes_context_without_reset():
    coordinate = sp.Symbol("A_star", real=True)
    delta = sp.DiracDelta(coordinate - 1)
    assert sift(delta) == delta
    assert sift(delta) == delta
    a = RV("A", continuous=False)
    assert coordinate == a.star()
    assert sift(delta) == sp.KroneckerDelta(1, coordinate)


def test_registry_reset_cannot_transfer_discrete_folding_to_continuous_coordinate():
    for continuous in (False, True, False, True):
        reset_registry()
        coordinate = RV("A", continuous=continuous).star()
        delta = sp.DiracDelta(coordinate - sp.Rational(1, 2))
        expected = delta if continuous else sp.KroneckerDelta(sp.Rational(1, 2), coordinate)
        assert sift(delta) == expected
        assert sift(delta) == expected
