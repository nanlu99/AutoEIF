"""General properties of the sifter, nuisance composition, fixed-measure gap, Prob nuisances and expectation recognition.

Every test here exercises a CLASS of inputs through the ordinary public
surfaces; none of them names a benchmark or a benchmark's symbols. Each
test is paired with the structural near-miss that must keep its behaviour,
so a pattern that is merely widened cannot pass.
"""
from __future__ import annotations

import pytest
import sympy as sp

import autoeif
from autoeif import RV, E, Estimand, Nuisance, Prob
from autoeif.symbols import JOINT_DENSITY, reset_registry


@pytest.fixture(autouse=True)
def _fresh():
    reset_registry()
    yield
    reset_registry()


# --------------------------------------------------------------------------
# 1. Sifter: the sifting rule applies to whichever variable the delta constrains
# --------------------------------------------------------------------------


def test_sifter_sifts_a_delta_on_a_non_innermost_integration_variable():
    from autoeif._pipeline.sifter import sift

    W = RV("W", continuous=False)
    M = RV("M", continuous=False)
    Y = RV("Y", continuous=True)
    Wv, Mv, Yv = W.symbol(), M.symbol(), Y.symbol()
    Ws = sp.Symbol("W_star", real=True)
    inner = sp.Integral(Yv * JOINT_DENSITY(Wv, Mv, Yv), (Yv, -sp.oo, sp.oo))
    body = sp.DiracDelta(Wv - Ws) * inner / (inner + 1)
    for limits in ([(Mv, -sp.oo, sp.oo), (Wv, -sp.oo, sp.oo)],
                   [(Wv, -sp.oo, sp.oo), (Mv, -sp.oo, sp.oo)]):
        out = sift(sp.Integral(body, *limits))
        assert not out.has(sp.DiracDelta), limits
        assert out.has(Ws) and not out.has(Wv)


def test_sifter_leaves_an_unconstrained_multivariable_integral_alone():
    from autoeif._pipeline.sifter import sift

    W = RV("W", continuous=False)
    M = RV("M", continuous=False)
    Wv, Mv = W.symbol(), M.symbol()
    e = sp.Integral(JOINT_DENSITY(Wv, Mv), (Mv, -sp.oo, sp.oo), (Wv, -sp.oo, sp.oo))
    assert sift(e).atoms(sp.Integral)


# --------------------------------------------------------------------------
# 2. Engine: the chain rule through any smooth head; |u| is a selector
# --------------------------------------------------------------------------


def _two_arm_regressions():
    X = RV("X", continuous=True)
    R = RV("R", continuous=False)
    Y = RV("Y", continuous=True)
    Xs = X.symbol()
    mu1 = Nuisance("mu1", E(Y | (sp.Eq(R.symbol(), 1), Xs)))
    mu0 = Nuisance("mu0", E(Y | (sp.Eq(R.symbol(), 0), Xs)))
    return X, Y, mu1(Xs), mu0(Xs)


@pytest.mark.parametrize("head", [sp.exp, sp.tanh, lambda u: sp.exp(-u ** 2)])
def test_smooth_composition_of_a_compound_nuisance_derives_without_an_obligation(head):
    X, _Y, m1, m0 = _two_arm_regressions()
    res = autoeif.derive(Estimand(E(head(m1 - m0), over=[X])))
    assert res.raw != 0
    assert not any("Max/Min" in str(c) for c in res.conditions)
    assert res.eif_claim == res.NO_OBSTRUCTION


def test_absolute_value_of_a_nuisance_gap_carries_the_tie_obligation():
    X, _Y, m1, m0 = _two_arm_regressions()
    res = autoeif.derive(Estimand(E(sp.Abs(m1 - m0), over=[X])))
    assert res.raw.has(sp.Heaviside)
    assert any("unique branch" in str(c) for c in res.conditions)
    assert res.eif_claim == "CONDITIONAL_ON_UNDISCHARGED_ASSUMPTIONS"


def test_a_kink_on_an_observed_coordinate_is_regular():
    X, Y, _m1, _m0 = _two_arm_regressions()
    res = autoeif.derive(Estimand(E(sp.Max(Y.symbol(), 0))))
    assert not res.conditions
    assert res.eif_claim == res.NO_OBSTRUCTION


# --------------------------------------------------------------------------
# 3. Fixed-measure justification gap: a density-degree rule, not a spelling
# --------------------------------------------------------------------------


def _reference_population_pieces(x_continuous=True):
    from autoeif import Density
    X = RV("X", continuous=x_continuous)
    R = RV("R", continuous=False)
    Y = RV("Y", continuous=True)
    Xs = X.symbol()
    y = Nuisance("y", E(Y | (sp.Eq(R.symbol(), 1), Xs)))
    return X, Xs, y, sp.Function("p_0"), Density(X)


def _gap(res):
    # The justification gap is derived from dependency provenance
    # (``autoeif.provenance``); the typed record carries that origin.
    return [c for c in res.conditions if getattr(c, "origin", "") == "fixed_measure_provenance"]


def test_fixed_measure_gap_fires_for_both_spellings_of_the_same_functional():
    X, Xs, y, p_0, dens = _reference_population_pieces()
    ratio = autoeif.derive(Estimand(E(p_0(Xs) / dens.at(Xs) * y(Xs), over=[X])))
    reset_registry()
    X, Xs, y, p_0, _ = _reference_population_pieces()
    direct = autoeif.derive(Estimand(sp.Integral(p_0(Xs) * y(Xs), (Xs, -sp.oo, sp.oo))))
    assert _gap(ratio) and _gap(direct)
    assert str(ratio.raw) == str(direct.raw)


def test_fixed_measure_gap_fires_for_lebesgue_measure_alone():
    X, Xs, y, _p_0, _ = _reference_population_pieces()
    res = autoeif.derive(Estimand(sp.Integral(y(Xs), (Xs, 0, 1))))
    assert _gap(res)


@pytest.mark.parametrize("which", ["discrete", "own_measure", "iterated", "squared_density"])
def test_fixed_measure_gap_is_silent_off_the_class(which):
    from autoeif import Density
    if which == "discrete":
        X, Xs, y, p_0, dens = _reference_population_pieces(x_continuous=False)
        est = Estimand(E(p_0(Xs) / dens.at(Xs) * y(Xs), over=[X]))
    elif which == "own_measure":
        X, Xs, y, _p_0, _ = _reference_population_pieces()
        est = Estimand(E(sp.sin(Xs) * y(Xs), over=[X]))
    elif which == "iterated":
        X, Xs, y, _p_0, _ = _reference_population_pieces()
        est = Estimand(E(y(Xs), over=[X]))
    else:
        # The point-mass path is refused for ∫ f² (it leaves the
        # model); the legitimate derivation is along dominated paths.
        X = RV("X", continuous=True)
        est = Estimand(E(Density(X).at(X.symbol()), over=[X]))
        assert not _gap(autoeif.derive(est, path="dominated"))
        return
    assert not _gap(autoeif.derive(est))


# --------------------------------------------------------------------------
# 4. Prob-valued nuisances lower like Expectation-valued ones
# --------------------------------------------------------------------------


def test_a_prob_nuisance_referenced_by_atom_lowers():
    X = RV("X", continuous=True)
    R = RV("R", continuous=False)
    Xs = X.symbol()
    e = Nuisance("e", Prob(sp.Eq(R.symbol(), 1), given=(Xs,)))
    res = autoeif.derive(Estimand(E(e(Xs), over=[X])))
    assert res.raw.has(sp.KroneckerDelta)


# --------------------------------------------------------------------------
# 5. Recogniser: covering measure, cross-event nesting is never collapsed
# --------------------------------------------------------------------------


def test_recogniser_treats_a_second_density_atom_as_a_function():
    from autoeif.identities.expectation_recognition import recognise_expectations
    from autoeif.symbols import MARGINAL_DENSITY

    A = RV("A", continuous=False)
    Z = RV("Z", continuous=False)
    Av, Zv = A.symbol(), Z.symbol()
    g = sp.Function("g")
    weight = MARGINAL_DENSITY[Av](Av) / (MARGINAL_DENSITY[Av](Av) + 1)
    e = sp.Integral(g(Av, Zv) * weight * JOINT_DENSITY(Av, Zv), (Av, -sp.oo, sp.oo), (Zv, -sp.oo, sp.oo))
    out = recognise_expectations(e)
    assert not out.atoms(sp.Integral)
    assert out.func.__name__ == "Expectation"


def test_tower_collapse_requires_the_same_event_on_both_atoms():
    from autoeif.identities.expectation_recognition import (
        _collapse_nested_expectations,
        _collapse_scalar_expectations,
    )
    from autoeif.symbols import Expectation

    A = RV("A", continuous=False)
    L = RV("L", continuous=False)
    Y = RV("Y", continuous=True)
    Av, Lv, Yv = A.symbol(), L.symbol(), Y.symbol()
    cross = Expectation(Expectation(Yv, Av, sp.Eq(Lv, 1)))           # E[E[Y | A, L=1]]
    assert _collapse_nested_expectations(cross) == cross
    assert _collapse_scalar_expectations(cross) == cross
    same = Expectation(Expectation(Yv, Av, sp.Eq(Lv, 1)), sp.Eq(Lv, 1))  # E[E[Y | A, L=1] | L=1]
    assert _collapse_nested_expectations(same) == Expectation(Yv, sp.Eq(Lv, 1))
    other_slice = Expectation(Expectation(Yv, Av, sp.Eq(Lv, 1)), sp.Eq(Lv, 0))
    assert _collapse_nested_expectations(other_slice) == other_slice
