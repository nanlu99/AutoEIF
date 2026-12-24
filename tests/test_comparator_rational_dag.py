"""Exact arithmetic, independent two-stage derivatives, mutants and bounds."""
from __future__ import annotations

import itertools

import pytest
import sympy as sp

from autoeif.rational_dag import RationalDAG, RationalDAGLimit, RationalDAGLimits
from benchmarks.literature_eif.harness import compare as cmp


def test_reduces_children_before_multiplication_and_reuses_them():
    x, y = sp.symbols("x y")
    engine = RationalDAG((x, y))
    child = x / (x + y) + y / (x + y)
    assert engine.equal((child + x)**5, (1 + x)**5)
    count = engine.operations
    assert engine.equal((child + x)**5, (1 + x)**5)
    assert engine.operations == count
    assert not engine.equal(child + x, 1 + 2*x)


@pytest.mark.parametrize("expr", [sp.Float(0.0), sp.sqrt(sp.Symbol("x")),
                                  sp.sin(sp.Symbol("x")), sp.zoo])
def test_inexact_or_nonrational_input_is_not_a_certificate(expr):
    with pytest.raises(RationalDAGLimit):
        RationalDAG(sp.symbols("x y")).equal(expr, sp.S.Zero)


def test_limits_and_deadline_never_produce_equality():
    x, y = sp.symbols("x y")
    with pytest.raises(RationalDAGLimit, match="term limit"):
        RationalDAG((x, y), limits=RationalDAGLimits(terms=2)).equal((x+y)**3, x)
    with pytest.raises(RationalDAGLimit, match="deadline"):
        RationalDAG((x,), stop=lambda: True).equal(x, x)
    with pytest.raises(RationalDAGLimit, match="power"):
        RationalDAG((x,)).equal(x**1000, x)


@pytest.mark.parametrize("limit,reason", [
    (dict(generators=1), "generator limit"),
    (dict(nodes=1), "DAG node limit"),
    (dict(degree=1), "degree limit"),
    (dict(coefficient_bits=1), "coefficient size limit"),
    (dict(products=1), "multiplication limit"),
])
def test_each_resource_bound_declines_even_an_equal_pair(limit, reason):
    x, y = sp.symbols("x y")
    expr = 3*(x+y)**2
    with pytest.raises(RationalDAGLimit, match=reason):
        RationalDAG((x, y), limits=RationalDAGLimits(**limit)).equal(expr, expr)


def two_stage(levels, residual_coef=1, weight_coef=1, k_levels=None):
    """Contamination derivative of the g-formula versus sequential residuals.

    Arbitrary cell masses and conditional means stay symbolic throughout.
    Treatment is binary; L has ``levels`` values and K ``k_levels`` (default
    ``levels``). The
    reference's coefficients default to the correct ones (Diaz et al. eq. (4),
    static a* = (1, 1)); any other value is a wrong-coefficient mutant.
    """
    k_levels = levels if k_levels is None else k_levels
    cells = list(itertools.product(range(levels), range(2), range(k_levels), range(2)))
    p = dict(zip(cells, sp.symbols(f"p0:{len(cells)}")))
    m = dict(zip(cells, sp.symbols(f"m0:{len(cells)}")))
    stars = sp.symbols("L_star A_star K_star B_star")
    y = sp.Symbol("Y_star")

    def mass(*prefix):
        return sum(v for cell, v in p.items() if cell[:len(prefix)] == prefix)

    def first(l, a):
        return sum(m[l,a,k,1]*mass(l,a,k)/mass(l,a) for k in range(k_levels))

    theta = sum(mass(l)*first(l,1) for l in range(levels))
    auto, ref = 0, 0
    for cell in cells:
        l,a,k,b = cell
        selector = sp.prod(sp.KroneckerDelta(s, v) for s,v in zip(stars, cell))
        auto += (selector-p[cell])*sp.diff(theta, p[cell])
        auto += selector*(y-m[cell])/p[cell]*sp.diff(theta, m[cell])
        g1, g2 = mass(l,a)/mass(l), p[cell]/mass(l,a,k)
        ref += selector*(weight_coef*int(a == 1)/g1*(m[l,a,k,1]-first(l,a))
                         + residual_coef*int(a == 1)*int(b == 1)/(g1*g2)*(y-m[cell])
                         + first(l,1)-theta)
    support = dict(zip(("L", "A", "K", "B"),
                       (tuple(range(levels)), (0,1), tuple(range(k_levels)), (0,1))))
    return auto, ref, support


def bounded(auto, ref, support, deadline=None, limits=None):
    return cmp._bounded_support_rational(auto, ref, support, list(support), [],
                                         cmp._Budget(deadline), limits=limits)


#: Enough room for the 24-case (3 x 2 covariate levels) instance; defaults are
#: calibrated for the item budget, not for this larger synthetic test.
LARGE = RationalDAGLimits(products=1_000_000, terms=10_000)


@pytest.mark.parametrize("levels,limits", [(2, None), (3, LARGE)])
def test_two_stage_exact_small_and_large(levels, limits):
    auto, ref, support = two_stage(levels, k_levels=2)
    result = bounded(auto, ref, support, limits=limits)
    assert result.proven, result.detail
    assert result.certificate["cases"] == result.certificate["zero_differences"] == 8*levels
    assert result.certificate["method"] == cmp.RATIONAL_DAG_METHOD
    assert "nonzero" in result.assumptions[-1]


@pytest.mark.parametrize("mutant", [dict(residual_coef=2),
                                    dict(residual_coef=sp.Rational(1001, 1000)),
                                    dict(weight_coef=-1)])
def test_a_wrong_coefficient_is_never_proven(mutant):
    auto, _, support = two_stage(2)
    _, wrong, _ = two_stage(2, **mutant)
    result = bounded(auto, wrong, support)
    assert not result.proven
    assert not result.skipped                # decided: a nonzero rational function
    assert "nonzero rational function" in result.detail
    assert result.certificate == {}


def test_an_extra_observation_term_is_never_proven():
    auto, ref, support = two_stage(2)
    assert not bounded(auto, ref + sp.Symbol("Y_star"), support).proven


def test_fallback_is_level_b_with_all_cases_through_compare_symbolic(monkeypatch):
    auto, ref, support = two_stage(2)
    monkeypatch.setattr(cmp, "_size", lambda _: 1_000_001)
    result = cmp.compare_symbolic(auto, ref, discrete_support=support, deadline=1e12)
    assert result.level.value == "B", result.detail
    assert result.stage == cmp.SUPPORT_CASE_SPLIT
    assert result.certificate["zero_differences"] == 16
    assert "nonzero" in " ".join(result.assumptions_used)
    assert result.to_dict()["certificate"]["method"] == cmp.RATIONAL_DAG_METHOD


def test_a_wrong_coefficient_through_compare_symbolic_is_not_a_pass(monkeypatch):
    auto, _, support = two_stage(2)
    _, wrong, _ = two_stage(2, residual_coef=2)
    monkeypatch.setattr(cmp, "_size", lambda _: 1_000_001)
    result = cmp.compare_symbolic(auto, wrong, discrete_support=support, deadline=1e12)
    assert result.level.value == "E"
    assert "nonzero rational function" in result.detail
    assert "certificate" not in result.to_dict()


def test_budget_controls_never_produce_equality(monkeypatch):
    auto, ref, support = two_stage(2)
    tiny = bounded(auto, ref, support, limits=RationalDAGLimits(products=10))
    assert not tiny.proven and tiny.skipped == cmp.SPLIT_SKIPPED_WORK_LIMIT
    assert "cumulative multiplication limit" in tiny.detail
    terms = bounded(auto, ref, support, limits=RationalDAGLimits(terms=3))
    assert not terms.proven and "term limit" in terms.detail
    # A deadline already passed: no case is decided.
    late = bounded(auto, ref, support, deadline=-1.0)
    assert not late.proven and late.skipped == cmp.SYMBOLIC_BUDGET_EXHAUSTED
    assert late.cases_decided == 0
    # A deadline passing mid-way (clock advanced by the arithmetic itself).
    ticks = iter(range(10**9))
    monkeypatch.setattr(cmp, "_clock", lambda: next(ticks))
    mid = bounded(auto, ref, support, deadline=2000)
    assert not mid.proven and mid.skipped == cmp.SYMBOLIC_BUDGET_EXHAUSTED
    assert 0 <= mid.cases_decided < 16


def test_fallback_refuses_a_zero_support_denominator():
    x = sp.Symbol("X_star")
    auto = sp.Pow(1-sp.KroneckerDelta(0,x), -1, evaluate=False)
    result = cmp._bounded_support_rational(auto, sp.S.One, {"X":(0,1)}, ["X"], [],
                                           cmp._Budget(None))
    assert not result.proven


def test_an_observation_dependent_opaque_atom_declines():
    x = sp.Symbol("X_star")
    e = sp.Function("Expectation")(sp.Symbol("Y"), sp.Eq(sp.Symbol("X"), x))
    result = cmp._bounded_support_rational(e, e, {"X": (0, 1)}, ["X"], [],
                                           cmp._Budget(None))
    assert not result.proven and result.skipped == cmp.SPLIT_SKIPPED_WORK_LIMIT
    assert "not an exact rational" in result.detail


def test_a_float_coefficient_declines():
    auto, ref, support = two_stage(2)
    result = bounded(auto, ref + sp.Float(1e-30)*sp.Symbol("Y_star"), support)
    assert not result.proven
