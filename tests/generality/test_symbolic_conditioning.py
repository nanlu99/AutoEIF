"""Exact finite-law first variations of conditional ratio functionals."""
from itertools import product

import pytest
import sympy as sp

from autoeif import RV, E, Estimand, Nuisance, derive
from autoeif._pipeline.compiler import lower
from autoeif.symbols import JOINT_DENSITY


def _finite_value(expr, coordinates, support, masses, observation=None):
    """Independent counting-integral interpreter, with lexical binder scopes."""
    domains = {v: sorted({row[i] for row in support}) for i, v in enumerate(coordinates)}
    pmf = dict(zip(support, masses))

    def visit(node, env):
        if node in env:
            return env[node]
        if isinstance(node, sp.Integral):
            def integrate(body, limits, local):
                if not limits:
                    return visit(body, local)
                var, lo, hi = limits[-1]
                assert (lo, hi) == (-sp.oo, sp.oo)
                return sum(integrate(body, limits[:-1], {**local, var: value})
                           for value in domains[var])
            return integrate(node.function, node.limits, env)
        if isinstance(node, sp.Function) and node.func == JOINT_DENSITY:
            return pmf.get(tuple(visit(arg, env) for arg in node.args), sp.S.Zero)
        if not node.args:
            return node
        args = tuple(visit(arg, env) for arg in node.args)
        if isinstance(node, (sp.DiracDelta, sp.KroneckerDelta)):
            return sp.Integer(args[0] == (args[1] if isinstance(node, sp.KroneckerDelta) else 0))
        return node.func(*args)
    return sp.simplify(visit(expr, observation or {}))


@pytest.mark.parametrize("extra,relation,power", [(0, sp.Ge, 1), (1, sp.Gt, 2), (2, sp.Le, 3), (1, sp.Lt, 1)])
def test_conditional_ratio_and_first_variation_on_exact_finite_laws(extra, relation, power):
    gate = RV("gate", continuous=False)
    response = RV("response", continuous=False)
    others = [RV(f"feature{i}", continuous=False) for i in range(extra)]
    coordinates = (gate.symbol(), response.symbol(), *(v.symbol() for v in others))
    support = list(product((-1, 0, 2), (1, 4), *((0, 3) for _ in others)))
    masses = [sp.Rational(i+1, len(support)*(len(support)+1)//2) for i in range(len(support))]
    event = relation(gate.symbol(), 0)
    functional = E(response.symbol()**power, given=(event,))
    lowered = lower(functional)
    derivative = derive(Estimand(functional), refold=False).raw
    selected = [bool(relation(row[0], 0)) for row in support]
    event_mass = sum(p for p, keep in zip(masses, selected) if keep)
    mean = sum(p*row[1]**power for p, row, keep in zip(masses, support, selected) if keep)/event_mass
    assert _finite_value(lowered, coordinates, support, masses) == mean
    for row, keep in zip(support, selected):
        observation = {rv.star(): value for rv, value in zip((gate, response, *others), row)}
        expected = (row[1]**power-mean)/event_mass if keep else 0
        actual = _finite_value(derivative, coordinates, support, masses, observation)
        assert actual == expected
        # Sign mutation must fail at every nonzero first variation.
        if expected != 0:
            assert -actual != expected


def test_implicit_nuisance_rebinding_is_capture_free_and_checks_arity():
    y, x = RV("response"), RV("covariate")
    mean = Nuisance("regression", E(y, given=x))
    lowered = lower(mean(y.symbol()))
    assert y.symbol() in lowered.free_symbols
    assert x.symbol() not in lowered.free_symbols
    assert all(y.symbol() != lim[0] for it in lowered.atoms(sp.Integral) for lim in it.limits)
    with pytest.raises(ValueError, match="argument"):
        lower(mean(x.symbol(), y.symbol()))


@pytest.mark.parametrize("relation", [sp.Ge, sp.Gt])
def test_boundary_weight_mutation_is_detected(monkeypatch, relation):
    from autoeif._pipeline import compiler

    def half_weight(event):
        return sp.Heaviside(event.lhs-event.rhs)

    monkeypatch.setattr(compiler, "_event_indicator", half_weight)
    with pytest.raises(AssertionError):
        test_conditional_ratio_and_first_variation_on_exact_finite_laws(0, relation, 1)


def test_continuous_null_boundary_keeps_canonical_representation():
    from autoeif._pipeline.compiler import _heaviside_weight
    x = RV("continuous_signal").symbol()
    threshold = sp.Symbol("threshold", real=True)
    assert _heaviside_weight([sp.Ge(x, threshold)]) == sp.Heaviside(x-threshold)
    assert _heaviside_weight([sp.Gt(x, threshold)]) == sp.Heaviside(x-threshold)
