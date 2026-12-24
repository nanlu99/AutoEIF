"""Derivative memoization must follow the active perturbation rules."""
import pytest
import sympy as sp

from autoeif._pipeline.engine import gateaux_diff
from autoeif.symbols import register_perturbed_atom


@pytest.mark.parametrize("arity", [0, 1])
def test_registering_a_moving_head_invalidates_a_prior_fixed_derivative(arity):
    head = sp.Function("user_moment")
    call = head(*((sp.Symbol("coordinate", real=True),) if arity else ()))
    assert gateaux_diff(call) == 0
    register_perturbed_atom(head, lambda *args: sp.Integer(arity+1))
    assert gateaux_diff(call) == arity+1


@pytest.mark.parametrize("arity", [0, 1])
def test_replacing_a_rule_invalidates_its_cached_derivative(arity):
    head = sp.Function("user_moment")
    call = head(*((sp.Symbol("coordinate", real=True),) if arity else ()))
    register_perturbed_atom(head, lambda *args: sp.S.One)
    assert gateaux_diff(call) == 1
    register_perturbed_atom(head, lambda *args: sp.Integer(3))
    assert gateaux_diff(call) == 3


@pytest.mark.parametrize("arity", [0, 1])
def test_cache_invalidation_mutation_is_detected(monkeypatch, arity):
    from autoeif import symbols

    monkeypatch.setattr(symbols, "_clear_pipeline_caches", lambda: None)
    with pytest.raises(AssertionError):
        test_registering_a_moving_head_invalidates_a_prior_fixed_derivative(arity)
