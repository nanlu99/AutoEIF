"""The infinite-horizon discounted-value derivation depends on its inputs.

Changing the reward or the target changes the candidate, a changed input outside the
class is refused with the reason, and the candidate is a function of the observed
transition (S, A, R, S_next) only, with the observed reward in its Bellman residual
(the derivation runs through the Bellman fixed point, :mod:`autoeif.fixed_point`).
The control that a changed gamma changes the candidate is the detector's positive
control.
"""
from __future__ import annotations

import pytest
import sympy as sp

from autoeif import derive
from autoeif.fixed_point import DiscountedValueEstimand, FixedPointError
from autoeif.mdp.infinite_horizon import infinite_horizon_dr_ope_model
from autoeif.symbols import reset_registry


def _model(gamma=sp.Rational(9, 10)):
    reset_registry()
    return infinite_horizon_dr_ope_model(gamma=gamma)


def m_star(name):
    return sp.Symbol(f"{name}_star", real=True)


def candidate(gamma=sp.Rational(9, 10), reward=None, normalisation=None):
    """Derive the discounted-value candidate, optionally with another reward or normalisation."""
    m = _model(gamma)
    e = m.estimand
    if reward is not None or normalisation is not None:
        e = DiscountedValueEstimand(
            e.state, e.action, e.next_state,
            e.reward if reward is None else reward(m),
            e.policy, e.initial_law, e.gamma,
            **({} if normalisation is None else {"normalisation": normalisation}))
    return sp.simplify(derive(e).raw)


# ------------------------------------------------------- the positive control

def test_changing_gamma_does_change_the_candidate():
    """The detector's control: a difference is seen when one exists."""
    assert candidate(gamma=sp.Rational(9, 10)) != candidate(gamma=sp.Rational(1, 2))


# ------------------------------------------------------- the contract

def test_changing_the_reward_changes_the_candidate():
    base = candidate()
    altered = candidate(reward=lambda m: m.R.symbol() ** 2)
    assert altered != base
    assert altered.has(m_star("R") ** 2)


def test_a_structurally_different_reward_changes_the_candidate():
    base = candidate()
    altered = candidate(reward=lambda m: m.R.symbol() * m.S.symbol() + 1)
    assert altered != base


def test_changing_the_target_normalisation_changes_the_candidate():
    """The unnormalised value is (1 − γ)^{-1} times the normalised one."""
    base = candidate()
    altered = candidate(normalisation=1)
    assert sp.simplify(altered - 10 * base) == 0


def test_a_policy_or_initial_law_that_moves_with_P_is_refused():
    from autoeif.dsl import Nuisance, Prob

    m = _model()
    e = m.estimand
    nu_hat = Nuisance("nu_hat", Prob(sp.Eq(m.S.symbol(), 0)))
    with pytest.raises(FixedPointError, match="different design"):
        derive(DiscountedValueEstimand(e.state, e.action, e.next_state, e.reward,
                                       e.policy, nu_hat, e.gamma))
    with pytest.raises(FixedPointError, match="no declared provenance"):
        derive(DiscountedValueEstimand(e.state, e.action, e.next_state, e.reward,
                                       sp.Function("pi_free"), e.initial_law, e.gamma))


def test_the_candidate_is_a_function_of_the_observed_coordinates_only():
    free = {s.name for s in candidate().free_symbols}
    assert free <= {"S_star", "A_star", "R_star", "S_next_star"}, free
    assert "S0" not in free and "S0_star" not in free


def test_the_bellman_residual_carries_the_observed_reward():
    cand = candidate()
    assert m_star("R") in cand.free_symbols
    assert "r" not in {type(f).__name__ for f in cand.atoms(sp.Function)}
