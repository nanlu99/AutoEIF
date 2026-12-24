"""Tests for the average-reward (γ = 1) MDP DR-OPE add-on."""
import sympy as sp


def test_average_reward_factory_uses_gamma_eq_1():
    from autoeif.mdp.average_reward import (
        AverageRewardModel,
        average_reward_dr_ope_model,
    )
    m = average_reward_dr_ope_model()
    assert isinstance(m, AverageRewardModel)
    assert m.operator.gamma == sp.Integer(1)


def test_average_reward_derive_is_refused_not_a_literal():
    """The boxed form w(S,A)[r(S,A) - eta + h(S') - h(S)] is not the EIF
    (tests/test_target_soundness_fixes.py gives the exact oracle), so ``derive``
    refuses the gamma = 1 regime instead of releasing it."""
    import pytest

    from autoeif import derive
    from autoeif.mdp.average_reward import average_reward_dr_ope_model

    m = average_reward_dr_ope_model()
    with pytest.raises(ValueError, match="average-reward"):
        derive(m.estimand)


def test_average_reward_operator_uses_deviation_sentinel():
    """For γ=1 the operator's resolvent_apply emits the deviation
    sentinel, not the resolvent sentinel."""
    from autoeif.mdp.average_reward import average_reward_dr_ope_model
    m = average_reward_dr_ope_model()
    g = sp.Function("g")(sp.Symbol("x"))
    out = m.operator.resolvent_apply(g)
    assert out.func is m.operator.deviation_apply_marker
