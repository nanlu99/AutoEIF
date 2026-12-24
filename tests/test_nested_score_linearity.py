"""Nested score sums remain linear after baseline rational normalization."""
import pytest
import sympy as sp

from autoeif.dsl import RV
from autoeif.score_calculus._algebra import raw_ring_normalise
from autoeif.score_calculus.score_action import NotReducible, reduce_dominated_jet
from autoeif.symbols import JOINT_DENSITY, get_star, is_continuous, reset_registry


@pytest.mark.parametrize("coefficient", [1, -2])
def test_nested_linear_score_branches_are_collected_without_changing_scope(coefficient):
    reset_registry()
    x, y = RV("U", continuous=True).symbol(), RV("V", continuous=True).symbol()
    score = sp.Function("score")
    density = JOINT_DENSITY(x, y)
    first = sp.Integral(x*density*score(x, y), (x, -sp.oo, sp.oo))
    second = sp.Integral(x**2*density*score(x, y), (x, -sp.oo, sp.oo))
    multiplier = coefficient*y/(1+y**2)
    jet = sp.Integral(multiplier*(first+second), (y, -sp.oo, sp.oo))
    action = reduce_dominated_jet(
        jet, rvs=(x, y), stars={x.name: get_star(x), y.name: get_star(y)},
        is_continuous=is_continuous, score=score)
    assert raw_ring_normalise(action.representer-multiplier*(x+x**2)) == 0
    assert not action.representer.has(score)
    steps = [step for step in action.trace if step.rule == "expand_nested_score_linear_sums"]
    assert steps and all(step.before_sha256 != step.after_sha256 for step in steps)
    assert any("split summand" in obligation for obligation in action.obligations)


def test_product_of_score_integrals_remains_nonlinear_and_refused():
    reset_registry()
    x = RV("U", continuous=True).symbol()
    score = sp.Function("score")
    first = sp.Integral(x*JOINT_DENSITY(x)*score(x), (x, -sp.oo, sp.oo))
    second = sp.Integral(x**2*JOINT_DENSITY(x)*score(x), (x, -sp.oo, sp.oo))
    with pytest.raises(NotReducible, match="multiple score|nonlinear|score action"):
        reduce_dominated_jet(
            first*second, rvs=(x,), stars={x.name: get_star(x)},
            is_continuous=is_continuous, score=score)
