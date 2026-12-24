"""Residual orthogonality requires normalized integration weights."""
import pytest
import sympy as sp

from autoeif import RV
from autoeif._pipeline.sifter import sift
from autoeif.symbols import JOINT_DENSITY


@pytest.mark.parametrize("shift", [1, 3])
def test_unnormalized_weight_is_not_a_probability_measure(shift):
    x = sp.Symbol("signal", real=True)
    weight = sp.exp(-(x-shift)**2)
    moment = sp.Integral(x*weight, (x, -sp.oo, sp.oo))
    expression = sp.Integral((x-moment)*weight, (x, -sp.oo, sp.oo))
    out = sift(expression)
    assert out != 0
    assert sp.simplify(out.doit() - shift*(sp.sqrt(sp.pi)-sp.pi)) == 0


@pytest.mark.parametrize("power", [1, 3])
def test_normalized_conditional_residual_still_cancels(power):
    x, z = RV("signal").symbol(), RV("stratum").symbol()
    density = JOINT_DENSITY(x, z)
    marginal = sp.Integral(density, (x, -sp.oo, sp.oo))
    weight = density/marginal
    moment = sp.Integral(x**power*weight, (x, -sp.oo, sp.oo))
    expression = sp.Integral((x**power-moment)*weight, (x, -sp.oo, sp.oo))
    assert sift(expression) == 0


@pytest.mark.parametrize("power", [1, 3])
def test_weighted_mean_coefficient_is_not_captured_as_a_second_moment(power):
    x = RV("signal", continuous=False).symbol()
    density = JOINT_DENSITY(x)
    moment = sp.Integral(x**power*density, (x, -sp.oo, sp.oo))
    expression = sp.Integral((x**(2*power)-x**power*moment)*density, (x, -sp.oo, sp.oo))
    assert sift(expression) != 0
    # Independent symmetric two-point law: this is a positive variance.
    assert sum(sp.Rational(1, 2)*v**(2*power) for v in (-2, 2)) == 2**(2*power)
