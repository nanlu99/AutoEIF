"""Zero-moment rewrites preserve free observation coordinates."""
import pytest
import sympy as sp

from autoeif import RV, ModelIdentity
from autoeif.symbols import JOINT_DENSITY


@pytest.mark.parametrize("kind", ["unconditional", "conditional"])
@pytest.mark.parametrize("power", [1, 3])
def test_external_coefficient_cannot_be_captured_by_a_moment(kind, power):
    y = RV("response", continuous=False).symbol()
    x = RV("covariate", continuous=False).symbol()
    density = JOINT_DENSITY(y, x)
    moment = y**power
    identity = (ModelIdentity.linear_combination_zero(integrand=moment)
                if kind == "unconditional" else
                ModelIdentity.conditional_moment_zero(residual=moment, conditioner=x))
    mass = sp.Integral(density, (y, -sp.oo, sp.oo), (x, -sp.oo, sp.oo))
    expression = 1 + moment * mass
    assert identity.apply(expression) == expression
    # Symmetric finite laws satisfy both odd zero moments, but this expression
    # is 1 + observed_y**power, which is not identically 1.
    for magnitude in (2, 5):
        assert sum(sp.Rational(1, 2)*v**power for v in (-magnitude, magnitude)) == 0
        assert 1 + magnitude**power != 1
    # Positive: split integral shards may still be combined with a true scalar.
    centered = 1 + sp.Integral(moment*density/2, *mass.limits)*2
    assert identity.apply(centered) == 1


@pytest.mark.parametrize("dimension", [1, 2])
@pytest.mark.parametrize("kind", ["expectation", "linear", "conditional"])
def test_zero_moment_identity_preserves_repeated_integrations(dimension, kind):
    variables = tuple(RV(f"coordinate{i}", continuous=False).symbol() for i in range(dimension))
    h = variables[0]
    density = JOINT_DENSITY(*variables)
    limits = tuple((v, -sp.oo, sp.oo) for v in variables)
    if kind == "expectation":
        identity = ModelIdentity.expectation_equals(integrand=h, equals=0)
    elif kind == "linear":
        identity = ModelIdentity.linear_combination_zero(integrand=h)
    else:
        identity = ModelIdentity.conditional_moment_zero(residual=h, conditioner=sp.S.Zero)
    invalid = 1 + 2*sp.Integral(h*density/2, *limits, limits[-1])
    assert identity.apply(invalid) == invalid
    assert identity.apply(1 + sp.Integral(h*density, *limits)) == 1
