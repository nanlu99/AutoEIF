"""Guards for a distribution-dependent exponent in the point-mass engine."""
import pytest
import sympy as sp

from autoeif import RV
from autoeif._pipeline.engine import UnsupportedNode, gateaux_diff
from autoeif.symbols import MARGINAL_DENSITY


def test_positive_fixed_base_keeps_moving_exponent_contribution():
    """A positive fixed base with the exponent f_Y(Y) keeps both the base and the
    exponent contribution (two-sided calculus control)."""
    y = RV("Y", continuous=True)
    f_y = MARGINAL_DENSITY[y.symbol()]
    exponent = f_y(y.symbol())
    de = sp.DiracDelta(y.symbol() - y.star()) - exponent

    assert sp.simplify(gateaux_diff(sp.Integer(2) ** exponent)
                       - sp.Integer(2) ** exponent * sp.log(2) * de) == 0


@pytest.mark.parametrize("base", [sp.Integer(0), sp.Integer(-2)])
def test_moving_exponent_refuses_nonpositive_fixed_base(base):
    y = RV("Y", continuous=True)
    exponent = MARGINAL_DENSITY[y.symbol()](y.symbol())

    with pytest.raises(UnsupportedNode, match="positive base"):
        gateaux_diff(sp.Pow(base, exponent, evaluate=False))
