"""SymPy tangent-space helpers remain expression-only, including known bad geometry."""
import pytest
import sympy as sp

from autoeif.dsl import EfficientScoreEstimand
from autoeif.lift import LiftRefused, lift_dsl_estimand
from autoeif.symbols import SymmetricFunction
from autoeif.tangent import IntersectionTangent, SymmetricLocationTangent, TangentSpace


class _Line(TangentSpace):
    def __init__(self, x, y, diagonal=False):
        super().__init__()
        self.x, self.y, self.diagonal = x, y, diagonal

    def project(self, score):
        a, b = sp.expand(score).coeff(self.x), sp.expand(score).coeff(self.y)
        return (a + b) * (self.x + self.y) / 2 if self.diagonal else a * self.x


@pytest.mark.parametrize("center", [sp.Integer(-2), sp.Rational(3, 2)])
def test_symmetric_pattern_shortcut_never_acquires_certificate_eligibility(center):
    x, theta = sp.symbols("measurement theta", real=True)
    density = SymmetricFunction("error_density")
    tangent = SymmetricLocationTangent(x, center, density)
    canonical = -sp.diff(density(x - center), x) / density(x - center)
    assert tangent.project(canonical) == 0
    # A constant multiple of the odd location score is odd, so the shortcut is
    # linear (2*canonical must not get an opaque atom, which would let a
    # reparametrised centre c*theta release a wrong EIF). Certification stays refused.
    assert tangent.project(2 * canonical) == 2 * tangent.project(canonical) == 0
    assert tangent.certification_scope()["eligible"] is False
    assert tangent.certification_scope()["status"] == "NON_CERTIFYING"
    estimand = EfficientScoreEstimand(parameter=theta, tangent_space=tangent,
                                     score_expr=2 * canonical)
    with pytest.raises(LiftRefused, match="CoxScoreOperator"):
        lift_dsl_estimand(estimand)


@pytest.mark.parametrize("swapped", [False, True])
def test_noncommuting_intersection_and_nonorthogonal_sum_are_noncertifying(swapped):
    x, y, theta = sp.symbols("x y theta", real=True)
    lines = [_Line(x, y), _Line(x, y, diagonal=True)]
    if swapped:
        lines.reverse()
    intersection = IntersectionTangent(lines)
    composed = intersection.project(x)
    assert composed != 0  # The true intersection of these two lines is {0}.
    assert sp.expand(intersection.project(composed) - composed) != 0
    summed = lines[0] + lines[1]
    assert sp.expand(summed.project(summed.project(x)) - summed.project(x)) != 0
    for tangent in (intersection, summed):
        assert tangent.certification_scope()["eligible"] is False
        estimand = EfficientScoreEstimand(parameter=theta, tangent_space=tangent, score_expr=x)
        with pytest.raises(LiftRefused, match="CoxScoreOperator"):
            lift_dsl_estimand(estimand)
