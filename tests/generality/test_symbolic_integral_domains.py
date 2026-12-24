"""Distributional rewrites must preserve measure, multiplicity and domain."""
import pytest
import sympy as sp

from autoeif import RV
from autoeif._pipeline.engine import UnsupportedNode, gateaux_diff
from autoeif._pipeline.refolder import _refold_marginal_subintegrals
from autoeif._pipeline.sifter import sift
from autoeif.identities.expectation_recognition import recognise_expectations
from autoeif.symbols import JOINT_DENSITY, register_perturbed_atom


@pytest.mark.parametrize("slope,root,order", [(2, 3, 0), (-3, -2, 0), (2, 1, 1), (-3, 2, 2)])
def test_affine_delta_jacobian_and_derivatives(slope, root, order):
    x = RV("dose", continuous=True).symbol()
    h = x**4 + 3*x**2 + 2*x + 1
    expression = sp.Integral(h * sp.DiracDelta(slope*(x-root), order), (x, -sp.oo, sp.oo))
    expected = (-1)**order * sp.diff(h, x, order).subs(x, root) / (abs(slope)*sp.Integer(slope)**order)
    assert sift(expression) == expected
    # Omitting the Jacobian is an observable mutation on both coordinates.
    assert expected != (-1)**order * sp.diff(h, x, order).subs(x, root)


@pytest.mark.parametrize("body", [lambda x: sp.DiracDelta(x**2-1),
                                      lambda x: 1/sp.DiracDelta(x-2),
                                      lambda x: sp.sin(sp.DiracDelta(x-2))])
def test_nonaffine_or_nonlinearly_embedded_delta_is_retained(body):
    x = sp.Symbol("position", real=True)
    expression = sp.Integral(body(x), (x, -sp.oo, sp.oo))
    assert sift(expression) == expression


@pytest.mark.parametrize("bounds,root", [((0, 1), 2), ((0, 1), 0), ((-2, 3), 1)])
def test_bounded_sifting_requires_a_separate_boundary_rule(bounds, root):
    x = sp.Symbol("position", real=True)
    expression = sp.Integral((x+1)*sp.DiracDelta(x-root), (x, *bounds))
    assert sift(expression) == expression


@pytest.mark.parametrize("bounds", [(0, 1), (-2, 4)])
def test_recognizer_does_not_drop_truncation(bounds):
    x = RV("signal", continuous=True).symbol()
    expression = sp.Integral(JOINT_DENSITY(x), (x, *bounds))
    assert recognise_expectations(expression) == expression


def test_recognizer_does_not_normalise_diagonal_joint_density():
    RV("signal", continuous=False)
    RV("stratum", continuous=False)
    u = sp.Symbol("diagonal", real=True)
    expression = sp.Integral(JOINT_DENSITY(u, u), (u, -sp.oo, sp.oo))
    assert recognise_expectations(expression) == expression
    # Two independent exact finite laws: diagonal mass is not total mass.
    for weights in [(1, 2, 3, 4), (4, 1, 2, 5)]:
        diagonal = sp.Rational(weights[0]+weights[3], sum(weights))
        assert diagonal != 1


def test_marginal_refolding_does_not_discard_an_extra_integration():
    x, y = (RV(name).symbol() for name in ("signal", "stratum"))
    u = sp.Symbol("extra", real=True)
    expression = sp.Integral(JOINT_DENSITY(x, y), (y, -sp.oo, sp.oo), (u, -sp.oo, sp.oo))
    assert _refold_marginal_subintegrals(expression) == expression


@pytest.mark.parametrize("moving_slot", ["lower", "upper", "argument"])
def test_engine_refuses_unsupported_moving_domains(moving_slot):
    x = sp.Symbol("position", real=True)
    moving = sp.Function("moving_mass")
    register_perturbed_atom(moving, lambda *args: sp.S.One)
    if moving_slot == "argument":
        density = sp.Function("moving_density")
        register_perturbed_atom(density, lambda *args: sp.S.One)
        expression = density(moving())
    else:
        bounds = (moving(), 3) if moving_slot == "lower" else (0, moving())
        expression = sp.Integral(1, (x, *bounds))
    with pytest.raises(UnsupportedNode, match="(limit|argument)"):
        gateaux_diff(expression)


def test_deep_sifting_does_not_leak_an_inner_bound_root():
    x, y = sp.symbols("outer inner", real=True)
    h, p = sp.Function("h"), sp.Function("p")
    expression = sp.Integral(h(x)*sp.Integral(p(y)*sp.DiracDelta(x-y),
                             (y, 0, 1)), (x, -sp.oo, sp.oo))
    # An unsupported interchange must retain the original lexical scope.
    assert sift(expression) == expression
    assert y not in sift(expression).free_symbols


def test_sifting_preserves_another_limits_coordinate_dependency():
    x, y = sp.symbols("outer inner", real=True)
    expression = sp.Integral((y+1)*sp.DiracDelta(x-2), (y, 0, x), (x, -sp.oo, sp.oo))
    assert sift(expression) == expression


def test_deep_sifting_does_not_erase_repeated_distribution_factors():
    x, y, z = sp.symbols("outer inner1 inner2", real=True)
    delta = sp.DiracDelta(x-2)
    expression = sp.Integral(sp.Integral(delta, (y, 0, 1)) *
                             sp.Integral(delta, (z, 0, 1)), (x, -sp.oo, sp.oo))
    assert sift(expression) == expression


def test_delta_root_substitution_does_not_capture_a_sibling_dummy():
    x, y = sp.symbols("outer inner", real=True)
    h = sp.Function("h")
    expression = sp.Integral(sp.DiracDelta(x-y)*sp.Integral(h(x, y), (y, 0, 1)),
                             (x, -sp.oo, sp.oo))
    out = sift(expression)
    assert y in out.free_symbols
    assert out.dummy_eq(sp.Integral(h(y, x), (x, 0, 1)))


@pytest.mark.parametrize("slope", [2, -3])
def test_jacobian_rule_mutation_is_detected(monkeypatch, slope):
    from autoeif._pipeline import sifter
    original = sifter._try_sift_one

    def omit_jacobian(body, var):
        out = original(body, var)
        return out*abs(slope) if out is not None else out

    monkeypatch.setattr(sifter, "_try_sift_one", omit_jacobian)
    with pytest.raises(AssertionError):
        test_affine_delta_jacobian_and_derivatives(slope, 3, 0)


@pytest.mark.parametrize("order,deep", [(1, False), (0, True)])
def test_other_sift_branches_preserve_free_root_coordinates(order, deep):
    x = RV("outer", continuous=True).symbol()
    y, z = sp.symbols("root_dummy nesting_dummy", real=True)
    h = sp.Function("h")
    delta = sp.DiracDelta(x-y, order)
    if deep:
        delta = sp.Integral(delta, (z, 0, 1))
    body = delta*sp.Integral(h(x, y), (y, 0, 1))
    out = sift(sp.Integral(body, (x, -sp.oo, sp.oo)))
    assert y in out.free_symbols
    assert all(lim[0] != y for it in out.atoms(sp.Integral) for lim in it.limits)


@pytest.mark.parametrize("dimension", [1, 2])
def test_total_density_normalisation_preserves_repeated_binders(dimension):
    from autoeif._pipeline.refolder import _collapse_total_density_to_unity
    variables = tuple(RV(f"coordinate{i}").symbol() for i in range(dimension))
    limits = tuple((v, -sp.oo, sp.oo) for v in variables)
    valid = sp.Integral(JOINT_DENSITY(*variables), *limits)
    invalid = sp.Integral(JOINT_DENSITY(*variables), *limits, limits[-1])
    assert _collapse_total_density_to_unity(valid) == 1
    assert _collapse_total_density_to_unity(invalid) == invalid


@pytest.mark.parametrize("slope,order", [(2, 0), (-3, 0), (1, 1)])
def test_counting_coordinates_do_not_borrow_continuous_delta_rules(slope, order):
    x = RV("count", continuous=False).symbol()
    expression = sp.Integral(x**2*sp.DiracDelta(slope*(x-1), order), (x, -sp.oo, sp.oo))
    assert sift(expression) == expression


@pytest.mark.parametrize("continuous,slope,order", [
    (False, 2, 0), (False, -3, 0), (False, 1, 1),
    (True, 2, 0), (True, 1, 1),
])
def test_alpha_renamed_coordinates_require_positive_measure_evidence(continuous, slope, order):
    from autoeif._pipeline.compiler import _alpha_rename_bound

    x = RV("coordinate", continuous=continuous).symbol()
    expression = sp.Integral((x+1)*sp.DiracDelta(slope*(x-1), order), (x, -sp.oo, sp.oo))
    aliased = _alpha_rename_bound(expression, {x})
    # Default refolding has no raw-binding collector. A real Dummy alone is
    # not evidence of its originating coordinate's reference measure.
    assert sift(aliased) == aliased
