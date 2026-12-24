"""Input validators on dsl.py dataclasses (defensive guards).

Verifies:
- ``EfficientScoreEstimand.__post_init__`` enforces "exactly one of
  ``score_expr`` or ``log_density``".
- ``ImplicitEstimand.__post_init__`` rejects parameters that do not
  appear in the moment equation's ``free_symbols``.
- The happy path (a valid ImplicitEstimand) constructs without error.

These guards only fire on invalid inputs and never on valid ones.
"""
import pytest
import sympy as sp

from autoeif import RV, E, EfficientScoreEstimand, ImplicitEstimand


def test_efficient_score_requires_one_of_score_or_logdensity_neither():
    """Constructing with neither ``score_expr`` nor ``log_density`` raises."""
    with pytest.raises(ValueError, match="exactly one"):
        EfficientScoreEstimand(parameter=sp.Symbol("theta"), tangent_space=None)


def test_efficient_score_requires_one_of_score_or_logdensity_both():
    """Constructing with both ``score_expr`` and ``log_density`` raises."""
    x = sp.Symbol("x")
    with pytest.raises(ValueError, match="exactly one"):
        EfficientScoreEstimand(
            parameter=sp.Symbol("theta"),
            tangent_space=None,
            score_expr=x,
            log_density=sp.log(x),
        )


def test_implicit_estimand_rejects_param_absent_from_equation():
    """β does not appear in equation ``x`` — must be flagged immediately."""
    with pytest.raises(ValueError, match="does not appear"):
        ImplicitEstimand(parameter=sp.Symbol("beta"), equation=sp.Symbol("x"))


def test_implicit_estimand_happy_path_constructs():
    """A moment equation that mentions β constructs without error."""
    Y = RV("Y", continuous=True)
    beta = sp.Symbol("beta")
    eq = E(beta * Y.symbol())  # an Expectation node — exotic, but valid
    # Should not raise. (Expectation may not expose .free_symbols cleanly;
    # the validator's defensive try/except keeps this construction path
    # open.)
    psi = ImplicitEstimand(parameter=beta, equation=eq)
    assert psi.parameter is beta
    assert psi.equation is eq

    # Also: a plain sp.Expr equation that does mention β.
    x = sp.Symbol("x")
    psi2 = ImplicitEstimand(parameter=beta, equation=beta * x - 1)
    assert psi2.parameter is beta
