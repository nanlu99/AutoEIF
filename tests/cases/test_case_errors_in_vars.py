"""Case test: Example 25.5 — errors-in-variables.

Setup
-----
Latent ``Z``; observed ``X1 = Z + e``, ``X2 = α + β Z + f`` with ``e, f``
independent mean-zero noise.  Estimand of interest is ``β`` defined
implicitly by an ``ImplicitEstimand`` score equation.

This is a research-grade EIF derivation; only structural
assertions are made — the implicit score lowers without error and references the
appropriate observation stars.
"""
from __future__ import annotations

import sympy as sp

from autoeif import RV, E, ImplicitEstimand, Model
from autoeif._pipeline.compiler import lower
from autoeif._pipeline.engine import gateaux_diff


def _build_model():
    X1 = RV("X1", continuous=True)
    X2 = RV("X2", continuous=True)
    Z = RV("Z", continuous=True)
    alpha, beta = sp.symbols("alpha beta", real=True)
    model = Model(
        rvs=(X1, X2, Z),
        constraints=(
            sp.Eq(X1.symbol(), Z.symbol() + sp.Symbol("e", real=True)),
            sp.Eq(
                X2.symbol(),
                alpha + beta * Z.symbol() + sp.Symbol("f", real=True),
            ),
        ),
        observe=(X1, X2),
    )
    return model, X1, X2, Z, alpha, beta


def test_errors_in_variables_implicit_score_lowers():
    model, X1, X2, Z, alpha, beta = _build_model()
    # Method-of-moments style score: E[ X1 (X2 - α - β X1) ] = 0
    # (Naive OLS on observed; a textbook starting-point for EIV diagnostics.)
    score_eq = E(X1.symbol() * (X2.symbol() - alpha - beta * X1.symbol()))
    impl = ImplicitEstimand(parameter=beta, equation=score_eq)
    psi = model.to_estimand(impl)
    lowered = lower(psi.expr)
    assert lowered is not None

    diffed = gateaux_diff(lowered)
    free = diffed.free_symbols
    # Both observed star symbols must appear after Gateaux differentiation.
    assert X1.star() in free
    assert X2.star() in free
    # β must remain as a free symbol — the EIF for an implicit estimand is
    # an expression in β, the score, and the observation stars.
    assert beta in free


def test_errors_in_variables_model_records_constraints():
    model, *_ = _build_model()
    assert len(model.constraints) == 2
    assert model.observe is not None
    assert {rv.name for rv in model.observe} == {"X1", "X2"}
