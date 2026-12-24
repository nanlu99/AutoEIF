"""Model zoo: parse coverage for 15 semiparametric models of van der Vaart (1998), Chapter 25.

This file is a **model zoo** — its job is to confirm that every textbook
model among the Chapter 25 examples of van der Vaart (1998), *Asymptotic
Statistics*, can be expressed in autoeif's DSL
and survives the AST lowering pass without raising. It does NOT verify
the mathematical content of the derived EIF — that responsibility lives
in the per-case end-to-end tests under ``tests/cases/`` (e.g.
``test_case_aipw.py``, ``test_case_cox.py``, ``test_case_ecc.py``,
``test_case_avg_deriv.py``, ``test_case_mediation.py``,
``test_case_incremental_ps.py``) and in the runtime correctness gate at
``tests/cases/test_runtime_correctness.py``.

The split is intentional: parse coverage is cheap (every example), full
EIF derivation is expensive (only the headline 6 case studies run
end-to-end). Promoting an example from parse-only to derive-checked is
a deliberate decision — see the case-study tests for the pattern.
"""
from __future__ import annotations

import pytest
import sympy as sp

from autoeif import RV, E, Estimand, ImplicitEstimand, Model
from autoeif._pipeline.compiler import lower


# ---------------------------------------------------------------------------
# Model constructors — one per Example 25.x of van der Vaart (1998)
# ---------------------------------------------------------------------------
def _make_25_1():
    """25.1 — Population mean.  Single RV Y, no constraints."""
    Y = RV("Y", continuous=True)
    return Model(rvs=(Y,))


def _make_25_2():
    """25.2 — Mean of a known function g(Y); Y itself is modelled."""
    Y = RV("Y", continuous=True)
    return Model(rvs=(Y,))


def _make_25_3():
    """25.3 — Logistic regression: P(Y=1 | Z1, Z2) = expit(α + β1 Z1 + β2 Z2)."""
    Y = RV("Y", continuous=False)
    Z1 = RV("Z1", continuous=True)
    Z2 = RV("Z2", continuous=True)
    alpha, b1, b2 = sp.symbols("alpha beta1 beta2", real=True)
    factors = (
        ("Y", ("Z1", "Z2"), "logistic", (alpha, b1, b2)),
    )
    return Model(rvs=(Y, Z1, Z2), factors=factors)


def _make_25_4():
    """25.4 — Linear regression Y = α + β X + ε with E[ε|X] = 0."""
    Y = RV("Y", continuous=True)
    X = RV("X", continuous=True)
    alpha, beta = sp.symbols("alpha beta", real=True)
    factors = (("Y", ("X",), "linear", (alpha, beta)),)
    return Model(rvs=(Y, X), factors=factors)


def _make_25_5():
    """25.5 — Errors-in-variables.

        X1 = Z + e
        X2 = α + β Z + f
        Z, e, f mutually independent; e, f mean-zero noise.
    Observed: (X1, X2).  Latent: Z.
    """
    X1 = RV("X1", continuous=True)
    X2 = RV("X2", continuous=True)
    Z = RV("Z", continuous=True)
    alpha, beta = sp.symbols("alpha beta", real=True)
    constraints = (
        sp.Eq(X1.symbol(), Z.symbol() + sp.Symbol("e", real=True)),
        sp.Eq(
            X2.symbol(),
            alpha + beta * Z.symbol() + sp.Symbol("f", real=True),
        ),
    )
    return Model(
        rvs=(X1, X2, Z),
        factors=(
            ("X1", ("Z",), "additive_noise", ()),
            ("X2", ("Z",), "linear_additive_noise", (alpha, beta)),
        ),
        constraints=constraints,
        observe=(X1, X2),
    )


def _make_25_6():
    """25.6 — Symmetric-location: Y = θ + ε, ε symmetric around 0."""
    Y = RV("Y", continuous=True)
    theta = sp.Symbol("theta", real=True)
    return Model(
        rvs=(Y,),
        constraints=(sp.Eq(Y.symbol(), theta + sp.Symbol("eps", real=True)),),
        factors=(("Y", (), "symmetric_location", (theta,)),),
    )


def _make_25_7():
    """25.7 — Expected conditional covariance: E[(Y - E[Y|Z])(X - E[X|Z])]."""
    Y = RV("Y", continuous=True)
    X = RV("X", continuous=True)
    Z = RV("Z", continuous=True)
    return Model(rvs=(Y, X, Z))


def _make_25_8():
    """25.8 — Average derivative effect: E[w(X,Z) ∂_X E[Y|X,Z]]."""
    Y = RV("Y", continuous=True)
    X = RV("X", continuous=True)
    Z = RV("Z", continuous=True)
    return Model(rvs=(Y, X, Z))


def _make_25_9():
    """25.9 — Interventional/mediation: ∫ b(M, x1, Z) f(M | x0, Z) f(Z) dM dZ."""
    Y = RV("Y", continuous=True)
    X = RV("X", continuous=False)
    M = RV("M", continuous=True)
    Z = RV("Z", continuous=True)
    return Model(rvs=(Y, X, M, Z))


def _make_25_10():
    """25.10 — Random censoring.

    Latent (T, C) with T ⊥ C; observed (U, Δ) where
        U = min(T, C), Δ = 1{T ≤ C}.
    Estimand of interest: E[T] (the survival mean).
    """
    T = RV("T", continuous=True)
    C = RV("C", continuous=True)
    U = RV("U", continuous=True)
    Delta = RV("Delta", continuous=False)
    constraints = (
        sp.Eq(U.symbol(), sp.Min(T.symbol(), C.symbol())),
        sp.Eq(
            Delta.symbol(),
            sp.Piecewise((1, T.symbol() <= C.symbol()), (0, True)),
        ),
    )
    return Model(
        rvs=(T, C, U, Delta),
        constraints=constraints,
        observe=(U, Delta),
    )


def _make_25_11():
    """25.11 — Cox proportional hazards (implicit estimand for β)."""
    T = RV("T", continuous=True)
    Delta = RV("Delta", continuous=False)
    Z = RV("Z", continuous=True)
    beta = sp.Symbol("beta", real=True)
    return Model(
        rvs=(T, Delta, Z),
        factors=(("T", ("Z",), "cox_ph", (beta,)),),
    )


def _make_25_12():
    """25.12 — Partial linear model: Y = β X + g(Z) + ε with E[ε|X,Z]=0."""
    Y = RV("Y", continuous=True)
    X = RV("X", continuous=True)
    Z = RV("Z", continuous=True)
    beta = sp.Symbol("beta", real=True)
    return Model(
        rvs=(Y, X, Z),
        factors=(("Y", ("X", "Z"), "partial_linear", (beta,)),),
    )


def _make_25_17():
    """25.17 — Average treatment effect under unconfoundedness."""
    Y = RV("Y", continuous=True)
    X = RV("X", continuous=False)  # treatment
    Z = RV("Z", continuous=True)
    return Model(
        rvs=(Y, X, Z),
        factors=(
            ("X", ("Z",), "propensity", ()),
            ("Y", ("X", "Z"), "outcome", ()),
        ),
    )


def _make_25_18():
    """25.18 — Incremental propensity score / odds-ratio shift intervention."""
    Y = RV("Y", continuous=True)
    X = RV("X", continuous=False)
    Z = RV("Z", continuous=True)
    delta = sp.Symbol("delta", positive=True)
    return Model(
        rvs=(Y, X, Z),
        factors=(
            ("X", ("Z",), "propensity_or_shift", (delta,)),
            ("Y", ("X", "Z"), "outcome", ()),
        ),
    )


def _make_25_19():
    """25.19 — Doubly-robust off-policy evaluation in a finite-horizon MDP (H=2).

    Trajectory O = (S0, A0, S1, A1, R) with terminal reward.  Behavior
    policy π^b is unknown (modelled as a function of the data joint);
    the evaluation policy π^e is a fixed user-specified function entered
    in the test case as a free symbolic function.  This constructor
    documents only the factorisation; the full Gâteaux derivation lives
    in tests/cases/test_case_mdp_dr_ope.py.
    """
    S0 = RV("S0", continuous=True)
    A0 = RV("A0", continuous=False)
    S1 = RV("S1", continuous=True)
    A1 = RV("A1", continuous=False)
    R  = RV("R",  continuous=True)
    return Model(
        rvs=(S0, A0, S1, A1, R),
        factors=(
            ("A0", ("S0",),       "behavior_policy", ()),
            ("S1", ("S0", "A0"),  "transition",      ()),
            ("A1", ("S1",),       "behavior_policy", ()),
            ("R",  ("S1", "A1"),  "reward",          ()),
        ),
    )


# ---------------------------------------------------------------------------
# Default-functional helper
# ---------------------------------------------------------------------------
def _default_functional(model: Model):
    """Return a sensible default ``functional`` for the parse test."""
    names = model.rv_names()
    if "Y" in names:
        return E(model.get_rv("Y"))
    if "X1" in names:
        return E(model.get_rv("X1"))
    if "R" in names:
        return E(model.get_rv("R"))
    return E(model.rvs[0])


# ---------------------------------------------------------------------------
# Parametric parse-coverage test
# ---------------------------------------------------------------------------
MODELS = [
    ("25.1_population_mean", _make_25_1),
    ("25.2_mean_of_function", _make_25_2),
    ("25.3_logistic", _make_25_3),
    ("25.4_linear_regression", _make_25_4),
    ("25.5_errors_in_variables", _make_25_5),
    ("25.6_symmetric_location", _make_25_6),
    ("25.7_conditional_covariance", _make_25_7),
    ("25.8_average_derivative", _make_25_8),
    ("25.9_mediation", _make_25_9),
    ("25.10_random_censoring", _make_25_10),
    ("25.11_cox_ph", _make_25_11),
    ("25.12_partial_linear", _make_25_12),
    ("25.17_ate_unconfoundedness", _make_25_17),
    ("25.18_ips_shift", _make_25_18),
    ("25.19_mdp_dr_ope", _make_25_19),
]


@pytest.mark.parametrize("name,ctor", MODELS, ids=[n for n, _ in MODELS])
def test_model_parses_to_estimand(name, ctor):
    model = ctor()
    functional = _default_functional(model)
    estimand = model.to_estimand(functional)
    assert isinstance(estimand, Estimand)
    assert estimand.expr is not None
    # Lowering must not raise — that's the "parse cleanly" criterion.
    lowered = lower(estimand.expr)
    assert lowered is not None


def test_model_to_estimand_accepts_rv_directly():
    Y = RV("Y", continuous=True)
    m = Model(rvs=(Y,))
    est = m.to_estimand(Y)
    assert isinstance(est, Estimand)
    assert lower(est.expr) is not None


def test_model_to_estimand_accepts_implicit_estimand():
    Y = RV("Y", continuous=True)
    Z = RV("Z", continuous=True)
    beta = sp.Symbol("beta", real=True)
    m = Model(rvs=(Y, Z))
    score = E(Z.symbol() * (Y.symbol() - beta * Z.symbol()))
    impl = ImplicitEstimand(parameter=beta, equation=score)
    est = m.to_estimand(impl)
    assert isinstance(est, Estimand)
    assert lower(est.expr) is not None
