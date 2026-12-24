"""B01's formula validated along a regular score path on a CONTINUOUS law.

B01's counterexample only exists for continuous X, and the benchmark's finite-law
harness cannot represent that -- which is why its numerical axis says
NOT_ATTEMPTED. That is a limitation of one harness, not a reason the check cannot
be done, so it is done here on an explicit continuous law with controlled
quadrature.

What is checked is the derivative representation

    d/dt theta(P_t)|_{t=0}  ==  E_P[ phi(O) s(O) ]

for the formula AutoEIF returns, which is retained unchanged:

    phi(O) = R * p_0(X) / (p(X) e(X)) * (Y - m(X)).

This is not a formal proof. It is an independent
check of one representation identity along one stated path. Nothing here
asks Lean to re-prove Psi -> DPsi.

The law
-------
    X ~ Uniform(0, 1)                      p(x) = 1
    R | X = x ~ Bernoulli(e(x)),  e(x) = 1/2 + x/4
    Y | R = 1, X = x  =  m(x) + eps,  m(x) = x,  eps = +-1 w.p. 1/2
    p_0(x) = 2x on (0, 1)                  fixed, known, integrates to 1

    theta(P) = int_0^1 m(x) p_0(x) dx = int_0^1 x * 2x dx = 2/3

Conditions, all satisfied by construction and asserted below:
  * positivity    -- e(x) in [1/2, 3/4], bounded away from 0 and 1 on the support
  * domination    -- p_0 << p; both live on (0, 1) where p = 1 > 0
  * integrability -- p_0/p = 2x <= 2 is bounded, and sigma^2(x) = 1 is finite
  * regular path  -- the score is bounded, so P_t is a valid law for |t| < 1

The path
--------
    s(O) = 1{R = 1} (Y - m(X)) h(X),   h(x) = x

E[s] = 0 and E[s | X] = 0, so the X-marginal and the propensity are unchanged:
the path moves ONLY the outcome regression, which is the direction B01's
argument is about. Along it m_t(x) = m(x) + t h(x) exactly.
"""
from __future__ import annotations

import pytest

N_GRID = 20001          # odd, for composite Simpson


def p_x(x):             # X-marginal density
    return 1.0


def e_x(x):             # propensity, bounded away from 0 and 1
    return 0.5 + x / 4.0


def m_x(x):             # outcome regression E[Y | R=1, X=x]
    return x


def p0_x(x):            # fixed, known reference density
    return 2.0 * x


def h_x(x):             # the score's covariate factor
    return x


def _simpson(f, a=0.0, b=1.0, n=N_GRID):
    """Composite Simpson on a fixed grid; deterministic, no RNG."""
    assert n % 2 == 1
    step = (b - a) / (n - 1)
    total = 0.0
    for i in range(n):
        x = a + i * step
        w = 1 if i in (0, n - 1) else (4 if i % 2 == 1 else 2)
        total += w * f(x)
    return total * step / 3.0


# ------------------------------------------------------------- the law holds

def test_law_satisfies_its_stated_conditions():
    for i in range(0, 101):
        x = i / 100.0
        assert 0.5 <= e_x(x) <= 0.75                      # positivity
        assert p_x(x) > 0                                 # domination denominator
        assert abs(p0_x(x) / p_x(x)) <= 2.0 + 1e-12       # bounded RN derivative
    assert abs(_simpson(p0_x) - 1.0) < 1e-9               # p_0 is a density
    assert abs(_simpson(p_x) - 1.0) < 1e-9


def test_target_value():
    assert abs(_simpson(lambda x: m_x(x) * p0_x(x)) - 2.0 / 3.0) < 1e-9


# ------------------------------------------------------- the formula is sane

def _phi(x, r, y):
    """B01's returned formula, retained exactly as AutoEIF produces it."""
    return r * p0_x(x) / (p_x(x) * e_x(x)) * (y - m_x(x))


def test_phi_has_mean_zero_under_P():
    def inner(x):
        return (e_x(x) * 0.5
                * (_phi(x, 1, m_x(x) + 1) + _phi(x, 1, m_x(x) - 1))
                + (1 - e_x(x)) * _phi(x, 0, 0.0))
    assert abs(_simpson(lambda x: inner(x) * p_x(x))) < 1e-9


# --------------------------------------------- the derivative representation

def _score(x, r, y):
    return (y - m_x(x)) * h_x(x) if r == 1 else 0.0


def test_score_is_a_valid_regular_score():
    """Mean zero overall AND conditionally, so the path is the intended one."""
    def cond(x):
        return e_x(x) * 0.5 * (_score(x, 1, m_x(x) + 1) + _score(x, 1, m_x(x) - 1))
    for i in range(0, 101):
        assert abs(cond(i / 100.0)) < 1e-12
    assert abs(_simpson(lambda x: cond(x) * p_x(x))) < 1e-12


def _e_phi_s():
    def inner(x):
        return e_x(x) * 0.5 * (
            _phi(x, 1, m_x(x) + 1) * _score(x, 1, m_x(x) + 1)
            + _phi(x, 1, m_x(x) - 1) * _score(x, 1, m_x(x) - 1))
    return _simpson(lambda x: inner(x) * p_x(x))


def test_derivative_representation_holds_along_the_path():
    """E[phi s] == d theta/dt, both computed from the law.

    Neither side is obtained by substituting into AutoEIF's expression.
    """
    lhs = _e_phi_s()
    rhs = _simpson(lambda x: p0_x(x) * h_x(x))
    assert abs(lhs - rhs) < 1e-8
    assert abs(lhs - 2.0 / 3.0) < 1e-8


@pytest.mark.parametrize("t", [0.2, 0.05, 0.01, -0.05, -0.2])
def test_finite_difference_of_theta_matches_the_same_quantity(t):
    """A second, cruder route to d theta/dt, as a cross-check on the first."""
    def theta(tt):
        return _simpson(lambda x: (m_x(x) + tt * h_x(x)) * p0_x(x))
    slope = (theta(t) - theta(-t)) / (2 * t)
    assert abs(slope - _e_phi_s()) < 1e-8


def test_a_wrong_formula_fails_the_same_check():
    """Non-vacuity: drop the p_0/p weight and the identity must break.

    Without this, passing would only show the check is satisfiable, not that it
    discriminates.
    """
    def wrong_phi(x, r, y):
        return r / e_x(x) * (y - m_x(x))          # un-reweighted AIPW term
    def inner(x):
        return e_x(x) * 0.5 * (
            wrong_phi(x, 1, m_x(x) + 1) * _score(x, 1, m_x(x) + 1)
            + wrong_phi(x, 1, m_x(x) - 1) * _score(x, 1, m_x(x) - 1))
    lhs = _simpson(lambda x: inner(x) * p_x(x))
    rhs = _simpson(lambda x: p0_x(x) * h_x(x))
    assert abs(lhs - rhs) > 0.1                   # int x = 1/2 vs int 2x^2 = 2/3


def test_this_is_not_presented_as_a_formal_proof():
    """The check's own scope, asserted so it cannot drift in the docs."""
    doc = __doc__ or ""
    assert "not a formal proof" in doc
    assert "asks Lean to re-prove Psi -> DPsi" in doc
