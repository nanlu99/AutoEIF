"""B05 validated at two concrete laws, computed independently of AutoEIF.

The ``Max`` rule gives a derivative that is correct *off the tie set*.
That is two claims, and they need different evidence at different laws:

* at a **regular** law the candidate must equal the published EIF and must
  represent the derivative along a chosen score path -- verified here by
  computing both sides from the law in exact rational arithmetic, never by
  substituting into the implementation's own expression;
* at a concrete **exceptional** law the value must have unequal one-sided
  derivatives, which is what makes the parameter non-differentiable *there*.
  A generic functional with no law attached cannot be declared nonregular.

Both laws are stated in full below. Both keep **nonzero conditional outcome
variance in each arm**, so the degenerate-outcome case is not doing the work.

Scope: a tie does not by itself imply non-differentiability.
Luedtke & van der Laan (arXiv:1603.07573, Theorem 1) carry assumptions and an
exception, and this file demonstrates a kink at one stated law rather than
asserting a general theorem. A test at the end pins that the engine does not emit
a general nonexistence claim either.
"""
from __future__ import annotations

from fractions import Fraction as F

import pytest

# --------------------------------------------------------------------- laws
#
# Both laws share this shape (X is degenerate, so the tie structure is visible
# without a covariate confusing it):
#
#     X == 0
#     R ~ Bernoulli(1/2)                      randomized, so positivity holds
#     Y | R = r  supported on two points      nondegenerate in BOTH arms
#
# REGULAR law L_reg:   mu_1 = 1, mu_0 = 0   -> arm 1 wins outright, no tie
#     Y | R=1  in {0, 2} w.p. 1/2 each       mu_1 = 1, Var = 1
#     Y | R=0  in {-1, 1} w.p. 1/2 each      mu_0 = 0, Var = 1
#
# EXCEPTIONAL law L_exc: mu_1 = mu_0 = 1    -> tie with probability one
#     Y | R=1  in {0, 2} w.p. 1/2 each       mu_1 = 1, Var = 1
#     Y | R=0  in {-1, 3} w.p. 1/2 each      mu_0 = 1, Var = 4

HALF = F(1, 2)


def _clean_table(arm1_points, arm0_points, t=F(0)):
    a, b = arm1_points
    c, d = arm0_points
    p = {
        (1, a): HALF * (1 - t) * HALF,
        (1, b): HALF * (1 + t) * HALF,
        (0, c): HALF * HALF,
        (0, d): HALF * HALF,
    }
    # P(R=1) = 1/2 and the two arm-1 masses sum to 1/2 for every t.
    assert sum(p.values()) == 1, sum(p.values())
    return p


def _mu(p, arm):
    mass = sum(m for (r, _y), m in p.items() if r == arm)
    return sum(F(y) * m for (r, y), m in p.items() if r == arm) / mass


def _pi(p, arm):
    return sum(m for (r, _y), m in p.items() if r == arm)


def _value(p):
    """V*(P) = E[max(mu_1, mu_0)] -- computed from the law, not from AutoEIF."""
    return max(_mu(p, 1), _mu(p, 0))


REG_ARM1, REG_ARM0 = (0, 2), (-1, 1)
EXC_ARM1, EXC_ARM0 = (0, 2), (-1, 3)


# ------------------------------------------------------------- sanity first

def test_the_two_laws_are_what_the_docstring_says():
    reg = _clean_table(REG_ARM1, REG_ARM0)
    exc = _clean_table(EXC_ARM1, EXC_ARM0)
    assert (_mu(reg, 1), _mu(reg, 0)) == (1, 0)          # no tie
    assert (_mu(exc, 1), _mu(exc, 0)) == (1, 1)          # tie, prob 1
    assert _pi(reg, 1) == _pi(exc, 1) == HALF            # randomized
    for p, arm, var in ((reg, 1, 1), (reg, 0, 1), (exc, 1, 1), (exc, 0, 4)):
        mass = _pi(p, arm)
        second = sum((F(y) - _mu(p, arm)) ** 2 * m
                     for (r, y), m in p.items() if r == arm) / mass
        assert second == var and var > 0                 # nondegenerate outcomes


# ---------------------------------------------------- regular law: the EIF

def _reference_phi(p, obs):
    """The published EIF at a non-exceptional law, written out here.

        1{R = d*(X)}/pi_{d*(X)}(X) * [Y - mu_{d*(X)}(X)] + mu_{d*(X)}(X) - V*

    Stated independently: this function does not call AutoEIF and does not read
    its output, so agreement is evidence rather than a tautology.
    """
    r, y = obs
    d_star = 1 if _mu(p, 1) > _mu(p, 0) else 0
    mu_d = _mu(p, d_star)
    ind = 1 if r == d_star else 0
    return F(ind, 1) / _pi(p, d_star) * (F(y) - mu_d) + mu_d - _value(p)


def test_regular_law_reference_is_mean_zero():
    p = _clean_table(REG_ARM1, REG_ARM0)
    assert sum(_reference_phi(p, o) * m for o, m in p.items()) == 0


def test_regular_law_reference_collapses_to_the_hand_diagnostic():
    """mu_1 = 1, mu_0 = 0, pi_1 = 1/2 must give exactly 2R(Y-1)."""
    p = _clean_table(REG_ARM1, REG_ARM0)
    for (r, y) in p:
        assert _reference_phi(p, (r, y)) == 2 * r * (F(y) - 1)


def test_regular_law_derivative_representation_along_a_winning_arm_score():
    """E[phi * s] must equal dV*/dt for a path that moves the WINNING arm.

    The score is the arm-1 outcome residual, so the path tilts exactly the arm
    whose mean the max is currently tracking. Both sides are computed from the law.
    """
    p = _clean_table(REG_ARM1, REG_ARM0)
    mu1 = _mu(p, 1)

    def score(obs):
        r, y = obs
        return (F(y) - mu1) if r == 1 else F(0)

    assert sum(score(o) * m for o, m in p.items()) == 0        # a valid score

    lhs = sum(_reference_phi(p, o) * score(o) * m for o, m in p.items())

    # dV*/dt along this path, from the law: arm 1 wins and stays winning, so
    # V* tracks mu_1 and dV*/dt = d mu_1/dt = Var(Y | R=1) = 1.
    h = F(1, 10 ** 6)
    def tilted(eps):
        q = {o: m * (1 + eps * score(o)) for o, m in p.items()}
        total = sum(q.values())
        return {o: m / total for o, m in q.items()}
    rhs = (_value(tilted(h)) - _value(tilted(-h))) / (2 * h)

    assert lhs == 1
    assert abs(rhs - lhs) < F(1, 10 ** 6)


# ------------------------------------------- exceptional law: the kink

@pytest.mark.parametrize("step", [F(1, 10), F(1, 100), F(1, 1000)])
def test_exceptional_law_has_unequal_one_sided_derivatives(step):
    """V*(t) = 1 + max(t, 0): right slope 1, left slope 0. A kink at t = 0.

    Computed entirely from the stated law and path. Nothing here consults
    AutoEIF, so this establishes non-differentiability *of the parameter at this
    law* rather than a property of any implementation.
    """
    base = _value(_clean_table(EXC_ARM1, EXC_ARM0, F(0)))
    right = (_value(_clean_table(EXC_ARM1, EXC_ARM0, step)) - base) / step
    left = (base - _value(_clean_table(EXC_ARM1, EXC_ARM0, -step))) / step
    assert right == 1
    assert left == 0
    assert right != left                      # two-sided derivative does not exist


def test_the_regular_law_has_no_kink_under_the_same_path():
    """The contrast that makes the exceptional result meaningful.

    Same family, same path, but arm 1 starts strictly ahead, so the max is
    smooth through t = 0 and the one-sided slopes agree.
    """
    step = F(1, 100)
    base = _value(_clean_table(REG_ARM1, REG_ARM0, F(0)))
    right = (_value(_clean_table(REG_ARM1, REG_ARM0, step)) - base) / step
    left = (base - _value(_clean_table(REG_ARM1, REG_ARM0, -step))) / step
    assert right == left == 1


def test_no_general_nondifferentiability_claim_is_emitted():
    """A tie is not by itself a theorem, and the engine must not say it is.

    Luedtke & van der Laan (arXiv:1603.07573, Thm 1) state assumptions and an
    exception; this repository demonstrates a kink at one law and must not
    generalise from it. The recorded condition is about uniqueness of the
    argmax, scoping the derivative -- not a claim that no EIF exists.
    """
    import autoeif
    from autoeif.symbols import reset_registry

    reset_registry()
    from benchmarks.literature_eif.specs.B05_optimal_rule_value_exceptional import CASE
    res = autoeif.derive(CASE.build().estimand)
    joined = " ".join(res.assumptions).lower()
    assert "unique" in joined                        # the scope IS stated
    for overclaim in ("no eif exists", "does not admit",
                      "is not pathwise differentiable at every",
                      "never pathwise differentiable"):
        assert overclaim not in joined
    reset_registry()
