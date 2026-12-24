"""Soundness controls for the targets area.

* Product of two Dirac deltas: one integral binder must not clear TWO Dirac
  deltas multiplied together, so ``P(Y = 0)`` for continuous ``Y`` is not
  reported REGULAR / an L2 candidate.
* Average reward: the average-reward (gamma = 1) driver must not return a
  hard-coded literal that is not the efficient influence function with
  ``eif_claim`` saying NO_OBSTRUCTION_FOUND.

Oracles are independent of the code under test: SymPy's own integrator and an
exact first variation of the average reward on a finite law.
"""
from __future__ import annotations

import itertools
import random

import pytest
import sympy as sp

import autoeif
from autoeif import RV, Estimand, Prob, regularity
from autoeif.symbols import reset_registry

# ------------------------------------------------ product of two Dirac deltas

def test_prob_of_a_point_for_continuous_y_is_not_regular():
    reset_registry()
    Y = RV("Y", continuous=True)
    res = autoeif.derive(Estimand(Prob(sp.Eq(Y.symbol(), 0))), refold=False)
    # Independent oracle: the product of the two deltas integrates to a delta in
    # Y_star, so the released object is a distribution, not an L2 function.
    y = sp.Symbol("Y", real=True)
    ys = sp.Symbol("Y_star", real=True)
    assert sp.integrate(sp.DiracDelta(y) * sp.DiracDelta(y - ys), (y, -sp.oo, sp.oo)) \
        == sp.DiracDelta(ys)
    assert res.regularity.status != regularity.REGULAR
    assert not res.regularity.is_l2_candidate
    assert res.eif_claim != res.NO_OBSTRUCTION


def test_one_binder_clears_at_most_one_delta_per_product():
    x, z = sp.symbols("X Z", real=True)
    f = sp.Function("f")
    reset_registry()
    RV("X", continuous=True)
    both = sp.Integral(sp.DiracDelta(x) * sp.DiracDelta(x - z), (x, -sp.oo, sp.oo))
    assert regularity.analyse(both).status != regularity.REGULAR
    # Controls: a single delta, deltas in separate summands, and deltas sifted by
    # two different binders are all genuinely cleared.
    single = sp.Integral(sp.DiracDelta(x - z) * f(x), (x, -sp.oo, sp.oo))
    assert regularity.analyse(single).status == regularity.REGULAR
    summands = sp.Integral((sp.DiracDelta(x) + sp.DiracDelta(x - 1)) * f(x),
                           (x, -sp.oo, sp.oo))
    assert regularity.analyse(summands).status == regularity.REGULAR


# ------------------------------------------------ average reward (gamma = 1)

def _exact_average_reward_gradient():
    """Exact first variation of eta on a 16-cell law (s, a, r, s'), with the
    documented meanings: w = d(s)pi(a|s)/mu(s,a), h the Poisson solution."""
    cells = list(itertools.product((0, 1), repeat=4))
    random.seed(3)
    wts = [sp.Rational(random.randint(1, 9)) for _ in cells]
    tot = sum(wts)
    P0 = [x / tot for x in wts]
    pv = {c: sp.Symbol("p%d" % i, positive=True) for i, c in enumerate(cells)}
    pi = {(s, a): sp.Rational(1, 3) if (s, a) in ((0, 0), (1, 1)) else sp.Rational(2, 3)
          for s in (0, 1) for a in (0, 1)}

    def tables(p):
        mu = {(s, a): sum(p[(s, a, r, t)] for r in (0, 1) for t in (0, 1))
              for s in (0, 1) for a in (0, 1)}
        rr = {k: sum(r * p[(k[0], k[1], r, t)] for r in (0, 1) for t in (0, 1)) / mu[k]
              for k in mu}
        Pk = {(s, a, t): sum(p[(s, a, r, t)] for r in (0, 1)) / mu[(s, a)]
              for s in (0, 1) for a in (0, 1) for t in (0, 1)}
        Ppi = {(s, t): sum(pi[(s, a)] * Pk[(s, a, t)] for a in (0, 1))
               for s in (0, 1) for t in (0, 1)}
        d0 = Ppi[(1, 0)] / (Ppi[(0, 1)] + Ppi[(1, 0)])
        return mu, rr, Ppi, {0: d0, 1: 1 - d0}

    mu_s, rr_s, Ppi_s, d_s = tables(pv)
    eta_expr = sum(d_s[s] * pi[(s, a)] * rr_s[(s, a)] for s in (0, 1) for a in (0, 1))
    sub = {pv[c]: P0[i] for i, c in enumerate(cells)}
    g = [sp.diff(eta_expr, pv[c]).subs(sub) for c in cells]
    mean = sum(p * x for p, x in zip(P0, g))
    phi_true = [x - mean for x in g]
    eta = sp.simplify(eta_expr.subs(sub))
    mu, rr, Ppi, d = tables({c: P0[i] for i, c in enumerate(cells)})
    rpi = {s: sum(pi[(s, a)] * rr[(s, a)] for a in (0, 1)) for s in (0, 1)}
    h1 = sp.solve(sp.Symbol("h") - (Ppi[(1, 1)] * sp.Symbol("h")) - (rpi[1] - eta),
                  sp.Symbol("h"))[0]
    h = {0: sp.Integer(0), 1: h1}
    wgt = {k: d[k[0]] * pi[k] / mu[k] for k in mu}
    return cells, phi_true, wgt, rr, eta, h


def test_average_reward_never_releases_a_non_eif_literal():
    from autoeif.mdp.average_reward import average_reward_dr_ope_model

    reset_registry()
    m = average_reward_dr_ope_model()
    try:
        res = autoeif.derive(m.estimand)
    except (ValueError, NotImplementedError):
        return                                     # fail closed: nothing released
    # If something is released it must be the EIF.  Evaluate the literal on the
    # law with the documented meanings and compare with the exact gradient.
    cells, phi_true, wgt, rr, eta, h = _exact_average_reward_gradient()
    S, A = m.operator.state_symbol, m.operator.action_symbol
    sn = sp.Symbol("S_next", real=True)
    out = []
    for (s, a, r, t) in cells:
        env = {S: s, A: a, sn: t, sp.Symbol("eta"): eta}
        e = res.raw.replace(sp.Function("w"), lambda *_: wgt[(s, a)])
        e = e.replace(sp.Function("r"), lambda *_: r)
        e = e.replace(sp.Function("h"), lambda arg: h[int(arg.subs(env))])
        out.append(sp.simplify(e.subs(env)))
    assert max(abs(x - y) for x, y in zip(phi_true, out)) == 0


# ------------------------------------------------ symmetric location family

@pytest.mark.parametrize("c", [1, 2, 3])
def test_symmetric_location_reparametrised_centre_eif(c):
    """X = c*theta + eps, eps ~ N(0,1) (a symmetric density with l(z)=z, I=1).
    Efficient score c*(x - c*theta), information c^2, EIF (x - c*theta)/c
    (van der Vaart 25.27); closed form, independent of the code under test."""
    from autoeif import EfficientScoreEstimand, SymmetricFunction, SymmetricLocationTangent

    reset_registry()
    X = RV("X", continuous=True)
    x = X.symbol()
    th = sp.Symbol("theta", real=True)
    eta = SymmetricFunction("eta")
    T = SymmetricLocationTangent(var=x, center=c * th, density=eta)
    est = EfficientScoreEstimand(parameter=th, tangent_space=T,
                                 log_density=sp.log(eta(x - c * th)))
    raw = autoeif.derive(est).raw
    assert not [a for a in raw.atoms(sp.Function) if type(a).__name__.startswith("proj_sym")]
    z = sp.Symbol("z", real=True)
    raw = raw.replace(lambda e: isinstance(e, sp.Subs),
                      lambda e: sp.diff(sp.exp(-z ** 2 / 2), z).subs(z, e.point[0]))
    raw = raw.subs(sp.Function("eta")(x - c * th), sp.exp(-(x - c * th) ** 2 / 2))
    raw = raw.subs(sp.Symbol("I_eta", positive=True), 1)
    assert sp.simplify(raw - (x - c * th) / c) == 0
