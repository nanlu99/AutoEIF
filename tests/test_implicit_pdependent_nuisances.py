"""Implicit estimating equations whose score depends on P through nuisances.

The class
---------
``θ(P)`` is the root of ``M(P, θ) = E_P[U(O, θ, η_P)] = 0`` where ``η_P`` is a
collection of P-dependent nuisance functionals, possibly parameterised
(``S(t; θ)``, a risk set at time ``t``). It is recognised from the dependency
structure of the lowered score -- :func:`autoeif.provenance.provenance_of`
reports that ``U`` varies with ``P`` -- and never from the name of a model.

The two derivatives
-------------------
The influence function is ``-(∂_θ M)^{-1} D_P M`` and the two factors are
different derivatives of the same object::

    ∂_θ M  at fixed P   -- through every θ, INCLUDING those inside η_P
    D_P M  at fixed θ   -- through the outer law AND through η_P

Each has a test below in which the naive version -- ignoring θ inside η, or
freezing η -- gives a different, checkable, wrong answer.
"""
from __future__ import annotations

import pytest
import sympy as sp

import autoeif
from autoeif import RV, E, Fixed, ImplicitEstimand, Nuisance, Prob
from autoeif._pipeline.compiler import lower
from autoeif.symbols import all_rvs, reset_registry


@pytest.fixture(autouse=True)
def _clean_registry():
    reset_registry()
    yield
    reset_registry()


def _class_note(res):
    return any("P-dependent nuisances" in a for a in res.assumptions)


# ---------------------------------------------------------------------------
# parameterised nuisances: the call site evaluates the family, capture-free
# ---------------------------------------------------------------------------
def test_a_parameterised_nuisance_is_evaluated_at_the_observation_without_capture():
    """``S(T)`` for ``S(t) = E[e^{βX} 1{T ≥ t}]`` must leave ``T`` free.

    The lowered body integrates over ``T``. Substituting ``t → T`` blindly
    would bind the observation's time inside the risk-set integral, turning
    "the risk set at my event time" into a constant. The integration variable
    is renamed instead, and the observation's ``T`` survives free.
    """
    T = RV("T", continuous=True)
    X = RV("X", continuous=True)
    beta = sp.Symbol("beta", real=True)
    t = sp.Symbol("t", real=True)
    S0 = Nuisance("S0", E(sp.exp(beta * X.symbol()) * sp.Heaviside(T.symbol() - t, 1)),
                  params=(t,))
    unfolded = lower(S0(T.symbol()))
    assert T.symbol() in unfolded.free_symbols
    assert t not in unfolded.free_symbols
    bound = {lim[0] for n in sp.preorder_traversal(unfolded)
             if isinstance(n, sp.Integral) for lim in n.limits}
    assert T.symbol() not in bound, "the observation's T must not be a bound variable"


def test_a_parameterised_nuisance_rejects_the_wrong_arity():
    T = RV("T", continuous=True)
    t = sp.Symbol("t", real=True)
    S0 = Nuisance("S0", E(sp.Heaviside(T.symbol() - t, 1)), params=(t,))
    with pytest.raises(ValueError, match="parameter"):
        S0()
    with pytest.raises(ValueError, match="parameter"):
        S0(1, 2)


# ---------------------------------------------------------------------------
# D_P at fixed θ: the perturbation must propagate through η_P
# ---------------------------------------------------------------------------
def _ipw_weighted_mean(*, freeze: bool):
    """``E[(Y − θ) R / e(X)] = 0`` with ``e = P(R=1|X)`` -- an unseen member.

    With the propensity P-dependent this is the AIPW influence function; with
    it frozen it is the IPW one. They differ by the augmentation term.
    """
    Y = RV("Y", continuous=True)
    R = RV("R", continuous=False)
    X = RV("X", continuous=True)
    theta = sp.Symbol("theta", real=True)
    x, r, y = X.symbol(), R.symbol(), Y.symbol()
    if freeze:
        e = Fixed("e")
        score = (y - theta) * r / e(x)
    else:
        e = Nuisance("e", Prob(sp.Eq(r, 1), given=(x,)))
        score = (y - theta) * r / e(x)
    return theta, ImplicitEstimand(parameter=theta, equation=E(score))


def test_the_class_is_recognised_from_dependency_structure():
    _, psi = _ipw_weighted_mean(freeze=False)
    res = autoeif.derive(psi)
    assert _class_note(res)
    assert any("defining relation" in a for a in res.assumptions)


def test_freezing_the_nuisance_leaves_the_class_and_changes_the_answer():
    """The near-miss and the mutation in one: a fixed weight is a Z-estimator.

    Freezing the propensity is exactly the error of computing ``D_P`` through
    the outer law only. It is not in the class, and it gives a different
    influence function, so 'propagation through η_P' is a measured property.
    """
    theta, frozen = _ipw_weighted_mean(freeze=True)
    res_frozen = autoeif.derive(frozen)
    assert not _class_note(res_frozen)
    reset_registry()
    theta, live = _ipw_weighted_mean(freeze=False)
    res_live = autoeif.derive(live)
    assert _class_note(res_live)
    assert sp.simplify(res_live.raw - res_frozen.raw) != 0


def test_the_unseen_member_yields_the_augmented_influence_function():
    """``R (Y − μ)/e + μ − θ`` with ``μ = E[Y | R = 1, X]`` -- the AIPW form.

    Checked as an identity of functions on the observation: the derived
    expression minus the augmented form must simplify to zero once the
    conditional regression is written in the same lowered vocabulary.
    """
    theta, psi = _ipw_weighted_mean(freeze=False)
    res = autoeif.derive(psi)
    Y = [rv for rv in all_rvs() if rv.name == "Y"][0]
    R = [rv for rv in all_rvs() if rv.name == "R"][0]
    X = [rv for rv in all_rvs() if rv.name == "X"][0]
    from autoeif.symbols import get_star

    ys, rs, xs = get_star(Y), get_star(R), get_star(X)
    # the derived object is written in the engine's own spelling; compare
    # numerically on a finite law instead of trusting a symbolic normal form
    from fractions import Fraction

    law = {  # (Y, R, X) -> mass, X binary, Y in {0, 2}
        (0, 0, 0): 2, (2, 0, 0): 1, (0, 1, 0): 3, (2, 1, 0): 2,
        (0, 0, 1): 1, (2, 0, 1): 2, (0, 1, 1): 1, (2, 1, 1): 4,
    }
    tot = sum(law.values())
    law = {k: Fraction(v, tot) for k, v in law.items()}

    def P(**c):
        return sum((m for k, m in law.items()
                    if all(k[("Y", "R", "X").index(n)] == v for n, v in c.items())),
                   Fraction(0))

    def e(x):
        return P(R=1, X=x) / P(X=x)

    def mu(x):
        return sum((Fraction(k[0]) * m for k, m in law.items() if k[1] == 1 and k[2] == x),
                   Fraction(0)) / P(R=1, X=x)

    theta_true = sum((mu(x) * P(X=x) for x in (0, 1)), Fraction(0))
    from benchmarks.literature_eif.specs.E00_common import FiniteEvaluator

    class _Law:
        coords = ("Y", "R", "X")

        def support(self):
            return [({n: Fraction(k[i]) for i, n in enumerate(self.coords)}, m)
                    for k, m in law.items()]

        def values(self, name):
            return sorted({k[self.coords.index(name)] for k in law})

        def prob(self, pred):
            return sum((m for k, m in law.items()
                        if pred({n: k[i] for i, n in enumerate(self.coords)})), Fraction(0))

        def marginal_prob(self, values):
            return P(**values)

    for point in law:
        obs = dict(zip(("Y", "R", "X"), point))
        got = FiniteEvaluator(_Law(), obs, {"theta": theta_true}).value(res.raw)
        y, r, x = point
        want = Fraction(r) * (Fraction(y) - mu(x)) / e(x) + mu(x) - theta_true
        assert got == want, (point, got, want)
    del ys, rs, xs


# ---------------------------------------------------------------------------
# ∂_θ at fixed P: the θ inside a parameterised nuisance counts
# ---------------------------------------------------------------------------
def test_theta_inside_a_parameterised_nuisance_reaches_the_jacobian():
    """``U = Y − θ − ν_θ(X)`` with ``ν_θ(x) = E[θ² X | X = x] = θ² x``.

    ``∂_θ E[U] = −1 − 2θ E[X]``. A Jacobian that stopped at the θ visible in
    ``U`` itself would report ``−1``. The two differ, so the test is a
    measurement and not a tautology.
    """
    from autoeif.implicit import derive_implicit

    Y = RV("Y", continuous=True)
    X = RV("X", continuous=True)
    theta = sp.Symbol("theta", real=True)
    nu = Nuisance("nu", E(theta ** 2 * X.symbol(), given=(X.symbol(),)), params=())
    score = Y.symbol() - theta - nu(X.symbol())
    psi = ImplicitEstimand(parameter=theta, equation=E(score))
    lowered = lower(psi.equation)
    jac = sp.simplify(sp.diff(lowered, theta))
    naive = sp.simplify(sp.diff(lower(E(Y.symbol() - theta)), theta))
    assert not naive.has(theta), "the visible θ enters linearly: no θ in the naive Jacobian"
    extra = sp.simplify(jac - naive)
    assert extra != 0 and extra.has(theta), "θ inside the nuisance must reach ∂_θ M"
    # And the full route uses the complete Jacobian: the influence function
    # carries the 2θE[X] term in its denominator.
    eif = derive_implicit(psi)
    assert eif.has(theta)
    denominators = [n for n in sp.preorder_traversal(eif) if isinstance(n, sp.Pow) and n.exp < 0]
    assert any(d.has(theta) for d in denominators)


def test_D_P_at_fixed_theta_does_not_differentiate_theta():
    """The perturbation derivative treats θ as a constant, by construction."""
    from autoeif._pipeline.engine import gateaux_diff

    Y = RV("Y", continuous=True)
    theta = sp.Symbol("theta", real=True)
    assert gateaux_diff(theta ** 2 * Y.symbol()) == 0


# ---------------------------------------------------------------------------
# near-miss: a fixed weight makes an ordinary Z-estimator
# ---------------------------------------------------------------------------
def test_a_fixed_weight_m_estimator_is_not_in_the_class_and_has_the_sandwich_form():
    Y = RV("Y", continuous=True)
    X = RV("X", continuous=True)
    theta = sp.Symbol("theta", real=True)
    w = Fixed("w")
    psi = ImplicitEstimand(parameter=theta, equation=E(w(X.symbol()) * (Y.symbol() - theta)))
    res = autoeif.derive(psi)
    assert not _class_note(res)
    from autoeif.symbols import get_star

    ys, xs = get_star(Y.symbol()), get_star(X.symbol())
    # −U(o*)/∂_θE[U] = w(X*)(Y* − θ)/E[w(X)]
    num = w(xs) * (ys - theta)
    assert sp.simplify(sp.expand(res.raw * (-lower(E(-w(X.symbol()))) ) - num)) == 0 or \
        sp.simplify(res.raw / num).free_symbols.isdisjoint({ys})


# ---------------------------------------------------------------------------
# the Cox score through the public surface
# ---------------------------------------------------------------------------
def _cox():
    T = RV("T", continuous=True)
    Delta = RV("Delta", continuous=False)
    X = RV("X", continuous=True)
    beta = sp.Symbol("beta", real=True)
    t = sp.Symbol("t", real=True)
    x, T_, d = X.symbol(), T.symbol(), Delta.symbol()
    at_risk = sp.Heaviside(T_ - t, 1)
    S0 = Nuisance("S0", E(sp.exp(beta * x) * at_risk), params=(t,))
    S1 = Nuisance("S1", E(x * sp.exp(beta * x) * at_risk), params=(t,))
    score = d * (x - S1(T_) / S0(T_))
    return beta, T, Delta, X, ImplicitEstimand(parameter=beta, equation=E(score))


def test_the_cox_score_is_statable_and_derives_through_the_public_surface():
    beta, T, Delta, X, psi = _cox()
    res = autoeif.derive(psi)
    stars = {T.star(), Delta.star(), X.star()}
    assert stars <= res.raw.free_symbols
    assert beta in res.raw.free_symbols
    assert _class_note(res)


def test_the_cox_influence_function_has_no_bartlett_residual():
    """Every term of the derived object carries the observation.

    The centring term ``E_P[U]`` re-expressed through the nuisances is a
    point-mass-FREE term. By
    construction there is none left -- every summand of the numerator mentions
    a star symbol -- which is what "the defining relation was applied" means.
    """
    beta, T, Delta, X, psi = _cox()
    res = autoeif.derive(psi)
    stars = {T.star(), Delta.star(), X.star()}
    numer, _ = sp.fraction(sp.together(res.raw))
    for term in sp.Add.make_args(sp.expand(numer)):
        assert term.free_symbols & stars, f"point-mass-free term survived: {term}"


def test_the_cox_score_evaluates_the_risk_sets_at_the_observed_time():
    """``S_k(T*)`` appears: the risk set is at the event time, not a free ``t``."""
    beta, T, Delta, X, psi = _cox()
    res = autoeif.derive(psi)
    t = sp.Symbol("t", real=True)
    assert t not in res.raw.free_symbols
    names = {f.func.__name__ for f in res.raw.atoms(sp.Function)}
    assert {"S0", "S1"} & names or res.raw.has(T.star())


def test_parameterised_nuisance_call_sites_are_named_back_structurally():
    """No renamed bound variable survives; the risk sets read as ``S0(·)``.

    The unfolded call site is an integral whose bound variables are dummies
    and whose argument is baked in. It is recognised back up to alpha-
    equivalence with the parameter as a wildcard, so the output is written in
    the declared names both at the observation (``S0(T*)``) and inside the
    propagated average (``S0(T)``), and no dummy ever reaches an atom.
    """
    beta, T, Delta, X, psi = _cox()
    res = autoeif.derive(psi)
    names = {f.func.__name__ for f in res.raw.atoms(sp.Function)}
    assert {"S0", "S1"} <= names, names
    leaked = {s for s in res.raw.free_symbols if "bound" in s.name}
    assert not leaked, f"renamed bound variable leaked: {leaked}"
    for atom in res.raw.atoms(sp.Function):
        if atom.func.__name__ == "Expectation":
            inner = {s.name for s in atom.args[0].free_symbols}
            assert not any("bound" in n for n in inner), atom
