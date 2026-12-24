"""Bellman backward recursion: the two-stage named-nuisance aliases.

Hosts the aliases that fold the inner ``Expectation`` atoms of the two-stage
model into ``Q``, ``V``, ``EV_S0A0``, and ``U``; every other horizon uses the
stage-generic rules of :mod:`.stagewise`. Each two-stage alias reads a
full-history object as its Markov reading, an almost-sure equality in the Markov
model M2 only; each is scoped ``model="M2"``, so the identity loop refuses it on
an estimand that does not declare M2.
"""
from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import sympy as sp

from ...identities._core import ModelIdentity
from ...identities.equality import EqualityKind
from ...symbols import Expectation

if TYPE_CHECKING:
    from .._types import MDPModel


def _markov_scoped(ident: ModelIdentity) -> ModelIdentity:
    """``ident`` declared an almost-sure equality of the Markov model M2."""
    return dataclasses.replace(ident, equality=EqualityKind.ALMOST_SURE.value, model="M2")


def _Q_alias(*, model: "MDPModel") -> ModelIdentity:
    """Alias E[R | S_0, A_0, S_1, A_1] = Q(S_1, A_1) via the Markov property.

    The auto-recogniser folds the conditional ``E[R | S0=S0*, A0=A0*,
    S1=S1*, A1=A1*]`` into an :class:`autoeif.symbols.Expectation` atom;
    by the Markov assumption this conditional only depends on
    ``(S_1, A_1)``, so it is replaced by ``Q(S_1, A_1)``.
    """
    R = model.R
    S1 = model.S_list[1]
    A1 = model.A_list[1]
    S0 = model.S_list[0]
    A0 = model.A_list[0]

    rv, s0v, a0v, s1v, a1v = (
        R.symbol(), S0.symbol(), A0.symbol(), S1.symbol(), A1.symbol(),
    )
    s0s, a0s, s1s, a1s = S0.star(), A0.star(), S1.star(), A1.star()
    Q_fn = sp.Function("Q")

    return _markov_scoped(ModelIdentity.substitute(
        {
            Expectation(
                rv,
                sp.Eq(s0v, s0s),
                sp.Eq(a0v, a0s),
                sp.Eq(s1v, s1s),
                sp.Eq(a1v, a1s),
            ): Q_fn(s1s, a1s),
        },
        description="Markov: E[R | S0, A0, S1, A1] = Q(S1, A1)",
        assumptions=(
            "Markov property: future reward depends on history only through (S_t, A_t)",
            "definition: Q(s, a) = E_P[R | S_1 = s, A_1 = a]",
        ),
    ))


def _V_alias(*, model: "MDPModel") -> ModelIdentity:
    """Alias the inner conditional-expectation atom to V(S_1)/f_S0_A0_S1.

    After Q + ρ_t collapse, the residual Expectation atom

        ``Expectation(R · ρ_1(A_1, S_1*) / f_S0_A0_S1(...),
                       Eq(S_0, S_0*), Eq(A_0, A_0*), Eq(S_1, S_1*))``

    evaluates to ``V(S_1*) / f_S0_A0_S1(S_0*, A_0*, S_1*)`` because

    .. math::

        E\\bigl[R \\cdot \\rho_1 \\bigm| S_0, A_0, S_1\\bigr]
            = E_{\\pi^e}\\bigl[Q(S_1, A_1) \\bigm| S_1\\bigr] = V(S_1),

    by the Markov property and the importance-weighting identity. The
    simplification is encoded as a ``substitute`` over the structurally
    exact ``Expectation`` atom.
    """
    R = model.R
    S0 = model.S_list[0]
    A0 = model.A_list[0]
    S1 = model.S_list[1]
    A1 = model.A_list[1]

    rv, s0v, a0v, s1v, a1v = (
        R.symbol(), S0.symbol(), A0.symbol(), S1.symbol(), A1.symbol(),
    )
    s0s, a0s, s1s = S0.star(), A0.star(), S1.star()

    rho_1 = sp.Function("rho_1")
    f_S0_A0_S1 = sp.Function("f_S0_A0_S1")
    V_fn = sp.Function("V")

    # The inner Expectation atom (after auto-recognise + ρ_t collapse +
    # the inner ``S1 → S1*`` substitution from the conditioning equation).
    inner = Expectation(
        rv * rho_1(a1v, s1s) / f_S0_A0_S1(s0s, a0s, s1s),
        sp.Eq(s0v, s0s),
        sp.Eq(a0v, a0s),
        sp.Eq(s1v, s1s),
    )

    return _markov_scoped(ModelIdentity.substitute(
        {inner: V_fn(s1s) / f_S0_A0_S1(s0s, a0s, s1s)},
        description=(
            "V(S1) := E_{π^e}[Q(S1, A1) | S1]  (folded out of nested "
            "Expectation via importance-weighting + Markov)"
        ),
        assumptions=(
            "Markov property",
            "definition: V(s) = ∫ π^e(a|s) · Q(s, a) da",
            "importance-weighting: E[ρ_1 · g(A_1) | S_t] = ∫ π^e(a|S_t) g(a) da",
        ),
    ))


def _EV_S0A0_and_U_aliases(*, model: "MDPModel") -> ModelIdentity:
    """Alias the residual multi-variable Integrals to ``EV_S0A0`` and ``U``.

    After Q + V folding, two raw Integrals survive at the top of res.raw:

    * The "EV_S0A0 integral" — integrating R, A_1, S_1 (and the dummy
      marginalisation vars A1prime, Rprime) against the joint at fixed
      ``(S_0^*, A_0^*)``. By Markov + importance-weighting this equals
      ``f_{S_0A_0}(S_0^*, A_0^*) · E[V(S_1) | S_0^*, A_0^*]``.
    * The "U integral" — same as above but with one extra outer
      integration over ``A_0`` (and a ``ρ_0`` factor). This equals
      ``f_{S_0}(S_0^*) · U(S_0^*)``.

    Both substitutions are combined into one ``substitute`` identity,
    which replaces the two literal Integral patterns.
    """
    f = sp.Function("f")
    f_S0 = sp.Function("f_S0")
    f_S0_A0 = sp.Function("f_S0_A0")
    f_S0_A0_S1 = sp.Function("f_S0_A0_S1")
    EV_S0A0 = sp.Function("EV_S0A0")
    U_fn = sp.Function("U")
    rho_0 = sp.Function("rho_0")
    rho_1 = sp.Function("rho_1")

    S0 = model.S_list[0]
    A0 = model.A_list[0]
    S1 = model.S_list[1]
    A1 = model.A_list[1]
    R = model.R

    _s0v, a0v, s1v, a1v, rv = (
        S0.symbol(), A0.symbol(), S1.symbol(), A1.symbol(), R.symbol(),
    )
    s0s, a0s = S0.star(), A0.star()

    # Dummy marginalisation variables (must match the names produced by
    # ``_build_marginal_ratios_h2`` in ``autoeif.mdp._estimand``).
    a1p = sp.Symbol("A1prime", real=True)
    rp = sp.Symbol("Rprime", real=True)

    # --- EV_S0A0 integral LHS ---
    ev_integrand = (
        rv
        * f(s0s, a0s, s1v, a1v, rv)
        * f(s0s, a0s, s1v, a1p, rp)
        * rho_1(a1v, s1v)
        / f_S0_A0_S1(s0s, a0s, s1v)
    )
    ev_lhs = sp.Integral(
        ev_integrand,
        (a1p, -sp.oo, sp.oo),
        (rp, -sp.oo, sp.oo),
        (rv, -sp.oo, sp.oo),
        (a1v, -sp.oo, sp.oo),
        (s1v, -sp.oo, sp.oo),
    )
    ev_rhs = f_S0_A0(s0s, a0s) * EV_S0A0(s0s, a0s)

    # --- U integral LHS ---
    u_integrand = (
        rv
        * f(s0s, a0v, s1v, a1v, rv)
        * f(s0s, a0v, s1v, a1p, rp)
        * rho_0(a0v, s0s)
        * rho_1(a1v, s1v)
        / f_S0_A0_S1(s0s, a0v, s1v)
    )
    u_lhs = sp.Integral(
        u_integrand,
        (a1p, -sp.oo, sp.oo),
        (rp, -sp.oo, sp.oo),
        (rv, -sp.oo, sp.oo),
        (a1v, -sp.oo, sp.oo),
        (s1v, -sp.oo, sp.oo),
        (a0v, -sp.oo, sp.oo),
    )
    u_rhs = f_S0(s0s) * U_fn(s0s)

    return _markov_scoped(ModelIdentity.substitute(
        {ev_lhs: ev_rhs, u_lhs: u_rhs},
        description=(
            "alias the residual multi-variable joint integrals to "
            "f_S0_A0 · EV_S0A0  and  f_S0 · U"
        ),
        assumptions=(
            "Markov property",
            "definition: U(s_0) = ∫ π^e(a_0|s_0) · E[V(S_1) | s_0, a_0] da_0",
            "definition: EV_S0A0(s_0, a_0) = E_P[V(S_1) | S_0 = s_0, A_0 = a_0]",
            "importance-weighting + tower property",
        ),
    ))


def _bellman_recursion_for_horizon(*, model: "MDPModel"):
    """Return the Bellman backward recursion identity list for H stages.

    One stage, and three or more: the stage-generic full-history rules
    (:mod:`.stagewise`), generated from the coordinate record -- the reward regression
    ``Q_T := E[R | H_a(T)]`` and the last stage's value ``V_T := E[R ρ_T | H_s(T)]``,
    then, from stage ``T−1`` back to the root ``U``, the intermediate regression
    ``Q_t := E[V_{t+1} | H_a(t)]`` and the sequential value ``V_t := E[ρ_t V_{t+1} |
    H_s(t)]`` (:func:`.stagewise.stagewise_bellman_rules`, the Bellman part of
    :func:`.stagewise.stagewise_bundle`; at one stage ``[Q, U]``). Two stages: the
    two-stage bundle ``[_Q_alias, _V_alias, _EV_S0A0_and_U_aliases]`` (Markov
    reading).
    """
    from .stagewise import checked_coordinates, stagewise_bellman_rules

    coords = checked_coordinates(model)
    if model.horizon == 2:
        return [
            _Q_alias(model=model),
            _V_alias(model=model),
            _EV_S0A0_and_U_aliases(model=model),
        ]
    return stagewise_bellman_rules(coords)


__all__ = [
    "_Q_alias",
    "_V_alias",
    "_EV_S0A0_and_U_aliases",
    "_bellman_recursion_for_horizon",
]
