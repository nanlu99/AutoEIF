"""Estimand builders for the MDP DR-OPE add-on.

Four builders are exported:

* ``build_dr_ope_estimand_finite_H(horizon=H, ...)`` — the parametric
  builder used by ``mdp_dr_ope_model`` for arbitrary finite ``H``: it allocates
  the coordinates in trajectory order and emits the trajectory IPW estimand
  ``Ψ = E_P[(∏_t ρ_t) R]`` together with the per-stage marginal-ratio
  expressions for ``π^b_t``;
* ``build_policy_value_estimand(S_list, A_list, R, pi_e)`` — the same
  construction over GIVEN coordinates, shared with the typed kind
  ``trajectory_policy_value``;
* ``build_two_stage_policy_value_estimand(S_list, A_list, R, pi_e)`` — the
  two-stage construction (``mdp_dr_ope_model(horizon=2)``);
* ``_build_marginal_ratios_h2(...)`` — the H=2 helper behind
  ``build_two_stage_policy_value_estimand``: it writes the marginal ratios as
  literal Integral fractions.
"""
from __future__ import annotations

from typing import List

import sympy as sp

from ..dsl import RV
from ..symbols import JOINT_DENSITY


# ---------------------------------------------------------------------------
# Two-stage builder.
# ---------------------------------------------------------------------------
def _build_marginal_ratios_h2(S0v, A0v, S1v, A1v, Rv):
    """Build π^b_0 and π^b_1 as literal Integral-fraction expressions.

    Each integrated coordinate is integrated out under its own primed dummy
    (:func:`_prime_for`: ``S1 → S1prime``), so the construction is the same for
    any coordinate names.
    """
    f = JOINT_DENSITY  # f(S0, A0, S1, A1, R)

    a0p = _prime_for(A0v)
    s1p = _prime_for(S1v)
    a1p = _prime_for(A1v)
    rp = _prime_for(Rv)

    f_S0_A0 = sp.Integral(
        sp.Integral(
            sp.Integral(f(S0v, A0v, s1p, a1p, rp), (s1p, -sp.oo, sp.oo)),
            (a1p, -sp.oo, sp.oo),
        ),
        (rp, -sp.oo, sp.oo),
    )

    f_S0 = sp.Integral(
        sp.Integral(
            sp.Integral(
                sp.Integral(
                    f(S0v, a0p, s1p, a1p, rp), (s1p, -sp.oo, sp.oo),
                ),
                (a1p, -sp.oo, sp.oo),
            ),
            (rp, -sp.oo, sp.oo),
        ),
        (a0p, -sp.oo, sp.oo),
    )

    pi_b_0 = f_S0_A0 / f_S0

    f_S0_A0_S1_A1 = sp.Integral(
        f(S0v, A0v, S1v, A1v, rp), (rp, -sp.oo, sp.oo),
    )

    f_S0_A0_S1 = sp.Integral(
        sp.Integral(
            f(S0v, A0v, S1v, a1p, rp), (a1p, -sp.oo, sp.oo),
        ),
        (rp, -sp.oo, sp.oo),
    )

    pi_b_1 = f_S0_A0_S1_A1 / f_S0_A0_S1

    return pi_b_0, pi_b_1


def build_two_stage_policy_value_estimand(S_list, A_list, R, pi_e):
    """The two-stage IPW estimand ``Ψ = E_P[π^e(A_0|S_0) π^e(A_1|S_1) R /
    (π^b_0 π^b_1)]`` over GIVEN coordinates (``mdp_dr_ope_model(horizon=2)``).

    One construction serves the MDP surface and the typed kind
    ``trajectory_policy_value`` at two stages, so the two surfaces state one
    functional, with one lowered form and one compiled derivative. It differs from
    the parametric :func:`build_policy_value_estimand` only in the nesting order of
    the marginalisation integrals of ``π^b_0``'s denominator. Returns
    ``(pi_b_factors, psi_expr)``.
    """
    (S0, S1), (A0, A1) = S_list, A_list
    s0v, a0v, s1v, a1v, rv = (S0.symbol(), A0.symbol(), S1.symbol(), A1.symbol(),
                              R.symbol())
    pi_b_0, pi_b_1 = _build_marginal_ratios_h2(s0v, a0v, s1v, a1v, rv)
    f = JOINT_DENSITY
    integrand = (
        pi_e(a0v, s0v) * pi_e(a1v, s1v) * rv * f(s0v, a0v, s1v, a1v, rv)
        / (pi_b_0 * pi_b_1)
    )
    psi_expr = sp.Integral(
        sp.Integral(
            sp.Integral(
                sp.Integral(
                    sp.Integral(integrand, (rv, -sp.oo, sp.oo)),
                    (a1v, -sp.oo, sp.oo),
                ),
                (s1v, -sp.oo, sp.oo),
            ),
            (a0v, -sp.oo, sp.oo),
        ),
        (s0v, -sp.oo, sp.oo),
    )
    return [pi_b_0, pi_b_1], psi_expr


# ---------------------------------------------------------------------------
# Parametric H builder.
# ---------------------------------------------------------------------------
def _trajectory_rvs(horizon: int, name_S: str, name_A: str, name_R: str):
    """Allocate the RVs IN TRAJECTORY ORDER ``S_0, A_0, …, S_{H-1}, A_{H-1}, R``.

    The registration order is the joint density's positional order (the Gâteaux
    engine and the expectation recogniser pair ``f(...)``'s arguments with the
    registered coordinates by position), and :func:`_trajectory_arg_order` lays the
    joint density out in trajectory order. Registering every state and then every action
    would give the same order for one stage only (the two-stage builder registers
    its own coordinates in trajectory order) and a corrupted derivative from two
    stages on. The caller checks the contract
    (:meth:`autoeif.mdp._coordinates.TrajectoryCoordinates.check_registry`): a
    coordinate registered earlier keeps its earlier position, so a registry laid out
    otherwise is refused, not silently reused.
    """
    S, A = [], []
    for t in range(horizon):
        S.append(RV(f"{name_S}{t}", continuous=True))
        A.append(RV(f"{name_A}{t}", continuous=False))
    R = RV(name_R, continuous=True)
    return tuple(S), tuple(A), R


def _trajectory_arg_order(S_list, A_list, R):
    """Return the canonical (S0, A0, S1, A1, ..., R) symbol list for f(...)."""
    args = []
    for S, A in zip(S_list, A_list):
        args.append(S.symbol())
        args.append(A.symbol())
    args.append(R.symbol())
    return args


def _prime_for(sym: sp.Symbol) -> sp.Symbol:
    """Return the dummy "primed" SymPy Symbol for ``sym`` (e.g. S0 → S0prime)."""
    return sp.Symbol(f"{sym.name}prime", real=True)


def _marginal_density(over: List[sp.Symbol], at: List[sp.Symbol], joint_args: List[sp.Symbol]):
    """Build ``∫ f(args_with_at_and_dummies) d(prime variants of `over`)``.

    ``at`` are the symbols whose value is "kept" (not integrated out);
    ``over`` are the symbols that get integrated out via primed dummies.
    """
    f = JOINT_DENSITY
    # For each joint argument: keep it if it's in `at`; otherwise replace with a primed dummy.
    at_set = {s.name for s in at}
    body_args = []
    integration_vars = []
    for s in joint_args:
        if s.name in at_set:
            body_args.append(s)
        else:
            p = _prime_for(s)
            body_args.append(p)
            integration_vars.append(p)
    expr = f(*body_args)
    # Wrap inner-first: the LAST element of ``integration_vars`` ends up
    # as the outermost Integral, so the limit-tuple order matches the
    # manual H=2 builder's convention (cf. ``_build_marginal_ratios_h2``,
    # which writes ``rp`` as the outermost dummy in ``f_S0_A0``).
    for p in integration_vars:
        expr = sp.Integral(expr, (p, -sp.oo, sp.oo))
    return expr


def _build_marginal_ratio_for_stage(t: int, S_list, A_list, R, joint_args):
    """Build π^b_t = f(history⊕(s_t,a_t)) / f(history⊕s_t)."""
    history_with_S_A = []
    for k in range(t + 1):
        history_with_S_A.append(S_list[k].symbol())
        history_with_S_A.append(A_list[k].symbol())
    history_with_S = list(history_with_S_A[:-1])  # drop A_t

    f_with_A = _marginal_density(over=[s for s in joint_args if s not in history_with_S_A],
                                 at=history_with_S_A, joint_args=joint_args)
    f_no_A = _marginal_density(over=[s for s in joint_args if s not in history_with_S],
                               at=history_with_S, joint_args=joint_args)
    return f_with_A / f_no_A


def build_dr_ope_estimand_finite_H(
    *,
    horizon: int,
    name_S: str = "S",
    name_A: str = "A",
    name_R: str = "R",
    pi_e: sp.Function,
):
    """Build the IPW estimand ``Ψ = E_P[(∏_t ρ_t) R]`` for arbitrary finite ``H``.

    Returns
    -------
    (S_list, A_list, R, pi_b_factors, psi_expr)

    Where ``pi_b_factors`` is ``[π^b_0, π^b_1, …, π^b_{H-1}]`` as literal
    SymPy ``Integral``-fraction expressions, and ``psi_expr`` is the
    fully-nested ``sp.Integral`` over the trajectory.
    """
    S_list, A_list, R = _trajectory_rvs(horizon, name_S, name_A, name_R)
    pi_b_factors, psi_expr = build_policy_value_estimand(S_list, A_list, R, pi_e)
    return S_list, A_list, R, pi_b_factors, psi_expr


def build_policy_value_estimand(S_list, A_list, R, pi_e):
    """The trajectory IPW estimand ``Ψ = E_P[(∏_t ρ_t) R]`` over GIVEN coordinates.

    The construction :func:`build_dr_ope_estimand_finite_H` applies after it
    allocates its coordinates; shared with the typed kind
    ``trajectory_policy_value`` (:func:`autoeif.policy_targets
    .trajectory_policy_value_target`), so the MDP surface and the typed surface
    write the same functional. The joint density's arguments are laid out in
    trajectory order ``(S_0, A_0, …, S_{H-1}, A_{H-1}, R)``.

    Returns ``(pi_b_factors, psi_expr)``.
    """
    horizon = len(S_list)
    joint_args = _trajectory_arg_order(S_list, A_list, R)

    pi_b_factors = [
        _build_marginal_ratio_for_stage(t, S_list, A_list, R, joint_args)
        for t in range(horizon)
    ]
    pi_e_factors = [
        pi_e(A_list[t].symbol(), S_list[t].symbol()) for t in range(horizon)
    ]

    # Integrand: (∏_t π^e(a_t, s_t)) · R · f(trajectory) / (∏_t π^b_t)
    pi_e_prod = pi_e_factors[0]
    for fact in pi_e_factors[1:]:
        pi_e_prod = pi_e_prod * fact
    pi_b_prod = pi_b_factors[0]
    for fact in pi_b_factors[1:]:
        pi_b_prod = pi_b_prod * fact

    f = JOINT_DENSITY
    integrand = pi_e_prod * R.symbol() * f(*joint_args) / pi_b_prod

    # Wrap in nested Integrals over every joint_arg.
    psi_expr = integrand
    for arg in reversed(joint_args):
        psi_expr = sp.Integral(psi_expr, (arg, -sp.oo, sp.oo))

    return pi_b_factors, psi_expr


__all__ = ["_build_marginal_ratios_h2", "build_dr_ope_estimand_finite_H",
           "build_policy_value_estimand", "build_two_stage_policy_value_estimand"]
