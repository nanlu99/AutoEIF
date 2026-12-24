"""Finite-horizon MDP DR-OPE factory.

Public entry point ``mdp_dr_ope_model(horizon=H)`` for arbitrary finite
``H``. Builds the IPW estimand ``Ψ = E_P[(∏_t ρ_t) R]`` and returns an
:class:`MDPModel` with stage-indexed ``Nuisance`` handles.

For ``H=2`` the two-stage builder
(:func:`~autoeif.mdp._estimand.build_two_stage_policy_value_estimand`) is used;
its marginalisation integrals are nested in a different order from the parametric
builder's.
"""
from __future__ import annotations

from typing import Optional

import sympy as sp

from ..dsl import RV, Estimand, Fixed, Nuisance
from ..symbols import all_rvs
from ._coordinates import CoordinateContractError, TrajectoryCoordinates
from ._estimand import build_dr_ope_estimand_finite_H, build_two_stage_policy_value_estimand
from ._types import MDPModel, ModelDeclaringEstimand, TrajectoryEstimand

#: The evaluation policy's provenance: Kallus and Uehara take ``π^e`` as
#: KNOWN (Kallus and Uehara, JMLR p. 4: "a given (known) target evaluation policy"),
#: so the shared builder declares the default policy a :class:`~autoeif.dsl.Fixed`
#: object of arity two, argument order (action, state).
#: ``Fixed`` returns the same SymPy head as ``sp.Function("pi_e")``; the
#: dependency record says ``fixed:pi_e`` and the proof-mode provenance check
#: accepts it.
PI_E_DESCRIPTION = ("known evaluation policy π^e(a | s), fixed: it does not move with "
                    "the law P; argument order (action, state)")


def _refuse_clashing_names(horizon: int, name_S: str, name_A: str, name_R: str,
                           policy: str) -> None:
    """Names the derivation or the rules already use, refused before anything is
    registered, as the typed surface refuses them
    (``spec.py``, kind ``trajectory_policy_value``):

    * a coordinate spelled ``<coordinate>prime`` -- the builder's integration dummy for
      that coordinate (``_estimand._prime_for``). A RESERVED spelling: the dummy is the
      bound variable of every marginal that integrates its coordinate out, and a
      coordinate with that name is captured there (a reward named ``A2prime`` changes
      the three-stage derivative); where the coordinate is never integrated out
      (``S0prime``) nothing is captured, but the spelling stays reserved;
    * a coordinate spelled like a joint-density head of the history
      (``S0_A0`` names ``f_S0_A0``, whose own marginal ``f_<name>`` would be the same
      symbol);
    * a coordinate or the evaluation policy named like a head the derivation or the
      rules print (``f``, ``f_<history>``, ``f_<coordinate>``, ``psi``, ``U``, ``Q``,
      ``Q_t``, ``V_t``, ``rho_t``, ``pi_b_t``), and a policy named like a coordinate.
    """
    traj = [n for t in range(horizon) for n in (f"{name_S}{t}", f"{name_A}{t}")]
    names = traj + [name_R]
    reserved = sorted(set(names) & {f"{n}prime" for n in names})
    if reserved:
        raise CoordinateContractError(
            f"the coordinate name(s) {reserved} use a reserved spelling: <coordinate>prime "
            f"is the builder's integration dummy for that coordinate, and a coordinate "
            f"named like it is captured by every marginal that integrates that "
            f"coordinate out; rename it")
    prefixes = ["_".join(traj[:k]) for k in range(1, len(traj) + 1)]
    # the joint heads of two or more history coordinates (a one-coordinate prefix is
    # the coordinate itself)
    joint = sorted(set(names) & (set(prefixes[1:])
                                 | ({f"{traj[1]}_{traj[0]}"} if len(traj) > 1 else set())))
    if joint:
        raise CoordinateContractError(
            f"the coordinate name(s) {joint} spell a joint density head of the history: "
            f"its marginal density f_<name> would be the same symbol; rename it")
    heads = ({"f", "psi", "U", "Q"} | {f"f_{h}" for h in prefixes} | {f"f_{n}" for n in names}
             | {f"{h}_{t}" for h in ("Q", "V", "rho", "pi_b", "mu") for t in range(horizon)})
    taken = sorted(set(names) & heads)
    if taken:
        raise CoordinateContractError(
            f"the coordinate name(s) {taken} name a head the derivation or the stage "
            f"rules print (densities, ψ, values, regressions, ratios); rename it")
    if policy in names or policy in heads:
        raise CoordinateContractError(
            f"the evaluation policy {policy!r} is named like a coordinate or a head the "
            f"derivation prints; the evaluation policy is a fixed function of (action, "
            f"state)")


def mdp_dr_ope_model(
    *,
    horizon: int = 2,
    name_S: str = "S",
    name_A: str = "A",
    name_R: str = "R",
    pi_e: Optional[sp.Function] = None,
    history: str = "markov",
) -> MDPModel:
    """Assemble the finite-horizon MDP DR-OPE bundle.

    Parameters
    ----------
    horizon : int, default 2
        Number of stages. The parametric estimand builder supports any
        ``H ≥ 1`` (CI tests cover H ∈ {2, 3, 4}).
    name_S, name_A, name_R : str
        Naming prefixes for the state/action/reward RVs.
    pi_e : sp.Function, optional
        Evaluation policy as a SymPy ``Function`` head of arity two, called
        ``pi_e(a_t, s_t)``. Defaults to ``pi_e``, declared
        :class:`~autoeif.dsl.Fixed` (known, external). A
        caller's head keeps the provenance the caller gave it: declared ``Fixed``
        it is fixed; a plain undeclared ``Function`` stays undeclared, which the
        formal provenance mode refuses.
    history : {"markov", "full"}, default "markov"
        The statistical model (Kallus and Uehara 2020, pp. 3-4). ``"full"`` is their
        non-Markov model M1: every trajectory factor is free, and the
        bundle is the stage-generic full-history one
        (:func:`autoeif.mdp._identities.stagewise.stagewise_bundle`) -- the
        regressions ``Q_t(H_a(t))``, the values ``V_t(H_s(t))``, the ratios
        ``ρ_t(a_t, H_s(t))``, no Markov statement anywhere. ``"markov"`` is their
        Markov model M2: from two stages on the estimand DECLARES M2 with its stage record, the bundle is the same
        stage-generic refold followed by M2's almost-sure identities
        (:mod:`autoeif.mdp._identities.markov`: one ratio, regression and value reading
        per stage ``t ≥ 1``), and :func:`autoeif.derive` projects the result onto M2's
        tangent space stage by stage (every cumulative ratio ``λ_t``, ``t ≥ 1``,
        becomes ``μ_t = E[λ_t | s_t, a_t]``; a projection, never a rewrite; a shape the
        projection cannot read is returned unprojected with an ``[unverified]``
        statement); at one stage the two models coincide. The FUNCTIONAL is the same for
        both -- one lowered target, one compiled derivative per horizon.

    The coordinates are registered in trajectory order ``S_0, A_0, …, S_{H-1},
    A_{H-1}, R``, the joint density's own order, and the builder refuses a registry
    laid out otherwise with a :class:`~autoeif.mdp._coordinates.CoordinateContractError`:
    the derivation reads the joint density positionally against it.

    Returns
    -------
    MDPModel
    """
    if horizon < 1:
        raise ValueError(f"horizon must be ≥ 1; got {horizon}")
    if history not in ("markov", "full"):
        raise ValueError(f"history must be 'markov' (Kallus and Uehara's Markov model M2) or "
                         f"'full' (Kallus and Uehara's non-Markov model M1); got {history!r}")
    if pi_e is None:
        Fixed("pi_e", arity=2, description=PI_E_DESCRIPTION)
        pi_e = sp.Function("pi_e")
    _refuse_clashing_names(horizon, name_S, name_A, name_R, pi_e.__name__)

    if horizon == 2:
        # Two-stage builder: its marginalisation integrals are nested in the
        # order the H = 2 derivation uses.
        S0 = RV(f"{name_S}0", continuous=True)
        A0 = RV(f"{name_A}0", continuous=False)
        S1 = RV(f"{name_S}1", continuous=True)
        A1 = RV(f"{name_A}1", continuous=False)
        R = RV(name_R, continuous=True)
        (pi_b_0, pi_b_1), psi_expr = build_two_stage_policy_value_estimand(
            (S0, S1), (A0, A1), R, pi_e)
        S_list = (S0, S1)
        A_list = (A0, A1)
        pi_b_factors = [pi_b_0, pi_b_1]
    else:
        S_list, A_list, R, pi_b_factors, psi_expr = build_dr_ope_estimand_finite_H(
            horizon=horizon,
            name_S=name_S,
            name_A=name_A,
            name_R=name_R,
            pi_e=pi_e,
        )

    coordinates = TrajectoryCoordinates.from_lists(S_list, A_list, R)
    # The positional contract: the derivation pairs the joint density's
    # arguments with the REGISTERED coordinates by position, and both builders lay the
    # joint density out in trajectory order. A registry laid out otherwise -- the
    # coordinates registered earlier in another order, or another coordinate
    # registered beside them -- would make every derivative below wrong without a
    # trace, so it is refused here, loudly, with both orders.
    coordinates.check_registry([rv.name for rv in all_rvs()])

    nuisances: dict = {}
    if history == "full":
        # The handles name what the rules return: the full-history objects.
        nuisances = _full_history_nuisances(S_list, A_list, R, pi_b_factors)
    elif horizon >= 2:
        # The Markov model M2 at every horizon from two on: the Markov readings
        # and the projection's μ_t.
        nuisances = _m2_nuisances(S_list, A_list, R, pi_b_factors)
    else:
        _markov_nuisances(nuisances, S_list, A_list, R, pi_b_factors, horizon)

    marginal_ratios = {f"pi_b_{t}": pi_b_factors[t] for t in range(horizon)}

    # The coordinate record travels on the estimand, so the positional contract is
    # checked again when the derivation runs.
    estimand: Estimand = TrajectoryEstimand(psi_expr, coordinates=coordinates)
    if history == "full":
        # The builder DECLARES the model its names are read in, on the object
        # every public path receives: a consumer (the semantic lift) reads the
        # declaration, never a name. The functional is the same expression.
        estimand = ModelDeclaringEstimand(psi_expr, coordinates=coordinates,
                                          statistical_model="M1")
    elif horizon >= 2:
        # Kallus and Uehara's Markov model M2 (any horizon from two on): the same
        # functional, the model DECLARED with the stage record its factorisation is
        # generated from, so `derive`
        # returns the efficient influence function OF THIS MODEL -- the projection of
        # the derived one onto the tangent space the factorisation compiler derives
        # (`ModelDeclaringEstimand.project_onto_model`), stage by stage. A shape the
        # projection cannot read (the raw derivative, a partial refold) is returned
        # unprojected with an [unverified] statement saying so.
        estimand = ModelDeclaringEstimand(psi_expr, coordinates=coordinates,
                                          statistical_model="M2", trajectory=coordinates)

    return MDPModel(
        S_list=S_list,
        A_list=A_list,
        R=R,
        pi_e=pi_e,
        estimand=estimand,
        nuisances=nuisances,
        marginal_ratios=marginal_ratios,
        horizon=horizon,
        # The joint density is laid out in trajectory order by both builders
        # (`_build_marginal_ratios_h2` and `_trajectory_arg_order`).
        coordinates=coordinates,
        history=history,
    )


def _markov_nuisances(nuisances: dict, S_list, A_list, R, pi_b_factors, horizon) -> None:
    """The nuisance handles of the one-stage Markov model: ``π^b_t``,
    ``ρ_t(a_t, s_t)``, the terminal ``Q(s, a)``, ``V_t(s_t)``, ``EV_t`` and
    ``U``."""
    # π^b_t and ρ_t for every stage.
    for t in range(horizon):
        nuisances[f"pi_b_{t}"] = Nuisance(name=f"pi_b_{t}", expr=pi_b_factors[t])
        nuisances[f"rho_{t}"] = Nuisance(
            name=f"rho_{t}",
            expr=("importance_ratio", (A_list[t], S_list[t])),
        )

    # Terminal Q (always at the last stage); V_t and EV_t for every stage; U.
    nuisances["Q"] = Nuisance(
        name="Q",
        expr=("conditional_expectation", (R, S_list[horizon - 1], A_list[horizon - 1])),
    )
    for t in range(horizon):
        nuisances[f"V_{t}"] = Nuisance(name=f"V_{t}", expr=("policy_value", (S_list[t],)))
        nuisances[f"EV_{t}"] = Nuisance(
            name=f"EV_{t}",
            expr=("conditional_expectation_of_V", (S_list[t], A_list[t])),
        )
    nuisances["U"] = Nuisance(name="U", expr=("policy_value_at_root", (S_list[0],)))


def _m2_nuisances(S_list, A_list, R, pi_b_factors) -> dict:
    """The nuisance handles of the Markov model M2 (every horizon from two on), as the
    stage-generic refold and M2's almost-sure identities print them: ``π^b_t``, the
    Markov ratios ``ρ_t(a_t, s_t)``, the regressions ``Q_t(s_t, a_t)`` (the terminal one
    of ``R``, the earlier ones of ``V_{t+1}``), the values ``V_t(s_t)`` (the root named
    ``U``), and the projection's ``μ_t(s_t, a_t) = E[ρ_0 ⋯ ρ_t | s_t, a_t]`` for
    ``t ≥ 1`` (Table 4, p. 36)."""
    from ._identities.stagewise import regression_name, value_name
    from ._projection import mu_name

    coords = TrajectoryCoordinates.from_lists(S_list, A_list, R)
    T = coords.horizon - 1
    out: dict = {}
    for t in range(coords.horizon):
        s, a = S_list[t], A_list[t]
        out[f"pi_b_{t}"] = Nuisance(name=f"pi_b_{t}", expr=pi_b_factors[t])
        out[f"rho_{t}"] = Nuisance(name=f"rho_{t}", expr=("importance_ratio", (a, s)))
        q = regression_name(coords, t)
        target = R if t == T else ("value", value_name(t + 1))
        out[q] = Nuisance(name=q, expr=("conditional_expectation", (target, s, a)))
        v = value_name(t)
        out[v] = Nuisance(name=v, expr=("policy_value", (s,)))
        if t >= 1:
            out[mu_name(t)] = Nuisance(
                name=mu_name(t),
                expr=("conditional_expectation_of_cumulative_ratio",
                      (tuple(f"rho_{k}" for k in range(t + 1)), s, a)))
    return out


def _full_history_nuisances(S_list, A_list, R, pi_b_factors) -> dict:
    """The nuisance handles of the full-history model (M1): every object reads
    the whole history -- ``π^b_t(a_t | H_s(t))``, ``ρ_t(a_t, H_s(t))``, the regressions
    ``Q_t(H_a(t))`` (the terminal one of ``R``, the earlier ones of ``V_{t+1}``) and the
    values ``V_t(H_s(t))`` (the root named ``U``). Names as the stage-generic rules
    print them."""
    from ._identities.stagewise import regression_name, value_name

    coords = TrajectoryCoordinates.from_lists(S_list, A_list, R)
    T = coords.horizon - 1
    out: dict = {}
    for t in range(coords.horizon):
        hs, ha = coords.state_history(t), coords.action_history(t)
        out[f"pi_b_{t}"] = Nuisance(name=f"pi_b_{t}", expr=pi_b_factors[t])
        out[f"rho_{t}"] = Nuisance(name=f"rho_{t}",
                                   expr=("importance_ratio", (A_list[t],) + hs))
        q = regression_name(coords, t)
        target = R if t == T else ("value", value_name(t + 1))
        out[q] = Nuisance(name=q, expr=("conditional_expectation", (target,) + ha))
        v = value_name(t)
        out[v] = Nuisance(name=v, expr=("policy_value", hs))
    return out


__all__ = ["mdp_dr_ope_model"]
