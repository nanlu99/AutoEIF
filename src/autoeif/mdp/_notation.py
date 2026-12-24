r"""Compact summation notation for the finite-horizon DR-OPE EIF, in the names the
derivation prints.

What the derivation returns (:func:`autoeif.derive` with the model's own bundle) is the
efficient influence function of the model the builder declares:

* Kallus and Uehara's NON-Markov model M1 (``history="full"``; their Theorem 1, Eq. (1)):

  .. math::

      \varphi_1(O) = U(S_0) + \sum_{t=0}^{H-1} \lambda_t \, \delta_t - \Psi,
      \qquad \lambda_t = \prod_{k=0}^{t} \rho_k(A_k, H_{s_k}),

  every regression and value at the observation's full history;

* their Markov model M2 (``history="markov"``, the default, from two stages on; their
  Theorem 3, Eq. (3)): the PROJECTION of :math:`\varphi_1` onto M2's tangent space,

  .. math::

      \varphi_3(O) = U(S_0) + \sum_{t=0}^{H-1} w_t \, \delta_t - \Psi,
      \qquad w_0 = \rho_0(A_0, S_0),\quad w_t = \mu_t(S_t, A_t) = E[\lambda_t \mid S_t, A_t]
      \ (t \ge 1),

  with the Markov readings :math:`Q_t(S_t, A_t)`, :math:`V_t(S_t)` (Table 4, p. 36);

and in both the stage residual is

.. math::

    \delta_t = V_{t+1} - Q_t \ (t < H-1), \qquad \delta_{H-1} = R - Q_{H-1}.

At one stage the two models coincide (``ρ_0 (R − Q(S_0, A_0)) + U(S_0) − Ψ``; the
single regression is printed ``Q``).

These helpers read the model's declared history and print exactly what
``derive(model.estimand, identities=model.identities())`` returns.

The compact form is DISPLAY and bookkeeping: it is assembled from the coordinate record,
not derived. The certified object is the derivation's output.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import sympy as sp

if TYPE_CHECKING:
    from ._types import MDPModel


def _coords(model: "MDPModel"):
    return model.trajectory_coordinates()


def _markov(model: "MDPModel") -> bool:
    """Whether the model's output is the Markov (M2) projection: the default history from
    two stages on."""
    return getattr(model, "history", "markov") != "full" and model.horizon >= 2


def _stars(rvs) -> tuple:
    return tuple(rv.star() for rv in rvs)


def _ratio(model: "MDPModel", k: int) -> sp.Expr:
    """``ρ_k`` as the model prints it: ``ρ_k(A_k, S_k)`` in M2 (and at one stage),
    ``ρ_k(A_k, S_0, A_0, …, S_k)`` in M1."""
    c = _coords(model)
    a = c.action(k).star()
    if _markov(model) or model.horizon == 1:
        return sp.Function(f"rho_{k}")(a, c.state(k).star())
    return sp.Function(f"rho_{k}")(a, *_stars(c.state_history(k)))


def cumulative_is_weight(model: "MDPModel", t: int) -> sp.Expr:
    r"""The cumulative importance weight :math:`\lambda_t = \prod_{k=0}^{t} \rho_k`, each
    ratio as the model prints it (Markov arguments in M2, full-history arguments in M1).

    Convention: ``cumulative_is_weight(model, -1)`` returns ``1`` (empty product).
    """
    if t < -1 or t >= model.horizon:
        raise ValueError(
            f"cumulative_is_weight: t must satisfy -1 ≤ t < H={model.horizon}; "
            f"got t={t}"
        )
    return sp.Mul(*[_ratio(model, k) for k in range(t + 1)])


def stage_weight(model: "MDPModel", t: int) -> sp.Expr:
    r"""The weight the model's efficient influence function puts on stage ``t``: the
    cumulative ratio :math:`\lambda_t` in M1; in M2 :math:`\rho_0(A_0, S_0)` at ``t = 0``
    and the marginal ratio :math:`\mu_t(S_t, A_t) = E[\lambda_t \mid S_t, A_t]` from
    ``t = 1`` on (the projection's weight; Table 4, p. 36)."""
    if t < 0 or t >= model.horizon:
        raise ValueError(f"stage_weight: t must satisfy 0 ≤ t < H={model.horizon}; got t={t}")
    if not _markov(model) or t == 0:
        return cumulative_is_weight(model, t)
    c = _coords(model)
    return sp.Function(f"mu_{t}")(c.state(t).star(), c.action(t).star())


def td_residual(model: "MDPModel", t: int) -> sp.Expr:
    r"""The stage-``t`` residual :math:`\delta_t` in the derivation's names:
    :math:`V_{t+1} - Q_t` for :math:`t < H - 1` and :math:`R - Q_{H-1}` at the last stage,
    each object at its Markov arguments in M2 (``Q_t(S_t, A_t)``, ``V_t(S_t)``) and at the
    observation's full history in M1 (the single regression of a one-stage process is
    printed ``Q``)."""
    from ._identities.stagewise import regression_name, value_name

    if t < 0 or t >= model.horizon:
        raise ValueError(
            f"td_residual: t must satisfy 0 ≤ t < H={model.horizon}; got t={t}"
        )
    c = _coords(model)
    H = model.horizon
    markov = _markov(model)
    q_args = ((c.state(t).star(), c.action(t).star()) if markov
              else _stars(c.action_history(t)))
    Q_t = sp.Function(regression_name(c, t))(*q_args)
    if t == H - 1:
        return c.reward.star() - Q_t
    v_args = ((c.state(t + 1).star(),) if markov else _stars(c.state_history(t + 1)))
    return sp.Function(value_name(t + 1))(*v_args) - Q_t


def compact_dr_ope_eif(model: "MDPModel") -> sp.Expr:
    r"""The compact form

    .. math::

        \varphi(O; P) = U(S_0^*) + \sum_{t=0}^{H-1} w_t \cdot \delta_t - \Psi

    with :math:`w_t` = :func:`stage_weight` and :math:`\delta_t` = :func:`td_residual`:
    Theorem 1 in M1, Theorem 3 (the projection) in M2. Equal, as an expression, to what
    ``derive(model.estimand, identities=model.identities())`` returns.
    """
    U_fn = sp.Function("U")
    psi = sp.Symbol("psi")
    s0_star = model.S_list[0].star()
    summation = sp.Integer(0)
    for t in range(model.horizon):
        summation = summation + stage_weight(model, t) * td_residual(model, t)
    return U_fn(s0_star) + summation - psi


def compact_dr_ope_eif_symbolic(
    *,
    horizon=None,
    model=None,
    expand_definitions: bool = False,
    reward_transform=None,
    name_suffix: str = "",
    history: str = "",
) -> sp.Expr:
    r"""The DR-OPE EIF as a SymPy ``Sum``, for DISPLAY (``sp.latex``):
    ``U(S^*_0) + Σ_{t=0}^{H-1} W_t · δ_t − Ψ``.

    Parameters
    ----------
    horizon : int | sp.Symbol | None
        Concrete ``H`` or a symbol; ``None`` reads ``model.horizon`` (a fresh positive
        integer symbol ``H`` without a model).
    model : MDPModel | None
        Optional model to read ``horizon`` and ``history`` from.
    expand_definitions : bool, default False
        ``False``: the weight and the residual are opaque indexed atoms
        (``W^{\mu}_t``/``W^{\rho}_t`` and ``δ_t``). ``True``: inlined -- in M1 the
        cumulative product ``\prod_{k=0}^{t} ρ_k``; in M2 ``ρ_0`` at ``t = 0`` and
        ``μ_t(S_t, A_t)`` after it; the residual ``V_{t+1} − Q_t``, ``reward_transform(R) − Q_{H−1}`` at
        the last stage.
    reward_transform : callable | None
        Applied to ``R^*`` in the last residual when ``expand_definitions=True``
        (``lambda r: r**2`` for a second-moment value, …).
    name_suffix : str
        Appended to ``Q``, ``V``, ``U``, ``Ψ`` (a transformed-reward EIF's own names).
    history : {"", "markov", "full"}
        The model whose EIF is displayed; ``""`` reads ``model.history`` (``"markov"``,
        the builder's default, without a model). ``"markov"``: Theorem 3's marginal
        weights ``W^{\mu}_t``; ``"full"``: Theorem 1's cumulative weights ``W^{\rho}_t``.
    """
    if horizon is None:
        H = (
            sp.Integer(model.horizon) if model is not None
            else sp.Symbol("H", integer=True, positive=True)
        )
    elif isinstance(horizon, int):
        H = sp.Integer(horizon)
    else:
        H = horizon
    if not history:
        history = getattr(model, "history", "markov") if model is not None else "markov"
    if history not in ("markov", "full"):
        raise ValueError(f"history must be 'markov' or 'full'; got {history!r}")
    markov = history == "markov"

    t = sp.Symbol("t", integer=True, nonnegative=True)
    k = sp.Symbol("k", integer=True, nonnegative=True)
    A_star = sp.IndexedBase(r"A^{*}")
    S_star = sp.IndexedBase(r"S^{*}")
    Hs_star = sp.IndexedBase(r"H^{*}_{s}")
    R_star = sp.Symbol(r"R^{*}")

    U = sp.Function(f"U{name_suffix}")
    Q = sp.Function(f"Q{name_suffix}")
    V = sp.Function(f"V{name_suffix}")
    rho = sp.Function(r"\rho")
    mu = sp.Function(r"\mu")
    psi = sp.Symbol(rf"\Psi{name_suffix}")

    transformed_R = (
        reward_transform(R_star) if reward_transform is not None else R_star
    )

    if expand_definitions:
        if markov:
            W_t = sp.Piecewise((rho(0, A_star[0], S_star[0]), sp.Eq(t, 0)),
                               (mu(t, S_star[t], A_star[t]), True))
            q_t, v_next = Q(t, S_star[t], A_star[t]), V(t + 1, S_star[t + 1])
        else:
            W_t = sp.Product(rho(k, A_star[k], Hs_star[k]), (k, 0, t))
            q_t, v_next = Q(t, Hs_star[t], A_star[t]), V(t + 1, Hs_star[t + 1])
        delta_t = sp.Piecewise(
            (transformed_R - q_t, sp.Eq(t, H - 1)),
            (v_next - q_t, True),
        )
    else:
        W = sp.IndexedBase(r"W^{\mu}" if markov else r"W^{\rho}")
        delta = sp.IndexedBase(rf"\delta{name_suffix}")
        W_t = W[t]
        delta_t = delta[t]

    return U(S_star[0]) + sp.Sum(W_t * delta_t, (t, 0, H - 1)) - psi


__all__ = [
    "cumulative_is_weight",
    "stage_weight",
    "td_residual",
    "compact_dr_ope_eif",
    "compact_dr_ope_eif_symbolic",
]
