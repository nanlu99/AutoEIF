"""Identity bundle for moment equations that ARE parametric scores.

When a user feeds an :class:`autoeif.dsl.ImplicitEstimand` whose moment
equation ``E[S(O; θ)] = 0`` happens to be the score of a parametric (or
semiparametric) model, two textbook identities collapse the centring
integrals that the IFT path leaves behind:

1. **Bartlett 1 (mean-zero score)** ``E_P[S(O; θ_0)] = 0`` — at the
   true parameter the score has mean zero. This collapses the
   numerator's centring integral that ``derive_implicit`` produces from
   the perturbation ``∂_t f_t``.
2. **Bartlett 2 (Fisher information)** ``E_P[∂_θ S] = -I_θ`` — the
   denominator of the IFT formula is exactly ``-I_θ`` at the truth.

For semiparametric models with conditional-moment structure (e.g.
regression ``Y = g_θ(X) + e`` with ``E[e | X] = 0``) a third class of
identity is sometimes load-bearing — when the user supplies the
*unweighted* moment, residual-orthogonality has to fire to collapse the
"non-Fisher" branch of ``∂_θ S``.

This module assembles those identities into a single bundle the user
can pass to ``derive(..., identities=...)``.

Usage
-----

van der Vaart (1998) §25.27, symmetric location::

    from autoeif.identities import score_based_identities

    score = -sp.diff(eta(Z.symbol() - theta), Z.symbol()) / eta(Z.symbol() - theta)
    psi = ImplicitEstimand(parameter=theta, equation=autoeif.E(score))
    res = derive(psi, identities=score_based_identities(
        parameter=theta,
        score=score,
        fisher_symbol=sp.Symbol("I_eta", positive=True),
    ))
    # res.raw == -η'(Z* - θ) / (I_eta · η(Z* - θ))

van der Vaart (1998) §25.28, regression with weighted moment::

    score = (Yv - g) * sp.diff(g, theta) / sigma2(Xv)
    res = derive(psi, identities=score_based_identities(
        parameter=theta,
        score=score,
        fisher_symbol=sp.Symbol("I_tilde", positive=True),
        moment_constraints=[(Yv - g, Xv)],
    ))
"""
from __future__ import annotations

from typing import Iterable, List, Tuple

import sympy as sp

from ._core import ModelIdentity


def score_based_identities(
    *,
    parameter: sp.Symbol,
    score: sp.Expr | None = None,
    density: sp.Expr | None = None,
    log_density: sp.Expr | None = None,
    fisher_symbol: sp.Symbol | None = None,
    moment_constraints: Iterable[Tuple[sp.Expr, sp.Expr]] = (),
) -> List[ModelIdentity]:
    """Bundle of identities for a moment equation that IS a parametric score.

    Parameters
    ----------
    parameter : sp.Symbol
        The parameter ``θ`` the score is differentiated against.
    score : sp.Expr, optional
        The integrand ``S(O; θ) = ∂_θ log p(O; θ)`` of the moment
        equation ``E_P[S(O; θ_0)] = 0``, written in registered RV
        symbols. Supply *one* of ``score``, ``log_density``, or
        ``density``; the other two are derived by symbolic
        differentiation.
    density : sp.Expr, optional
        The model density ``p(O; θ)`` (e.g. ``eta(Z - theta)`` for the
        symmetric-location family). The factory derives the score via
        ``score = ∂_θ log(density)``. Mutually exclusive with ``score``
        and ``log_density``.
    log_density : sp.Expr, optional
        The model log-density ``log p(O; θ)``. The factory derives the
        score via ``score = ∂_θ log_density``. Mutually exclusive with
        ``score`` and ``density``.
    fisher_symbol : sp.Symbol, optional
        A SymPy symbol naming the Fisher information ``I_θ`` of the
        model. When supplied, the bundle includes Bartlett 2 identities
        replacing ``∫ ∂_θ S · f → -fisher_symbol``. When omitted, only
        Bartlett 1 (and any user-supplied moment constraints) is shipped
        — the denominator of the IFT EIF stays as a raw integral.
    moment_constraints : iterable of (residual, conditioner)
        Optional list of conditional-moment constraints
        ``E[residual | conditioner] = 0`` that hold by model assumption.
        Each pair triggers a :meth:`ModelIdentity.conditional_moment_zero`
        identity. Useful when the user supplies a non-efficient score
        (e.g. unweighted OLS for van der Vaart (1998) §25.28); the constraint is what
        collapses the residual-orthogonality branch of ``∂_θ S``.

    Returns
    -------
    list[ModelIdentity]
        Pass directly to ``autoeif.derive(..., identities=…)``.
    """
    supplied = sum(x is not None for x in (score, density, log_density))
    if supplied != 1:
        raise ValueError(
            "score_based_identities: supply exactly one of "
            "`score`, `density`, or `log_density`."
        )
    if density is not None:
        score = sp.diff(sp.log(sp.sympify(density)), parameter)
    elif log_density is not None:
        score = sp.diff(sp.sympify(log_density), parameter)
    score = sp.sympify(score)
    grad_score = sp.diff(score, parameter)

    bundle: List[ModelIdentity] = []

    # --- Bartlett 1: E[S] = 0 ---
    # Cover both the un-expanded ``∫ S · f d(rvs)`` shape (single Integral
    # over the joint, which is what ``lower(E[score])`` produces directly)
    # and the post-expand ``Add`` of single-Integral fragments (which is
    # what the gateaux + sift pipeline emits after expanding products).
    bundle.append(
        ModelIdentity.expectation_equals(
            integrand=score,
            equals=sp.S.Zero,
            description="Bartlett 1: E_P[S(O; θ_0)] = 0",
            assumptions=(
                "score regularity (interchange of differentiation and integration)",
                "θ = θ_true (Bartlett identity holds only at the truth)",
            ),
        )
    )
    bundle.append(
        ModelIdentity.linear_combination_zero(
            integrand=score,
            description="Bartlett 1 (post-expand): Σ_k ∫ S_k · f = 0",
            assumptions=(
                "score regularity (interchange of differentiation and integration)",
                "θ = θ_true (Bartlett identity holds only at the truth)",
            ),
        )
    )

    # --- Bartlett 2: E[∂_θ S] = -I_θ ---
    if fisher_symbol is not None:
        bundle.append(
            ModelIdentity.expectation_equals(
                integrand=grad_score,
                equals=-fisher_symbol,
                description=(
                    f"Bartlett 2: E_P[∂_θ S] = -{fisher_symbol} (Fisher information)"
                ),
                assumptions=(
                    f"definition: {fisher_symbol} = -E_P[∂_θ S(O; θ_0)] (Fisher information)",
                    "score regularity (Bartlett's second identity)",
                ),
            )
        )
        bundle.append(
            ModelIdentity.linear_combination_zero(
                integrand=grad_score + fisher_symbol,
                description=(
                    f"Bartlett 2 (post-expand): Σ_k ∫(∂_θ S)_k·f + {fisher_symbol} = 0"
                ),
                assumptions=(
                    f"definition: {fisher_symbol} = -E_P[∂_θ S(O; θ_0)] (Fisher information)",
                    "score regularity (Bartlett's second identity)",
                ),
            )
        )

    # --- Conditional-moment constraints E[r | X] = 0 ---
    for residual, conditioner in moment_constraints:
        bundle.append(
            ModelIdentity.conditional_moment_zero(
                residual=residual,
                conditioner=conditioner,
                description=(
                    f"Conditional moment: E[{residual} | {conditioner}] = 0"
                ),
                assumptions=(
                    f"model assumption: E[{residual} | {conditioner}] = 0",
                ),
            )
        )

    return bundle


__all__ = ["score_based_identities"]
