"""Identity bundle for the finite-horizon MDP DR-OPE add-on.

Two factories are exposed:

* :func:`mdp_dr_ope_identities` — the rewrite rules that refold the raw
  derivative into named-nuisance form (``π^b_t``, ``ρ_t``, ``Q_t``, ``V_t``,
  ``U``).
* :func:`mdp_dr_ope_textbook_form` — final cosmetic-compaction rules
  (``cancel`` / ``together``-style cleanups).

Both return ``List[ModelIdentity]``. Pass them to :func:`autoeif.derive`
via the ``identities=`` kwarg, or use :meth:`autoeif.mdp.MDPModel.identities`.

Implementation note
-------------------
The auto-recogniser in the core pipeline already aliases the partial
joint integrals ``∫ f(...) d(...)`` as named density Functions
``f_S0``, ``f_S0_A0``, ``f_S0_A0_S1``, ``f_S0_A0_S1_A1`` (see
``autoeif.identities.expectation_recognition``). The identities work
on top of those aliases: they factor

    f(s0, a0) = π^b_0(a0|s0) · f(s0)
    f(s0, a0, s1, a1) = π^b_1(a1|s0,a0,s1) · f(s0, a0, s1)

(the density heads found by their recorded density bindings), then call
``cancel`` to collapse the resulting common factors. This mirrors the Cox bundle's
``risk_set_aliases`` pattern, with the difference that the source atoms are
named density Functions rather than ``Expectation`` atoms.

Per-rule files:

* ``pi_b.py``  — π^b_t marginal-ratio aliases
* ``rho.py``   — ρ_t importance-weight collapse
* ``bellman.py`` — Q, V, EV_S0A0, U named-atom aliases
* ``psi.py``   — ψ centring
"""
from __future__ import annotations

from typing import TYPE_CHECKING, List

from ...identities._core import ModelIdentity
from .bellman import (
    _bellman_recursion_for_horizon,
    _EV_S0A0_and_U_aliases,
    _Q_alias,
    _V_alias,
)
from .pi_b import (
    _pi_b_0_alias,
    _pi_b_1_alias,
    _pi_b_t_alias,
    _pi_b_t_aliases_for_horizon,
)
from .psi import _psi_centring_alias
from .rho import _rho_t_collapse, _rho_t_collapse_for_horizon

if TYPE_CHECKING:
    from .._types import MDPModel


def mdp_dr_ope_identities(*, model: "MDPModel") -> List[ModelIdentity]:
    """Identity bundle for refolding the MDP DR-OPE EIF into textbook form.

    Returns a list suitable for ``derive(..., identities=...)``, ordered
    recognise → π^b → ρ → Bellman → ψ; recognise is handled by the engine's
    auto-recogniser (always-on) and ψ centring lives in
    :func:`mdp_dr_ope_textbook_form`.

    A full-history model (``history="full"``, Kallus and Uehara's M1) gets the
    stage-generic full-history bundle (:func:`.stagewise.stagewise_bundle`) at every
    horizon: no rule in it reads a horizon or carries a Markov statement. The Markov
    model (the default) from two stages on gets the same bundle followed by M2's
    almost-sure identities (two stages, or three and more; the projection is on
    the estimand). At one stage the per-rule helpers below generate the
    stage-generic bundle.
    """
    if getattr(model, "history", "markov") == "full":
        from .stagewise import checked_coordinates, stagewise_bundle

        return stagewise_bundle(checked_coordinates(model), model.pi_e)
    if getattr(model, "horizon", 2) >= 2:
        # Kallus and Uehara's Markov model M2 (any horizon from two on): the same
        # stage-generic refold, then M2's almost-sure identities (the Markov readings
        # of the ratios, regressions and values at every stage t ≥ 1). The projection
        # onto M2's tangent space is NOT here -- it is not an identity -- but on the
        # estimand, applied by `derive` after this bundle has run.
        from .markov import markov_bundle
        from .stagewise import checked_coordinates, stagewise_bundle

        coords = checked_coordinates(model)
        return [*stagewise_bundle(coords, model.pi_e), *markov_bundle(coords)]
    return [
        # π^b_t forward sweep (one alias per stage).
        *_pi_b_t_aliases_for_horizon(model=model),
        # ρ_t collapse (one identity covering all H stages).
        _rho_t_collapse_for_horizon(model=model),
        # Bellman backward recursion (Q, V_t, EV_t, U).
        *_bellman_recursion_for_horizon(model=model),
    ]


def mdp_dr_ope_textbook_form(*, model: "MDPModel") -> List[ModelIdentity]:
    """Cosmetic-compaction identities applied after :func:`mdp_dr_ope_identities`.

    Ships the ``psi`` centring alias (``E[R · Π_t ρ_t] = Ψ``) so the EIF
    carries an explicit ``− Ψ`` term.
    """
    if getattr(model, "history", "markov") == "full" or getattr(model, "horizon", 2) >= 2:
        from .stagewise import checked_coordinates, stagewise_textbook_form

        return list(stagewise_textbook_form(checked_coordinates(model)))
    return [
        _psi_centring_alias(model=model),
    ]


__all__ = [
    "mdp_dr_ope_identities",
    "mdp_dr_ope_textbook_form",
    # Re-exports of the per-rule helpers.
    "_pi_b_0_alias",
    "_pi_b_1_alias",
    "_pi_b_t_alias",
    "_rho_t_collapse",
    "_Q_alias",
    "_V_alias",
    "_EV_S0A0_and_U_aliases",
    "_psi_centring_alias",
]
