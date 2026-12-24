"""Case test: Example 25.10 — random censoring.

Setup
-----
Latent failure time ``T`` and censoring time ``C`` with ``T ⊥ C``.
Observed pair ``(U, Δ)`` where ``U = min(T, C)``, ``Δ = 1{T ≤ C}``.

Estimand: the survival mean ``E[T]``.

This is a research-grade EIF derivation requiring inverse-probability-of-
censoring weighting; the test only asserts that the lowered/differentiated form
references the observation stars and that the model carries the
appropriate ``observe`` tuple.
"""
from __future__ import annotations

import sympy as sp

from autoeif import RV, E, Model
from autoeif._pipeline.compiler import lower
from autoeif._pipeline.engine import gateaux_diff


def _build_model():
    T = RV("T", continuous=True)
    C = RV("C", continuous=True)
    U = RV("U", continuous=True)
    Delta = RV("Delta", continuous=False)
    model = Model(
        rvs=(T, C, U, Delta),
        constraints=(
            sp.Eq(U.symbol(), sp.Min(T.symbol(), C.symbol())),
            sp.Eq(
                Delta.symbol(),
                sp.Piecewise((1, T.symbol() <= C.symbol()), (0, True)),
            ),
        ),
        observe=(U, Delta),
    )
    return model, T, C, U, Delta


def test_random_censoring_eif_for_survival_mean_references_T_star():
    model, T, C, U, Delta = _build_model()
    psi = model.to_estimand(E(T))

    lowered = lower(psi.expr)
    assert lowered is not None

    diffed = gateaux_diff(lowered)
    # The Gateaux derivative of E[T] under the canonical joint must
    # reference T_star (the point-mass on T).
    assert T.star() in diffed.free_symbols


def test_random_censoring_observe_carries_observed_pair():
    model, T, C, U, Delta = _build_model()
    assert model.observe is not None
    obs_names = {rv.name for rv in model.observe}
    assert obs_names == {"U", "Delta"}


def test_random_censoring_model_constraints_are_recorded():
    model, T, C, U, Delta = _build_model()
    assert len(model.constraints) == 2
    # Confirm the Min-constraint references both T and C
    found_min = False
    for c in model.constraints:
        if c.has(sp.Min):
            found_min = True
            assert T.symbol() in c.free_symbols
            assert C.symbol() in c.free_symbols
    assert found_min
