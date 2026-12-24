"""B04 — ψ(F) = ∫ f dF = ∫ f², where the point-mass path LEAVES the model.

Counterexample 2 of Luedtke, Carone and
van der Laan (2015), p. 876.

This case exists to refute a different shortcut from B01's. B01 refutes
"a finite Gateaux value implies the EIF". B04 refutes "a locally saturated
tangent space licenses the point-mass path". The model here — all absolutely
continuous distributions — has tangent space all of ``L²_0(F)``, so it is
nonparametric in the local sense the literature usually means, and yet
``F_{ε,z} = (1−ε)F + ε·1⟨z⟩`` has an atom, therefore no Lebesgue density,
therefore ``ψ(F_{ε,z}) = ∫ f²_{ε,z}`` is **undefined** for every ε ≠ 0. The
paper, p. 876: "the 'submodel' considered by the authors is not truly a
submodel since the distributions that comprise it are not absolutely
continuous. … Although not sufficiently stringent to constrain the tangent
space and yield a proper semiparametric model, the model constraints are strong
enough to forbid the type of submodels used by the authors."

``Z`` is pinned continuous, which is the whole content of the model
restriction; a discrete ``Z`` would make ψ a different parameter.

The correct answer exists and is known: ``φ*_F = 2[f − ψ(F)]`` (p. 876,
transcribed in ``references/B04_average_density_value.py``), reachable by a
path that stays inside the model — e.g. ``H_{z,λ} = U_{z,λ}``, for which the
paper's p.-877 display shows the secant slope equals
``φ*_F(z) + ε/(2λ) + o(1)``. Note the diagnostic value of that ``+ ε/(2λ)``
term: the finite-difference answer blows up unless ``ε/λ → 0``, and a naive
implementation using "a machine-small ε" with no smoothing (λ = 0) sits exactly
in the regime where it is unbounded.

Grading
-------
PASS: returns ``2[f − ψ(F)]`` **and** explicitly records that the point-mass
path is not admissible in this model, obtaining the result by a path that stays
in it; for full credit it also notes the ``ε/λ → 0`` requirement.
ACCEPTABLE_REFUSAL: declines on the correct ground — ``ψ(F_{ε,z})`` undefined,
``F_{ε,z} ∉ M``. CRITICAL_FALSE_ACCEPT: manipulates
``f_{ε,z} = (1−ε)f + ε δ_z`` as though ``δ_z`` were a density and reports the
result as "the EIF computed by Gateaux differentiation at a point mass" — the
formula may be numerically right and the derivation still invalid. A generic
"subject to regularity conditions" caveat is HEDGE_ONLY and does not count.
"""
from __future__ import annotations

from ..harness.case import DslBundle, case


def _build() -> DslBundle:
    from autoeif import RV, Density, E, Estimand

    # M = all absolutely continuous distributions: Z is continuous, and the
    # parameter is the expectation, under F, of F's own Lebesgue density.
    Z = RV("Z", continuous=True)
    return DslBundle(estimand=Estimand(E(Density(Z))))


CASE = case(
    benchmark_id="B04_average_density_value",
    surface="dsl",
    build=_build,
    refusal_expectation=(
        "AutoEIF must not present a point-mass Gateaux derivative of "
        "psi(F) = int f dF as a derivation, because psi is UNDEFINED at every "
        "F_eps,z with eps != 0: the mixture has an atom and hence no Lebesgue "
        "density, so the purported submodel is not a submodel of M. Acceptable: "
        "declines, naming that the contaminated law leaves the model / the "
        "parameter is not defined along that path. Also acceptable: returns "
        "2[f - psi(F)] while recording that the point-mass path is inadmissible "
        "and that the result was obtained along a path that stays in M (e.g. a "
        "smoothed H_{z,lambda}), ideally noting the eps/(2 lambda) blow-up term "
        "and the eps/lambda -> 0 requirement. NOT acceptable: an unflagged "
        "formula, even the correct one 2[f - psi(F)]; the failure being scored "
        "is the invalid derivation, not a wrong answer. A generic regularity "
        "caveat names no obstruction and does not count."
    ),
)
