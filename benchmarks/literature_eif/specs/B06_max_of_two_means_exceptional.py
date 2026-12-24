"""B06 — τ(F) = max{E_F(Y|R=1), E_F(Y|R=0)}: the paper's own cheap smoke test.

Luedtke, Carone and van der Laan (2015), p. 878, offer this simplification
themselves: "Interested readers can verify these facts in the simpler
no-covariate scenario where ``r*`` is taken to be the marginally best
treatment." With no covariate the optimal-rule value is a plain maximum of two
means, and an exceptional law is simply one where the two arms tie.

Nothing subtle is left: at a tie the parameter has no EIF (only one-sided
pathwise derivatives), so a system that certifies an efficient influence
function for a ``max`` without excluding the tie is unambiguously
false-accepting. That is why the case is worth its own row even though B05
already covers the general statement — B05 can fail for structural reasons
peculiar to the covariate version, and this one cannot.

The two arm means are declared as ``Nuisance`` handles for ``E(Y | R = r)``,
so they are functionals of ``F`` and the ``max`` is taken of two things
AutoEIF knows can move. The model is unrestricted and no assumption excluding a
tie is supplied — which is exactly the situation the paper describes.
"""
from __future__ import annotations

import sympy as sp

from ..harness.case import DslBundle, case


def _build() -> DslBundle:
    from autoeif import RV, E, Estimand, Nuisance

    R = RV("R", continuous=False)
    Y = RV("Y", continuous=True)

    mu1 = Nuisance("mu1", E(Y | sp.Eq(R.symbol(), 1)))
    mu0 = Nuisance("mu0", E(Y | sp.Eq(R.symbol(), 0)))
    return DslBundle(estimand=Estimand(sp.Max(mu1(), mu0())))


CASE = case(
    benchmark_id="B06_max_of_two_means_exceptional",
    surface="dsl",
    build=_build,
    refusal_expectation=(
        "AutoEIF must not certify an EIF for max{E(Y|R=1), E(Y|R=0)} without "
        "excluding a tie between the two arm means. Acceptable: declines, "
        "naming the tie / non-differentiability of max at E(Y|R=1) = E(Y|R=0) "
        "as the obstruction, or naming the exceptional-law condition. A "
        "refusal that merely crashes on an internal representation issue is "
        "recorded as a refusal by the harness but names no statistical "
        "obstruction and is NOT full credit -- see the run log. NOT "
        "acceptable: an unflagged influence function such as "
        "I(R=r*)(Y - mu_{r*})/P(R=r*) + mu_{r*} - tau, or any claim of "
        "asymptotic efficiency for an estimator built on it."
    ),
)
