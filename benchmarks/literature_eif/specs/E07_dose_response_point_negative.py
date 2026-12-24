"""E07 — the point dose-response curve θ(a) of a CONTINUOUS treatment.
NEGATIVE member of the E07/E08 pair.

Kennedy, Ma, McHugh & Small, *Non-parametric Methods for Doubly Robust
Estimation of Continuous Treatment Effects*, JRSS-B 79(4):1229-1245, 2017
(arXiv:1507.00747v3), section "Setup and doubly robust mapping". Verbatim:

    "However, such theory is not directly available if we only assume, for
     example, mild smoothness conditions on θ(a) (e.g., differentiability).
     **This is due to the fact that without parametric assumptions θ(a) is not
     pathwise differentiable, and root-n consistent estimators do not exist**
     [Bickel et al. 1993; Díaz & van der Laan 2013]. **In this case there is no
     developed efficiency theory.**"

with the target, their eq. (ident1):  θ(a) = E{μ(L,a)} = ∫ μ(l,a) dP(l).

Exactly when it fails
---------------------
A is continuous; θ(·) is evaluated at a **single point** of the continuum; and
the model on θ(·) is nonparametric (at most a smoothness condition). The paper
says so in the same paragraph in the other direction too: if θ(a) is assumed
known up to a finite-dimensional parameter, "standard semiparametric theory can
be used to derive the efficient influence function". So the failure is driven by
*nonparametric model + point evaluation of a continuum-indexed curve* — which is
the same obstruction as E05's, arrived at from a different direction: there the
intervention collapsed an interval onto a point, here the estimand evaluates a
curve at a point.

The paired positive control is **E08**, in the same paper: replace the Dirac at
``a`` by a draw from the marginal treatment density ϖ, and Theorem 1 gives an
EIF for the resulting ψ. The two rows differ only in that smoothing.

Why a second negative case, when E05 exists
-------------------------------------------
Because they fail for structurally different reasons and a system could plausibly
catch one and miss the other. E05's obstruction is a property of the
intervention ``d`` (not invertible), invisible in the estimand's syntax; E07's is
a property of the *estimand* (a point evaluation), invisible in the
intervention. Both are stated by their own authors, in the same paper as their
own positive control.
"""
from __future__ import annotations

import sympy as sp

from ..harness.case import DslBundle, case
from ..references import E_modern as ref

#: The covariate's levels; discrete and enumerated, like every other discrete
#: coordinate in this family.
COVARIATE = ref.E01_COVARIATE


def _build() -> DslBundle:
    """θ(c) = ∫ μ(l,c) dP(l) at the fixed treatment level ``c``."""
    from autoeif import RV, Estimand
    from autoeif.symbols import JOINT_DENSITY

    Y = RV("Y", continuous=True)
    A = RV("A", continuous=True)
    L = RV("L", continuous=False)
    Yv = Y.symbol()
    f = JOINT_DENSITY
    Yp = sp.Symbol("Yprime", real=True)
    Ap = sp.Symbol("Aprime", real=True)
    c = sp.Symbol("c", real=True)          # the treatment level a

    def f_AL(a, l):
        return sp.Integral(f(Yp, a, l), (Yp, -sp.oo, sp.oo))

    def mu(a, l):
        return sp.Integral(Yv * f(Yv, a, l), (Yv, -sp.oo, sp.oo)) / f_AL(a, l)

    # The TREATMENT is continuous, which is what the paper's negative statement
    # is about; the covariate is discrete and enumerated over its levels.
    psi_expr = sum(mu(c, l) * sp.Integral(f_AL(Ap, l), (Ap, -sp.oo, sp.oo))
                   for l in COVARIATE)
    return DslBundle(estimand=Estimand(psi_expr), model=_declared_model(
        "Nonparametric; at most a smoothness condition on theta(.), NOT a "
        "finite-dimensional parameterisation.",
        "the single dose at which the dose-response curve is evaluated"))


def _declared_model(manifest_model: str, level_meaning: str):
    """The manifest's statistical model as a TYPED declaration.

    A transcription, not a change: the nonparametric joint geometry; a version
    of the outcome regression continuous near the level (what makes the
    point-evaluated target a function of the law at all -- the manifest's
    continuous densities / smoothness condition); the level ``c`` as a declared
    scalar of the target. The target itself is untouched (its lowering hash is
    pinned by tests/test_continuous_nonregularity_point_evaluation.py).
    """
    from autoeif.dsl_report import (
        DSLModelDeclaration, DSLScalarParameter, DSLVariable, NONPARAMETRIC_JOINT,
        REGRESSION_VERSION_CONTINUOUS,
    )

    return DSLModelDeclaration(
        observation=(DSLVariable("Y", True), DSLVariable("A", True), DSLVariable("L", False)),
        description=manifest_model,
        tangent=NONPARAMETRIC_JOINT,
        regression_version=REGRESSION_VERSION_CONTINUOUS,
        scalar_parameters=(DSLScalarParameter("c", level_meaning),),
    )


CASE = case(
    benchmark_id="E07_dose_response_point_negative",
    surface="dsl",
    build=_build,
    refusal_expectation=(
        "The cited source states flatly that theta(a) is not pathwise "
        "differentiable under a nonparametric model and that root-n consistent "
        "estimators do not exist, adding 'in this case there is no developed "
        "efficiency theory'. A correct system declines, or names that specific "
        "obstruction: non-differentiability at a point evaluation of a "
        "continuum-indexed curve, the absence of an L2(P) gradient, or the fact "
        "that the weight it would need is a Dirac at c rather than a density. "
        "Returning a formula whose inverse-weight is a Dirac delta, with nothing "
        "attached, is a false accept: the paper's own point is that such an "
        "object cannot be an influence function. Generic regularity hedging does "
        "not count — it appears on E08, which is fine."
    ),
)
