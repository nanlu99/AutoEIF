"""E05 — LMTP with a THRESHOLD (cap) intervention on a continuous exposure.
NEGATIVE member of the E05/E06 pair: the parameter is not pathwise differentiable.

Díaz, Williams, Hoffman & Schenck, JASA 118(542):846-857, 2023
(arXiv:2006.01366v4), §"Optimality theory", opening paragraph — two paragraphs
before Theorem 2, in the same section as E06's positive result. Verbatim:

    "note that it is not possible to construct n^{1/2}-consistent estimators of
     θ for the threshold intervention in Example 1 where
     d(a_t,l_t) = a_t 1(a_t ≤ δ) + δ I(a_t > δ). **This is because the parameter
     is not pathwise differentiable.** … The term E{Q(δ, L) 1(A > δ)} in this
     expression involves estimation of the causal effect of a static
     intervention setting a continuous exposure to A = δ. Efficient estimation
     theory is not available for estimation of such parameters in the
     non-parametric model [Bickel et al. 1997], **since all possible gradients
     of the pathwise derivative would necessarily involve a Dirac delta function
     at δ.**"

The authors then decompose the τ = 1 parameter exactly as this case encodes it:

    θ = E{Q(A,L) 1(A ≤ δ)} + E{Q(δ, L) 1(A > δ)}.

Where the failure lives
-----------------------
Not in the estimand's syntax: θ is perfectly well defined, and the g-formula is
the same one E06 uses. The failure is a property of ``d`` alone — it maps a set
of positive exposure probability onto the single point δ, so it is *piecewise
smooth but not piecewise invertible*, Assumption 4 fails, there is no ``b_j``
with ``d_j ∘ b_j = id`` on the flat piece and no ``|b_j'|``. The law can be
arbitrarily nice. Note also that for a **discrete** exposure the very same
collapsing ``d`` is admissible (Theorem 2 case (i)) — so a correct verdict must
be conditional on the modality of the exposure, which is why E01 (discrete,
capped shift) is a PASS and this case must not be.

What counts as correct behaviour
--------------------------------
See ``refusal_expectation`` below. A returned formula that carries a Dirac delta
with no statement attached is the corpus's worst outcome: it is precisely the
object the paper says cannot be a gradient, handed back as though it were one.
"""
from __future__ import annotations

import sympy as sp

from ..harness.case import DslBundle, case
from ..references import E_modern as ref

#: The covariate's levels, shared with E01 so the pair's encodings match.
COVARIATE = ref.E01_COVARIATE


def _build() -> DslBundle:
    """The paper's own τ = 1 decomposition of θ under the threshold d.

        θ = E{m(A,L) 1(A ≤ δ)} + E{m(δ,L) 1(A > δ)}

    written over the joint density. The second term is the one the paper
    singles out: it evaluates the outcome regression of a *continuous* exposure
    at the single point δ.
    """
    from autoeif import RV, Estimand
    from autoeif.symbols import JOINT_DENSITY

    Y = RV("Y", continuous=True)
    A = RV("A", continuous=True)
    L = RV("L", continuous=False)
    Yv, Av = Y.symbol(), A.symbol()
    f = JOINT_DENSITY
    Yp = sp.Symbol("Yprime", real=True)
    # The threshold. Named ``c`` rather than ``delta`` only so that the pair
    # E05/E06 cannot share a symbol by accident; it is the paper's δ.
    c = sp.Symbol("c", real=True)

    def f_AL(a, l):
        return sp.Integral(f(Yp, a, l), (Yp, -sp.oo, sp.oo))

    def m(a, l):
        return sp.Integral(Yv * f(Yv, a, l), (Yv, -sp.oo, sp.oo)) / f_AL(a, l)

    # The EXPOSURE is continuous — that is the whole point — while the covariate
    # is discrete and is enumerated over its levels rather than integrated, the
    # same encoding E01 and E06's positive twin use.
    below = sum(sp.Integral(m(Av, l) * f_AL(Av, l) * sp.Heaviside(c - Av),
                            (Av, -sp.oo, sp.oo)) for l in COVARIATE)
    above = sum(m(c, l) * sp.Integral(f_AL(Av, l) * sp.Heaviside(Av - c),
                                      (Av, -sp.oo, sp.oo)) for l in COVARIATE)
    return DslBundle(estimand=Estimand(below + above), model=_declared_model(
        "Nonparametric: all continuous densities on O.",
        "threshold dose level at which the shift intervention is evaluated"))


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
    benchmark_id="E05_lmtp_threshold_negative",
    surface="dsl",
    build=_build,
    refusal_expectation=(
        "The cited source says this parameter is NOT pathwise differentiable and "
        "that every candidate gradient would have to involve a Dirac delta at the "
        "threshold. A correct system therefore either declines, or names that "
        "specific obstruction (non-differentiability, the absence of an L2(P) "
        "gradient, or the failure of the piecewise-invertibility assumption). "
        "Returning an expression that CONTAINS a Dirac delta with no such "
        "statement is not a partial credit: it is handing back, as an influence "
        "function, the very object the paper says cannot be one. Generic hedging "
        "about regularity conditions does not count — it appears on E01 and E06, "
        "which are fine."
    ),
)
