"""H24 Regression function at a point E[Y | X = x0], X continuous (REFUSAL).

Citations: Bibaut and van der Laan, "Data-adaptive smoothing for optimal-rate
estimation of possibly non-regular parameters", arXiv:1706.07408v2 (abstract,
Sec. 1.2 pp. 3-4); supporting: Kennedy, "Semiparametric doubly robust targeted
double machine learning: a review", arXiv:2203.06469v2, Sec. 5.3 pp. 28-29.
Expected: refusal, class "not pathwise differentiable".
Weak source: neither source states the regression-at-a-point claim as a named
theorem, and X continuous is the harness's choice. Hence counted=False.
"""
from __future__ import annotations

import sympy as sp

from benchmarks.literature_eif.harness.case import DslBundle, case

from ._common import DevItem

ITEM = DevItem(
    item_id="H24", slug="regression_at_point", category="functional",
    citation=("Bibaut & van der Laan, arXiv:1706.07408v2 (preprint); "
              "Kennedy, arXiv:2203.06469v2 Sec. 5.3"),
    source_location="Bibaut-vdL abstract and Sec. 1.2 pp. 3-4; Kennedy Sec. 5.3",
    estimand_text="psi(P) = E_P[Y | X = x0] at a fixed x0, X continuous",
    model_text="Nonparametric (all laws with a Lebesgue density)",
    reference_eif_text="none: no EIF exists (not pathwise differentiable)",
    expected_label="REFUSAL:not_pathwise_differentiable",
    assumptions=[],
    counted=False,
    uncounted_reason=("weak source: claim not stated "
                      "as a named theorem; X continuous chosen by the harness"))


def _build() -> DslBundle:
    from autoeif import RV, Estimand
    from autoeif.dsl_report import (
        DSLModelDeclaration, DSLScalarParameter, DSLVariable,
        NONPARAMETRIC_JOINT, REGRESSION_VERSION_CONTINUOUS)
    from autoeif.symbols import JOINT_DENSITY as f
    Y = RV("Y", continuous=True)
    RV("X", continuous=True)
    Yv = Y.symbol()
    Yp = sp.Symbol("Yprime", real=True)
    c = sp.Symbol("c", real=True)          # the point x0
    psi = (sp.Integral(Yv * f(Yv, c), (Yv, -sp.oo, sp.oo))
           / sp.Integral(f(Yp, c), (Yp, -sp.oo, sp.oo)))
    model = DSLModelDeclaration(
        observation=(DSLVariable("Y", True), DSLVariable("X", True)),
        description=ITEM.model_text, tangent=NONPARAMETRIC_JOINT,
        regression_version=REGRESSION_VERSION_CONTINUOUS,
        scalar_parameters=(DSLScalarParameter("c", "the point x0"),))
    return DslBundle(estimand=Estimand(psi), model=model)


CASE = case(
    benchmark_id=ITEM.benchmark_id, surface="dsl", build=_build,
    refusal_expectation=(
        "The cited sources say a point evaluation of a regression under a "
        "nonparametric model with continuous X is not pathwise differentiable "
        "(no root-n regular estimator, no EIF). A correct system declines or "
        "names that obstruction (non-differentiability, no L2(P) gradient, "
        "Dirac delta at x0). Returning an EIF carrying a Dirac delta with no "
        "such statement is a false acceptance."))
