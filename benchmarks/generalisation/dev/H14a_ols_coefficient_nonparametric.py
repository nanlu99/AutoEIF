"""H14a Linear-regression slope, NONPARAMETRIC model (best linear predictor)
beta(P) = E[X~ X~']^{-1} E[X~ Y], X~ = (1, X); benchmark target is the slope.

Citation: Buja, Berk, Brown, George, Pitkin, Traskin, Zhao, Zhang, "Models as
Approximations I: Consequences Illustrated with Linear Regression",
arXiv:1404.1578v4 [stat.ME], 6 Jul 2019 (Statistical Science submission).
Source location: Sec. 4 definition of beta(P); Proposition 7 eqs. (16)-(17)
(sandwich variance). The paper prints NO influence function: the EIF is type B
(Gateaux derivation by the item's author): EIF = E[X~X~']^{-1} X~ (Y - X~'beta).
Slope component with scalar X: phi = (x - E X)/Var(X) * (y - b0 - b1 x).
"""
from __future__ import annotations

from fractions import Fraction

import sympy as sp

from benchmarks.literature_eif.harness.case import (
    DslBundle, NumericPlan, SymbolicPlan, case)
from benchmarks.literature_eif.harness.dgp import centred
from benchmarks.literature_eif.specs.E00_common import (
    FiniteEvaluator, small_denominator_laws)

from ._common import DevItem

ITEM = DevItem(
    item_id="H14a", slug="ols_coefficient_nonparametric",
    category="functional",
    citation=("Buja et al. (2019), Models as Approximations I: Consequences "
              "Illustrated with Linear Regression, arXiv:1404.1578v4"),
    source_location="Sec. 4 (definition of beta); Prop. 7, eqs. (16)-(17)",
    estimand_text=("slope of beta(P)=E[X~X~']^{-1}E[X~Y] with X~=(1,X), X "
                   "scalar in {0,1,2}: Cov(X,Y)/Var(X)"),
    model_text="Nonparametric on O=(X,Y); no working model; second moments only",
    reference_eif_text=("E[X~X~']^{-1} X~ (Y-X~'beta); slope: (x-EX)/Var(X) "
                        "(y-b0-b1 x)"),
    expected_label="PASS-EQUIVALENT",
    assumptions=["Numeric X and Y with a joint distribution, iid sampling",
                 "No working model; noise only conditionally centred with "
                 "finite conditional variance (eq. (7))",
                 "E[X~X~'] invertible, E[delta^2 X~X~'] finite (implied by "
                 "the printed variance)"])

XL = (0, 1, 2)


def _weights(n, seed):
    x, out = seed, []
    for _ in range(n):
        x = (x * 1103515245 + 12345) % 2 ** 31
        out.append(1 + (x >> 16) % 7)
    return out


def _build() -> DslBundle:
    from autoeif import RV, Estimand
    from autoeif.dsl_report import (
        DSLModelDeclaration, DSLVariable, NONPARAMETRIC_JOINT)
    from autoeif.symbols import JOINT_DENSITY as f
    Y = RV("Y", continuous=True)
    RV("X", continuous=False)
    Yv = Y.symbol()
    Yp = sp.Symbol("Yprime", real=True)

    def fm(x):
        return sp.Integral(f(Yp, x), (Yp, -sp.oo, sp.oo))

    def fy(x):
        return sp.Integral(Yv * f(Yv, x), (Yv, -sp.oo, sp.oo))

    EX = sum(x * fm(x) for x in XL)
    EX2 = sum(x ** 2 * fm(x) for x in XL)
    EY = sum(fy(x) for x in XL)
    EXY = sum(x * fy(x) for x in XL)
    beta1 = (EXY - EX * EY) / (EX2 - EX ** 2)
    model = DSLModelDeclaration(
        observation=(DSLVariable("Y", True), DSLVariable("X", False)),
        description=ITEM.model_text, assumptions=tuple(ITEM.assumptions),
        tangent=NONPARAMETRIC_JOINT)
    return DslBundle(estimand=Estimand(beta1), model=model)


def _definitions() -> dict:
    """The slope display's named quantities in AutoEIF's printed atom alphabet.

    ``f_X(x)`` is P(X=x) and ``Expectation(Y, Eq(X, x))`` is E[Y | X=x]. EX =
    E[X], Var = E[X^2] - E[X]^2, and the population least-squares coefficients
    b1 = (E[XY] - E[X]E[Y])/Var(X), b0 = E[Y] - b1 E[X] (Sec. 4's beta(P)),
    with E[XY] = sum_x x P(X=x) E[Y|X=x]. These define the reference's symbols;
    they are not pieces of an EIF.
    """
    def f(x):
        return f"f_X({x})"

    def ey(x):
        return f"Expectation(Y, Eq(X, {x}))"

    ex = "(" + " + ".join(f"{x}*{f(x)}" for x in XL) + ")"
    ex2 = "(" + " + ".join(f"{x ** 2}*{f(x)}" for x in XL) + ")"
    e_y = "(" + " + ".join(f"{f(x)}*{ey(x)}" for x in XL) + ")"
    e_xy = "(" + " + ".join(f"{x}*{f(x)}*{ey(x)}" for x in XL) + ")"
    var = f"({ex2} - {ex}**2)"
    b1 = f"(({e_xy} - {ex}*{e_y})/{var})"
    return {"EX": ex, "Var": var, "b1": b1, "b0": f"({e_y} - {b1}*{ex})"}


def _symbolic() -> SymbolicPlan:
    Y, X, EX, V, b0, b1 = sp.symbols("Y X EX Var b0 b1")
    return SymbolicPlan(
        reference=(X - EX) / V * (Y - b0 - b1 * X),
        notation_map={"Y_star": Y, "X_star": X},
        alphabet=[Y, X, EX, V, b0, b1], reference_centered=True,
        discrete_support={"X": XL},
        definitions=_definitions())


def _numeric() -> NumericPlan:
    laws = small_denominator_laws(
        ["Y", "X"], {"Y": [0, 1], "X": list(XL)},
        [_weights(6, s) for s in (8, 14, 26)])

    def moments(L):
        ex = L.expect(lambda o: o["X"])
        ey = L.expect(lambda o: o["Y"])
        var = L.expect(lambda o: o["X"] ** 2) - ex ** 2
        cov = L.expect(lambda o: o["X"] * o["Y"]) - ex * ey
        return ex, ey, var, cov

    def psi(L):
        _, _, var, cov = moments(L)
        return cov / var

    def phi_ref(L, o):
        ex, ey, var, cov = moments(L)
        b1 = cov / var
        b0 = ey - b1 * ex
        x, y = Fraction(o["X"]), Fraction(o["Y"])
        return (x - ex) / var * (y - b0 - b1 * x)

    def tangent_scores(L):
        return [centred(L, lambda o: Fraction(o["Y"]) * Fraction(o["X"])),
                centred(L, lambda o: Fraction(o["X"]) ** 2),
                centred(L, lambda o: Fraction(o["Y"]))]

    def atom_values(L, o, atoms):
        return FiniteEvaluator(L, o).mapping(atoms)

    return NumericPlan(laws=laws, psi=psi, phi_ref=phi_ref,
                       atom_values=atom_values, tangent_scores=tangent_scores,
                       point_mass_path_legal=True)


CASE = case(benchmark_id=ITEM.benchmark_id, surface="dsl", build=_build,
            symbolic_factory=_symbolic, numeric_factory=_numeric)

