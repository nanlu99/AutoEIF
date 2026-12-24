"""H02 ATT  E[Y(1)-Y(0) | A=1].

Citation: Chernozhukov, Chetverikov, Demirer, Duflo, Hansen, Newey, Robins,
"Double/Debiased Machine Learning for Treatment and Structural Parameters",
arXiv:1608.00060v7 (Econometrics J. 21(1):C1-C68, 2018 for the published
version; numbering here is arXiv v7). Hahn (1998) is cited by the paper but
was not read.
Source location: Sec. 5.1, eq. (5.4) and the efficiency remark after Thm 5.1.
Estimand (statistical): theta = E[g(1,X)-g(0,X) | D=1], g(d,x)=E[Y|D=d,X=x].
Reference (printed, type A): psi = D(Y-g(X))/p - m(X)(1-D)(Y-g(X))/
  (p(1-m(X))) - D theta/p with g(X)=g(0,X), m=P(D=1|X), p=P(D=1).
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
    item_id="H02", slug="att", category="functional",
    citation=("Chernozhukov et al. (2018), Double/debiased machine learning "
              "for treatment and structural parameters, Econometrics J. "
              "21(1):C1-C68; arXiv:1608.00060v7"),
    source_location="Sec. 5.1, eq. (5.4); efficiency statement after Thm 5.1",
    estimand_text="theta = E[g(1,X)-g(0,X) | D=1]; X discrete on the laws",
    model_text=("Nonparametric on W=(Y,D,X), D binary; eqs. (5.1)-(5.2) only "
                "define g, m (no restriction)"),
    reference_eif_text=("D(Y-g(X))/p - m(X)(1-D)(Y-g(X))/(p(1-m(X))) "
                        "- D theta/p"),
    expected_label="PASS-A",
    assumptions=["Unconfoundedness (Rosenbaum-Rubin 1983), invoked in Sec 5.1",
                 "Assumption 5.1(a) eqs (5.1)-(5.2) hold, D in {0,1}",
                 "(c) P(eps<=m(X)<=1-eps)=1", "(b),(d),(e) moment bounds"])

LV = (0, 1)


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
    RV("D", continuous=False)
    RV("X", continuous=False)
    Yv = Y.symbol()
    Yp = sp.Symbol("Yprime", real=True)

    def fm(d, x):
        return sp.Integral(f(Yp, d, x), (Yp, -sp.oo, sp.oo))

    def g(d, x):
        return sp.Integral(Yv * f(Yv, d, x), (Yv, -sp.oo, sp.oo)) / fm(d, x)

    num = sum(fm(1, x) * (g(1, x) - g(0, x)) for x in LV)
    den = sum(fm(1, x) for x in LV)
    model = DSLModelDeclaration(
        observation=(DSLVariable("Y", True), DSLVariable("D", False),
                     DSLVariable("X", False)),
        description=ITEM.model_text, assumptions=tuple(ITEM.assumptions),
        tangent=NONPARAMETRIC_JOINT)
    return DslBundle(estimand=Estimand(num / den), model=model)


def _definitions() -> dict:
    """The paper's named quantities in AutoEIF's printed atom alphabet.

    ``f_D_X(d, x)`` is P(D=d, X=x), ``Expectation(Y, Eq(D, d), Eq(X, x))`` is
    g(d, x), and a function of the observation's X is written by its value at
    each level, ``sum_x KroneckerDelta(x, X_star) * h(x)``. Sec. 5.1 notation:
    g0 = g(0, X), m = m(X) = P(D=1 | X), p = P(D=1), theta = the ATT. These
    define the reference's symbols; they are not pieces of an EIF.
    """
    def g(d, x):
        return f"Expectation(Y, Eq(D, {d}), Eq(X, {x}))"

    def f(d, x):
        return f"f_D_X({d}, {x})"

    def at_obs(h):
        return " + ".join(f"KroneckerDelta({x}, X_star)*{h(x)}" for x in LV)

    p = "(" + " + ".join(f(1, x) for x in LV) + ")"
    att = " + ".join(f"{f(1, x)}*({g(1, x)} - {g(0, x)})" for x in LV)
    return {
        "g0": at_obs(lambda x: g(0, x)),
        "m": at_obs(lambda x: f"{f(1, x)}/({f(0, x)} + {f(1, x)})"),
        "p": p,
        "theta": f"({att})/{p}",
    }


def _symbolic() -> SymbolicPlan:
    Y, g0, m, p, th, ID = sp.symbols("Y g0 m p theta I_D1")
    D = ID
    ref = D * (Y - g0) / p - m * (1 - D) * (Y - g0) / (p * (1 - m)) - D * th / p
    return SymbolicPlan(
        reference=ref,
        notation_map={"Y_star": Y, "KroneckerDelta(1, D_star)": ID},
        alphabet=[Y, g0, m, p, th, ID], reference_centered=True,
        discrete_support={"D": (0, 1), "X": LV},
        definitions=_definitions())


def _numeric() -> NumericPlan:
    laws = small_denominator_laws(
        ["Y", "D", "X"], {"Y": [0, 1], "D": [0, 1], "X": list(LV)},
        [_weights(8, s) for s in (5, 17, 29)])

    def pm(L, x):
        return L.marginal_prob({"X": x})

    def mm(L, x):
        return L.marginal_prob({"D": 1, "X": x}) / pm(L, x)

    def g(L, d, x):
        return L.cond_expect(lambda o: o["Y"],
                             lambda o: o["D"] == d and o["X"] == x)

    def pD(L):
        return L.marginal_prob({"D": 1})

    def psi(L):
        return sum((L.marginal_prob({"D": 1, "X": x})
                    * (g(L, 1, x) - g(L, 0, x)) for x in LV),
                   Fraction(0)) / pD(L)

    def phi_ref(L, o):
        d, x, y = Fraction(o["D"]), o["X"], Fraction(o["Y"])
        p, m, th = pD(L), mm(L, x), psi(L)
        res = y - g(L, 0, x)
        return d * res / p - m * (1 - d) * res / (p * (1 - m)) - d * th / p

    def atom_values(L, o, atoms):
        return FiniteEvaluator(L, o).mapping(atoms)

    def tangent_scores(L):
        return [centred(L, lambda o: Fraction(o["Y"]) * Fraction(o["D"])),
                centred(L, lambda o: Fraction(o["D"]) * Fraction(o["X"])),
                centred(L, lambda o: Fraction(o["Y"]) * Fraction(o["X"]))]

    return NumericPlan(laws=laws, psi=psi, phi_ref=phi_ref,
                       atom_values=atom_values, tangent_scores=tangent_scores,
                       point_mass_path_legal=True)


CASE = case(benchmark_id=ITEM.benchmark_id, surface="dsl", build=_build,
            symbolic_factory=_symbolic, numeric_factory=_numeric)
