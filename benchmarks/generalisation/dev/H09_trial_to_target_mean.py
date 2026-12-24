"""H09 Trial-to-target potential outcome mean
psi(a) = E[ E[Y | X, R=1, A=a] | R=0 ]   (benchmark: a = 1).

Citation: Dahabreh, Robertson, Petito, Hernan, Steingrimsson, "Efficient and
robust methods for causally interpretable meta-analysis: transporting
inferences from multiple randomized trials to a target population",
arXiv:1908.09230v5 (Biometrics preprint format, 2022; volume/pages not in
the text). Single-trial reduction (m=1).
Source location: Thm 1 eqs. (6)-(7); Sec. 5.1 unnumbered display Psi^1
(first-order influence function under the nonparametric model; proof in a
Web Appendix not in the arXiv text).
Reference EIF: (1/pi0){ I(R=1,A=a) P(R=0|X)/(P(R=1|X)P(A=a|X,R=1))
  (Y-mu(X)) + I(R=0)(mu(X)-psi) }, pi0=P(R=0), mu=E[Y|X,R=1,A=a].
Target-sample A and Y are observed but unused by the functional.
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
    item_id="H09", slug="trial_to_target_mean", category="functional",
    citation=("Dahabreh, Robertson, Petito, Hernan, Steingrimsson (2022), "
              "Efficient and robust methods for causally interpretable "
              "meta-analysis, arXiv:1908.09230v5"),
    source_location="Thm 1 eqs. (6)-(7); Sec. 5.1 display Psi^1 (m=1 trial)",
    estimand_text=("psi(1) = E[ E[Y|X,R=1,A=1] | R=0 ]; R=1 trial, R=0 target"),
    model_text="Nonparametric model for observed data (R,X,A,Y), all finite",
    reference_eif_text=("(1/pi0){I(R=1,A=1)P(R=0|X)/(P(R=1|X)P(A=1|X,R=1)) "
                        "(Y-mu(X)) + I(R=0)(mu(X)-psi)}"),
    expected_label="PASS-A",
    assumptions=["A1 Consistency", "A2 Exchangeability over treatment in trial",
                 "A3 Positivity of treatment assignment in trial",
                 "A4 Exchangeability over S (here R)",
                 "A5 Positivity of trial participation: f(x,R=0)!=0 => "
                 "P(R=1|X=x)>0"])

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
    RV("R", continuous=False)
    RV("X", continuous=False)
    RV("A", continuous=False)
    Yv = Y.symbol()
    Yp = sp.Symbol("Yprime", real=True)

    def f3(r, x, a):
        return sp.Integral(f(Yp, r, x, a), (Yp, -sp.oo, sp.oo))

    def mu(x):
        return (sp.Integral(Yv * f(Yv, 1, x, 1), (Yv, -sp.oo, sp.oo))
                / f3(1, x, 1))

    def pxr0(x):
        return sum(f3(0, x, a) for a in LV)

    pi0 = sum(pxr0(x) for x in LV)
    psi = sum(pxr0(x) * mu(x) for x in LV) / pi0
    model = DSLModelDeclaration(
        observation=(DSLVariable("Y", True), DSLVariable("R", False),
                     DSLVariable("X", False), DSLVariable("A", False)),
        description=ITEM.model_text, assumptions=tuple(ITEM.assumptions),
        tangent=NONPARAMETRIC_JOINT)
    return DslBundle(estimand=Estimand(psi), model=model)


def _definitions() -> dict:
    """The display's named quantities in AutoEIF's printed atom alphabet.

    ``f_R_X_A(r, x, a)`` is P(R=r, X=x, A=a) and
    ``Expectation(Y, Eq(R, 1), Eq(X, x), Eq(A, 1))`` is mu(x); a function of the
    observation's X is written by its value at each level. I(R=1, A=1), I(R=0),
    mu(X), P(R=0|X), P(R=1|X), P(A=1|X, R=1), pi0 = P(R=0) and psi(1), all in
    the paper's notation (benchmark a = 1). These define the reference's
    symbols; they are not pieces of an EIF.
    """
    def f(r, x, a):
        return f"f_R_X_A({r}, {x}, {a})"

    def mu(x):
        return f"Expectation(Y, Eq(R, 1), Eq(X, {x}), Eq(A, 1))"

    def at_x(h):
        return " + ".join(f"KroneckerDelta({x}, X_star)*{h(x)}" for x in LV)

    def p_rx(r, x):
        return "(" + " + ".join(f(r, x, a) for a in (0, 1)) + ")"

    def p_x(x):
        return "(" + " + ".join(f(r, x, a) for r in (0, 1) for a in (0, 1)) + ")"

    pi0 = "(" + " + ".join(p_rx(0, x) for x in LV) + ")"
    return {
        "I_R1A1": "KroneckerDelta(1, R_star)*KroneckerDelta(1, A_star)",
        "I_R0": "KroneckerDelta(0, R_star)",
        "mu": at_x(mu),
        "pR0X": at_x(lambda x: f"{p_rx(0, x)}/{p_x(x)}"),
        "pR1X": at_x(lambda x: f"{p_rx(1, x)}/{p_x(x)}"),
        "gA": at_x(lambda x: f"{f(1, x, 1)}/{p_rx(1, x)}"),
        "pi0": pi0,
        "psi": "(" + " + ".join(f"{p_rx(0, x)}*{mu(x)}" for x in LV) + f")/{pi0}",
    }


def _symbolic() -> SymbolicPlan:
    Y, mu, ps, pi0, I1, I0, pR0, pR1, gA = sp.symbols(
        "Y mu psi pi0 I_R1A1 I_R0 pR0X pR1X gA")
    ref = (I1 * pR0 / (pR1 * gA) * (Y - mu) + I0 * (mu - ps)) / pi0
    return SymbolicPlan(
        reference=ref, notation_map={"Y_star": Y},
        alphabet=[Y, mu, ps, pi0, I1, I0, pR0, pR1, gA],
        reference_centered=True,
        discrete_support={"R": (0, 1), "X": LV, "A": (0, 1)},
        definitions=_definitions())


def _numeric() -> NumericPlan:
    laws = small_denominator_laws(
        ["Y", "R", "X", "A"],
        {"Y": [0, 1], "R": [0, 1], "X": list(LV), "A": [0, 1]},
        [_weights(16, s) for s in (2, 9, 27)])

    def pX(L, x):
        return L.marginal_prob({"X": x})

    def pRX(L, r, x):
        return L.marginal_prob({"R": r, "X": x}) / pX(L, x)

    def gA(L, x):
        return (L.marginal_prob({"R": 1, "X": x, "A": 1})
                / L.marginal_prob({"R": 1, "X": x}))

    def mu(L, x):
        return L.cond_expect(
            lambda o: o["Y"],
            lambda o: o["R"] == 1 and o["X"] == x and o["A"] == 1)

    def pi0(L):
        return L.marginal_prob({"R": 0})

    def psi(L):
        return sum((L.marginal_prob({"R": 0, "X": x}) * mu(L, x)
                    for x in LV), Fraction(0)) / pi0(L)

    def phi_ref(L, o):
        r, x, a, y = o["R"], o["X"], o["A"], Fraction(o["Y"])
        t1 = 0
        if r == 1 and a == 1:
            t1 = pRX(L, 0, x) / (pRX(L, 1, x) * gA(L, x)) * (y - mu(L, x))
        t2 = (mu(L, x) - psi(L)) if r == 0 else 0
        return (t1 + t2) / pi0(L)

    def tangent_scores(L):
        return [centred(L, lambda o: Fraction(o["Y"]) * Fraction(o["R"])),
                centred(L, lambda o: Fraction(o["X"]) * Fraction(o["A"])),
                centred(L, lambda o: Fraction(o["Y"]) * Fraction(o["X"]))]

    def atom_values(L, o, atoms):
        return FiniteEvaluator(L, o).mapping(atoms)

    return NumericPlan(laws=laws, psi=psi, phi_ref=phi_ref,
                       atom_values=atom_values, tangent_scores=tangent_scores,
                       point_mass_path_legal=True)


CASE = case(benchmark_id=ITEM.benchmark_id, surface="dsl", build=_build,
            symbolic_factory=_symbolic, numeric_factory=_numeric)

