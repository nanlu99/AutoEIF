"""H03 Variance of the CATE (VTE).

Citation: Levy, van der Laan, Hubbard, Pirracchio, "A fundamental measure of
treatment effect heterogeneity", J. Causal Inference 9(1):83-108, 2021,
doi 10.1515/jci-2019-0003 (preprint text read).
Source location: Sec. 2 display (preprint p.9) and Theorem A.1, App. A.1.
Estimand: Psi(P) = var_P(b_P(W)), b_P(W) = E[Y|A=1,W] - E[Y|A=0,W].
Model: nonparametric on O=(W,A,Y).
Reference EIF (printed): D* = 2 (b(W)-E b) (2A-1)/g(A|W) (Y-Qbar(A,W))
                              + (b(W)-E b)^2 - Psi.
Written here as a plain function of a finite law (``phi_ref``), independent of
AutoEIF, and as a machine-readable ``SymbolicPlan`` reference (``_symbolic``)
built from the printed formula. Expected label PASS-A is a fixed
requirement (never edited to fit the harness).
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

LEVELS_W = (0, 1)

ITEM = DevItem(
    item_id="H03", slug="variance_cate", category="functional",
    citation=("Levy, van der Laan, Hubbard, Pirracchio (2021), A fundamental "
              "measure of treatment effect heterogeneity, J. Causal Inference "
              "9(1):83-108, doi 10.1515/jci-2019-0003"),
    source_location="Sec. 2 display (preprint p.9); Theorem A.1, App. A.1",
    estimand_text="Psi(P) = Var_P( E[Y|A=1,W] - E[Y|A=0,W] ); W discrete here",
    model_text="Nonparametric on O=(W,A,Y); A binary; positivity 0<P(A=a|W)<1",
    reference_eif_text=("D* = 2(b-Eb)(2A-1)/g(A|W)(Y-Qbar(A,W)) + (b-Eb)^2 - Psi"),
    expected_label="PASS-A",
    assumptions=["Randomisation Y_a indep A | W", "Positivity 0<P(A=a|W)<1",
                 "Finite second moment of b(W) and Y (left implicit)"])


def _build() -> DslBundle:
    from autoeif import RV, Estimand
    from autoeif.dsl_report import (
        DSLModelDeclaration, DSLVariable, NONPARAMETRIC_JOINT)
    from autoeif.symbols import JOINT_DENSITY as f
    Y = RV("Y", continuous=True)
    RV("A", continuous=False)
    RV("W", continuous=False)
    Yv = Y.symbol()
    Yp = sp.Symbol("Yprime", real=True)

    def f_AW(a, w):
        return sp.Integral(f(Yp, a, w), (Yp, -sp.oo, sp.oo))

    def m(a, w):
        return sp.Integral(Yv * f(Yv, a, w), (Yv, -sp.oo, sp.oo)) / f_AW(a, w)

    def p_w(w):
        return f_AW(0, w) + f_AW(1, w)

    def b(w):
        return m(1, w) - m(0, w)

    second = sum(p_w(w) * b(w) ** 2 for w in LEVELS_W)
    first = sum(p_w(w) * b(w) for w in LEVELS_W)
    model = DSLModelDeclaration(
        observation=(DSLVariable("Y", True), DSLVariable("A", False),
                     DSLVariable("W", False)),
        description=ITEM.model_text, assumptions=tuple(ITEM.assumptions),
        tangent=NONPARAMETRIC_JOINT)
    return DslBundle(estimand=Estimand(second - first ** 2), model=model)


def _symbolic() -> SymbolicPlan:
    """Printed D*, as a plain SymPy expression over named atoms.

    Atom names follow AutoEIF's printing (cf. E01): ``f_A_W(a, w)`` joint pmf of
    (A, W) with Y integrated out, ``Expectation(Y, Eq(A, a), Eq(W, w))``.
    """
    Yo = sp.Symbol("Y_obs")
    iA = {a: sp.Symbol(f"ind_A{a}") for a in (0, 1)}
    iW = {w: sp.Symbol(f"ind_W{w}") for w in LEVELS_W}
    p = {(a, w): sp.Symbol(f"p_A{a}_W{w}") for a in (0, 1) for w in LEVELS_W}
    m = {(a, w): sp.Symbol(f"m_A{a}_W{w}") for a in (0, 1) for w in LEVELS_W}
    pw = {w: p[(0, w)] + p[(1, w)] for w in LEVELS_W}
    b = {w: m[(1, w)] - m[(0, w)] for w in LEVELS_W}
    eb = sum(pw[w] * b[w] for w in LEVELS_W)
    psi = sum(pw[w] * (b[w] - eb) ** 2 for w in LEVELS_W)
    ref = (sum(iW[w] * (
        sum(iA[a] * 2 * (b[w] - eb) * (2 * a - 1) * pw[w] / p[(a, w)]
            * (Yo - m[(a, w)]) for a in (0, 1))
        + (b[w] - eb) ** 2) for w in LEVELS_W) - psi)
    notation = {"Y_star": Yo}
    for a in (0, 1):
        notation[f"KroneckerDelta({a}, A_star)"] = iA[a]
    for w in LEVELS_W:
        notation[f"KroneckerDelta({w}, W_star)"] = iW[w]
        for a in (0, 1):
            notation[f"f_A_W({a}, {w})"] = p[(a, w)]
            notation[f"Expectation(Y, Eq(A, {a}), Eq(W, {w}))"] = m[(a, w)]
    alphabet = ([Yo] + list(iA.values()) + list(iW.values())
                + list(p.values()) + list(m.values()))
    # Every reference atom is already named by the notation map, so no
    # definitions are needed: the support (the levels the numerical laws use)
    # lets the comparator evaluate the indicators and the pmf normalisation
    # sum_{a,w} f_A_W(a, w) = 1, which Psi = Var(b(W)) uses.
    return SymbolicPlan(reference=ref, notation_map=notation,
                        alphabet=alphabet, reference_centered=True,
                        discrete_support={"A": (0, 1), "W": LEVELS_W})


def _numeric() -> NumericPlan:
    laws = small_denominator_laws(
        ["Y", "A", "W"], {"Y": [0, 1], "A": [0, 1], "W": list(LEVELS_W)},
        [[5, 3, 4, 2, 6, 1, 3, 5], [2, 6, 3, 5, 1, 4, 7, 2],
         [4, 4, 1, 7, 3, 5, 2, 6]])

    def m(L, a, w):
        return L.cond_expect(lambda o: o["Y"],
                             lambda o: o["A"] == a and o["W"] == w)

    def b(L, w):
        return m(L, 1, w) - m(L, 0, w)

    def pw(L, w):
        return L.marginal_prob({"W": w})

    def psi(L):
        eb = sum((pw(L, w) * b(L, w) for w in LEVELS_W), Fraction(0))
        return sum((pw(L, w) * (b(L, w) - eb) ** 2 for w in LEVELS_W),
                   Fraction(0))

    def phi_ref(L, o):
        a, w, y = o["A"], o["W"], Fraction(o["Y"])
        eb = sum((pw(L, v) * b(L, v) for v in LEVELS_W), Fraction(0))
        g = L.marginal_prob({"A": a, "W": w}) / pw(L, w)
        return (2 * (b(L, w) - eb) * (2 * Fraction(a) - 1) / g * (y - m(L, a, w))
                + (b(L, w) - eb) ** 2 - psi(L))

    def atom_values(L, o, atoms):
        return FiniteEvaluator(L, o).mapping(atoms)

    def tangent_scores(L):
        return [centred(L, lambda o: Fraction(o["Y"]) * Fraction(o["A"])),
                centred(L, lambda o: Fraction(o["A"]) * Fraction(o["W"]))]

    return NumericPlan(laws=laws, psi=psi, phi_ref=phi_ref,
                       atom_values=atom_values, tangent_scores=tangent_scores,
                       point_mass_path_legal=True)


CASE = case(benchmark_id=ITEM.benchmark_id, surface="dsl", build=_build,
            symbolic_factory=_symbolic, numeric_factory=_numeric)
