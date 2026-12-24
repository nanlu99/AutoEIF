"""H05 Value of a fixed, known rule d(W):  Psi_d(P) = E_P[ Qbar(d(W), W) ].

Citation: Luedtke, van der Laan, "Statistical inference for the mean outcome
under a possibly non-unique optimal treatment strategy", Annals of Statistics
44(2):713-742, 2016, doi 10.1515/15-AOS1384 (arXiv:1603.07573v1).
Source location: Sec. 2, unnumbered display D(d,P), p.5 (type B reading: the
display is evaluated at a FIXED known rule d; Sec. 1 text supports it).
Benchmark rule: d(w) = w on binary W.
Reference EIF: I(A=d(W))/g(A|W) (Y-Qbar(A,W)) + Qbar(d(W),W) - Psi_d.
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
    item_id="H05", slug="value_fixed_rule", category="functional",
    citation=("Luedtke & van der Laan (2016), Statistical inference for the "
              "mean outcome under a possibly non-unique optimal treatment "
              "strategy, Ann. Statist. 44(2):713-742, arXiv:1603.07573v1"),
    source_location="Sec. 2, display for D(d,P), p.5 (evaluated at fixed d)",
    estimand_text=("Psi_d(P) = E_P[Qbar(d(W),W)], d fixed known; here "
                   "d(w)=w, W binary, Qbar(a,w)=E[Y|A=a,W=w]"),
    model_text="Nonparametric on O=(W,A,Y); A binary",
    reference_eif_text=("I(A=d(W))/g(A|W) (Y-Qbar(A,W)) + Qbar(d(W),W) - "
                        "Psi_d(P)"),
    expected_label="PASS-A",
    assumptions=["Pr_0(0<g_0(1|W)<1) so Psi is well defined (as printed); "
                 "paper states causal assumptions are outside its scope",
                 "Integrability of Y (left implicit)"])

LV = (0, 1)


def d_rule(w):
    return w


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
    RV("A", continuous=False)
    RV("W", continuous=False)
    Yv = Y.symbol()
    Yp = sp.Symbol("Yprime", real=True)

    def fm(a, w):
        return sp.Integral(f(Yp, a, w), (Yp, -sp.oo, sp.oo))

    def q(a, w):
        return sp.Integral(Yv * f(Yv, a, w), (Yv, -sp.oo, sp.oo)) / fm(a, w)

    psi = sum((fm(0, w) + fm(1, w)) * q(d_rule(w), w) for w in LV)
    model = DSLModelDeclaration(
        observation=(DSLVariable("Y", True), DSLVariable("A", False),
                     DSLVariable("W", False)),
        description=ITEM.model_text, assumptions=tuple(ITEM.assumptions),
        tangent=NONPARAMETRIC_JOINT)
    return DslBundle(estimand=Estimand(psi), model=model)


def _definitions() -> dict:
    """The display's named quantities in AutoEIF's printed atom alphabet.

    ``f_A_W(a, w)`` is P(A=a, W=w) and ``Expectation(Y, Eq(A, a), Eq(W, w))`` is
    Qbar(a, w); a function of the observation is written by its value at each
    support point, ``sum KroneckerDelta(a, A_star)*KroneckerDelta(w, W_star)*h``.
    I(A=d(W)), g(A|W), Qbar(A,W), Qbar(d(W),W) and Psi_d = E[Qbar(d(W),W)] at
    the fixed rule ``d_rule``. These define the reference's symbols; they are
    not pieces of an EIF.
    """
    cells = [(a, w) for a in (0, 1) for w in LV]

    def q(a, w):
        return f"Expectation(Y, Eq(A, {a}), Eq(W, {w}))"

    def f(a, w):
        return f"f_A_W({a}, {w})"

    def pw(w):
        return "(" + " + ".join(f(a, w) for a in (0, 1)) + ")"

    def at(a, w):
        return f"KroneckerDelta({a}, A_star)*KroneckerDelta({w}, W_star)"

    return {
        "I_A_eq_d": " + ".join(at(d_rule(w), w) for w in LV),
        "g": " + ".join(f"{at(a, w)}*{f(a, w)}/{pw(w)}" for a, w in cells),
        "QA": " + ".join(f"{at(a, w)}*{q(a, w)}" for a, w in cells),
        "Qd": " + ".join(f"KroneckerDelta({w}, W_star)*{q(d_rule(w), w)}"
                         for w in LV),
        "Psi": " + ".join(f"{pw(w)}*{q(d_rule(w), w)}" for w in LV),
    }


def _symbolic() -> SymbolicPlan:
    Y, QA, Qd, g, Psi, Ind = sp.symbols("Y QA Qd g Psi I_A_eq_d")
    return SymbolicPlan(
        reference=Ind / g * (Y - QA) + Qd - Psi,
        notation_map={"Y_star": Y}, alphabet=[Y, QA, Qd, g, Psi, Ind],
        reference_centered=True,
        discrete_support={"A": (0, 1), "W": LV},
        definitions=_definitions())


def _numeric() -> NumericPlan:
    laws = small_denominator_laws(
        ["Y", "A", "W"], {"Y": [0, 1], "A": [0, 1], "W": list(LV)},
        [_weights(8, s) for s in (3, 19, 41)])

    def pw(L, w):
        return L.marginal_prob({"W": w})

    def Q(L, a, w):
        return L.cond_expect(lambda o: o["Y"],
                             lambda o: o["A"] == a and o["W"] == w)

    def psi(L):
        return sum((pw(L, w) * Q(L, d_rule(w), w) for w in LV), Fraction(0))

    def phi_ref(L, o):
        a, w, y = o["A"], o["W"], Fraction(o["Y"])
        g = L.marginal_prob({"A": a, "W": w}) / pw(L, w)
        ind = 1 if a == d_rule(w) else 0
        return ind / g * (y - Q(L, a, w)) + Q(L, d_rule(w), w) - psi(L)

    def atom_values(L, o, atoms):
        return FiniteEvaluator(L, o).mapping(atoms)

    def tangent_scores(L):
        return [centred(L, lambda o: Fraction(o["Y"]) * Fraction(o["A"])),
                centred(L, lambda o: Fraction(o["A"]) * Fraction(o["W"])),
                centred(L, lambda o: Fraction(o["Y"]) * Fraction(o["W"]))]

    return NumericPlan(laws=laws, psi=psi, phi_ref=phi_ref,
                       atom_values=atom_values, tangent_scores=tangent_scores,
                       point_mass_path_legal=True)


CASE = case(benchmark_id=ITEM.benchmark_id, surface="dsl", build=_build,
            symbolic_factory=_symbolic, numeric_factory=_numeric)
