"""H11 Generalized front-door functional.

Citation: Fulcher, Shpitser, Marealle, Tchetgen Tchetgen, "Robust inference on
population indirect causal effects: the generalized front-door criterion",
JRSS-B 82(1):199-214, 2020. Source: Lemma 1 eq. (3) (functional), Theorem 1
eq. (5) (EIF). Model: nonparametric M_np (Sec 3.2); O=(Y,Z,A,C), discrete
Z, A, C (the formulas are sums); a* is a fixed reference level (here 1).
Psi = sum_{z,c} P(z|a*,c) sum_a E[Y|a,z,c] P(a|c) P(c).
Reference EIF eq. (5), printed:
  (Y-E[Y|A,Z,C]) f(Z|a*,C)/f(Z|A,C)
  + I(A=a*)/f(A|C) { sum_a E[Y|a,Z,C] f(a|C)
                     - sum_a sum_zbar E[Y|a,zbar,C] f(zbar|A,C) f(a|C) }
  + sum_z E[Y|A,z,C] f(z|a*,C) - Psi.
The reference is given as a plain function of a finite law and as a
machine-readable SymbolicPlan (``_symbolic``) built from the printed eq. (5).
Expected label PASS-A is a fixed requirement.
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

LV = (0, 1)
ASTAR = 1

ITEM = DevItem(
    item_id="H11", slug="front_door_generalized", category="model_restriction",
    citation=("Fulcher, Shpitser, Marealle, Tchetgen Tchetgen (2020), Robust "
              "inference on population indirect causal effects: the "
              "generalized front-door criterion, JRSS-B 82(1):199-214"),
    source_location="Lemma 1 eq. (3); Theorem 1 eq. (5)",
    estimand_text=("Psi = sum_{z,c} P(z|a*,c) sum_a E[Y|a,z,c] P(a|c) P(c); "
                   "identification structure M1-M3 (front-door), observed-data "
                   "model nonparametric"),
    model_text="Nonparametric M_np on O=(Y,Z,A,C); Z,A,C discrete; P1-P2 positivity",
    reference_eif_text="Theorem 1 eq. (5), three-part EIF (see module docstring)",
    expected_label="PASS-A",
    assumptions=["M1 consistency", "M2 Z(a*) indep A | C",
                 "M3 Y(a,z) indep Z(a*) | A=a,C", "P1-P2 positivity"])


def _build() -> DslBundle:
    from autoeif import RV, Estimand
    from autoeif.dsl_report import (
        DSLModelDeclaration, DSLVariable, NONPARAMETRIC_JOINT)
    from autoeif.symbols import JOINT_DENSITY as f
    Y = RV("Y", continuous=True)
    RV("Z", continuous=False)
    RV("A", continuous=False)
    RV("C", continuous=False)
    Yv = Y.symbol()
    Yp = sp.Symbol("Yprime", real=True)

    def f_ZAC(z, a, c):
        return sp.Integral(f(Yp, z, a, c), (Yp, -sp.oo, sp.oo))

    def f_AC(a, c):
        return sum(f_ZAC(z, a, c) for z in LV)

    def m(a, z, c):
        return (sp.Integral(Yv * f(Yv, z, a, c), (Yv, -sp.oo, sp.oo))
                / f_ZAC(z, a, c))

    # sum_c sum_z f(z,a*,c)/f(a*,c) * sum_a m(a,z,c) f(a,c)  (f(c) cancels)
    psi = sum(f_ZAC(z, ASTAR, c) / f_AC(ASTAR, c)
              * sum(m(a, z, c) * f_AC(a, c) for a in LV)
              for c in LV for z in LV)
    model = DSLModelDeclaration(
        observation=(DSLVariable("Y", True), DSLVariable("Z", False),
                     DSLVariable("A", False), DSLVariable("C", False)),
        description=ITEM.model_text, assumptions=tuple(ITEM.assumptions),
        tangent=NONPARAMETRIC_JOINT)
    return DslBundle(estimand=Estimand(psi), model=model)


def _symbolic() -> SymbolicPlan:
    """Printed eq. (5) over named atoms (``f_Z_A_C``, ``f_A_C``, E[Y|a,z,c])."""
    import itertools
    Yo = sp.Symbol("Y_obs")
    iA = {a: sp.Symbol(f"ind_A{a}") for a in LV}
    iZ = {z: sp.Symbol(f"ind_Z{z}") for z in LV}
    iC = {c: sp.Symbol(f"ind_C{c}") for c in LV}
    p = {(z, a, c): sp.Symbol(f"p_Z{z}_A{a}_C{c}")
         for z in LV for a in LV for c in LV}
    m = {(a, z, c): sp.Symbol(f"m_A{a}_Z{z}_C{c}")
         for a in LV for z in LV for c in LV}
    pac = {(a, c): sum(p[(z, a, c)] for z in LV) for a in LV for c in LV}
    pc = {c: sum(pac[(a, c)] for a in LV) for c in LV}

    def fz(z, a, c):          # f(z|a,c)
        return p[(z, a, c)] / pac[(a, c)]

    def fa(a, c):             # f(a|c)
        return pac[(a, c)] / pc[c]

    psi = sum(pc[c] * fz(z, ASTAR, c) * sum(m[(a, z, c)] * fa(a, c) for a in LV)
              for c in LV for z in LV)
    t1 = sum(iA[a] * iZ[z] * iC[c] * (Yo - m[(a, z, c)])
             * fz(z, ASTAR, c) / fz(z, a, c)
             for a in LV for z in LV for c in LV)
    t2 = sum(iA[ASTAR] * iZ[z] * iC[c] / fa(ASTAR, c) * (
        sum(m[(a2, z, c)] * fa(a2, c) for a2 in LV)
        - sum(m[(a2, zb, c)] * fz(zb, ASTAR, c) * fa(a2, c)
              for a2 in LV for zb in LV))
        for z in LV for c in LV)
    t3 = sum(iA[a] * iC[c] * sum(m[(a, zz, c)] * fz(zz, ASTAR, c) for zz in LV)
             for a in LV for c in LV)
    ref = t1 + t2 + t3 - psi
    notation = {"Y_star": Yo}
    for a in LV:
        notation[f"KroneckerDelta({a}, A_star)"] = iA[a]
        notation[f"KroneckerDelta({a}, Z_star)"] = iZ[a]
        notation[f"KroneckerDelta({a}, C_star)"] = iC[a]
    for z, a, c in itertools.product(LV, LV, LV):
        notation[f"f_Z_A_C({z}, {a}, {c})"] = p[(z, a, c)]
        conds = {"Z": z, "A": a, "C": c}
        for perm in itertools.permutations("ZAC"):
            key = ", ".join(f"Eq({v}, {conds[v]})" for v in perm)
            notation[f"Expectation(Y, {key})"] = m[(a, z, c)]
    for a, c in itertools.product(LV, LV):
        notation[f"f_A_C({a}, {c})"] = pac[(a, c)]
    alphabet = ([Yo] + list(iA.values()) + list(iZ.values()) + list(iC.values())
                + list(p.values()) + list(m.values()))
    # Every reference atom is already named by the notation map, so no
    # definitions are needed: the support (the levels the numerical laws use)
    # lets the comparator's support case split evaluate the indicators
    # sum_c 1[C = c] = 1 and the pmf normalisation of f_Z_A_C.
    return SymbolicPlan(reference=ref, notation_map=notation,
                        alphabet=alphabet, reference_centered=True,
                        discrete_support={"Z": LV, "A": LV, "C": LV})


def _numeric() -> NumericPlan:
    laws = small_denominator_laws(
        ["Y", "Z", "A", "C"], {k: list(LV) for k in "YZAC"},
        [[5, 3, 4, 2, 6, 1, 3, 5, 2, 7, 4, 6, 3, 2, 5, 4],
         [2, 6, 3, 5, 1, 4, 7, 2, 5, 3, 6, 4, 2, 5, 3, 6],
         [4, 4, 1, 7, 3, 5, 2, 6, 3, 2, 5, 6, 4, 3, 2, 5]])

    def P(L, **kw):
        return L.marginal_prob(kw)

    def m(L, a, z, c):
        return L.cond_expect(lambda o: o["Y"],
                             lambda o: (o["A"], o["Z"], o["C"]) == (a, z, c))

    def f_z(L, z, a, c):      # f(z|a,c)
        return P(L, Z=z, A=a, C=c) / P(L, A=a, C=c)

    def f_a(L, a, c):         # f(a|c)
        return P(L, A=a, C=c) / P(L, C=c)

    def psi(L):
        return sum((P(L, C=c) * f_z(L, z, ASTAR, c)
                    * sum((m(L, a, z, c) * f_a(L, a, c) for a in LV), Fraction(0))
                    for c in LV for z in LV), Fraction(0))

    def phi_ref(L, o):
        y, z, a, c = Fraction(o["Y"]), o["Z"], o["A"], o["C"]
        t1 = (y - m(L, a, z, c)) * f_z(L, z, ASTAR, c) / f_z(L, z, a, c)
        inner = (sum((m(L, a2, z, c) * f_a(L, a2, c) for a2 in LV), Fraction(0))
                 - sum((m(L, a2, zb, c) * f_z(L, zb, a, c) * f_a(L, a2, c)
                        for a2 in LV for zb in LV), Fraction(0)))
        t2 = (Fraction(1) if a == ASTAR else Fraction(0)) / f_a(L, a, c) * inner
        t3 = sum((m(L, a, zz, c) * f_z(L, zz, ASTAR, c) for zz in LV), Fraction(0))
        return t1 + t2 + t3 - psi(L)

    def atom_values(L, o, atoms):
        return FiniteEvaluator(L, o).mapping(atoms)

    def tangent_scores(L):
        return [centred(L, lambda o: Fraction(o["Y"]) * Fraction(o["Z"])),
                centred(L, lambda o: Fraction(o["A"]) * Fraction(o["C"]))]

    return NumericPlan(laws=laws, psi=psi, phi_ref=phi_ref,
                       atom_values=atom_values, tangent_scores=tangent_scores,
                       point_mass_path_legal=True)


CASE = case(benchmark_id=ITEM.benchmark_id, surface="dsl", build=_build,
            symbolic_factory=_symbolic, numeric_factory=_numeric)
