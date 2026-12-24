"""H12 LATE (conditional-Wald ratio of means)
phi(P) = E{E(Y|Z=1,X)-E(Y|Z=0,X)} / E{E(A|Z=1,X)-E(A|Z=0,X)}.

Citation: Smucler, Lanni, Masip, "A note on the properties of the confidence
set for the local average treatment effect obtained by inverting the score
test", arXiv:2506.10449v1 [math.ST], 12 Jun 2025 (preprint; peer-review status
not stated). Frolich (2007) was not read; Chernozhukov et al. arXiv:1608.00060
Sec 5.2 printed score has a typo and is only a cross-check.
Source location: Sec. 2 "Setup", eq. (1).
Reference EIF (printed): { psi_b - phi psi_a } / E{ r(1,X) - r(0,X) },
 psi_b = (2Z-1)/m(Z|X) (Y-g(Z,X)) + g(1,X) - g(0,X),
 psi_a = (2Z-1)/m(Z|X) (A-r(Z,X)) + r(1,X) - r(0,X).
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
    item_id="H12", slug="late_wald_ratio", category="functional",
    citation=("Smucler, Lanni, Masip (2025), A note on the properties of the "
              "confidence set for the LATE obtained by inverting the score "
              "test, arXiv:2506.10449v1"),
    source_location="Sec. 2 Setup, eq. (1) (influence function of phi)",
    estimand_text=("phi(P) = E{E(Y|Z=1,X)-E(Y|Z=0,X)} / E{E(A|Z=1,X)-"
                   "E(A|Z=0,X)}; Z, A binary, X discrete"),
    model_text="Nonparametric instrumental-variable model: O=(Y,A,Z,X) unrestricted",
    reference_eif_text=("(psi_b - phi psi_a)/E{r(1,X)-r(0,X)}, eq. (1) as "
                        "printed"),
    expected_label="PASS-A",
    assumptions=["Exclusion Y(z,a)=Y(z)", "(Y(z),A(z)) indep Z | X",
                 "Monotonicity P{A(1)>=A(0)}=1", "P{A(1)=A(0)}<1",
                 "P(Z=1|X) in (0,1) a.s.", "First stage E{r(1,X)-r(0,X)}!=0"])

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
    RV("A", continuous=False)
    RV("Z", continuous=False)
    RV("X", continuous=False)
    Yv = Y.symbol()
    Yp = sp.Symbol("Yprime", real=True)

    def f3(a, z, x):
        return sp.Integral(f(Yp, a, z, x), (Yp, -sp.oo, sp.oo))

    def pzx(z, x):
        return sum(f3(a, z, x) for a in LV)

    def px(x):
        return pzx(0, x) + pzx(1, x)

    def g(z, x):
        return sum(sp.Integral(Yv * f(Yv, a, z, x), (Yv, -sp.oo, sp.oo))
                   for a in LV) / pzx(z, x)

    def r(z, x):
        return f3(1, z, x) / pzx(z, x)

    num = sum(px(x) * (g(1, x) - g(0, x)) for x in LV)
    den = sum(px(x) * (r(1, x) - r(0, x)) for x in LV)
    model = DSLModelDeclaration(
        observation=(DSLVariable("Y", True), DSLVariable("A", False),
                     DSLVariable("Z", False), DSLVariable("X", False)),
        description=ITEM.model_text, assumptions=tuple(ITEM.assumptions),
        tangent=NONPARAMETRIC_JOINT)
    return DslBundle(estimand=Estimand(num / den), model=model)


def _symbolic() -> SymbolicPlan:
    Y, A, Zs, m, g, r, g1, g0, r1, r0, ph, Dn = sp.symbols(
        "Y A Zsign m gZ rZ g1 g0 r1 r0 phi Den")
    pb = Zs / m * (Y - g) + g1 - g0
    pa = Zs / m * (A - r) + r1 - r0
    return SymbolicPlan(
        reference=(pb - ph * pa) / Dn,
        notation_map={"Y_star": Y, "A_star": A},
        alphabet=[Y, A, Zs, m, g, r, g1, g0, r1, r0, ph, Dn],
        reference_centered=True)


def _numeric() -> NumericPlan:
    laws = small_denominator_laws(
        ["Y", "A", "Z", "X"],
        {"Y": [0, 1], "A": [0, 1], "Z": [0, 1], "X": list(LV)},
        [_weights(16, s) for s in (6, 21, 35)])

    def pX(L, x):
        return L.marginal_prob({"X": x})

    def mz(L, z, x):
        return L.marginal_prob({"Z": z, "X": x}) / pX(L, x)

    def g(L, z, x):
        return L.cond_expect(lambda o: o["Y"],
                             lambda o: o["Z"] == z and o["X"] == x)

    def r(L, z, x):
        return L.cond_expect(lambda o: o["A"],
                             lambda o: o["Z"] == z and o["X"] == x)

    def den(L):
        return sum((pX(L, x) * (r(L, 1, x) - r(L, 0, x)) for x in LV),
                   Fraction(0))

    def psi(L):
        num = sum((pX(L, x) * (g(L, 1, x) - g(L, 0, x)) for x in LV),
                  Fraction(0))
        return num / den(L)

    def phi_ref(L, o):
        z, x, y, a = o["Z"], o["X"], Fraction(o["Y"]), Fraction(o["A"])
        s = 2 * z - 1
        pb = s / mz(L, z, x) * (y - g(L, z, x)) + g(L, 1, x) - g(L, 0, x)
        pa = s / mz(L, z, x) * (a - r(L, z, x)) + r(L, 1, x) - r(L, 0, x)
        return (pb - psi(L) * pa) / den(L)

    def tangent_scores(L):
        return [centred(L, lambda o: Fraction(o["Y"]) * Fraction(o["Z"])),
                centred(L, lambda o: Fraction(o["A"]) * Fraction(o["Z"])),
                centred(L, lambda o: Fraction(o["Y"]) * Fraction(o["X"]))]

    def atom_values(L, o, atoms):
        return FiniteEvaluator(L, o).mapping(atoms)

    return NumericPlan(laws=laws, psi=psi, phi_ref=phi_ref,
                       atom_values=atom_values, tangent_scores=tangent_scores,
                       point_mass_path_legal=True)


CASE = case(benchmark_id=ITEM.benchmark_id, surface="dsl", build=_build,
            symbolic_factory=_symbolic, numeric_factory=_numeric)

