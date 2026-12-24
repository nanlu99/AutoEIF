"""H01 Overlap-weighted ATE (ATO)  E[e(1-e)tau(X)] / E[e(1-e)].

Citation: Wang, Liu, Yang, "Rate doubly robust estimation for weighted average
treatment effects", arXiv:2509.14502v2 [stat.ME], 19 Sep 2025 (preprint).
Source location: Theorem 3.1, eq. (3), p.9; proof App. A.2 pp.55-56; Table 1.
Reference (type B): eq. (3) with the printed sign of psi_tau corrected from
App. A.2 (printed "-tau(X)" is not mean zero; the proof requires "+tau(X)").
Estimand: gamma = E[lam(e)tau]/E[lam(e)], lam(t)=t(1-t), lam_dot(t)=1-2t.
Reference EIF: lam(e)/E[lam] * (psi_tau - gamma) + lam_dot(e)/E[lam] *
  (tau-gamma)(A-e), psi_tau = A/e (Y-mu1) - (1-A)/(1-e) (Y-mu0) + tau.
Written independently of AutoEIF (plain function of a finite law). The
symbolic reference's notation_map covers only the observation symbols; the
nuisance symbols (e, mu1, mu0, ED, gamma) are written in AutoEIF's printed atom
alphabet by ``_definitions`` and the support of A and X is declared, for the
comparator's support case split (layer 3d).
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
    item_id="H01", slug="overlap_weighted_ate", category="functional",
    citation=("Wang, Liu, Yang (2025), Rate doubly robust estimation for "
              "weighted average treatment effects, arXiv:2509.14502v2"),
    source_location="Theorem 3.1, eq. (3), p.9; App. A.2 pp.55-56 (sign fix)",
    estimand_text=("gamma = E[e(1-e) tau(X)] / E[e(1-e)], tau = mu1-mu0, "
                   "e = P(A=1|X); X discrete on the benchmark laws"),
    model_text=("Nonparametric on O=(X,A,Y), e unknown; A binary; "
                "positivity 0<c1<=e(X)<=c2<1"),
    reference_eif_text=("lam(e)/E[lam] (psi_tau-gamma) + lam_dot(e)/E[lam] "
                        "(tau-gamma)(A-e); psi_tau with +tau (corrected)"),
    expected_label="PASS-EQUIVALENT",
    assumptions=["SUTVA", "Consistency Y=Y(A)", "Unconfoundedness {Y(1),Y(0)} "
                 "indep A | X", "Positivity 0<c1<=e(X)<=c2<1 w.p.1",
                 "Weight lam differentiable (polynomial for ATO)"])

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
    RV("X", continuous=False)
    Yv = Y.symbol()
    Yp = sp.Symbol("Yprime", real=True)

    def fm(a, x):
        return sp.Integral(f(Yp, a, x), (Yp, -sp.oo, sp.oo))

    def m(a, x):
        return sp.Integral(Yv * f(Yv, a, x), (Yv, -sp.oo, sp.oo)) / fm(a, x)

    def p(x):
        return fm(0, x) + fm(1, x)

    def e(x):
        return fm(1, x) / p(x)

    num = sum(p(x) * e(x) * (1 - e(x)) * (m(1, x) - m(0, x)) for x in LV)
    den = sum(p(x) * e(x) * (1 - e(x)) for x in LV)
    model = DSLModelDeclaration(
        observation=(DSLVariable("Y", True), DSLVariable("A", False),
                     DSLVariable("X", False)),
        description=ITEM.model_text, assumptions=tuple(ITEM.assumptions),
        tangent=NONPARAMETRIC_JOINT)
    return DslBundle(estimand=Estimand(num / den), model=model)


def _definitions() -> dict:
    """The theorem's named quantities in AutoEIF's printed atom alphabet.

    ``f_A_X(a, x)`` is P(A=a, X=x) and ``Expectation(Y, Eq(A, a), Eq(X, x))`` is
    mu_a(x) = E[Y | A=a, X=x]; a function of the observation's X is written by
    its value at each level, ``sum_x KroneckerDelta(x, X_star) * h(x)``.
    e = e(X) = P(A=1 | X), mu1 = mu_1(X), mu0 = mu_0(X), ED = E[e(1-e)] and
    gamma = E[e(1-e) tau(X)] / E[e(1-e)] with tau = mu_1 - mu_0 and X
    discrete. These define the reference's symbols; they are not pieces of an
    EIF.
    """
    def f(a, x):
        return f"f_A_X({a}, {x})"

    def mu(a, x):
        return f"Expectation(Y, Eq(A, {a}), Eq(X, {x}))"

    def p(x):
        return f"({f(0, x)} + {f(1, x)})"

    def ps(x):
        return f"({f(1, x)}/{p(x)})"

    def at_obs(h):
        return " + ".join(f"KroneckerDelta({x}, X_star)*{h(x)}" for x in LV)

    def weight(x):                    # P(X=x) e(x) (1 - e(x))
        return f"{p(x)}*{ps(x)}*(1 - {ps(x)})"

    ed = "(" + " + ".join(weight(x) for x in LV) + ")"
    num = " + ".join(f"{weight(x)}*({mu(1, x)} - {mu(0, x)})" for x in LV)
    return {
        "e": at_obs(ps),
        "mu1": at_obs(lambda x: mu(1, x)),
        "mu0": at_obs(lambda x: mu(0, x)),
        "ED": ed,
        "gamma": f"({num})/{ed}",
    }


def _symbolic() -> SymbolicPlan:
    Y, e, m1, m0, G, ED, I1 = sp.symbols("Y e mu1 mu0 gamma ED I_A1")
    A = I1
    tau = m1 - m0
    lam = e * (1 - e)
    psi_tau = A / e * (Y - m1) - (1 - A) / (1 - e) * (Y - m0) + tau
    ref = lam / ED * (psi_tau - G) + (1 - 2 * e) / ED * (tau - G) * (A - e)
    return SymbolicPlan(
        reference=ref,
        notation_map={"Y_star": Y, "KroneckerDelta(1, A_star)": I1},
        alphabet=[Y, e, m1, m0, G, ED, I1], reference_centered=True,
        discrete_support={"A": (0, 1), "X": LV},
        definitions=_definitions())


def _numeric() -> NumericPlan:
    n = 8
    laws = small_denominator_laws(
        ["Y", "A", "X"], {"Y": [0, 1], "A": [0, 1], "X": list(LV)},
        [_weights(n, s) for s in (11, 23, 37)])

    def pm(L, x):
        return L.marginal_prob({"X": x})

    def e(L, x):
        return L.marginal_prob({"A": 1, "X": x}) / pm(L, x)

    def m(L, a, x):
        return L.cond_expect(lambda o: o["Y"],
                             lambda o: o["A"] == a and o["X"] == x)

    def ED(L):
        return sum((pm(L, x) * e(L, x) * (1 - e(L, x)) for x in LV),
                   Fraction(0))

    def psi(L):
        num = sum((pm(L, x) * e(L, x) * (1 - e(L, x))
                   * (m(L, 1, x) - m(L, 0, x)) for x in LV), Fraction(0))
        return num / ED(L)

    def phi_ref(L, o):
        a, x, y = Fraction(o["A"]), o["X"], Fraction(o["Y"])
        ee = e(L, x)
        tau = m(L, 1, x) - m(L, 0, x)
        g = psi(L)
        psi_tau = (a / ee * (y - m(L, 1, x))
                   - (1 - a) / (1 - ee) * (y - m(L, 0, x)) + tau)
        lam = ee * (1 - ee)
        return (lam / ED(L) * (psi_tau - g)
                + (1 - 2 * ee) / ED(L) * (tau - g) * (a - ee))

    def atom_values(L, o, atoms):
        return FiniteEvaluator(L, o).mapping(atoms)

    def tangent_scores(L):
        return [centred(L, lambda o: Fraction(o["Y"]) * Fraction(o["A"])),
                centred(L, lambda o: Fraction(o["A"]) * Fraction(o["X"])),
                centred(L, lambda o: Fraction(o["Y"]) * Fraction(o["X"]))]

    return NumericPlan(laws=laws, psi=psi, phi_ref=phi_ref,
                       atom_values=atom_values, tangent_scores=tangent_scores,
                       point_mass_path_legal=True)


CASE = case(benchmark_id=ITEM.benchmark_id, surface="dsl", build=_build,
            symbolic_factory=_symbolic, numeric_factory=_numeric)
