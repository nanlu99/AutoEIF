"""H10 Natural direct effect (discrete mediator)
NDE = E(Y_{1,M_0}) - E(Y_{0,M_0}) = theta_0 - delta_0.

Citation: Tchetgen Tchetgen, Shpitser, "Semiparametric theory for causal
mediation analysis: efficiency bounds, multiple robustness and sensitivity
analysis", Annals of Statistics 40(3):1816-1845, 2012, doi 10.1214/12-AOS990
(arXiv:1210.4654).
Source location: Sec. 2.1-2.2, Theorem 1 (journal p.8), S^{eff,nonpar}_{NDE}.
Reference EIF (printed): I(E=1) f(M|0,X)/(f(1|X) f(M|1,X)) (Y-mu(X,M,1))
  + I(E=0)/f(0|X) (mu(X,M,1) - Y - eta(1,0,X) + eta(0,0,X))
  + eta(1,0,X) - eta(0,0,X) - theta_0 + delta_0.
NOTE the paper misprints the delta_e EIF with "+delta_e" before Theorem 1;
the NDE oracle is the printed Theorem 1 formula, not S_theta0 - S_delta0.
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
    item_id="H10", slug="natural_direct_effect", category="functional",
    citation=("Tchetgen Tchetgen & Shpitser (2012), Semiparametric theory for "
              "causal mediation analysis, Ann. Statist. 40(3):1816-1845, "
              "doi 10.1214/12-AOS990, arXiv:1210.4654"),
    source_location="Sec. 2.1-2.2, eqs. (2)-(3); Theorem 1 (journal p.8)",
    estimand_text=("NDE = theta_0 - delta_0, theta_0 = sum_{m,x} E(Y|E=1,M=m,"
                   "X=x) f(m|E=0,x) f(x), delta_0 = E[E(Y|E=0,X)]; M, X "
                   "discrete"),
    model_text=("M_nonpar: unrestricted law of O=(X,E,M,Y), E binary, "
                "positivity"),
    reference_eif_text="S^{eff,nonpar}_NDE of Theorem 1 as printed",
    expected_label="PASS-A",
    assumptions=["Consistency: M_e=M if E=e; Y_{e,m}=Y if E=e,M=m",
                 "Sequential ignorability (Imai-Keele-Tingley)",
                 "Positivity f(m|E,X)>0 and f(e|X)>0 w.p.1",
                 "Confounders X pre-exposure"])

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
    RV("E", continuous=False)
    RV("M", continuous=False)
    RV("X", continuous=False)
    Yv = Y.symbol()
    Yp = sp.Symbol("Yprime", real=True)

    def f3(e, m, x):
        return sp.Integral(f(Yp, e, m, x), (Yp, -sp.oo, sp.oo))

    def mu(e, m, x):
        return (sp.Integral(Yv * f(Yv, e, m, x), (Yv, -sp.oo, sp.oo))
                / f3(e, m, x))

    def pex(e, x):
        return sum(f3(e, m, x) for m in LV)

    def px(x):
        return pex(0, x) + pex(1, x)

    def eta(e, es, x):
        return sum(mu(e, m, x) * f3(es, m, x) / pex(es, x) for m in LV)

    theta0 = sum(px(x) * eta(1, 0, x) for x in LV)
    delta0 = sum(px(x) * eta(0, 0, x) for x in LV)
    model = DSLModelDeclaration(
        observation=(DSLVariable("Y", True), DSLVariable("E", False),
                     DSLVariable("M", False), DSLVariable("X", False)),
        description=ITEM.model_text, assumptions=tuple(ITEM.assumptions),
        tangent=NONPARAMETRIC_JOINT)
    return DslBundle(estimand=Estimand(theta0 - delta0), model=model)


def _definitions() -> dict:
    """Theorem 1's named quantities in AutoEIF's printed atom alphabet.

    ``f_E_M_X(e, m, x)`` is P(E=e, M=m, X=x) and
    ``Expectation(Y, Eq(E, e), Eq(M, m), Eq(X, x))`` is mu(x, m, e) =
    E[Y | E=e, M=m, X=x]; a function of the observation is written by its value
    at each level of the coordinates it depends on. f(e|X) = P(E=e | X),
    f(m|e, x) = P(M=m | E=e, X=x), w = f(M|0,X)/f(M|1,X), eta(e, e', x) =
    sum_m mu(x, m, e) f(m | e', x), theta_0 = sum_x P(X=x) eta(1, 0, x) and
    delta_0 = sum_x P(X=x) eta(0, 0, x). These define the reference's symbols;
    they are not pieces of an EIF.
    """
    def f(e, m, x):
        return f"f_E_M_X({e}, {m}, {x})"

    def mu(e, m, x):
        return f"Expectation(Y, Eq(E, {e}), Eq(M, {m}), Eq(X, {x}))"

    def p_ex(e, x):                   # P(E=e, X=x)
        return "(" + " + ".join(f(e, m, x) for m in LV) + ")"

    def p_x(x):                       # P(X=x)
        return "(" + " + ".join(p_ex(e, x) for e in LV) + ")"

    def f_e(e, x):                    # f(e | x)
        return f"({p_ex(e, x)}/{p_x(x)})"

    def f_m(m, e, x):                 # f(m | e, x)
        return f"({f(e, m, x)}/{p_ex(e, x)})"

    def eta(e, es, x):
        return "(" + " + ".join(f"{mu(e, m, x)}*{f_m(m, es, x)}" for m in LV) + ")"

    def at_x(h):
        return " + ".join(f"KroneckerDelta({x}, X_star)*{h(x)}" for x in LV)

    return {
        "mu1": " + ".join(
            f"KroneckerDelta({m}, M_star)*KroneckerDelta({x}, X_star)*{mu(1, m, x)}"
            for m in LV for x in LV),
        "w": " + ".join(
            f"KroneckerDelta({m}, M_star)*KroneckerDelta({x}, X_star)"
            f"*({f_m(m, 0, x)}/{f_m(m, 1, x)})" for m in LV for x in LV),
        "pE1": at_x(lambda x: f_e(1, x)),
        "pE0": at_x(lambda x: f_e(0, x)),
        "eta10": at_x(lambda x: eta(1, 0, x)),
        "eta00": at_x(lambda x: eta(0, 0, x)),
        "theta0": " + ".join(f"{p_x(x)}*{eta(1, 0, x)}" for x in LV),
        "delta0": " + ".join(f"{p_x(x)}*{eta(0, 0, x)}" for x in LV),
    }


def _symbolic() -> SymbolicPlan:
    (Y, mu1, w, pe1, pe0, e10, e00, th, de, I1, I0) = sp.symbols(
        "Y mu1 w pE1 pE0 eta10 eta00 theta0 delta0 I_E1 I_E0")
    # w = f(M|E=0,X)/f(M|E=1,X)
    ref = (I1 * w / pe1 * (Y - mu1)
           + I0 / pe0 * (mu1 - Y - e10 + e00) + e10 - e00 - th + de)
    return SymbolicPlan(
        reference=ref,
        notation_map={"Y_star": Y, "KroneckerDelta(1, E_star)": I1,
                      "KroneckerDelta(0, E_star)": I0},
        alphabet=[Y, mu1, w, pe1, pe0, e10, e00, th, de, I1, I0],
        reference_centered=True,
        discrete_support={"E": LV, "M": LV, "X": LV},
        definitions=_definitions())


def _numeric() -> NumericPlan:
    laws = small_denominator_laws(
        ["Y", "E", "M", "X"],
        {"Y": [0, 1], "E": [0, 1], "M": [0, 1], "X": list(LV)},
        [_weights(16, s) for s in (4, 15, 33)])

    def pX(L, x):
        return L.marginal_prob({"X": x})

    def fE(L, e, x):
        return L.marginal_prob({"E": e, "X": x}) / pX(L, x)

    def fM(L, m, e, x):
        return (L.marginal_prob({"M": m, "E": e, "X": x})
                / L.marginal_prob({"E": e, "X": x}))

    def mu(L, e, m, x):
        return L.cond_expect(
            lambda o: o["Y"],
            lambda o: o["E"] == e and o["M"] == m and o["X"] == x)

    def eta(L, e, es, x):
        return sum((mu(L, e, m, x) * fM(L, m, es, x) for m in LV), Fraction(0))

    def theta0(L):
        return sum((pX(L, x) * eta(L, 1, 0, x) for x in LV), Fraction(0))

    def delta0(L):
        return sum((pX(L, x) * eta(L, 0, 0, x) for x in LV), Fraction(0))

    def psi(L):
        return theta0(L) - delta0(L)

    def phi_ref(L, o):
        e, m, x, y = o["E"], o["M"], o["X"], Fraction(o["Y"])
        t1 = 0
        if e == 1:
            t1 = (fM(L, m, 0, x) / (fE(L, 1, x) * fM(L, m, 1, x))
                  * (y - mu(L, 1, m, x)))
        t2 = 0
        if e == 0:
            t2 = (mu(L, 1, m, x) - y - eta(L, 1, 0, x) + eta(L, 0, 0, x)) \
                / fE(L, 0, x)
        return (t1 + t2 + eta(L, 1, 0, x) - eta(L, 0, 0, x)
                - theta0(L) + delta0(L))

    def tangent_scores(L):
        return [centred(L, lambda o: Fraction(o["Y"]) * Fraction(o["E"])),
                centred(L, lambda o: Fraction(o["M"]) * Fraction(o["E"])),
                centred(L, lambda o: Fraction(o["Y"]) * Fraction(o["M"])
                        * Fraction(o["X"]))]

    def atom_values(L, o, atoms):
        return FiniteEvaluator(L, o).mapping(atoms)

    return NumericPlan(laws=laws, psi=psi, phi_ref=phi_ref,
                       atom_values=atom_values, tangent_scores=tangent_scores,
                       point_mass_path_legal=True)


CASE = case(benchmark_id=ITEM.benchmark_id, surface="dsl", build=_build,
            symbolic_factory=_symbolic, numeric_factory=_numeric)

