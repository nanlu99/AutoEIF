"""H07 Variable importance  Theta_s = E[(E[Y|X] - E[Y|X_{-s}])^2].

Citation: Williamson, Gilbert, Carone, Simon, "Nonparametric variable
importance assessment using machine learning techniques", Biometrics
77(1):9-22, 2021, doi 10.1111/biom.13392 (PMC7946807 manuscript numbering).
Source location: Sec. 2.1, eqs. (3)-(5) and Lemma 1 (EIF of Theta_s).
Benchmark: X = (X1, X2), s = {1}, X_{-s} = X2, all discrete; Y binary.
Reference EIF (Lemma 1): 2(y-mu(x))(mu(x)-mu_s(x2)) + (mu(x)-mu_s(x2))^2
  - Theta_s. (The JASA 2023 R^2 influence function has a printed defect and
  is NOT used.) The mean-zero check against the Gateaux derivative is the
  the item author's, not the paper's.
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
    item_id="H07", slug="variable_importance", category="functional",
    citation=("Williamson, Gilbert, Carone, Simon (2021), Nonparametric "
              "variable importance assessment using machine learning "
              "techniques, Biometrics 77(1):9-22, doi 10.1111/biom.13392"),
    source_location="Sec. 2.1, eqs. (3)-(5); Lemma 1 (EIF of Theta_s)",
    estimand_text=("Theta_s(P) = E[(E[Y|X]-E[Y|X_{-s}])^2], X=(X1,X2), "
                   "s={1}, X_{-s}=X2"),
    model_text=("Nonparametric; only restriction: Y|X=x has finite second "
                "moment P-a.s."),
    reference_eif_text=("2{y-mu(x)}{mu(x)-mu_s(x)} + {mu(x)-mu_s(x)}^2 - "
                        "Theta_s"),
    expected_label="PASS-A",
    assumptions=["Finite conditional second moment of Y (model, Sec 2.1)",
                 "Estimator assumptions A1-A3 (Sec 2.3) are not EIF "
                 "assumptions; var(Y)>0 and E Y^2<inf left implicit"])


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
    RV("X1", continuous=False)
    RV("X2", continuous=False)
    Yv = Y.symbol()
    Yp = sp.Symbol("Yprime", real=True)
    L = (0, 1)

    def fm(x1, x2):
        return sp.Integral(f(Yp, x1, x2), (Yp, -sp.oo, sp.oo))

    def fy(x1, x2):
        return sp.Integral(Yv * f(Yv, x1, x2), (Yv, -sp.oo, sp.oo))

    def mu(x1, x2):
        return fy(x1, x2) / fm(x1, x2)

    def mus(x2):
        return sum(fy(a, x2) for a in L) / sum(fm(a, x2) for a in L)

    theta = sum(fm(a, b) * (mu(a, b) - mus(b)) ** 2 for a in L for b in L)
    model = DSLModelDeclaration(
        observation=(DSLVariable("Y", True), DSLVariable("X1", False),
                     DSLVariable("X2", False)),
        description=ITEM.model_text, assumptions=tuple(ITEM.assumptions),
        tangent=NONPARAMETRIC_JOINT)
    return DslBundle(estimand=Estimand(theta), model=model)


#: Levels of X1 and X2, as used by the numerical laws below.
LEVELS = (0, 1)


def _definitions() -> dict:
    """Lemma 1's named quantities in AutoEIF's printed atom alphabet.

    ``f_X1_X2(a, b)`` is P(X1=a, X2=b) and ``Expectation(Y, Eq(X1, a), Eq(X2, b))``
    is mu(a, b); a function of the observation is written by its value at each
    support point. mu = mu(x), mu_s = mu_s(x2) = E[Y | X2 = x2] =
    sum_a P(X1=a, X2=x2) mu(a, x2) / P(X2=x2), Theta = Theta_s. These define the
    reference's symbols; they are not pieces of an EIF.
    """
    def mu(a, b):
        return f"Expectation(Y, Eq(X1, {a}), Eq(X2, {b}))"

    def f(a, b):
        return f"f_X1_X2({a}, {b})"

    def mus(b):
        num = " + ".join(f"{f(a, b)}*{mu(a, b)}" for a in LEVELS)
        den = " + ".join(f(a, b) for a in LEVELS)
        return f"(({num})/({den}))"

    return {
        "mu": " + ".join(f"KroneckerDelta({a}, X1_star)*KroneckerDelta({b}, X2_star)"
                         f"*{mu(a, b)}" for a in LEVELS for b in LEVELS),
        "mu_s": " + ".join(f"KroneckerDelta({b}, X2_star)*{mus(b)}" for b in LEVELS),
        "Theta": " + ".join(f"{f(a, b)}*({mu(a, b)} - {mus(b)})**2"
                            for a in LEVELS for b in LEVELS),
    }


def _symbolic() -> SymbolicPlan:
    Y, mu, mus, Th = sp.symbols("Y mu mu_s Theta")
    return SymbolicPlan(
        reference=2 * (Y - mu) * (mu - mus) + (mu - mus) ** 2 - Th,
        notation_map={"Y_star": Y}, alphabet=[Y, mu, mus, Th],
        reference_centered=True,
        discrete_support={"X1": LEVELS, "X2": LEVELS},
        definitions=_definitions())


def _numeric() -> NumericPlan:
    L2 = (0, 1)
    laws = small_denominator_laws(
        ["Y", "X1", "X2"], {"Y": [0, 1], "X1": [0, 1], "X2": [0, 1]},
        [_weights(8, s) for s in (7, 13, 31)])

    def p(L, a, b):
        return L.marginal_prob({"X1": a, "X2": b})

    def mu(L, a, b):
        return L.cond_expect(lambda o: o["Y"],
                             lambda o: o["X1"] == a and o["X2"] == b)

    def mus(L, b):
        return L.cond_expect(lambda o: o["Y"], lambda o: o["X2"] == b)

    def psi(L):
        return sum((p(L, a, b) * (mu(L, a, b) - mus(L, b)) ** 2
                    for a in L2 for b in L2), Fraction(0))

    def phi_ref(L, o):
        a, b, y = o["X1"], o["X2"], Fraction(o["Y"])
        dlt = mu(L, a, b) - mus(L, b)
        return 2 * (y - mu(L, a, b)) * dlt + dlt ** 2 - psi(L)

    def atom_values(L, o, atoms):
        return FiniteEvaluator(L, o).mapping(atoms)

    def tangent_scores(L):
        return [centred(L, lambda o: Fraction(o["Y"]) * Fraction(o["X1"])),
                centred(L, lambda o: Fraction(o["X1"]) * Fraction(o["X2"])),
                centred(L, lambda o: Fraction(o["Y"]) * Fraction(o["X2"]))]

    return NumericPlan(laws=laws, psi=psi, phi_ref=phi_ref,
                       atom_values=atom_values, tangent_scores=tangent_scores,
                       point_mass_path_legal=True)


CASE = case(benchmark_id=ITEM.benchmark_id, surface="dsl", build=_build,
            symbolic_factory=_symbolic, numeric_factory=_numeric)
