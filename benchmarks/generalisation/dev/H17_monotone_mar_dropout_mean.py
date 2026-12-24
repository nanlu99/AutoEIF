"""H17 Mean outcome with monotone two-stage MAR dropout (R=3).

Citation: Barnwell & Chaudhuri, "A note on efficiency in estimation with
monotonically missing at random data", McGill working paper (Aug 10, 2023);
published as "Efficiency in estimation under monotonic attrition",
Econometric Theory 41(6):1358-1391, 2025, DOI 10.1017/S0266466624000203
(journal text not read; numbering is the working paper's).
Source: Lemma 1 / Proposition 2 (sec. 2.2-3), eq. (1) MAR, eq. (2).
Printed (m = Y - beta, a=1, b=R=3):
  EIF = sum_{r=2}^3 I(C>=r)/P(C>=r|T_{r-1}) (E[Y|T_r]-E[Y|T_{r-1}]) + E[Y|T_1] - beta.
Encoding of the observed law: coordinates (Y, C, Z1, Z2); unobserved
components carry the sentinel 2 (Z2=2 iff C=1, Y=2 iff C<3). Z1, Z2, Y binary.
Symbolic reference: the printed display above over named symbols (the inverse
probability weights, E[Y|T_2], E[Y|T_1] and beta), with the nuisance symbols
written in AutoEIF's printed atom alphabet by ``_definitions`` and the support of
(C, Z1, Z2) declared, for the comparator's support case split (layer 3d). The
numeric finite-law reference below is unchanged.
"""
from __future__ import annotations

import itertools
from fractions import Fraction

import sympy as sp

from benchmarks.literature_eif.harness.case import (
    DslBundle, NumericPlan, SymbolicPlan, case)
from benchmarks.literature_eif.harness.dgp import FiniteLaw, centred
from benchmarks.literature_eif.specs.E00_common import FiniteEvaluator

from ._common import DevItem

NA = 2

ITEM = DevItem(
    item_id="H17", slug="monotone_mar_dropout_mean", category="sequential",
    citation=("Barnwell & Chaudhuri (2023 working paper; Econometric Theory "
              "41(6):1358-1391, 2025), Efficiency in estimation under "
              "monotonic attrition"),
    source_location="Working paper Lemma 1 and Proposition 2; eq. (1) MAR, eq. (2), eq. (5)",
    estimand_text="beta = E[Y], Y a component of Z_3, observed only if C=3 (two-stage dropout, R=3)",
    model_text=("Monotone MAR (eq. 1): P(C=r|T_R(Z),C>=r)=P(C=r|T_r(Z),C>=r); "
                "no other restriction, hence nonparametric (saturated) for O=(C,T_C(Z))"),
    reference_eif_text=("Lemma 1 specialised: sum_{r=2}^3 I(C>=r)/P(C>=r|T_{r-1}) "
                        "(E[Y|T_r]-E[Y|T_{r-1}]) + E[Y|T_1] - beta"),
    expected_label="PASS-EQUIVALENT",
    assumptions=["(1) MAR", "A1 iid", "A2 P(C=R|T_R(Z)) bounded away from 0",
                 "A3 M full column rank (trivial: M=-1)", "V finite positive definite",
                 "implicit: finite second moments of Y and nuisance regressions"])


def _build() -> DslBundle:
    from autoeif import RV, Estimand
    from autoeif.dsl_report import (
        DSLModelDeclaration, DSLVariable, NONPARAMETRIC_JOINT)
    from autoeif.symbols import JOINT_DENSITY as f
    Y = RV("Y", continuous=True)
    for n in ("C", "Z1", "Z2"):
        RV(n, continuous=False)
    Yv = Y.symbol()
    Yp = sp.Symbol("Yprime", real=True)

    def fy(c, z1, z2):           # sum over Y of f
        return sp.Integral(f(Yp, c, z1, z2), (Yp, -sp.oo, sp.oo))

    def m2(z1, z2):              # E[Y | Z1,Z2, C=3]
        return sp.Integral(Yv * f(Yv, 3, z1, z2), (Yv, -sp.oo, sp.oo)) / fy(3, z1, z2)

    def f_ge2(z1, z2):           # mass of {C>=2, Z1=z1, Z2=z2}
        return fy(2, z1, z2) + fy(3, z1, z2)

    def f_z1(z1):
        return fy(1, z1, NA) + sum(f_ge2(z1, z2) for z2 in (0, 1))

    def f_ge2_z1(z1):
        return sum(f_ge2(z1, z2) for z2 in (0, 1))

    # beta = sum_{z1} f(z1) sum_{z2} P(z2|z1,C>=2) m2(z1,z2)
    psi = sum(f_z1(z1) * sum(f_ge2(z1, z2) / f_ge2_z1(z1) * m2(z1, z2) for z2 in (0, 1))
              for z1 in (0, 1))
    model = DSLModelDeclaration(
        observation=(DSLVariable("Y", True), DSLVariable("C", False),
                     DSLVariable("Z1", False), DSLVariable("Z2", False)),
        description=ITEM.model_text, assumptions=tuple(ITEM.assumptions),
        tangent=NONPARAMETRIC_JOINT)
    return DslBundle(estimand=Estimand(psi), model=model)


def _law(k, p1, h1, p2, h2, py):
    """Observed law of O=(Y,C,Z1,Z2) from MAR factors (Fractions).

    p1[z1]; h1[z1]=P(C=1|z1); p2[z1][z2]; h2[(z1,z2)]=P(C=2|z1,z2,C>=2);
    py[(z1,z2)]=P(Y=1|z1,z2).
    """
    m = {}
    for z1 in (0, 1):
        m[(NA, 1, z1, NA)] = p1[z1] * h1[z1]
        for z2 in (0, 1):
            base = p1[z1] * (1 - h1[z1]) * p2[z1][z2]
            m[(NA, 2, z1, z2)] = base * h2[(z1, z2)]
            for y in (0, 1):
                q = py[(z1, z2)] if y == 1 else 1 - py[(z1, z2)]
                m[(y, 3, z1, z2)] = base * (1 - h2[(z1, z2)]) * q
    return FiniteLaw.from_mapping(("Y", "C", "Z1", "Z2"), m, f"mar{k}")


def _laws():
    F = Fraction
    return [
        _law(0, {0: F(2, 5), 1: F(3, 5)}, {0: F(1, 4), 1: F(1, 3)},
             {0: {0: F(1, 2), 1: F(1, 2)}, 1: {0: F(1, 3), 1: F(2, 3)}},
             {(0, 0): F(1, 5), (0, 1): F(1, 4), (1, 0): F(1, 3), (1, 1): F(1, 6)},
             {(0, 0): F(1, 5), (0, 1): F(3, 5), (1, 0): F(1, 2), (1, 1): F(4, 5)}),
        _law(1, {0: F(1, 2), 1: F(1, 2)}, {0: F(1, 5), 1: F(2, 5)},
             {0: {0: F(2, 3), 1: F(1, 3)}, 1: {0: F(1, 4), 1: F(3, 4)}},
             {(0, 0): F(1, 3), (0, 1): F(1, 6), (1, 0): F(1, 5), (1, 1): F(2, 5)},
             {(0, 0): F(2, 3), (0, 1): F(1, 3), (1, 0): F(1, 4), (1, 1): F(1, 2)}),
        _law(2, {0: F(1, 3), 1: F(2, 3)}, {0: F(1, 6), 1: F(1, 2)},
             {0: {0: F(3, 5), 1: F(2, 5)}, 1: {0: F(1, 2), 1: F(1, 2)}},
             {(0, 0): F(1, 4), (0, 1): F(1, 3), (1, 0): F(1, 2), (1, 1): F(1, 5)},
             {(0, 0): F(1, 3), (0, 1): F(1, 2), (1, 0): F(2, 5), (1, 1): F(3, 4)}),
    ]


def _definitions() -> dict:
    """The display's named quantities in AutoEIF's printed atom alphabet.

    ``f_C_Z1_Z2(c, z1, z2)`` is P(C=c, Z1=z1, Z2=z2) and
    ``Expectation(Y, Eq(C, 3), Eq(Z1, z1), Eq(Z2, z2))`` is E[Y | T_2] =
    E[Y | Z1=z1, Z2=z2] under MAR (identified on the completers C=3), exactly
    the nuisance of the numeric reference below. E[Y | T_1] = sum_{z2}
    P(C>=2, z1, z2)/P(C>=2, z1) E[Y | T_2], P(C>=2 | T_1) = P(C>=2, z1)/P(z1) and
    P(C>=3 | T_2) = P(C>=2 | T_1) P(C=3 | z1, z2, C>=2) (MAR), beta = E[Y].

    The observation space is not a product: Z2 is the sentinel 2 exactly when
    C=1, and the dropout stage is observed. A function of the observation is
    therefore written as a sum over the observed cells (c, z1, z2), each with the
    product of its three indicators, so that it is 0 off those cells, exactly as
    the cell-indicator terms of AutoEIF's output are. The weights W2 =
    I(C>=2)/P(C>=2 | T_1) and W3 = I(C>=3)/P(C>=3 | T_2) are the display's
    indicator-over-probability factors written as one function of the
    observation: T_2 is not observed at C=1, so the probability alone is not a
    function there. These define the reference's symbols; they are not pieces of
    an EIF.
    """
    cells = ([(1, z1, NA) for z1 in (0, 1)]
             + [(c, z1, z2) for c in (2, 3) for z1 in (0, 1) for z2 in (0, 1)])
    stage2 = [cell for cell in cells if cell[0] >= 2]

    def f(c, z1, z2):
        return f"f_C_Z1_Z2({c}, {z1}, {z2})"

    def m2(z1, z2):
        return f"Expectation(Y, Eq(C, 3), Eq(Z1, {z1}), Eq(Z2, {z2}))"

    def ge2(z1, z2):                  # P(C>=2, Z1=z1, Z2=z2)
        return f"({f(2, z1, z2)} + {f(3, z1, z2)})"

    def ge2_z1(z1):                   # P(C>=2, Z1=z1)
        return "(" + " + ".join(ge2(z1, z2) for z2 in (0, 1)) + ")"

    def p_z1(z1):                     # P(Z1=z1): all three stages
        return f"({f(1, z1, NA)} + {ge2_z1(z1)})"

    def m1(z1):                       # E[Y | T_1 = z1]
        num = " + ".join(f"{ge2(z1, z2)}*{m2(z1, z2)}" for z2 in (0, 1))
        return f"(({num})/{ge2_z1(z1)})"

    def ind(c, z1, z2):
        return (f"KroneckerDelta({c}, C_star)*KroneckerDelta({z1}, Z1_star)"
                f"*KroneckerDelta({z2}, Z2_star)")

    return {
        "m2": " + ".join(f"{ind(*cell)}*{m2(cell[1], cell[2])}" for cell in stage2),
        "m1": " + ".join(f"{ind(*cell)}*{m1(cell[1])}" for cell in cells),
        "W2": " + ".join(f"{ind(*cell)}*{p_z1(cell[1])}/{ge2_z1(cell[1])}"
                         for cell in stage2),
        "W3": " + ".join(
            f"{ind(3, z1, z2)}*{p_z1(z1)}/{ge2_z1(z1)}*{ge2(z1, z2)}/{f(3, z1, z2)}"
            for z1 in (0, 1) for z2 in (0, 1)),
        "beta": " + ".join(f"{p_z1(z1)}*{m1(z1)}" for z1 in (0, 1)),
    }


def _symbolic() -> SymbolicPlan:
    """Printed display: sum_{r=2}^3 I(C>=r)/P(C>=r|T_{r-1}) (E[Y|T_r]-E[Y|T_{r-1}])
    + E[Y|T_1] - beta, with E[Y|T_3] = Y."""
    Y, m1, m2, W2, W3, beta = sp.symbols("Y m1 m2 W2 W3 beta")
    ref = W2 * (m2 - m1) + W3 * (Y - m2) + m1 - beta
    return SymbolicPlan(
        reference=ref, notation_map={"Y_star": Y},
        alphabet=[Y, m1, m2, W2, W3, beta], reference_centered=True,
        discrete_support={"C": (1, 2, 3), "Z1": (0, 1), "Z2": (0, 1, NA)},
        definitions=_definitions())


def _numeric() -> NumericPlan:
    def P(L, **kw):
        return L.marginal_prob(kw)

    def ge2(L, **kw):            # P(C>=2, ...)
        return P(L, C=2, **kw) + P(L, C=3, **kw)

    def m2(L, z1, z2):           # E[Y | T_2] = E[Y|Z1,Z2,C=3]
        return L.cond_expect(lambda o: o["Y"],
                             lambda o: (o["C"], o["Z1"], o["Z2"]) == (3, z1, z2))

    def m1(L, z1):               # E[Y | T_1] under MAR
        return sum((ge2(L, Z1=z1, Z2=z2) / ge2(L, Z1=z1) * m2(L, z1, z2)
                    for z2 in (0, 1)), Fraction(0))

    def psi(L):
        return sum((P(L, Z1=z1) * m1(L, z1) for z1 in (0, 1)), Fraction(0))

    def phi_ref(L, o):
        c, z1, z2, y = o["C"], o["Z1"], o["Z2"], Fraction(o["Y"])
        out = m1(L, z1) - psi(L)
        if c >= 2:               # r = 2: I(C>=2)/P(C>=2|T_1) (E[Y|T_2]-E[Y|T_1])
            out += (m2(L, z1, z2) - m1(L, z1)) * P(L, Z1=z1) / ge2(L, Z1=z1)
        if c == 3:               # r = 3: I(C>=3)/P(C>=3|T_2) (Y - E[Y|T_2])
            out += (y - m2(L, z1, z2)) * ge2(L, Z1=z1, Z2=z2) / P(L, C=3, Z1=z1, Z2=z2) \
                * P(L, Z1=z1) / ge2(L, Z1=z1)
        return out

    def atom_values(L, o, atoms):
        return FiniteEvaluator(L, o).mapping(atoms)

    def tangent_scores(L):
        return [centred(L, lambda o: Fraction(o["C"]) * Fraction(o["Z1"])),
                centred(L, lambda o: Fraction(o["Y"]) * Fraction(o["Z2"]))]

    return NumericPlan(laws=_laws(), psi=psi, phi_ref=phi_ref,
                       atom_values=atom_values, tangent_scores=tangent_scores,
                       point_mass_path_legal=True)


CASE = case(benchmark_id=ITEM.benchmark_id, surface="dsl", build=_build,
            symbolic_factory=_symbolic, numeric_factory=_numeric)
