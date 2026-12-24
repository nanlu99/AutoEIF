"""H20 Value of a known two-stage dynamic regime d=(d1,d2).

Citation: Diaz, Williams, Hoffman, Schenck, JASA 118(542):846-857, 2023,
arXiv:2006.01366v4.
Source: Theorem 2 p. 15 / eq. (4); deterministic d_t(h_t) specialisation by the
item's author (class B). Regime here: d1(L1)=L1, d2(A1,L1,L2)=(A1+L2) mod 2.
EIF = 1{A1=d1}/g1 {m2(d2(H2),H2)-m1(A1,L1)}
      + 1{A1=d1}1{A2=d2}/(g1 g2) {Y-m2(A2,H2)} + m1(d1(L1),L1) - theta.
Symbolic reference: the printed display above over named symbols (the indicators
1{A1=d1(L1)} and 1{A2=d2(H2)}, the propensities g1(A1|L1) and g2(A2|H2) at the
observation, the regressions m2(d2(H2),H2), m2(A2,H2), m1(A1,L1), m1(d1(L1),L1)
and theta), with the nuisance symbols written in AutoEIF's printed atom alphabet
by ``_definitions`` and the support of the four discrete coordinates (L1, A1,
L2, A2) declared, for the comparator's support case split (layer 3d). The
outcome Y is continuous and carries no declared support. The numeric finite-law
reference below is unchanged."""
from __future__ import annotations

import itertools
from fractions import Fraction

import sympy as sp

from benchmarks.literature_eif.harness.case import (
    DslBundle, NumericPlan, SymbolicPlan, case)
from benchmarks.literature_eif.harness.dgp import centred
from benchmarks.literature_eif.specs.E00_common import (
    FiniteEvaluator, small_denominator_laws)

from ._common import DevItem

LV = (0, 1)
COORDS = ["Y", "L1", "A1", "L2", "A2"]

ITEM = DevItem(
    item_id="H20", slug="dynamic_two_stage_regime", category="sequential",
    citation=("Diaz, Williams, Hoffman, Schenck (2023), Nonparametric causal "
              "effects based on longitudinal modified treatment policies, "
              "JASA 118(542):846-857, DOI 10.1080/01621459.2021.1955691; "
              "arXiv:2006.01366v4"),
    source_location="Theorem 1 p. 12 (identification); Theorem 2 p. 15 with eq. (4), p. 14-15",
    estimand_text='theta = E[m_1(d_1(L_1), L_1)] for the known regime d1(L1)=L1, d2=(A1+L2)%2',
    model_text=("Nonparametric model on Z=(L1,A1,L2,A2,Y) (sec. 2), tau=2; "
                "A1,A2,L1,L2 binary, Y in {0,1} (mean outcome)"),
    reference_eif_text='Theorem 2 eq. (4) specialised to deterministic d_t(h_t): see module docstring',
    expected_label="PASS-EQUIVALENT",
    assumptions=["Assumption 1 positivity (support inclusion)",
                 "Assumption 2/3 sequential randomization (NPSEM)",
                 "Theorem 2: A_t discrete; d does not depend on P",
                 "implicit: consistency, bounded weights / g_t > 0, finite second moments"])


def _build() -> DslBundle:
    from autoeif import RV, Estimand
    from autoeif.dsl_report import (
        DSLModelDeclaration, DSLVariable, NONPARAMETRIC_JOINT)
    from autoeif.symbols import JOINT_DENSITY as f
    Y = RV("Y", continuous=True)
    for n in ("L1", "A1", "L2", "A2"):
        RV(n, continuous=False)
    Yv = Y.symbol()
    Yp = sp.Symbol("Yprime", real=True)

    def fm(l1=None, a1=None, l2=None, a2=None):
        """Marginal mass: sum over discrete coords left as None, integrate Y."""
        tot = 0
        for v in itertools.product(*[(x,) if x is not None else LV for x in (l1, a1, l2, a2)]):
            tot += sp.Integral(f(Yp, *v), (Yp, -sp.oo, sp.oo))
        return tot

    def m2(l1, a1, l2, a2):  # E[Y | L1,A1,L2,A2]
        return sp.Integral(Yv * f(Yv, l1, a1, l2, a2), (Yv, -sp.oo, sp.oo)) / fm(l1, a1, l2, a2)

    def d1(l1):
        return l1

    def d2(a1, l1, l2):
        return (a1 + l2) % 2

    # theta = sum_{l1,l2} f(l1) f(l2|l1,A1=d1(l1)) E[Y|l1,d1,l2,d2(d1,l1,l2)]
    psi = sum(fm(l1) * fm(l1, d1(l1), l2) / fm(l1, d1(l1))
              * m2(l1, d1(l1), l2, d2(d1(l1), l1, l2))
              for l1 in LV for l2 in LV)

    model = DSLModelDeclaration(
        observation=(DSLVariable("Y", True), DSLVariable("L1", False),
                     DSLVariable("A1", False), DSLVariable("L2", False),
                     DSLVariable("A2", False)),
        description=ITEM.model_text, assumptions=tuple(ITEM.assumptions),
        tangent=NONPARAMETRIC_JOINT)
    return DslBundle(estimand=Estimand(psi), model=model)


def _definitions() -> dict:
    """The display's named quantities in AutoEIF's printed atom alphabet.

    ``f_L1_A1_L2_A2(l1, a1, l2, a2)`` is P(L1=l1, A1=a1, L2=l2, A2=a2) and
    ``Expectation(Y, Eq(L1, l1), Eq(A1, a1), Eq(L2, l2), Eq(A2, a2))`` is
    m_2(a2, h_2) = E[Y | A2=a2, H2=(l1, a1, l2)], the nuisance of the numeric
    reference below. g_1(a1|l1) = P(l1, a1)/P(l1), g_2(a2|h_2) = P(h_2, a2)/P(h_2),
    m_1(a1, l1) = E[m_2(d_2(H2), H2) | A1=a1, L1=l1] = sum_{l2} P(l2|l1, a1)
    m_2(d_2(a1, l1, l2), h_2) and theta = sum_{l1} P(l1) m_1(d_1(l1), l1), for the
    regime d_1(l1) = l1, d_2(a1, l1, l2) = (a1 + l2) mod 2.

    A function of the observation is written by its value at each level of the
    coordinates it depends on, ``sum_c KroneckerDelta(c, C_star) * h(c)``, so it
    is 0 off the observed cell exactly as the cell-indicator terms of AutoEIF's
    output are. Id1 = 1{A1 = d_1(L1)} and Id2 = 1{A2 = d_2(A1, L1, L2)} are the
    regime's indicators written that way (the observed A1 and A2 against the
    value the regime assigns); g1, g2, m2, m2d, m1 and m1d are the display's
    g_1(A1|L1), g_2(A2|H2), m_2(A2,H2), m_2(d_2(H2),H2), m_1(A1,L1) and
    m_1(d_1(L1),L1) so written. These define the reference's symbols; they are
    not pieces of an EIF.
    """
    def d1(l1):
        return l1

    def d2(a1, l1, l2):
        return (a1 + l2) % 2

    def f(l1, a1, l2, a2):
        return f"f_L1_A1_L2_A2({l1}, {a1}, {l2}, {a2})"

    def m2(l1, a1, l2, a2):
        return (f"Expectation(Y, Eq(L1, {l1}), Eq(A1, {a1}), Eq(L2, {l2}), "
                f"Eq(A2, {a2}))")

    def p_h2(l1, a1, l2):                 # P(L1=l1, A1=a1, L2=l2)
        return "(" + " + ".join(f(l1, a1, l2, a2) for a2 in LV) + ")"

    def p_h1(l1, a1):                     # P(L1=l1, A1=a1)
        return "(" + " + ".join(p_h2(l1, a1, l2) for l2 in LV) + ")"

    def p_l1(l1):                         # P(L1=l1)
        return "(" + " + ".join(p_h1(l1, a1) for a1 in LV) + ")"

    def m1(a1, l1):                       # E[m_2(d_2(H2), H2) | A1=a1, L1=l1]
        return "(" + " + ".join(
            f"{p_h2(l1, a1, l2)}/{p_h1(l1, a1)}*{m2(l1, a1, l2, d2(a1, l1, l2))}"
            for l2 in LV) + ")"

    def over(coords, term):               # sum over the observed cells of ``coords``
        return " + ".join(
            "*".join(f"KroneckerDelta({v}, {c}_star)" for c, v in zip(coords, cell))
            + f"*({term(*cell)})"
            for cell in itertools.product(LV, repeat=len(coords)))

    return {
        "Id1": " + ".join(f"KroneckerDelta({l1}, L1_star)*KroneckerDelta({d1(l1)}, A1_star)"
                          for l1 in LV),
        # d_2 does not depend on l1, so Id2 is a function of (A1, L2, A2) only.
        "Id2": " + ".join(
            f"KroneckerDelta({a1}, A1_star)*KroneckerDelta({l2}, L2_star)"
            f"*KroneckerDelta({d2(a1, 0, l2)}, A2_star)"
            for a1 in LV for l2 in LV),
        "g1": over(("L1", "A1"), lambda l1, a1: f"{p_h1(l1, a1)}/{p_l1(l1)}"),
        "g2": over(("L1", "A1", "L2", "A2"),
                   lambda l1, a1, l2, a2: f"{f(l1, a1, l2, a2)}/{p_h2(l1, a1, l2)}"),
        "m2": over(("L1", "A1", "L2", "A2"), m2),
        "m2d": over(("L1", "A1", "L2"),
                    lambda l1, a1, l2: m2(l1, a1, l2, d2(a1, l1, l2))),
        "m1": over(("L1", "A1"), lambda l1, a1: m1(a1, l1)),
        "m1d": over(("L1",), lambda l1: m1(d1(l1), l1)),
        "theta": " + ".join(f"{p_l1(l1)}*{m1(d1(l1), l1)}" for l1 in LV),
    }


def _symbolic() -> SymbolicPlan:
    """Printed eq. (4), regime d1(L1)=L1, d2=(A1+L2)%2:
    1{A1=d1}/g1 {m2(d2(H2),H2) - m1(A1,L1)}
    + 1{A1=d1}1{A2=d2}/(g1 g2) {Y - m2(A2,H2)} + m1(d1(L1),L1) - theta."""
    Y, Id1, Id2, g1, g2, m1, m1d, m2, m2d, th = sp.symbols(
        "Y Id1 Id2 g1 g2 m1 m1d m2 m2d theta")
    ref = Id1 / g1 * (m2d - m1) + Id1 * Id2 / (g1 * g2) * (Y - m2) + m1d - th
    return SymbolicPlan(
        reference=ref,
        notation_map={"Y_star": Y},
        alphabet=[Y, Id1, Id2, g1, g2, m1, m1d, m2, m2d, th],
        reference_centered=True,
        discrete_support={"L1": LV, "A1": LV, "L2": LV, "A2": LV},
        definitions=_definitions())


def _w(n, k):
    return [((k + 3) * i * i + (2 * k + 1) * i + k) % 7 + 1 for i in range(n)]


def _numeric() -> NumericPlan:
    laws = small_denominator_laws(COORDS, {c: list(LV) for c in COORDS},
                                  [_w(32, 1), _w(32, 2), _w(32, 4)])

    def P(L, **kw):
        return L.marginal_prob(kw)

    def g1(L, a1, l1):
        return P(L, A1=a1, L1=l1) / P(L, L1=l1)

    def g2(L, a2, l1, a1, l2):
        return P(L, A2=a2, L1=l1, A1=a1, L2=l2) / P(L, L1=l1, A1=a1, L2=l2)

    def M2(L, a2, l1, a1, l2):
        return L.cond_expect(lambda o: o["Y"], lambda o: (o["L1"], o["A1"], o["L2"], o["A2"]) == (l1, a1, l2, a2))

    def d1(l1):
        return l1

    def d2(a1, l1, l2):
        return (a1 + l2) % 2

    def M1(L, a1, l1):  # E[ m2(d2(H2), H2) | A1=a1, L1=l1 ]
        return sum((P(L, L1=l1, A1=a1, L2=l2) / P(L, L1=l1, A1=a1)
                    * M2(L, d2(a1, l1, l2), l1, a1, l2) for l2 in LV), Fraction(0))

    def psi(L):
        return sum((P(L, L1=l1) * M1(L, d1(l1), l1) for l1 in LV), Fraction(0))

    def phi_ref(L, o):
        y, l1, a1, l2, a2 = Fraction(o["Y"]), o["L1"], o["A1"], o["L2"], o["A2"]
        i1 = Fraction(a1 == d1(l1))
        i2 = Fraction(a2 == d2(a1, l1, l2))
        w1 = i1 / g1(L, a1, l1)
        w2 = i1 * i2 / (g1(L, a1, l1) * g2(L, a2, l1, a1, l2))
        return (w1 * (M2(L, d2(a1, l1, l2), l1, a1, l2) - M1(L, a1, l1))
                + w2 * (y - M2(L, a2, l1, a1, l2)) + M1(L, d1(l1), l1) - psi(L))

    def atom_values(L, o, atoms):
        return FiniteEvaluator(L, o).mapping(atoms)

    def tangent_scores(L):
        return [centred(L, lambda o: Fraction(o["Y"]) * Fraction(o["L2"])),
                centred(L, lambda o: Fraction(o["A1"]) * Fraction(o["A2"]))]

    return NumericPlan(laws=laws, psi=psi, phi_ref=phi_ref,
                       atom_values=atom_values, tangent_scores=tangent_scores,
                       point_mass_path_legal=True)


CASE = case(benchmark_id=ITEM.benchmark_id, surface="dsl", build=_build,
            symbolic_factory=_symbolic, numeric_factory=_numeric)
