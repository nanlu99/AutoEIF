"""H19 Static two-time-point g-formula E[Y^{a1,a2}], a*=(1,1).

Citation: Diaz, Williams, Hoffman, Schenck, JASA 118(542):846-857, 2023,
arXiv:2006.01366v4. Source: Theorem 2 p. 15 / eq. (4) pp. 14-15 (general d);
static specialisation d(a_t,h_t)=a_t* by the item's author (class B).
EIF = 1{A1=a1*}/g1 {m2(a2*,H2)-m1(A1,L1)}
      + 1{A1=a1*}1{A2=a2*}/(g1 g2) {Y-m2(A2,H2)} + m1(a1*,L1) - theta.
Symbolic reference: the printed display above over named symbols (the indicators
1{A1=a1*} and 1{A2=a2*}, the propensities g1(A1|L1) and g2(A2|H2) at the
observation, the regressions m2(a2*,H2), m2(A2,H2), m1(A1,L1), m1(a1*,L1) and
theta), with the nuisance symbols written in AutoEIF's printed atom alphabet by
``_definitions`` and the support of the four discrete coordinates (L1, A1, L2,
A2) declared, for the comparator's support case split (layer 3d). The outcome Y
is continuous and carries no declared support. The numeric finite-law reference
below is unchanged."""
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
    item_id="H19", slug="static_two_stage_gformula", category="sequential",
    citation=("Diaz, Williams, Hoffman, Schenck (2023), Nonparametric causal "
              "effects based on longitudinal modified treatment policies, "
              "JASA 118(542):846-857, DOI 10.1080/01621459.2021.1955691; "
              "arXiv:2006.01366v4"),
    source_location="Theorem 1 p. 12 (identification); Theorem 2 p. 15 with eq. (4), p. 14-15",
    estimand_text='theta = E[m_1(A_1^d, L_1)], static regime A1=A2=1 (g-formula); m2=E[Y|A2,H2], m1=E[m2(a2*,H2)|A1,L1]',
    model_text=("Nonparametric model on Z=(L1,A1,L2,A2,Y) (sec. 2), tau=2; "
                "A1,A2,L1,L2 binary, Y in {0,1} (mean outcome)"),
    reference_eif_text='Theorem 2 eq. (4) specialised to static d: see module docstring (r_t = 1{A_t=a_t*}/g_t)',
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

    a1s, a2s = 1, 1          # static regime a* = (1, 1)
    # theta = sum_{l1,l2} f(l1) f(l2|l1,a1*) E[Y|l1,a1*,l2,a2*]
    psi = sum(fm(l1) * fm(l1, a1s, l2) / fm(l1, a1s) * m2(l1, a1s, l2, a2s)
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
    m_1(a1, l1) = E[m_2(a2*, H2) | A1=a1, L1=l1] = sum_{l2} P(l2|l1, a1) m_2(a2*, h_2)
    and theta = sum_{l1} P(l1) m_1(a1*, l1), with the static regime a* = (1, 1).

    A function of the observation is written by its value at each level of the
    coordinates it depends on, ``sum_c KroneckerDelta(c, C_star) * h(c)``, so it
    is 0 off the observed cell exactly as the cell-indicator terms of AutoEIF's
    output are. g1, g2, m2, m2s, m1 and m1s are the display's g_1(A1|L1),
    g_2(A2|H2), m_2(A2,H2), m_2(a2*,H2), m_1(A1,L1) and m_1(a1*,L1) so written.
    These define the reference's symbols; they are not pieces of an EIF.
    """
    A1S, A2S = 1, 1                       # static regime a* = (1, 1)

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

    def m1(a1, l1):                       # E[m_2(a2*, H2) | A1=a1, L1=l1]
        return "(" + " + ".join(
            f"{p_h2(l1, a1, l2)}/{p_h1(l1, a1)}*{m2(l1, a1, l2, A2S)}"
            for l2 in LV) + ")"

    def over(coords, term):               # sum over the observed cells of ``coords``
        return " + ".join(
            "*".join(f"KroneckerDelta({v}, {c}_star)" for c, v in zip(coords, cell))
            + f"*({term(*cell)})"
            for cell in itertools.product(LV, repeat=len(coords)))

    return {
        "g1": over(("L1", "A1"), lambda l1, a1: f"{p_h1(l1, a1)}/{p_l1(l1)}"),
        "g2": over(("L1", "A1", "L2", "A2"),
                   lambda l1, a1, l2, a2: f"{f(l1, a1, l2, a2)}/{p_h2(l1, a1, l2)}"),
        "m2": over(("L1", "A1", "L2", "A2"), m2),
        "m2s": over(("L1", "A1", "L2"), lambda l1, a1, l2: m2(l1, a1, l2, A2S)),
        "m1": over(("L1", "A1"), lambda l1, a1: m1(a1, l1)),
        "m1s": over(("L1",), lambda l1: m1(A1S, l1)),
        "theta": " + ".join(f"{p_l1(l1)}*{m1(A1S, l1)}" for l1 in LV),
    }


def _symbolic() -> SymbolicPlan:
    """Printed eq. (4), static a* = (1, 1): 1{A1=a1*}/g1 {m2(a2*,H2) - m1(A1,L1)}
    + 1{A1=a1*}1{A2=a2*}/(g1 g2) {Y - m2(A2,H2)} + m1(a1*,L1) - theta."""
    Y, I1, I2, g1, g2, m1, m1s, m2, m2s, th = sp.symbols(
        "Y I_A1 I_A2 g1 g2 m1 m1s m2 m2s theta")
    ref = I1 / g1 * (m2s - m1) + I1 * I2 / (g1 * g2) * (Y - m2) + m1s - th
    return SymbolicPlan(
        reference=ref,
        notation_map={"Y_star": Y, "KroneckerDelta(1, A1_star)": I1,
                      "KroneckerDelta(1, A2_star)": I2},
        alphabet=[Y, I1, I2, g1, g2, m1, m1s, m2, m2s, th],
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

    A1S, A2S = 1, 1

    def M1(L, a1, l1):  # E[ m2(a2*, H2) | A1=a1, L1=l1 ]
        return sum((P(L, L1=l1, A1=a1, L2=l2) / P(L, L1=l1, A1=a1) * M2(L, A2S, l1, a1, l2)
                    for l2 in LV), Fraction(0))

    def psi(L):
        return sum((P(L, L1=l1) * M1(L, A1S, l1) for l1 in LV), Fraction(0))

    def phi_ref(L, o):
        y, l1, a1, l2, a2 = Fraction(o["Y"]), o["L1"], o["A1"], o["L2"], o["A2"]
        i1 = Fraction(a1 == A1S)
        i2 = Fraction(a2 == A2S)
        w1 = i1 / g1(L, a1, l1)
        w2 = i1 * i2 / (g1(L, a1, l1) * g2(L, a2, l1, a1, l2))
        return (w1 * (M2(L, A2S, l1, a1, l2) - M1(L, a1, l1))
                + w2 * (y - M2(L, a2, l1, a1, l2)) + M1(L, A1S, l1) - psi(L))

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
