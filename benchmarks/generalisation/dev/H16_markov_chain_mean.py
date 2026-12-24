"""H16 Mean outcome E[Y_a] = E[Y|A=a] under the Markov chain A -> M -> Y.

Citation: Rotnitzky & Smucler (2020), JMLR 21(188); arXiv:1912.00306v2.
Source: Theorem 6 eq. (16) specialised by the item's author (Figure 7 / sec. 3
text: chi_a = E[Y|A=a] = int int y p(y|m) p(m|a)); the paper does not print
this DAG's EIF.
Derived reference (class B): pa(A)=empty, J = I(A=a)Y/P(A=a), irrel empty:
  EIF = { E[J|M,A] - E[J|A] } + { E[J|Y,M] - E[J|M] }.
Input: typed ``expression`` estimand with a ``factorized`` DAG model,
``specs/H16_markov_chain_mean.json``: E_{A=1}[ E_P[Y | A] ] (the fixed singleton
law is the typed event-selection convention) under p(A) p(M|A) p(Y|M) with
``conditional_independence: "declared"``. The tangent space is derived by the
factorisation compiler from the parent sets; no EIF is supplied. The DSL
surface is UNEXPRESSIBLE, because the DSL model declaration has no
Markov-chain restriction (record in ``PRE_A1_SURFACE``). The finite-law
reference drives the harness reference self-check along the model's tilt scores;
pointwise comparison (layer 4) reads the projected candidate's
conditional-expectation atoms with the harness's generic typed-atom interpreter
(``harness/typed_atoms.py``): exact finite sums, no item-specific reading.
"""
from __future__ import annotations

from fractions import Fraction
from itertools import product

from benchmarks.literature_eif.harness.case import NumericPlan, case
from benchmarks.literature_eif.harness.dgp import FiniteLaw
from benchmarks.literature_eif.harness.typed_atoms import typed_atom_values

from ._common import DevItem

A_LEVEL = 1

ITEM = DevItem(
    item_id="H16", slug="markov_chain_mean", category="model_restriction",
    citation=("Rotnitzky & Smucler (2020), JMLR 21(188):1-86; "
              "arXiv:1912.00306v2"),
    source_location="Sec. 3 Figure 7 text; Theorem 6 eq. (16) (specialised by the item's author)",
    estimand_text="chi_a = E[Y | A=a] = E[Y_a], A randomized, chain A -> M -> Y",
    model_text="M(G), G: A -> M -> Y; Y indep A given M; A has no parents",
    reference_eif_text=("eq. (16) specialised: {E[J|M,A]-E[J|A]} + {E[J|Y,M]-E[J|M]}, "
                        "J = I(A=a)Y/P(A=a)"),
    expected_label="PASS-EQUIVALENT",
    assumptions=["P in M(G) (local Markov)", "g-formula (1) valid",
                 "implicit: P(A=a) > 0", "E[phi^2] < infinity"],
)

#: The DSL surface record: the DSL model declaration has
#: no Markov-chain restriction; the typed route below expresses the item instead.
PRE_A1_SURFACE = {
    "surface": "none",
    "input_status": "UNEXPRESSIBLE",
    "unexpressible_reason": ("no DSL surface to declare a Markov-chain "
                             "(conditional independence) restriction"),
}
SPEC_PATH = "benchmarks/generalisation/dev/specs/H16_markov_chain_mean.json"
#: The DAG's parent sets, in topological order (M(G) for G = A -> M -> Y).
PARENTS = (("A", ()), ("M", ("A",)), ("Y", ("M",)))


def reference_law(pa, pm_given_a, py_given_m, name="chain"):
    m = {(a, mm, y): Fraction(pa[a]) * Fraction(pm_given_a[a][mm]) * Fraction(py_given_m[mm][y])
         for a in (0, 1) for mm in (0, 1) for y in (0, 1)}
    return FiniteLaw.from_mapping(("A", "M", "Y"), m, name)


def laws():
    F = Fraction
    return [
        reference_law({0: F(1, 2), 1: F(1, 2)}, {0: {0: F(3, 4), 1: F(1, 4)}, 1: {0: F(1, 5), 1: F(4, 5)}},
                      {0: {0: F(2, 3), 1: F(1, 3)}, 1: {0: F(1, 4), 1: F(3, 4)}}, "chain0"),
        reference_law({0: F(2, 5), 1: F(3, 5)}, {0: {0: F(1, 3), 1: F(2, 3)}, 1: {0: F(3, 5), 1: F(2, 5)}},
                      {0: {0: F(1, 6), 1: F(5, 6)}, 1: {0: F(1, 2), 1: F(1, 2)}}, "chain1"),
        reference_law({0: F(1, 3), 1: F(2, 3)}, {0: {0: F(1, 2), 1: F(1, 2)}, 1: {0: F(1, 7), 1: F(6, 7)}},
                      {0: {0: F(3, 5), 1: F(2, 5)}, 1: {0: F(2, 7), 1: F(5, 7)}}, "chain2"),
    ]


def psi(L):
    return L.cond_expect(lambda o: o["Y"], lambda o: o["A"] == A_LEVEL)


def phi_ref(L, o):
    pA = L.marginal_prob({"A": A_LEVEL})

    def J(p):
        return Fraction(p["A"] == A_LEVEL) * p["Y"] / pA

    def E(given):
        return L.cond_expect(J, given)
    t1 = E(lambda p: p["M"] == o["M"] and p["A"] == o["A"]) - E(lambda p: p["A"] == o["A"])
    t2 = E(lambda p: p["Y"] == o["Y"] and p["M"] == o["M"]) - E(lambda p: p["M"] == o["M"])
    return t1 + t2


def tangent_scores(L):
    """Scores of the one-factor tilts of M(G), 1{pa=u}(1{v=x} - P(v=x | pa=u)):
    they span the model's tangent space, so the reference is checked only along
    paths that stay in the model."""
    out = []
    for v, pa in PARENTS:
        for u in product(*(L.values(c) for c in pa)):
            cell = dict(zip(pa, u))
            mass = L.marginal_prob(cell)
            if mass == 0:
                continue
            for x in L.values(v):
                prob = L.marginal_prob({**cell, v: x}) / mass
                out.append(lambda o, cell=cell, v=v, x=x, prob=prob: (
                    Fraction(all(o[c] == w for c, w in cell.items()))
                    * (Fraction(o[v] == x) - prob)))
    return out


def _numeric():
    return NumericPlan(laws=laws(), psi=psi, phi_ref=phi_ref,
                       atom_values=typed_atom_values,
                       tangent_scores=tangent_scores, point_mass_path_legal=False,
                       rational_model_evaluation=True)


#: ``restricted_model="typed_spec"`` (layer 4R): the comparison target is the projection
#: of the reference onto the tangent space of the model the typed spec DECLARES
#: (layer 4R, ``harness/restricted.py``); no tangent mathematics is written here.
CASE = case(benchmark_id=ITEM.benchmark_id, surface="typed_spec", spec_path=SPEC_PATH,
            numeric_factory=_numeric, restricted_model="typed_spec")
