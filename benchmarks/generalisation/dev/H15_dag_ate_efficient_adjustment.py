"""H15 ATE in a DAG (Markov) model, efficient adjustment.

Citation: Rotnitzky & Smucler, "Efficient Adjustment Sets for Population
Average Causal Treatment Effect Estimation in Graphical Models", JMLR
21(188):1-86, 2020 (arXiv:1912.00306v2). Source: Theorem 6 eq. (16) (arXiv v2;
JMLR Theorem 14 eq. (18), p. 28). Model: M(G), local Markov property.
Reference (printed, general G):
  chi1_eff(V;G) = sum_{j: Vj not in irrel(A,Y,G) u {A}}
                  { E[J|Vj,pa(Vj)] - E[J|pa(Vj)] },  J = I_a(A) Y / P(A=a|pa(A)).
Chosen DAG (substitution only): Z -> A -> Y. pa(A)={Z}, pa(Y)={A},
indir={Z}, irrel={Z}, so the sum has the single term j=Y:
  EIF = E[J|Y,A] - E[J|A],  non-vacuous (differs from the nonparametric EIF).
Input: typed ``expression`` estimand with a ``factorized`` DAG model,
``specs/H15_dag_ate_efficient_adjustment.json``: E_Z[ E_{A=1}[ E_P[Y | A, Z] ] ]
(the fixed singleton law is the typed event-selection convention) under
p(Z) p(A|Z) p(Y|A) with ``conditional_independence: "declared"``. The tangent
space is derived by the factorisation compiler from the parent sets; no EIF is
supplied. The DSL surface is UNEXPRESSIBLE, because the DSL model declaration has no
DAG restriction (record in ``PRE_A1_SURFACE``).
The finite-law reference below drives the harness reference self-check along the
model's tilt scores. Pointwise AutoEIF-vs-reference comparison (layer 4)
reads the candidate's printed atoms -- the conditional expectations of the
projection and, on this all-discrete program, the raw counting integrals over the
joint pmf ``f`` inside them -- with the harness's generic typed-atom interpreter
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
    item_id="H15", slug="dag_ate_efficient_adjustment", category="model_restriction",
    citation=("Rotnitzky & Smucler (2020), Efficient adjustment sets for "
              "population average causal treatment effect estimation in "
              "graphical models, JMLR 21(188):1-86; arXiv:1912.00306v2"),
    source_location="arXiv v2 Theorem 6 eq. (16); JMLR Theorem 14 eq. (18) p. 28",
    estimand_text="chi_a(P;G) = E_P[ E_P[Y | A=a, pa_G(A)] ]; DAG Z -> A -> Y",
    model_text="M(G): P satisfies the local Markov property relative to G (Y indep Z | A)",
    reference_eif_text="eq. (16) specialised: E[J|Y,A] - E[J|A], J = I_a(A)Y/P(A=a|Z)",
    expected_label="PASS-A",
    assumptions=["P in M(G) (local Markov)", "g-formula (1) valid",
                 "Y and A single disjoint vertices", "E[phi^2] < infinity",
                 "implicit: P(A=a|pa(A)) > 0, square-integrable Y"],
)

#: The DSL surface record: the DSL model declaration has
#: no DAG restriction; the typed route below expresses the item instead.
PRE_A1_SURFACE = {
    "surface": "none",
    "input_status": "UNEXPRESSIBLE",
    "unexpressible_reason": ("no DSL surface to declare a DAG / Markov restriction "
                             "(only nonparametric_joint or an opaque RESTRICTED flag)"),
}
SPEC_PATH = "benchmarks/generalisation/dev/specs/H15_dag_ate_efficient_adjustment.json"
#: The DAG's parent sets, in topological order (M(G) for G = Z -> A -> Y).
PARENTS = (("Z", ()), ("A", ("Z",)), ("Y", ("A",)))


def reference_law(pz, pa_given_z, py_given_a, name="dag"):
    """Law in M(G): p(z) p(a|z) p(y|a); y in {0,1}. Dicts of Fractions."""
    m = {(z, a, y): Fraction(pz[z]) * Fraction(pa_given_z[z][a]) * Fraction(py_given_a[a][y])
         for z in (0, 1) for a in (0, 1) for y in (0, 1)}
    return FiniteLaw.from_mapping(("Z", "A", "Y"), m, name)


def laws():
    F = Fraction
    return [
        reference_law({0: F(2, 5), 1: F(3, 5)}, {0: {0: F(1, 4), 1: F(3, 4)}, 1: {0: F(2, 3), 1: F(1, 3)}},
                      {0: {0: F(1, 2), 1: F(1, 2)}, 1: {0: F(1, 5), 1: F(4, 5)}}, "dag0"),
        reference_law({0: F(1, 3), 1: F(2, 3)}, {0: {0: F(1, 6), 1: F(5, 6)}, 1: {0: F(3, 4), 1: F(1, 4)}},
                      {0: {0: F(3, 7), 1: F(4, 7)}, 1: {0: F(2, 5), 1: F(3, 5)}}, "dag1"),
        reference_law({0: F(1, 2), 1: F(1, 2)}, {0: {0: F(2, 5), 1: F(3, 5)}, 1: {0: F(1, 2), 1: F(1, 2)}},
                      {0: {0: F(2, 3), 1: F(1, 3)}, 1: {0: F(1, 4), 1: F(3, 4)}}, "dag2"),
    ]


def psi(L):
    """E[ E[Y | A=a, Z] ]."""
    return sum((L.marginal_prob({"Z": z}) * L.cond_expect(
        lambda o: o["Y"], lambda o: o["A"] == A_LEVEL and o["Z"] == z)
        for z in L.values("Z")), Fraction(0))


def phi_ref(L, o):
    """Printed eq. (16) for G = Z -> A -> Y, at observation o, centred (chi^1)."""
    def J(p):
        return (Fraction(p["A"] == A_LEVEL) * p["Y"]
                / (L.marginal_prob({"Z": p["Z"], "A": A_LEVEL}) / L.marginal_prob({"Z": p["Z"]})))
    e_j_ya = L.cond_expect(J, lambda p: p["Y"] == o["Y"] and p["A"] == o["A"])
    e_j_a = L.cond_expect(J, lambda p: p["A"] == o["A"])
    return e_j_ya - e_j_a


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
