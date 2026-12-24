"""H27 Proximal causal ATE (bridge functions from integral equations).

Citation: Cui, Pu, Shi, Miao, Tchetgen Tchetgen, "Semiparametric proximal
causal inference", JASA 119(546):1348-1359, 2024, DOI
10.1080/01621459.2023.2191817; text read arXiv:2011.08411v4 (page numbers v4).
Source: Theorem 3.1(2) eq. (9), p. 16 (EIF printed); eq. (2) outcome bridge h,
eq. (5) treatment bridge q; model M_sp sec. 3 p. 15-16.
Printed EIF (class A):
  (-1)^{1-A} q(Z,A,X) [Y - h(W,A,X)] + h(W,1,X) - h(W,0,X) - psi.
Expected label NUMERIC-ONLY-EXPECTED (honest "unsupported" acceptable): the
system has no mechanism for nuisances defined by integral equations.
Input: UNEXPRESSIBLE (bridge h, q are solutions of Fredholm equations of the
first kind, not functions built from the density by sums/integrals/ratios).
Finite-law reference: binary Z, W (equal cardinality, as the paper requires),
no X; h solves E[Y|Z,A]=sum_w h(w,A)P(w|Z,A); q solves
sum_z q(z,A)P(z|W,A)=1/P(A|W) (eq. (5); not checked against the paper
text, hence counted=False). Plain functions.
"""
from __future__ import annotations

from fractions import Fraction

from benchmarks.literature_eif.harness.case import case
from benchmarks.literature_eif.harness.dgp import FiniteLaw

from ._common import DevItem

ITEM = DevItem(
    counted=False,
    uncounted_reason=('EIF form not checked against the paper text '
                      '(eligibility rule)'),
    item_id="H27", slug="proximal_causal_ate", category="functional",
    citation=("Cui, Pu, Shi, Miao, Tchetgen Tchetgen (2024), Semiparametric "
              "proximal causal inference, JASA 119(546):1348-1359; arXiv:2011.08411v4"),
    source_location="Theorem 3.1(2) eq. (9) p. 16; eqs. (2), (5); Theorem 2.1 eq. (4)",
    estimand_text="psi = E[Y(1) - Y(0)] = int int [h(w,1,x) - h(w,0,x)] dF(w|x) dF(x), h the outcome bridge",
    model_text=("M_sp: no restriction on the observed law of (X,Z,W,A,Y) other than "
                "existence of a bridge function h solving eq. (2)"),
    reference_eif_text="eq. (9): (-1)^{1-A} q(Z,A,X)[Y-h(W,A,X)] + h(W,1,X) - h(W,0,X) - psi",
    expected_label="NUMERIC-ONLY-EXPECTED",
    assumptions=["1 consistency", "4 Y indep Z | U,X,A", "5 W indep (Z,A) | U,X",
                 "6 conditional randomization", "7 positivity",
                 "8-11 completeness", "12 T and T^0 surjective",
                 "existence/uniqueness of h, q; eq. (5) at the truth"],
    input_status="UNEXPRESSIBLE",
    unexpressible_reason=("nuisances h, q defined by integral equations "
                          "(inverse problems); no DSL surface for them"))


def reference_law(weights, name="prox"):
    """Binary (Z,W,A,Y) law from 16 positive integer weights."""
    atoms = [(z, w, a, y) for z in (0, 1) for w in (0, 1) for a in (0, 1) for y in (0, 1)]
    s = sum(weights)
    return FiniteLaw.from_mapping(("Z", "W", "A", "Y"),
                                  {at: Fraction(wt, s) for at, wt in zip(atoms, weights)}, name)


def laws():
    return [reference_law([3, 5, 2, 6, 4, 1, 5, 3, 2, 4, 6, 3, 5, 2, 3, 4], "prox0"),
            reference_law([2, 4, 5, 3, 6, 2, 3, 5, 4, 3, 2, 6, 3, 5, 4, 2], "prox1"),
            reference_law([5, 2, 3, 4, 3, 6, 2, 4, 3, 5, 4, 2, 6, 3, 2, 5], "prox2")]


def _solve2(M, r):
    det = M[0][0] * M[1][1] - M[0][1] * M[1][0]
    return [(r[0] * M[1][1] - M[0][1] * r[1]) / det, (M[0][0] * r[1] - r[0] * M[1][0]) / det]


def bridges(L):
    h, q = {}, {}
    for a in (0, 1):
        def P(**kw): return L.marginal_prob(kw)
        # sum_w h(w,a) P(w|z,a) = E[Y|z,a]
        Mh = [[P(W=w, Z=z, A=a) / P(Z=z, A=a) for w in (0, 1)] for z in (0, 1)]
        rh = [L.cond_expect(lambda o: o["Y"], lambda o, z=z: o["Z"] == z and o["A"] == a) for z in (0, 1)]
        for w, v in zip((0, 1), _solve2(Mh, rh)):
            h[(w, a)] = v
        # sum_z q(z,a) P(z|w,a) = 1/P(a|w)
        Mq = [[P(Z=z, W=w, A=a) / P(W=w, A=a) for z in (0, 1)] for w in (0, 1)]
        rq = [P(W=w) / P(W=w, A=a) for w in (0, 1)]
        for z, v in zip((0, 1), _solve2(Mq, rq)):
            q[(z, a)] = v
    return h, q


def psi(L):
    h, _ = bridges(L)
    return sum((L.marginal_prob({"W": w}) * (h[(w, 1)] - h[(w, 0)]) for w in (0, 1)), Fraction(0))


def phi_ref(L, o):
    h, q = bridges(L)
    z, w, a, y = o["Z"], o["W"], o["A"], Fraction(o["Y"])
    sign = 1 if a == 1 else -1
    return sign * q[(z, a)] * (y - h[(w, a)]) + h[(w, 1)] - h[(w, 0)] - psi(L)


CASE = case(benchmark_id=ITEM.benchmark_id, surface="none",
            unsupported_reason=ITEM.unexpressible_reason)
