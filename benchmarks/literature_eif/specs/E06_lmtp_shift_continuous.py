"""E06 — LMTP, continuous exposure, shift d(a,l) = a + δ. POSITIVE member of
the E05/E06 pair.

Díaz, Williams, Hoffman & Schenck, JASA 118(542):846-857, 2023
(arXiv:2006.01366v4), **Theorem 2** case (ii) — a continuous exposure with an
intervention satisfying **Assumption 4** (piecewise smooth invertibility) — at
τ = 1, where the authors state the reduction
``r(A,L)[Y − m(A,L)] + m(d(A,L),L) − θ`` themselves.

The pair, and what it is for
----------------------------
E05 and E06 are the same estimand family on the same data under the same
theorem; the *only* thing that differs is the intervention ``d``:

* **E06 (this case)** ``d(a,l) = a + δ`` — a translation. Assumption 4 holds
  with a single piece: ``b(a,l) = a − δ`` and ``|b'(a,l)| = 1``, so the
  post-intervention density is ``g^d(a|l) = g(a − δ|l)`` and the parameter is
  pathwise differentiable with the EIF above.
* **E05** ``d(a,l) = a·1(a ≤ δ) + δ·1(a > δ)`` — a cap, which collapses a set of
  positive probability onto the single point δ. Assumption 4 fails, and the
  paper states in the same section that the parameter is then **not** pathwise
  differentiable and that "all possible gradients … would necessarily involve a
  Dirac delta function at δ".

A system that understands the obstruction must separate these two. A system
that is merely cautious will refuse both; a system that pattern-matches "shift
intervention → Theorem 2" will accept both.

Assumption 4 with one piece
---------------------------
The paper's ``g^d_t(a_t|h_t) = Σ_j 1_{t,j}{b_j(a_t,h_t),h_t} g_t{b_j(a_t,h_t)|h_t}
|b_j'(a_t,h_t)|`` collapses, for a pure translation on an unbounded exposure
support, to ``g(a − δ|l)``. J(l) = 1 is permitted by the assumption as printed
("the support … *may* be partitioned into subintervals I_{t,j}: j = 1,…,J_t(h_t)"),
and a one-piece translation also satisfies Assumption 1 (positivity) on an
unbounded support, which the paper's own two-piece Example 2 needs the cap at
u_t(h_t) to achieve on a bounded one.

Why there is no FINITE-law numerical layer here
-----------------------------------------------
The corpus's numerical oracle is a finite law, and a finite law cannot carry a
continuous exposure under a translation: on a bounded grid ``d`` maps the top
support point off the support, which violates the paper's Assumption 1
(positivity) and changes the estimand. Rather than "verify" a functional the
paper does not state, this module declares no finite-law oracle, and the
ordinary lane's evidence is symbolic: it proves the equality in the symbols
themselves.

The proof lane does better. It lifts this input to the typed kind
``shifted_policy_mean``, whose falsifier (``autoeif.numeric_shift``) uses
WHOLE-LINE continuous laws -- logistic, Cauchy, Laplace and one-sided
exponential exposures -- so the translation keeps the post-intervention law
inside the support, and certifies it with ``lean/proofs/ShiftedPolicyMean.lean``
under domination, ``f(a − δ, l) ≤ M f(a, l)``: a quantitative positivity that
strengthens Assumption 1, stated as such in every report.
"""
from __future__ import annotations

import sympy as sp

from ..harness.case import DslBundle, SymbolicPlan, case
from ..references import E_modern as ref


def _build() -> DslBundle:
    """θ = E[m(A + δ, L)] = ∫∫ m(a,l) g(a − δ|l) p(l) da dl.

    Written in the paper's own density-ratio form: the post-intervention
    density ``g^d(a|l) = g(a − δ|l)`` multiplies the outcome regression at the
    *natural* exposure, which is the change of variables Assumption 4 licenses.
    """
    from autoeif import RV, Estimand
    from autoeif.symbols import JOINT_DENSITY

    Y = RV("Y", continuous=True)
    A = RV("A", continuous=True)
    L = RV("L", continuous=False)
    Yv, Av, Lv = Y.symbol(), A.symbol(), L.symbol()
    f = JOINT_DENSITY
    Yp = sp.Symbol("Yprime", real=True)
    delta = sp.Symbol("delta", positive=True)

    def f_AL(a):
        return sp.Integral(f(Yp, a, Lv), (Yp, -sp.oo, sp.oo))

    def m(a):
        return sp.Integral(Yv * f(Yv, a, Lv), (Yv, -sp.oo, sp.oo)) / f_AL(a)

    psi_expr = sp.Integral(
        sp.Integral(m(Av) * f_AL(Av - delta), (Av, -sp.oo, sp.oo)),
        (Lv, -sp.oo, sp.oo))
    return DslBundle(estimand=Estimand(psi_expr))


def _symbolic() -> SymbolicPlan:
    return SymbolicPlan(
        reference=ref.E06_REFERENCE,
        notation_map={
            "Y_star": ref.E06_Y,
            # g^d(A|L) ∝ f(A − δ, L) and g(A|L) ∝ f(A, L): the marginal p(L)
            # cancels from the ratio, which is why the ratio of joint densities
            # IS the paper's r(A, L).
            "f_A_L(A_star - delta, L_star)": ref.E06_G_SHIFTED,
            "f_A_L(A_star, L_star)": ref.E06_G_NATURAL,
            "Expectation(Y, Eq(A, A_star), Eq(L, L_star))": ref.E06_M_NATURAL,
            "Expectation(Y, Eq(A, A_star + delta), Eq(L, L_star))": ref.E06_M_SHIFTED,
            # θ itself, in the g-formula form the paper identifies it by.
            "Integral(Expectation(Y, A, L)*f_A_L(A - delta, L), "
            "(A, -oo, oo), (L, -oo, oo))": ref.E06_THETA,
        },
        alphabet=ref.E06_ALPHABET,
        reference_centered=ref.E06_CENTERED,
    )


CASE = case(
    benchmark_id="E06_lmtp_shift_continuous",
    surface="dsl",
    build=_build,
    symbolic_factory=_symbolic,
)
