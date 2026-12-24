"""E01 — LMTP at a single time point (τ = 1), discrete exposure.

Díaz, Williams, Hoffman & Schenck, *Nonparametric Causal Effects Based on
Longitudinal Modified Treatment Policies*, JASA 118(542):846-857, 2023
(arXiv:2006.01366v4), **Theorem 2**, with the τ = 1 reduction the authors state
themselves in the sentence immediately after it:

    "Note that if τ=1, then D_1(Z)−θ reduces to the efficient influence function
     for a single time point intervention presented by [Díaz & van der Laan
     (2012)], equal to r(A, L)[Y − Q(A,L)] + Q(d(A,L), L) − θ."

That sentence is the authors'; it is not a substitution made here.

What makes this case structurally different from an AIPW formula
----------------------------------------------------------------
The intervention is a *modified treatment policy*: the assigned exposure
``d(A, L)`` is a function of the exposure the unit would otherwise have
received. So the weight is not ``1{A=a}/g(a|L)`` — there is no fixed arm — but
the **density ratio** ``r = g^d/g`` between the post-intervention exposure law
and the natural one, and the outcome regression is evaluated at the *shifted*
exposure ``m(d(A,L), L)`` rather than at a constant. A deriver that treats an
intervention as "set A to a" cannot produce either factor.

The exposure here is discrete, which is Theorem 2's own case (i); the
post-intervention pmf is then the paper's discrete display
``g^d(a|h) = Σ_s 1{d(s,h)=a} g(s|h)``. The intervention is Example 2's shift
with δ = 1, capped at the conditional upper support point: ``d(a,l) = a+1`` for
``a ≤ 1`` and ``d(2,l) = 2``. See E06 for the continuous-exposure member, where
the Jacobian ``|b'|`` of Assumption 4 is what carries the change of variables.
"""
from __future__ import annotations

from fractions import Fraction

import sympy as sp

from ..harness.case import DslBundle, NumericPlan, SymbolicPlan, case
from ..harness.dgp import centred
from ..references import E_modern as ref
from .E00_common import FiniteEvaluator, small_denominator_laws

#: The supports and the intervention, taken from the reference module so the
#: DSL builder, the reference formula and the numerical side cannot drift apart.
LEVELS = ref.E01_LEVELS
COVARIATE = ref.E01_COVARIATE
d = ref.e01_d


# --------------------------------------------------------------- the estimand
def _build() -> DslBundle:
    """θ = E[m(d(A,L), L)], written as the g-formula over the joint density.

    ``autoeif.derive`` is the public DSL entry point; ``JOINT_DENSITY`` is the
    density atom the DSL's own ``Density`` docstring names. Nothing private is
    touched.
    """
    from autoeif import RV, Estimand
    from autoeif.policy_targets import single_time_mtp_target

    Y = RV("Y", continuous=True)
    A = RV("A", continuous=False)
    L = RV("L", continuous=False)
    # θ = Σ_l Σ_s m(d(s), l) g(s|l) p(l) = Σ_l Σ_s m(d(s), l) f(s, l), built by
    # the PRODUCTION builder, which the control route and the typed kind
    # share. BOTH
    # discrete coordinates are enumerated over their support rather than
    # written as an integral against a dominating measure: the faithful
    # encoding of a discrete coordinate (Theorem 2 case (i)), and it keeps the
    # output free of an ``Integral`` carrying an ``Eq`` condition.
    psi_expr = single_time_mtp_target(Y, A, L, LEVELS, COVARIATE, d)
    return DslBundle(estimand=Estimand(psi_expr))


# ------------------------------------------------------------------- layer 1-3
def _symbolic() -> SymbolicPlan:
    notation = {"Y_star": ref.E01_Y}
    # 1{A = a} and 1{L = l}: AutoEIF prints a discrete indicator as a Kronecker
    # delta against the point-mass coordinate.
    for a in LEVELS:
        notation[f"KroneckerDelta({a}, A_star)"] = ref.E01_IND_A[a]
    for l in COVARIATE:
        notation[f"KroneckerDelta({l}, L_star)"] = ref.E01_IND_L[l]
    # joint pmfs of (A, L); g(a|l) = f(a,l)/f(l), and the marginal f(l) cancels
    # from every ratio the published formula uses.
    for a in LEVELS:
        for l in COVARIATE:
            notation[f"f_A_L({a}, {l})"] = ref.E01_P[(a, l)]
    # outcome regressions, one per (exposure level, covariate level)
    for (a, l), sym in ref.E01_M.items():
        notation[f"Expectation(Y, Eq(A, {a}), Eq(L, {l}))"] = sym
    return SymbolicPlan(
        reference=ref.E01_REFERENCE,
        notation_map=notation,
        alphabet=ref.E01_ALPHABET,
        reference_centered=ref.E01_CENTERED,
    )


# ----------------------------------------------------------------- layers 4-5
def _numeric() -> NumericPlan:
    # Support order: (Y, A, L) in itertools.product order — 2 x 3 x 2 = 12
    # points. The weights are dependent across coordinates on purpose: a
    # product law would make m(a, l) constant in a and hide most of the
    # formula.
    laws = small_denominator_laws(
        ["Y", "A", "L"],
        {"Y": [0, 1], "A": list(LEVELS), "L": list(COVARIATE)},
        [[5, 3, 4, 2, 6, 1, 3, 5, 2, 7, 4, 6],
         [2, 6, 3, 5, 1, 4, 7, 2, 5, 3, 6, 4],
         [4, 4, 1, 7, 3, 5, 2, 6, 3, 2, 5, 6]])

    def m(law, a, l) -> Fraction:
        """m(a, l) = E[Y | A = a, L = l], by direct summation."""
        return law.cond_expect(lambda o: o["Y"],
                               lambda o: o["A"] == a and o["L"] == l)

    def p_AL(law, a, l) -> Fraction:
        return law.marginal_prob({"A": a, "L": l})

    def r(law, a, l) -> Fraction:
        """r(a,l) = g^d(a|l)/g(a|l), with g^d(a|l) = Σ_s 1{d(s)=a} g(s|l)."""
        shifted = sum((p_AL(law, s, l) for s in LEVELS if d(s) == a),
                      Fraction(0))
        return shifted / p_AL(law, a, l)

    def psi(law) -> Fraction:
        """θ = E[m(d(A,L), L)] — the paper's own statistical target."""
        return sum((p_AL(law, a, l) * m(law, d(a), l)
                    for a in LEVELS for l in COVARIATE), Fraction(0))

    def phi_ref(law, o) -> Fraction:
        a, l = o["A"], o["L"]
        return (r(law, a, l) * (Fraction(o["Y"]) - m(law, a, l))
                + m(law, d(a), l) - psi(law))

    def atom_values(law, o, atoms):
        return FiniteEvaluator(law, o).mapping(atoms)

    def tangent_scores(law):
        # Locally nonparametric model: any bounded centred function is a legal
        # direction. Two that move the exposure law and the outcome law
        # separately, since the estimand depends on both.
        return [
            centred(law, lambda o: Fraction(o["Y"]) * Fraction(o["A"])),
            centred(law, lambda o: Fraction(o["A"]) * Fraction(o["L"])),
        ]

    return NumericPlan(
        laws=laws, psi=psi, phi_ref=phi_ref, atom_values=atom_values,
        tangent_scores=tangent_scores, point_mass_path_legal=True,
        approximation_note=(
            "The exposure is discrete on {0,1,2}. That is Theorem 2's own case "
            "(i), not a discretisation of case (ii): the post-intervention pmf "
            "is the paper's discrete display g^d(a|h) = Σ_s 1{d(s,h)=a} g(s|h), "
            "so the formula tested here is exactly the theorem's. What a pass "
            "therefore does NOT claim is the continuous branch, where g^d "
            "carries the Jacobian |b_j'| of Assumption 4 — that is E06's job."
        ),
    )


CASE = case(
    benchmark_id="E01_lmtp_single_time",
    surface="dsl",
    build=_build,
    symbolic_factory=_symbolic,
    numeric_factory=_numeric,
)
