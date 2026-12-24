"""E08 — ψ, the stochastic-intervention surrogate for the dose-response curve.
POSITIVE member of the E07/E08 pair.

Kennedy, Ma, McHugh & Small, JRSS-B 79(4):1229-1245, 2017
(arXiv:1507.00747v3), **Theorem 1** (theorems in the source are unlabelled
environments, numbered by document order; the text itself says "in Theorem 1
below we give the efficient influence function for this parameter"):

    ψ = ∫∫ μ(l,a) ϖ(a) dP(l) da,
    EIF = ξ(Z;π,μ) − ψ + ∫{μ(L,a) − ∫μ(l,a)dP(l)} ϖ(a) da,
    ξ(Z;π,μ) = [(Y − μ(L,A))/π(A|L)] ∫π(A|l)dP(l) + ∫μ(l,A)dP(l).

The smoothing that makes it work: instead of fixing ``A = a`` (a Dirac, which is
E07's obstruction), draw A from its own **marginal** density ϖ. The paper's
reading: ψ "represents the average outcome under an intervention that randomly
assigns treatment based on the density ϖ (i.e., a randomized trial)".

Two traps this row exists to catch
----------------------------------
1. **The uncentred pseudo-outcome.** ``ξ`` is deliberately *not* centred:
   ``E{ξ} = ψ``, and the property the paper states for it is a *conditional*
   one, ``E{ξ(Z;π̄,μ̄) | A = a} = θ(a)`` when either nuisance is correct. A
   system that reports ξ as "the EIF" is reporting the doubly robust mapping and
   is also dropping the third term entirely. The reference here is the whole
   centred object.
2. **ϖ is a functional of P.** The third term exists only because the marginal
   density that defines the intervention is itself unknown and estimated from
   the same data; if ϖ were a fixed known intervention density the term would
   vanish. After expanding it, the published EIF carries ``−2ψ`` where a
   fixed-ϖ derivation would give ``−ψ``. That coefficient is the audible
   signature, and it is the same discrimination as E03's Lemma 2 vs Lemma 1.

Both rewrites used to put the formula in the output's alphabet are the paper's
own and are written out in ``references/E_modern.py``: ``∫π(A|l)dP(l) = ϖ(A)``
by the tower property, and ``∫∫μ(l,a)dP(l)ϖ(a)da = ψ``.

The numerical layer discretises the treatment — read the note
-------------------------------------------------------------
The paper's Theorem 1 is stated for a continuous treatment, with π and ϖ genuine
densities (Assumption 2 is a positivity bound π ≥ π_min, which the paper itself
calls "a particularly strong assumption with continuous treatments"). The finite
law used for layers 4-5 makes the treatment discrete, so every integral is a sum
against counting measure. The functional and the formula are unchanged in form
under that reading — nothing in the derivation of Theorem 1 uses continuity of A
beyond the meaning of the dominating measure — so the numerical layer is a fair
test of the formula's algebraic content. What a numerical pass therefore does
**not** claim: anything about π as a Radon-Nikodym derivative with respect to
Lebesgue measure, about the positivity bound, or about the second-stage kernel
smoothing (Theorem 2) whose rate is explicitly slower than root-n. The symbolic
layer, which is run against the *continuous* derivation, carries that part.

The proof lane does better. It lifts this input to the typed kind
``stochastic_dose_response``, whose falsifier (``autoeif.numeric_dose``) uses
CONTINUOUS laws with a compact treatment support satisfying Kennedy et al.'s
conditions -- never a grid -- and certifies it with
``lean/proofs/StochasticDoseResponse.lean`` under those conditions: positivity
π ≥ π_min on the treatment support (Assumption 2) and a bounded ϖ (from their
Theorem 2's compact support and continuous ϖ), with domination derived in Lean.
The bounded ϖ is an addition to the recorded assumptions, stated as such in every report.
"""
from __future__ import annotations

from fractions import Fraction

import sympy as sp

from ..harness.case import DslBundle, NumericPlan, SymbolicPlan, case
from ..harness.dgp import centred
from ..references import E_modern as ref
from .E00_common import FiniteEvaluator, small_denominator_laws

LEVELS = (0, 1, 2)


def _build() -> DslBundle:
    """ψ = ∫∫ μ(l,a) ϖ(a) p(l) da dl, over the joint density."""
    from autoeif import RV, Estimand
    from autoeif.symbols import JOINT_DENSITY

    Y = RV("Y", continuous=True)
    A = RV("A", continuous=True)
    L = RV("L", continuous=False)
    Yv, Av, Lv = Y.symbol(), A.symbol(), L.symbol()
    f = JOINT_DENSITY
    Yp = sp.Symbol("Yprime", real=True)
    Ap = sp.Symbol("Aprime", real=True)
    Lp = sp.Symbol("Lprime", real=True)

    def f_AL(a, l):
        return sp.Integral(f(Yp, a, l), (Yp, -sp.oo, sp.oo))

    def mu(a, l):
        return sp.Integral(Yv * f(Yv, a, l), (Yv, -sp.oo, sp.oo)) / f_AL(a, l)

    f_L = sp.Integral(f_AL(Ap, Lv), (Ap, -sp.oo, sp.oo))      # p(l)
    varpi = sp.Integral(f_AL(Av, Lp), (Lp, -sp.oo, sp.oo))    # ϖ(a)
    psi_expr = sp.Integral(
        sp.Integral(mu(Av, Lv) * varpi * f_L, (Av, -sp.oo, sp.oo)),
        (Lv, -sp.oo, sp.oo))
    return DslBundle(estimand=Estimand(psi_expr))


def _symbolic() -> SymbolicPlan:
    return SymbolicPlan(
        reference=ref.E08_REFERENCE,
        notation_map={
            "Y_star": ref.E08_Y,
            "f_A(A_star)": ref.E08_VARPI,          # ϖ(A), the marginal density
            "f_L(L_star)": ref.E08_FL,             # p(L)
            "f_A_L(A_star, L_star)": ref.E08_FAL,  # π(A|L) = f_AL/f_L
            "Expectation(Y, Eq(A, A_star), Eq(L, L_star))": ref.E08_MU,
            "Integral(f_L(L)*Expectation(Y, L, Eq(A, A_star)), (L, -oo, oo))":
                ref.E08_T_A,                       # ∫ μ(l,A) dP(l)
            "Integral(f_A(A)*Expectation(Y, A, Eq(L, L_star)), (A, -oo, oo))":
                ref.E08_T_L,                       # ∫ μ(L,a) ϖ(a) da
            "Integral(Expectation(Y, A, L)*f_A(A)*f_L(L), (A, -oo, oo), "
            "(L, -oo, oo))": ref.E08_PSI,          # ψ itself
            # The same two objects in the recogniser's structured spelling:
            # ``∫ h(a) ϖ(a) da`` IS ``E_P[h(A)]`` (the integral of a function
            # of A against A's marginal density), so the atom
            # ``Expectation(Expectation(Y, A, Eq(L, L_star)))`` denotes
            # ∫ μ(a, L) ϖ(a) da exactly as the Integral spelling above does.
            # Renaming, not algebra: both spellings map to one reference
            # object, and the finite-law evaluator scores them identically.
            "Expectation(Expectation(Y, L, Eq(A, A_star)))": ref.E08_T_A,
            "Expectation(Expectation(Y, A, Eq(L, L_star)))": ref.E08_T_L,
        },
        alphabet=ref.E08_ALPHABET,
        reference_centered=ref.E08_CENTERED,
    )


def _numeric() -> NumericPlan:
    # Support order (Y, A, L): 2 x 3 x 2 = 12 points.
    laws = small_denominator_laws(
        ["Y", "A", "L"], {"Y": [0, 1], "A": list(LEVELS), "L": [0, 1]},
        # Weights checked so that every phi value stays an exact rational
        # through sympy's nsimplify/simplify normalisation; see
        # ``small_denominator_laws`` for why that has to be checked at all.
        [[3, 8, 2, 1, 3, 3, 3, 6, 2, 3, 4, 4],
         [7, 3, 1, 7, 7, 6, 5, 3, 8, 1, 8, 3],
         [8, 1, 5, 6, 1, 6, 3, 6, 6, 7, 7, 6]])

    def mu(law, a, l) -> Fraction:
        return law.cond_expect(lambda o: o["Y"],
                               lambda o: o["A"] == a and o["L"] == l)

    def varpi(law, a) -> Fraction:
        """ϖ(a): the MARGINAL treatment law — a functional of P, not a fixed
        intervention density. That is what the third term of the EIF is for."""
        return law.marginal_prob({"A": a})

    def p_L(law, l) -> Fraction:
        return law.marginal_prob({"L": l})

    def pi(law, a, l) -> Fraction:
        """π(a|l), the generalized propensity score."""
        return law.marginal_prob({"A": a, "L": l}) / p_L(law, l)

    def psi(law) -> Fraction:
        return sum((mu(law, a, l) * varpi(law, a) * p_L(law, l)
                    for a in LEVELS for l in law.values("L")), Fraction(0))

    def phi_ref(law, o) -> Fraction:
        a, l = o["A"], o["L"]
        t_A = sum((mu(law, a, ll) * p_L(law, ll) for ll in law.values("L")),
                  Fraction(0))
        t_L = sum((mu(law, aa, l) * varpi(law, aa) for aa in LEVELS), Fraction(0))
        values = {
            ref.E08_Y: sp.Rational(Fraction(o["Y"])),
            ref.E08_VARPI: sp.Rational(varpi(law, a)),
            ref.E08_FL: sp.Rational(p_L(law, l)),
            ref.E08_FAL: sp.Rational(law.marginal_prob({"A": a, "L": l})),
            ref.E08_MU: sp.Rational(mu(law, a, l)),
            ref.E08_T_A: sp.Rational(t_A),
            ref.E08_T_L: sp.Rational(t_L),
            ref.E08_PSI: sp.Rational(psi(law)),
        }
        return Fraction(sp.Rational(
            sp.together(ref.E08_REFERENCE.subs(values, simultaneous=True))))

    def atom_values(law, o, atoms):
        return FiniteEvaluator(law, o).mapping(atoms)

    def tangent_scores(law):
        return [
            centred(law, lambda o: Fraction(o["Y"]) * Fraction(o["A"])),
            centred(law, lambda o: Fraction(o["A"]) * Fraction(o["L"])),
        ]

    return NumericPlan(
        laws=laws, psi=psi, phi_ref=phi_ref, atom_values=atom_values,
        tangent_scores=tangent_scores, point_mass_path_legal=True,
        approximation_note=(
            "DISCRETISED: the paper's treatment is continuous and pi, varpi are "
            "Lebesgue densities; the finite law makes A discrete on {0,1,2} and "
            "reads every integral as a sum against counting measure. The "
            "functional and the published formula are unchanged in form under "
            "that reading, so this is a fair test of the formula's algebraic "
            "content — but a pass claims LESS than the theorem: nothing about "
            "positivity of a continuous propensity (their Assumption 2), nothing "
            "about pi as a Radon-Nikodym derivative with respect to Lebesgue "
            "measure, and nothing about the second-stage kernel smoothing whose "
            "rate is explicitly slower than root-n. The symbolic layer, run "
            "against the continuous derivation, is what carries those."
        ),
    )


CASE = case(
    benchmark_id="E08_stochastic_dose_response",
    surface="dsl",
    build=_build,
    symbolic_factory=_symbolic,
    numeric_factory=_numeric,
)
