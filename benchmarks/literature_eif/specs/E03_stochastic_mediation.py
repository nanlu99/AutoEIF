"""E03 — stochastic interventional mediation: θ(δ) = E{Y(A_δ, Z)}.

Díaz & Hejazi, *Causal Mediation Analysis for Stochastic Interventions*,
JRSS-B 82(3):661-683, 2020 (arXiv:1901.02776v2), **Theorem 2**, with the
``D^A`` component taken from **Lemma 2** — the *exponential tilt*
``g_δ(a|w) ∝ exp(δ a) g(a|w)``, not Lemma 1's modified treatment policy.

Which lemma, and why that one
-----------------------------
Theorem 2 is deliberately incomplete: it gives ``D^Y`` and ``D^{Z,W}`` once and
for all and leaves ``D^A`` as "the efficient score corresponding to the
non-parametric model for g", to be computed per intervention. Lemma 1 does that
for a modified treatment policy (which does **not** depend on P) and Lemma 2 for
the exponential tilt (which **does**: ``g_δ`` is a functional of ``g``). Lemma 2
is used here because that P-dependence is the discriminating structure — it is
exactly what produces the extra factor ``g_δ(a|w)/g(a|w)`` that Lemma 1's
``D^A`` does not carry. A deriver that treats the intervention density as a
fixed known object gets a formula that is too small by that factor.

Lemma 1 is also not available for this encoding: it assumes the piecewise
smooth invertibility condition, which is a continuous-exposure assumption. The
tilt is stated for a general dominating measure ``κ`` — "counting if binary,
Lebesgue if continuous" — so a **binary** exposure is inside the lemma as
printed, and the paper itself records that Kennedy's incremental propensity
score intervention is the tilt under ``δ' = exp(δ)``. This case uses ``δ'`` (the
symbol ``epsilon``) directly, which is the authors' own reparameterisation.

What this needs that a plain AIPW formula does not
--------------------------------------------------
1. ``D^Y`` divides by ``e(a|z,w) = P(A=a|Z=z,W=w)`` — the propensity given the
   **mediator**, not the covariates. No AIPW formula contains that object; it
   appears because the intervention moves A while Z is left at its natural
   value, so the mediator must be conditioned on rather than intervened on.
2. The intervention density is a functional of P (see above), so the derivative
   has a third component ``D^A`` that is not an outcome residual at all.
3. The three components attach to three different factors of the likelihood,
   and only their sum is centred: ``D^{Z,W}`` alone has mean θ(δ).

How layer 3 is attempted
-------------------------------
Two transcriptions of Theorem 2 + Lemma 2 exist. ``E03_REFERENCE`` (primitive
joint pmfs) drives the numerical layer. ``E03_NAMED_REFERENCE`` is the
same theorem in the source's NAMED objects -- ``m``, ``g``, ``e``, ``phi`` -- at
AutoEIF's observation symbols; the two agree at every support point
(``tests/test_stochastic_mediation.py``). The comparison declares ONE
generic identity, ``compare.declared_conditional_means``, given the source's
definitions of those four objects as data (``_paper_definitions``) and Theorem
1's integrand as the target (``_identification_target``). The closure uses
only definitions, the binary support of ``A``, the tower property, Bayes' rule
for the binary exposure and linearity; it names the derivation's fragments
of θ(δ) and of ``∫φ g_δ dκ`` by those definitions instead of declaring a symbol
per fragment, and an atom it cannot name stays in place. No notation map.
The fragments have no names in the paper; declaring one symbol per fragment
would mean writing AutoEIF's output into the reference, so it is not done.
"""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache

import sympy as sp

from ..harness.case import DslBundle, NumericPlan, SymbolicPlan, case
from ..harness.dgp import centred
from ..references import E_modern as ref
from .E00_common import FiniteEvaluator, small_denominator_laws

#: δ' = exp(δ), the paper's own reparameterisation of the tilt. δ' = 1 would be
#: the natural experiment, so a value away from 1 is needed for the case to
#: probe anything.
EPSILON = Fraction(2)


def _build() -> DslBundle:
    """θ(δ) = ∫ Σ_a m(a,z,w) g_δ(a|w) p(z,w) dν(z,w), over the joint density."""
    from autoeif import RV, Estimand
    from autoeif.symbols import JOINT_DENSITY

    Y = RV("Y", continuous=True)
    A = RV("A", continuous=False)
    Z = RV("Z", continuous=False)
    W = RV("W", continuous=False)
    Yv, Zv, Wv = Y.symbol(), Z.symbol(), W.symbol()
    f = JOINT_DENSITY
    Yp = sp.Symbol("Yprime", real=True)
    Zp = sp.Symbol("Zprime", real=True)
    eps = sp.Symbol("epsilon", positive=True)

    def p_AZW(a):
        return sp.Integral(f(Yp, a, Zv, Wv), (Yp, -sp.oo, sp.oo))

    def m(a):
        return sp.Integral(Yv * f(Yv, a, Zv, Wv), (Yv, -sp.oo, sp.oo)) / p_AZW(a)

    def p_AW(a):
        return sp.Integral(sp.Integral(f(Yp, a, Zp, Wv), (Yp, -sp.oo, sp.oo)),
                           (Zp, -sp.oo, sp.oo))

    p_ZW = p_AZW(0) + p_AZW(1)
    p_W = p_AW(0) + p_AW(1)
    g1, g0 = p_AW(1) / p_W, p_AW(0) / p_W
    # The exponential tilt, written so that the path fluctuating g fluctuates
    # g_δ too — which is the whole point of Lemma 2.
    gd1 = eps * g1 / (eps * g1 + g0)
    gd0 = g0 / (eps * g1 + g0)

    psi_expr = sp.Integral(
        sp.Integral((m(0) * gd0 + m(1) * gd1) * p_ZW, (Zv, -sp.oo, sp.oo)),
        (Wv, -sp.oo, sp.oo))
    return DslBundle(estimand=Estimand(psi_expr))


def _paper_definitions():
    """The source's named objects as DEFINITIONS over the problem's own
    coordinates (Theorem 2, Lemma 2): ``m(a, z, w) = E[Y | A = a, Z, W]``,
    ``g(a, w) = P(A = a | W)``, ``e(a, z, w) = P(A = a | Z, W)`` and
    ``phi(a, w) = E[m(a, Z, W) | W]``. Data stated from the paper, not pieces of
    any derivation's output."""
    from autoeif.conditional_closure import NuisanceDefinition

    Y, A, Z, W = (sp.Symbol(n, real=True) for n in ("Y", "A", "Z", "W"))
    lv = {n: sp.Symbol(f"{n}_level", real=True) for n in ("m", "g", "e", "phi")}
    return [NuisanceDefinition("m", Y, (Z, W), ((A, lv["m"]),), (lv["m"],)),
            NuisanceDefinition("g", A, (W,), (), (lv["g"],), "pmf"),
            NuisanceDefinition("e", A, (Z, W), (), (lv["e"],), "pmf"),
            NuisanceDefinition("phi", sp.Function("m")(lv["phi"]), (W,), (), (lv["phi"],))]


def _identification_target():
    """Theorem 1's integrand: θ(δ) = E[Σ_a m(a, Z, W) g_δ(a | W)]."""
    Z, W = (sp.Symbol(n, real=True) for n in ("Z", "W"))
    g, m, eps = sp.Function("g"), sp.Function("m"), ref.E03_EPSILON
    den = eps * g(1, W) + g(0, W)
    return (m(1, Z, W) * eps * g(1, W) + m(0, Z, W) * g(0, W)) / den


def _symbolic() -> SymbolicPlan:
    from ..harness.compare import declared_conditional_means

    # No notation map and no alphabet: atoms are interpreted by the declared
    # identity against the source's own definitions (module docstring).
    return SymbolicPlan(
        reference=ref.E03_NAMED_REFERENCE, notation_map={}, alphabet=[],
        reference_centered=ref.E03_CENTERED, psi_symbol=ref.E03_THETA,
        extra_identities=[declared_conditional_means(
            binary=("A",), psi=ref.E03_THETA, definitions=_paper_definitions(),
            target=_identification_target())],
    )


def _numeric() -> NumericPlan:
    # Support order (Y, A, Z, W) in itertools.product order: 2^4 = 16 points.
    # ONE law, deliberately, and for a measured reason rather than an assumed
    # one. Every observation costs a substitution into AutoEIF's unrefolded
    # 4655-operation output plus the runner's nsimplify/simplify normalisation
    # — about 30 seconds — and the runner asks for that at every one of the 16
    # support points and again at every step of the von Mises path. A second
    # law also risks the nsimplify defect documented in
    # ``small_denominator_laws``: on the sibling case E04's second law the
    # normalisation returned 2**(249/742)*3**(143/742)*5**(453/742)*7**(81/371)/3
    # for an exact rational and the comparison could not complete at all, with
    # no mismatch having occurred.
    laws = small_denominator_laws(
        ["Y", "A", "Z", "W"],
        {"Y": [0, 1], "A": [0, 1], "Z": [0, 1], "W": [0, 1]},
        [[3, 5, 2, 6, 4, 1, 5, 3, 2, 7, 3, 4, 6, 2, 5, 3]])

    # Memoised on the law. The runner asks for psi and the nuisances again at
    # every observation and again at every step of the von Mises path; the law
    # is part of the key, so a perturbed law is always recomputed and the
    # derivative check never reads a value belonging to the base law.
    @lru_cache(maxsize=None)
    def p(law, **coords) -> Fraction:
        return law.marginal_prob(coords)

    @lru_cache(maxsize=None)
    def m(law, a, z, w) -> Fraction:
        """m(a,z,w) = E[Y | A=a, Z=z, W=w]."""
        return law.cond_expect(
            lambda o: o["Y"],
            lambda o: o["A"] == a and o["Z"] == z and o["W"] == w)

    @lru_cache(maxsize=None)
    def g_delta(law, a, w) -> Fraction:
        """g_δ(a|w) = δ' g(a|w) / (δ' g(1|w) + g(0|w)) for a = 1, and the
        complementary form for a = 0 — the tilt with δ' = exp(δ)."""
        g1 = p(law, A=1, W=w)
        g0 = p(law, A=0, W=w)
        denom = EPSILON * g1 + g0
        return (EPSILON * g1 / denom) if a == 1 else (g0 / denom)

    @lru_cache(maxsize=None)
    def phi_nuis(law, a, w) -> Fraction:
        """φ(a,w) = Σ_z m(a,z,w) r(z|w), Lemma 2's nuisance."""
        pw = p(law, W=w)
        return sum((m(law, a, z, w) * p(law, Z=z, W=w) / pw
                    for z in law.values("Z")), Fraction(0))

    @lru_cache(maxsize=None)
    def phi_bar(law, w) -> Fraction:
        """∫ φ(a',w) g_δ(a'|w) dκ(a') — the integral Lemma 2 subtracts.

        Transcribed with the integration variable renamed. As printed, the
        lemma writes ``∫ φ(a, w) g_δ(a|w) dκ(a)`` with ``a`` both bound and free
        (a variable-capture ambiguity in the
        source); the intended reading is the one used here.
        """
        return sum((phi_nuis(law, a, w) * g_delta(law, a, w)
                    for a in law.values("A")), Fraction(0))

    @lru_cache(maxsize=None)
    def psi(law) -> Fraction:
        """θ(δ) = ∫ m(a,z,w) g_δ(a|w) p(z,w) dν(a,z,w), Theorem 1."""
        return sum((p(law, Z=z, W=w) * m(law, a, z, w) * g_delta(law, a, w)
                    for a in law.values("A")
                    for z in law.values("Z")
                    for w in law.values("W")), Fraction(0))

    def phi_ref(law, o) -> Fraction:
        """Theorem 2 + Lemma 2, evaluated by substituting into the transcribed
        SymPy expression in ``references/E_modern.py``."""
        a, z, w = o["A"], o["Z"], o["W"]
        values = {
            ref.E03_Y: sp.Rational(Fraction(o["Y"])),
            ref.E03_EPS: sp.Rational(EPSILON),
            ref.E03_IND0: sp.Integer(1 if a == 0 else 0),
            ref.E03_IND1: sp.Integer(1 if a == 1 else 0),
            ref.E03_GW0: sp.Rational(p(law, A=0, W=w)),
            ref.E03_GW1: sp.Rational(p(law, A=1, W=w)),
            ref.E03_E0: sp.Rational(p(law, A=0, Z=z, W=w)),
            ref.E03_E1: sp.Rational(p(law, A=1, Z=z, W=w)),
            ref.E03_M0: sp.Rational(m(law, 0, z, w)),
            ref.E03_M1: sp.Rational(m(law, 1, z, w)),
            ref.E03_PHI0: sp.Rational(phi_nuis(law, 0, w)),
            ref.E03_PHI1: sp.Rational(phi_nuis(law, 1, w)),
            ref.E03_PHIBAR: sp.Rational(phi_bar(law, w)),
            ref.E03_THETA: sp.Rational(psi(law)),
        }
        return Fraction(sp.Rational(
            sp.together(ref.E03_REFERENCE.subs(values, simultaneous=True))))

    def atom_values(law, o, atoms):
        return FiniteEvaluator(law, o, scalars={"epsilon": EPSILON}).mapping(atoms)

    def tangent_scores(law):
        return [
            centred(law, lambda o: Fraction(o["Y"]) * Fraction(o["A"])),
            centred(law, lambda o: Fraction(o["Z"]) * Fraction(o["W"])),
        ]

    return NumericPlan(
        laws=laws, psi=psi, phi_ref=phi_ref, atom_values=atom_values,
        tangent_scores=tangent_scores, point_mass_path_legal=True,
        approximation_note=(
            "The exposure is binary and the mediator and covariate are discrete, "
            "so kappa is counting measure — the case the paper's own notation "
            "table names ('counting if binary, Lebesgue if continuous'). Nothing "
            "here is discretised: the tilt g_delta ∝ exp(delta a) g is exactly "
            "the paper's Example 2 with delta' = exp(delta) = 2. What a pass does "
            "NOT claim is the continuous-exposure branch, nor Lemma 1's modified "
            "treatment policy, whose D^A is a different formula."
        ),
    )


CASE = case(
    benchmark_id="E03_stochastic_mediation",
    surface="dsl",
    build=_build,
    symbolic_factory=_symbolic,
    numeric_factory=_numeric,
)
