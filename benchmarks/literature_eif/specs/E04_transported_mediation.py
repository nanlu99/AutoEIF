"""E04 — transported interventional (in)direct effect component θ^T.

Rudolph, Williams & Díaz, *Practical causal mediation analysis: extending
nonparametric estimators to accommodate multiple mediators and multiple
intermediate confounders*, Biostatistics 25(4):997-1014, 2024
(arXiv:2212.08164v1), **Theorem 2** — the *transported* result. (arXiv v1
numbering; in the published version the nontransported result is Theorem 4.1 and
the transported one moved to Supplementary Material §S5, whose number could not
be read from the PMC rendering.)

    θ^T = ∫ b(a',z,m,w,S=1) q(z|a',w,S=0) p(m|a*,w,S=0) p(w|S=0) dν(w,z,m)

The outcome model comes from the **source** (S=1); the intermediate-confounder
law, the mediator law and the covariate law come from the **target** (S=0). That
factorisation is the transport, and it is what makes the EIF unlike anything
else in this corpus: every component is restricted to its own population by an
``1{s=·}``, every component is rescaled by ``1/t = 1/P(S=0)``, and the outcome
term carries the extra odds factor ``(1−c)/c`` with ``c = P(S=1|A,Z,M,W)``.

Structural features a plain AIPW formula does not have
------------------------------------------------------
* a **selection indicator** that differs per component (``1{s=1,a=a'}`` on the
  outcome score, ``1{s=0,…}`` on the other three);
* a **transport weight** ``(1−c)/c``, an odds of being in the target population
  given everything;
* a **ratio of two conditional densities of the intermediate confounder**,
  ``h_Z = q(z|a',w,S=0)/r(z|a',m,w,S=0)``, times a ratio of two treatment models
  ``g(a'|w)/g(a*|w)`` and two mediator-conditional treatment models
  ``e(a*|m,w,S=0)/e(a'|m,w,S=0)`` — five densities in one weight;
* centring by ``1{s=0}/t`` rather than by a bare ``−θ^T``, because θ^T is a
  parameter of the *conditional* law given S=0. That is why the estimand as
  encoded here divides by ``P(S=0)``: without it the functional is ``t·θ^T`` and
  the whole ``1{s=0}/t`` structure of the EIF disappears.

A note on the observed-data model
---------------------------------
The paper's observed data is ``O = (S, W, A, Z, M, SY)``: the outcome is seen
only in the source. The finite law used here carries Y on both arms. That does
not change the answer, and the reason is worth stating rather than assuming:
θ^T does not depend on the law of Y given S=0 at all, so its canonical gradient
has a zero component in that block — the published formula is already constant
in Y on ``{S=0}``. So the EIF is the same in the two models, and the enlarged
one is what a finite product-support law can represent.

How layer 3 and the Lean layer are reached
------------------------------------------
Layer 3 compares through the declared notation map below (the printed atoms
read as the paper's joint pmfs and regressions, the two centring scalars K1,
K2 as halves of θ^T). Two further checks do not depend on that map:

* the paper's Theorem 2 written in its NAMED objects
  (``references/E_modern.E04_NAMED_REFERENCE``), checked against
  ``E04_REFERENCE`` at every support point of four laws, and the generic
  definition-driven closure (:mod:`autoeif.conditional_closure`: held
  coordinates, population-specific pmfs, the selection odds, the tower property
  through a named mean, Bayes' rule, Fubini) which closes THIS module's
  derivation to it exactly (``tests/test_transported_mediation.py``);
* the typed kind ``transported_mediation``: the DSL input is lifted to it (the
  roles read off the functional) and certified by
  ``lean/proofs/TransportedMediation.lean`` relative to the compiled
  derivative.
"""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache

import sympy as sp

from ..harness.case import DslBundle, NumericPlan, SymbolicPlan, case
from ..harness.dgp import centred
from ..references import E_modern as ref
from .E00_common import FiniteEvaluator, small_denominator_laws

#: The two treatment levels of the contrast, a' and a*.
A_PRIME, A_STAR = 1, 0


def _build() -> DslBundle:
    from autoeif import RV, Estimand
    from autoeif.symbols import JOINT_DENSITY

    S = RV("S", continuous=False)
    W = RV("W", continuous=False)
    A = RV("A", continuous=False)
    Z = RV("Z", continuous=False)
    M = RV("M", continuous=False)
    Y = RV("Y", continuous=True)
    Wv, Zv, Mv, Yv = W.symbol(), Z.symbol(), M.symbol(), Y.symbol()
    f = JOINT_DENSITY
    Yp = sp.Symbol("Yprime", real=True)
    Zp = sp.Symbol("Zprime", real=True)
    Mp = sp.Symbol("Mprime", real=True)

    def p5(s, a, z, m):
        """density of (S=s, W, A=a, Z=z, M=m)."""
        return sp.Integral(f(s, Wv, a, z, m, Yp), (Yp, -sp.oo, sp.oo))

    def b(s, a):
        """E[Y | S=s, W, A=a, Z, M] — the outcome regression."""
        return (sp.Integral(Yv * f(s, Wv, a, Zv, Mv, Yv), (Yv, -sp.oo, sp.oo))
                / p5(s, a, Zv, Mv))

    # everything below is within the target population S = 0
    p_w_a1 = sp.Integral(sp.Integral(p5(0, A_PRIME, Zp, Mp), (Zp, -sp.oo, sp.oo)),
                         (Mp, -sp.oo, sp.oo))
    p_w_a0 = sp.Integral(sp.Integral(p5(0, A_STAR, Zp, Mp), (Zp, -sp.oo, sp.oo)),
                         (Mp, -sp.oo, sp.oo))
    q_z = sp.Integral(p5(0, A_PRIME, Zv, Mp), (Mp, -sp.oo, sp.oo)) / p_w_a1
    p_m = sp.Integral(p5(0, A_STAR, Zp, Mv), (Zp, -sp.oo, sp.oo)) / p_w_a0
    t_S0 = sp.Integral(p_w_a1 + p_w_a0, (Wv, -sp.oo, sp.oo))     # P(S = 0)
    p_w0 = (p_w_a1 + p_w_a0) / t_S0                              # p(w | S = 0)

    psi_expr = sp.Integral(
        sp.Integral(sp.Integral(b(1, A_PRIME) * q_z * p_m * p_w0,
                                (Zv, -sp.oo, sp.oo)), (Mv, -sp.oo, sp.oo)),
        (Wv, -sp.oo, sp.oo))
    return DslBundle(estimand=Estimand(psi_expr))


# ------------------------------------------------------------------ symbolic
# Every atom the derivation prints is renamed into the reference's alphabet of
# joint pmfs and regressions, keyed by its printed form. The reference's own
# primitives are the same joint pmfs (references/E_modern, "E04"), so the
# densities are renames; the nested expectation atoms are the paper's
# regressions read off their conditioning sets:
#
#   E[Y | S=1, W, A=a', Z, M]                              -> b(a', z, m, w, S=1)
#   E[ E[Y | S=1, W, A=a', Z, M] | S=0, W, A=a* ]  (over M) -> u(z, w)
#   E[ E[Y | S=1, W, A=a', Z, M] | S=0, W, A=a' ]  (over Z) -> v(m, w)
#   f(S=0,W,A=a*) . E[ u(Z, W) | S=0, W, A=a' ]             -> P(S=0,W,A=a*) ubar(w)
#
# and the two scalars that carry the centring, K1 = E[u(Z,W) | S=0, A=a'] and
# K2 = E[ f(S=0,W,A=a*) u(Z,W) / f(S=0,W,A=a') | S=0, A=a' ], are the two
# halves of theta^T: writing both as sums over (w, z) with the Bayes rule,
# K1 + K2 = sum_w ubar(w) P(S=0, W=w) / P(S=0, A=a'), so
# theta^T = (K1 + K2) P(S=0, A=a') / P(S=0). Three more identifications are
# definitions on binary coordinates: 1{S=0} = 1 - 1{S=1}, 1{A=a*} = 1 - 1{A=a'},
# and t = P(S=0) = P(S=0, A=a') + P(S=0, A=a*). One identification is a
# theorem of the paper's own definitions: ubar(w) = sum_z u(z,w) q(z|a',w) and
# vbar(w) = sum_m v(m,w) p(m|a*,w) are both sum_{z,m} b(a',z,m,w,S=1) q(z|a',w)
# p(m|a*,w) (Fubini over the product measure), so the reference's vbar is
# written as ubar, the one atom the derivation prints. No other step is
# algebra on the EIF; the harness's normaliser does the rest, and the paper's
# P(S=0,W,A=a',Z,M) and P(S=0,W,A=a',M) cancel out of h_M (1-c)/c exactly as
# the paper's own nuisance definitions say they must.
_IS1 = sp.Symbol("ind_S1")
_IA1 = sp.Symbol("ind_A1")
_PSA1 = sp.Symbol("p_S0_A1")     # P(S=0, A=a')
_PSA0 = sp.Symbol("p_S0_A0")     # P(S=0, A=a*)
_K1 = sp.Symbol("K1_S0_A1")      # E[u(Z, W) | S=0, A=a']
_K2 = sp.Symbol("K2_S0_A1")      # E[P(S=0,W,A=a*) u(Z,W) / P(S=0,W,A=a') | S=0, A=a']

_B_KEY = "Expectation(Y, Eq(S, 1), Eq(W, W_star), Eq(A, 1), Eq(Z, Z_star), Eq(M, M_star))"
_U_KEY = ("Expectation(Expectation(Y, M, Eq(S, 1), Eq(W, W_star), Eq(A, 1), Eq(Z, Z_star)), "
          "Eq(S, 0), Eq(W, W_star), Eq(A, 0))")
_V_KEY = ("Expectation(Expectation(Y, Z, Eq(S, 1), Eq(W, W_star), Eq(A, 1), Eq(M, M_star)), "
          "Eq(S, 0), Eq(W, W_star), Eq(A, 1))")
_PUBAR_KEY = ("Expectation(f_S_W_A(0, W_star, 0)*Expectation(Expectation(Y, M, Z, Eq(S, 1), "
              "Eq(W, W_star), Eq(A, 1)), Eq(S, 0), Eq(W, W_star), Eq(A, 0), Held(Z)), "
              "Eq(S, 0), Eq(W, W_star), Eq(A, 1))")
_K1_KEY = ("Expectation(Expectation(Expectation(Y, M, W, Z, Eq(S, 1), Eq(A, 1)), W, Eq(S, 0), "
           "Eq(A, 0), Held(Z)), Eq(S, 0), Eq(A, 1))")
_K2_KEY = ("Expectation(f_S_W_A(0, W, 0)*Expectation(Expectation(Y, M, W, Z, Eq(S, 1), "
           "Eq(A, 1)), W, Eq(S, 0), Eq(A, 0), Held(Z))/f_S_W_A(0, W, 1), Eq(S, 0), Eq(A, 1))")

_REPRESENTATION_CHANGE = (
    "Joint pmfs are renamed one to one. Binary coordinates: 1{S=0} = 1 - 1{S=1}, "
    "1{A=a*} = 1 - 1{A=a'}. Marginalisation: t = P(S=0) = P(S=0,A=a') + P(S=0,A=a*). "
    "The centring scalar: theta^T = sum_w ubar(w) P(W=w | S=0) is read as "
    "(K1 + K2) P(S=0,A=a') / P(S=0) with K1 = E[u(Z,W) | S=0, A=a'] and "
    "K2 = E[P(S=0,W,A=a*) u(Z,W) / P(S=0,W,A=a') | S=0, A=a'], the two conditional "
    "expectations the derivation prints; both are definitions, not algebra on the EIF. "
    "ubar(w) = vbar(w): both are sum_{z,m} b(a',z,m,w,S=1) q(z|a',w) p(m|a*,w) by "
    "Fubini, so the reference's vbar is written as ubar."
)


def _symbolic() -> SymbolicPlan:
    reference = ref.E04_REFERENCE.subs({
        ref.E04_IND_S1A1: _IS1 * _IA1,
        ref.E04_IND_S0A1: (1 - _IS1) * _IA1,
        ref.E04_IND_S0A0: (1 - _IS1) * (1 - _IA1),
        ref.E04_IND_S0: 1 - _IS1,
        ref.E04_T: _PSA1 + _PSA0,
        ref.E04_THETA: (_K1 + _K2) * _PSA1 / (_PSA1 + _PSA0),
        ref.E04_VBAR: ref.E04_UBAR,
    })
    return SymbolicPlan(
        reference=reference,
        notation_map={
            "Y_star": ref.E04_Y,
            "KroneckerDelta(1, S_star)": _IS1,
            "KroneckerDelta(0, S_star)": 1 - _IS1,
            "KroneckerDelta(1, A_star)": _IA1,
            "KroneckerDelta(0, A_star)": 1 - _IA1,
            "f_S_A(0, 1)": _PSA1,
            "f_S_A(0, 0)": _PSA0,
            "f_S_W_A(0, W_star, 1)": ref.E04_PW_A1,
            "f_S_W_A(0, W_star, 0)": ref.E04_PW_A0,
            "f_S_W_A_Z(0, W_star, 1, Z_star)": ref.E04_P_Z,
            "f_S_W_A_M(0, W_star, 0, M_star)": ref.E04_P_M,
            "f_S_W_A_Z_M(1, W_star, 1, Z_star, M_star)": ref.E04_P1_ZM,
            _B_KEY: ref.E04_B,
            _U_KEY: ref.E04_U,
            _V_KEY: ref.E04_V,
            _PUBAR_KEY: ref.E04_PW_A0 * ref.E04_UBAR,
            _K1_KEY: _K1,
            _K2_KEY: _K2,
        },
        alphabet=[ref.E04_Y, _IS1, _IA1, _PSA1, _PSA0, ref.E04_PW_A1, ref.E04_PW_A0,
                  ref.E04_P_Z, ref.E04_P_M, ref.E04_P_ZM_A1, ref.E04_P_M_A1,
                  ref.E04_P1_ZM, ref.E04_B, ref.E04_U, ref.E04_UBAR, ref.E04_V,
                  _K1, _K2],
        reference_centered=ref.E04_CENTERED,
        representation_change=_REPRESENTATION_CHANGE,
    )


def _numeric() -> NumericPlan:
    # Support order (S, W, A, Z, M, Y) in itertools.product order: 2^6 = 64
    # points. ONE law, and for a measured reason. Each observation costs a
    # substitution into AutoEIF's unrefolded output plus the runner's
    # nsimplify/simplify normalisation (about 4.6 s), asked for at all 64
    # support points and again at every step of the von Mises path. A second
    # law was measured and ran straight into the nsimplify defect documented in
    # ``small_denominator_laws``: the normalisation returned
    # 2**(249/742)*3**(143/742)*5**(453/742)*7**(81/371)/3 for an exact
    # rational, so the comparison could not complete — with no mismatch having
    # occurred, and with law0 agreeing exactly at all 64 points.
    laws = small_denominator_laws(
        ["S", "W", "A", "Z", "M", "Y"],
        {c: [0, 1] for c in ("S", "W", "A", "Z", "M", "Y")},
        [[3, 5, 2, 6, 4, 1, 5, 3, 2, 7, 3, 4, 6, 2, 5, 3,
          4, 2, 6, 3, 5, 7, 1, 4, 3, 6, 2, 5, 4, 3, 7, 2,
          5, 3, 4, 6, 2, 5, 3, 7, 6, 1, 4, 2, 5, 3, 6, 4,
          2, 6, 3, 5, 7, 2, 4, 3, 5, 4, 2, 6, 3, 5, 2, 7]])

    # Memoised on the law. The runner asks for psi and the nuisances again at
    # every observation and again at every step of the von Mises path; the law
    # is part of the key, so a perturbed law is always recomputed and the
    # derivative check never reads a value belonging to the base law.
    @lru_cache(maxsize=None)
    def p(law, **coords) -> Fraction:
        return law.marginal_prob(coords)

    def cond(law, fn, **coords) -> Fraction:
        return law.cond_expect(fn, lambda o: all(o[k] == v for k, v in coords.items()))

    @lru_cache(maxsize=None)
    def b(law, z, m, w) -> Fraction:
        """b(a', z, m, w, S=1) — the outcome regression in the SOURCE."""
        return cond(law, lambda o: o["Y"], S=1, W=w, A=A_PRIME, Z=z, M=m)

    @lru_cache(maxsize=None)
    def q(law, z, w) -> Fraction:
        """q(z | a', w, S=0)."""
        return p(law, S=0, W=w, A=A_PRIME, Z=z) / p(law, S=0, W=w, A=A_PRIME)

    @lru_cache(maxsize=None)
    def r_dens(law, z, m, w) -> Fraction:
        """r(z | a', m, w, S=0)."""
        return (p(law, S=0, W=w, A=A_PRIME, Z=z, M=m)
                / p(law, S=0, W=w, A=A_PRIME, M=m))

    @lru_cache(maxsize=None)
    def h_Z(law, z, m, w) -> Fraction:
        return q(law, z, w) / r_dens(law, z, m, w)

    @lru_cache(maxsize=None)
    def h_M(law, z, m, w) -> Fraction:
        g_ratio = p(law, S=0, W=w, A=A_PRIME) / p(law, S=0, W=w, A=A_STAR)
        e_ratio = (p(law, S=0, W=w, A=A_STAR, M=m)
                   / p(law, S=0, W=w, A=A_PRIME, M=m))
        return h_Z(law, z, m, w) * g_ratio * e_ratio

    @lru_cache(maxsize=None)
    def u(law, z, w) -> Fraction:
        """u(z,w) = E{b(a',Z,M,W,S=1) h_M | Z=z, A=a', W=w, S=0}."""
        denom = p(law, S=0, W=w, A=A_PRIME, Z=z)
        return sum((p(law, S=0, W=w, A=A_PRIME, Z=z, M=m) / denom
                    * b(law, z, m, w) * h_M(law, z, m, w)
                    for m in law.values("M")), Fraction(0))

    @lru_cache(maxsize=None)
    def u_bar(law, w) -> Fraction:
        """ū(w) = E{u(Z,W) | A=a', W=w, S=0}."""
        return sum((q(law, z, w) * u(law, z, w) for z in law.values("Z")),
                   Fraction(0))

    @lru_cache(maxsize=None)
    def v(law, m, w) -> Fraction:
        """v(m,w) = E{b(a',Z,M,W,S=1) h_Z | M=m, A=a', W=w, S=0}."""
        denom = p(law, S=0, W=w, A=A_PRIME, M=m)
        return sum((p(law, S=0, W=w, A=A_PRIME, Z=z, M=m) / denom
                    * b(law, z, m, w) * h_Z(law, z, m, w)
                    for z in law.values("Z")), Fraction(0))

    @lru_cache(maxsize=None)
    def v_bar(law, w) -> Fraction:
        """v̄(w) = E{v(M,W) | A=a*, W=w, S=0}."""
        denom = p(law, S=0, W=w, A=A_STAR)
        return sum((p(law, S=0, W=w, A=A_STAR, M=m) / denom * v(law, m, w)
                    for m in law.values("M")), Fraction(0))

    @lru_cache(maxsize=None)
    def psi(law) -> Fraction:
        """θ^T = ∫ b(a',z,m,w,S=1) q(z|a',w,0) p(m|a*,w,0) p(w|S=0)."""
        t = p(law, S=0)
        return sum((p(law, S=0, W=w) / t * v_bar(law, w)
                    for w in law.values("W")), Fraction(0))

    def phi_ref(law, o) -> Fraction:
        s, w, a, z, m = o["S"], o["W"], o["A"], o["Z"], o["M"]
        values = {
            ref.E04_Y: sp.Rational(Fraction(o["Y"])),
            ref.E04_IND_S1A1: sp.Integer(1 if (s == 1 and a == A_PRIME) else 0),
            ref.E04_IND_S0A1: sp.Integer(1 if (s == 0 and a == A_PRIME) else 0),
            ref.E04_IND_S0A0: sp.Integer(1 if (s == 0 and a == A_STAR) else 0),
            ref.E04_IND_S0: sp.Integer(1 if s == 0 else 0),
            ref.E04_T: sp.Rational(p(law, S=0)),
            ref.E04_PW_A1: sp.Rational(p(law, S=0, W=w, A=A_PRIME)),
            ref.E04_PW_A0: sp.Rational(p(law, S=0, W=w, A=A_STAR)),
            ref.E04_P_Z: sp.Rational(p(law, S=0, W=w, A=A_PRIME, Z=z)),
            ref.E04_P_M: sp.Rational(p(law, S=0, W=w, A=A_STAR, M=m)),
            ref.E04_P_ZM_A1: sp.Rational(p(law, S=0, W=w, A=A_PRIME, Z=z, M=m)),
            ref.E04_P_M_A1: sp.Rational(p(law, S=0, W=w, A=A_PRIME, M=m)),
            ref.E04_P1_ZM: sp.Rational(p(law, S=1, W=w, A=A_PRIME, Z=z, M=m)),
            ref.E04_B: sp.Rational(b(law, z, m, w)),
            ref.E04_U: sp.Rational(u(law, z, w)),
            ref.E04_UBAR: sp.Rational(u_bar(law, w)),
            ref.E04_V: sp.Rational(v(law, m, w)),
            ref.E04_VBAR: sp.Rational(v_bar(law, w)),
            ref.E04_THETA: sp.Rational(psi(law)),
        }
        return Fraction(sp.Rational(
            sp.together(ref.E04_REFERENCE.subs(values, simultaneous=True))))

    def atom_values(law, o, atoms):
        return FiniteEvaluator(law, o).mapping(atoms)

    def tangent_scores(law):
        return [
            centred(law, lambda o: Fraction(o["Y"]) * Fraction(o["S"])),
            centred(law, lambda o: Fraction(o["Z"]) * Fraction(o["M"])),
        ]

    return NumericPlan(
        laws=laws, psi=psi, phi_ref=phi_ref, atom_values=atom_values,
        tangent_scores=tangent_scores, point_mass_path_legal=True,
        approximation_note=(
            "All six coordinates are binary, so every integral in the paper is a "
            "sum and nothing is discretised; the treatment is categorical in the "
            "paper too. The finite law does carry Y on the S=0 arm, which the "
            "paper's observed data (S,W,A,Z,M,SY) does not — see the module "
            "docstring for why that does not change the EIF."
        ),
    )


CASE = case(
    benchmark_id="E04_transported_mediation",
    surface="dsl",
    build=_build,
    symbolic_factory=_symbolic,
    numeric_factory=_numeric,
)
