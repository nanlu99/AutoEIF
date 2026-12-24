"""F04 — infinite-horizon discounted OPE, against Kallus & Uehara (2022) Thm. 3.

What AutoEIF is asked: ``autoeif.infinite_horizon_dr_ope_model(gamma=1/2)``, then
``autoeif.derive(model.estimand)``. The output is DERIVED from that input,
through the Bellman fixed point (``src/autoeif/fixed_point.py``): the implicit-function
rule for the affine fixed point, the adjoint rule with the known initial law (Lemma 1,
Eq. (11)), the ordinary Gâteaux engine, sifter and recogniser on the Bellman operator,
and definitional renaming only. It prints

    (R_star − q(S_star, A_star) + v(S_next_star)/2) · eta(S_star, A_star) · w(S_star)

The published reference is **Theorem 3** of Kallus & Uehara, *Operations Research*
70(6):3282-3302, 2022 (arXiv v6 of 1909.05850, p. 16; the EIF display is unnumbered,
Eq. (3) there is the efficiency bound):

    φ_eff(s, a, r, s') = w(s) η(s, a) ( r + γ v(s') − q(s, a) ).

It is not centred by −ρ and needs no centring: E[φ] = 0 by the Bellman equation;
the (1−γ) normalisation lives inside ``w`` (the γ-discounted average visitation
frequency over the data's state marginal).

**The notation map holds definitional renamings only.** Each AutoEIF name carries its
definition in the result's ``assumptions`` (``[definition]`` lines) and in its
recorded fixed-point binding, and is the paper's object by that definition:
``w(s) = d_S(s)/f_S(s)`` (p. 6: the occupancy over the data's state marginal);
``eta(s, a) = π^e(a, s) f_S(s)/f_{S,A}(s, a)`` (= π^e/π^b); ``q`` the unique bounded
solution of ``q(s, a) = E[R + γ v(S') | s, a]`` and ``v(s) = Σ_a π^e(a | s) q(s, a)``
(p. 6); ``R_star`` the realised reward. The map renames nothing else: a free
``V_pi(S0)`` is not renamed to ``Ψ/(1−γ)`` and the regression ``r(S, A)`` is not
renamed to the realised reward.

The numerical layer checks the printed formula with each name read at its definition
(exact rational oracle, ``F00_rl_common.Transition``), and the derivative BEFORE any
renaming read literally (``raw_atom_values``: the joint pmf, the occupancy density and
the value at their definitions), so a renaming error cannot pass. The reference's own
von Mises identity is checked along a FULL basis of the M_3 tangent space (11
directions on these laws, ``transition_tangent_basis``), not four hand-picked ones.

The proof lane reaches Lean through the semantic lift to the typed kind
``discounted_policy_value`` (model M_3, declared factors with declared conditional
independence) and ``lean/proofs/DiscountedOPE.lean``, under the paper's clauses
and the overlap bounds (w ≤ C_w, η ≤ C_η).
"""
from __future__ import annotations

from fractions import Fraction

import sympy as sp

from ..harness.case import DslBundle, NumericPlan, SymbolicPlan, case
from ..references import F_rl as ref
from .F00_rl_common import (
    PI_E,
    RawAtomEvaluator,
    UnreadableAtom,
    transition,
    transition_law,
    transition_laws,
    transition_tangent_basis,
)

F = Fraction

GAMMA = F(1, 2)
#: ``p^{(0)}_{π^e}``, the initial-state distribution of the evaluation policy.
#: Paper 2 assumes it **known** (arXiv v6 p. 5), so it is an input here and not
#: a functional of the observed law -- which is also why Theorem 3's EIF has no
#: initial-state term.
P0_E = {F(0): F(1, 3), F(1): F(2, 3)}

#: AutoEIF's printed atoms -> the paper's objects; each a definition AutoEIF attaches
#: to the name (quoted in the module docstring).
NOTATION = {
    "R_star": ref.R,                       # the realised reward r
    "w(S_star)": ref.w_s,                  # "w(s) = d_S(s)/f_S(s)"
    "eta(S_star, A_star)": ref.eta,        # "eta(s, a) = pi_e(a, s) f_S(s)/f_S_A(s, a)"
    "q(S_star, A_star)": ref.q,            # the bounded fixed point q = E[R + γ v(S') | s, a]
    "v(S_next_star)": ref.v_next,          # "v(s) = ∫ pi_e(a, s) q(s, a) dμ_A(a)"
    "psi": ref.Psi,
}


def _build() -> DslBundle:
    from autoeif import infinite_horizon_dr_ope_model

    m = infinite_horizon_dr_ope_model(gamma=sp.Rational(1, 2))
    return DslBundle(estimand=m.estimand)


def _symbolic() -> SymbolicPlan:
    return SymbolicPlan(
        reference=ref.INF_MDP,
        notation_map=NOTATION,
        alphabet=[ref.Psi, ref.R, ref.eta, ref.q, ref.v_next, ref.w_s],
        reference_centered=ref.CENTERED,
    )


def _overlap_law():
    """An overlap control: a behaviour policy that nearly avoids one action at each
    state (η = π^e/π^b up to 40/3), stochastic rewards, the occupancy far from the
    data's state law. Every factor positive, so the law is in M_3 and ρ identified."""
    S, A = (0, 1), (0, 1)
    pb = {(0, 0): F(19, 20), (0, 1): F(1, 20), (1, 0): F(1, 20), (1, 1): F(19, 20)}
    prew = {(s, a): [F(1, 3), F(2, 3)] if (s + a) % 2 else [F(3, 4), F(1, 4)]
            for s in S for a in A}
    ptr = {(s, a): {0: F(1, 5), 1: F(4, 5)} if a == 1 else {0: F(7, 10), 1: F(3, 10)}
           for s in S for a in A}
    return transition_law("trans_overlap", {0: F(4, 5), 1: F(1, 5)}, pb, prew, ptr,
                          rewards=(0, 1))


class _RawReader(RawAtomEvaluator):
    """The derivative BEFORE renaming, read literally: ``f`` the joint pmf, an
    ``Integral`` a sum, ``Expectation`` a conditional mean (the base class), and the
    two objects the fixed-point pass introduces read at their DEFINITIONS --
    ``d_e(s, a)`` the normalised discounted occupancy pmf (1 − γ)Σγ^k (K*)^k (ν0 ⊗ π^e)
    at (s, a), ``v(s)`` the value. Nothing else is read."""

    def __init__(self, law, obs, joint_order, t):
        super().__init__(law, obs, joint_order)
        self.t = t

    def _function(self, expr, env):
        name = expr.func.__name__
        if name == "d_e" and len(expr.args) == 2:
            s, a = (self.ev(x, env) for x in expr.args)
            return self.t.d[s] * PI_E(a, s)
        if name == "v" and len(expr.args) == 1:
            return self.t.v[self.ev(expr.args[0], env)]
        if name in ("w", "eta", "q"):
            raise UnreadableAtom(f"{expr}: a renamed object in the RAW derivative")
        return super()._function(expr, env)


def _numeric() -> NumericPlan:
    # Seed 20260919, not the corpus-wide 20260918: under 20260918 one support point
    # evaluated to a rational nsimplify mangled (harness plumbing); the seed fixes
    # the laws of this row.
    laws = transition_laws(n_laws=3, seed=20260919) + [_overlap_law()]

    def psi(law):
        """ρ^{π^e} = (1−γ) E_{p^{(0)}_{π^e}}[v(s_0)], the paper's normalised return."""
        return transition(law, GAMMA, P0_E).psi

    def phi_ref(law, o):
        t = transition(law, GAMMA, P0_E)
        return (t.w[o["S"]] * t.eta(o)
                * (F(o["R"]) + GAMMA * t.v[o["S_next"]] - t.q[(o["S"], o["A"])]))

    def atom_values(law, obs, atoms):
        t = transition(law, GAMMA, P0_E)
        return {
            "R_star": F(obs["R"]),
            "w(S_star)": t.w[obs["S"]],
            "eta(S_star, A_star)": t.eta(obs),
            "q(S_star, A_star)": t.q[(obs["S"], obs["A"])],
            "v(S_next_star)": t.v[obs["S_next"]],
            "psi": t.psi,
        }

    def raw_atom_values(law, obs, atoms):
        t = transition(law, GAMMA, P0_E)
        return _RawReader(law, obs, ("S", "A", "R", "S_next"), t).mapping(atoms)

    return NumericPlan(
        laws=laws, psi=psi, phi_ref=phi_ref, atom_values=atom_values,
        # A full basis of the M_3 tangent space: each direction rescales one
        # factor of Definition 3's factorisation, so its tilt stays in M_3.
        tangent_scores=transition_tangent_basis,
        # M_3 requires s' ⟂ r | s, a; a point-mass mixture destroys it, so the
        # point-mass path is not legal and the factor tilts are the real check.
        point_mass_path_legal=False,
        raw_atom_values=raw_atom_values,
    )


CASE = case(
    benchmark_id="F04_infinite_discounted",
    surface="mdp",
    build=_build,
    symbolic_factory=_symbolic,
    numeric_factory=_numeric,
)
