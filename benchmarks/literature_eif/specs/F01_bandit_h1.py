"""F01 — contextual bandit / H = 1, on the public ``autoeif.mdp`` surface.

What AutoEIF is asked: ``mdp_dr_ope_model(horizon=1)``, then
``autoeif.derive(model.estimand, identities=model.identities())`` -- the model's own
identity bundle, exactly as F02 passes it.

The rules are written once per stage and generated from the model's coordinate record
(``src/autoeif/mdp/_identities/stagewise.py``); a one-stage process uses the
generated set (two stages keep F02's recorded Markov-reading bundle, three or more
are refused), so the H = 1 output refolds to

    R_star·ρ_0(A0*, S0*) − psi − Q(S0*, A0*)·ρ_0(A0*, S0*) + U(S0*),

and every name in it carries its definition in the result's ``assumptions``
(quoted beside the notation map below). The derivation is the raw one; only the
naming step is added. The
numerical layer checks both: the refolded formula with each name read at its
definition, and the derivative before refolding read literally by the corpus's
``RawAtomEvaluator`` (``NumericPlan.raw_atom_values``); the row passes only if both
agree with the reference, so a refolding error cannot pass the ordinary lane.

The reference is the H = 1 specialisation of JMLR Theorem 3 — equivalently of
Theorem 1, since at ``T = 0`` the NMDP and MDP efficient influence functions
coincide (``H_{a_0} = (s_0, a_0)`` and ``λ_0 = μ_0 = η_0``). It is a
**specialisation by substitution**, not a quoted formula; the paper prints no
H = 1 EIF.

**No reward-convention mismatch arises here.** At ``T = 0`` the paper's per-step
reward ``r_0`` *is* the only reward, so AutoEIF's single terminal ``R`` and the
paper's ``r_t`` sum are the same object. F01 is the one rung of this family
where that is true.

The proof lane reaches Lean through the semantic lift to the typed kind
``trajectory_policy_value`` (one stage) and ``lean/proofs/PolicyValue.lean``
, under Kallus and Uehara's Assumptions 1 (bounded density ratio) and 2
(bounded rewards).
"""
from __future__ import annotations

from fractions import Fraction

from ..harness.case import DslBundle, NumericPlan, SymbolicPlan, case
from ..harness.dgp import centred
from ..references import F_rl as ref
from .F00_rl_common import RawAtomEvaluator, bandit_laws, joint_order_for_horizon, traj

F = Fraction

#: AutoEIF's refolded atoms -> the paper's objects. Every identification is the
#: definition AutoEIF itself attaches, as an assumption string, to the identity that
#: introduced the name (quoted beside it).
NOTATION = {
    "R_star": ref.R,                       # the realised reward r_0
    "rho_0(A0_star, S0_star)": ref.eta0,   # "ρ_0(A0, S0) = π^e(A0 | S0) / π^b_0(A0 | S0)"
    "Q(S0_star, A0_star)": ref.q0,         # "Q(S0, A0) = E_P[R | S0, A0]"
    "U(S0_star)": ref.v0,                  # "U(S0) = E_P[R · ρ_0 | S0] = E_{π^e}[R | S0]"
    "psi": ref.Psi,                        # "Ψ(P) = E_P[ρ_0 · R]"
}


def _build() -> DslBundle:
    from autoeif.mdp import mdp_dr_ope_model

    m = mdp_dr_ope_model(horizon=1)
    return DslBundle(estimand=m.estimand, identities=m.identities())


def _symbolic() -> SymbolicPlan:
    return SymbolicPlan(
        reference=ref.H1,
        notation_map=NOTATION,
        alphabet=[ref.Psi, ref.R, ref.eta0, ref.q0, ref.v0],
        reference_centered=ref.CENTERED,
    )


def _numeric() -> NumericPlan:
    laws = bandit_laws(n_laws=4, seed=20260918)
    order = joint_order_for_horizon(1)

    def psi(law):
        """ρ^{π^e} = E[v_0(s_0)], by direct summation over the law."""
        return traj(law, 1).rho

    def phi_ref(law, o):
        t = traj(law, 1)
        return -t.rho + t.eta(o, 0) * (F(o["R"]) - t.q_t(o, 0)) + t.v_t(o, 0)

    def atom_values(law, obs, atoms):
        """Each refolded atom at its definition, from the exact oracle."""
        t = traj(law, 1)
        return {
            "R_star": F(obs["R"]),
            "rho_0(A0_star, S0_star)": t.eta(obs, 0),
            "Q(S0_star, A0_star)": t.q_t(obs, 0),
            "U(S0_star)": t.v_t(obs, 0),
            "psi": t.rho,
        }

    def tangent_scores(law):
        # H=1 is locally nonparametric, so any bounded centred function is a
        # legal direction.
        return [centred(law, lambda o: F(o["R"])),
                centred(law, lambda o: F(o["A0"]) * (1 + F(o["S0"])))]

    def raw_atom_values(law, obs, atoms):
        """The derivative BEFORE refolding, read literally: the refolded check above evaluates the names at their definitions, so
        only this check ties the printed formula to the derivative it was folded
        from."""
        return RawAtomEvaluator(law, obs, order).mapping(atoms)

    return NumericPlan(
        laws=laws, psi=psi, phi_ref=phi_ref, atom_values=atom_values,
        tangent_scores=tangent_scores, point_mass_path_legal=True,
        raw_atom_values=raw_atom_values,
    )


CASE = case(
    benchmark_id="F01_bandit_h1",
    surface="mdp",
    build=_build,
    symbolic_factory=_symbolic,
    numeric_factory=_numeric,
)
