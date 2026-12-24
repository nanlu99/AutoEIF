"""F05 — the two-stage NON-Markov decision process (JMLR Theorem 1).

What AutoEIF is asked: ``mdp_dr_ope_model(horizon=2, history="full")``, then
``autoeif.derive(model.estimand, identities=model.identities())`` -- F05's OWN public
builder, model and identity bundle. The model is Kallus and
Uehara's M_1 (JMLR p. 4: "the nonparametric model where each distribution is unknown
and free"): every factor of the trajectory law
``P(s_0) π^b_0(a_0 | s_0) P(s_1 | s_0, a_0) π^b_1(a_1 | s_0, a_0, s_1) P(R | s_0, a_0,
s_1, a_1)`` may read the whole history. The identity bundle is the stage-generic
full-history one (``src/autoeif/mdp/_identities/stagewise.py``): every regression and
value reads the whole history, and no rule carries a Markov statement. The output
refolds to

    R_star·ρ_0·ρ_1 − psi − Q_0(S0*, A0*)·ρ_0 − Q_1(H_a1*)·ρ_0·ρ_1 + V_1(H_s1*)·ρ_0 + U(S0*),

with ``ρ_1 = ρ_1(A1*, S0*, A0*, S1*)``, which is Theorem 1, Eq. (1) at ``T = 1`` after
renaming.

The row's own names are the full-history objects (the Markov names ``Q(S1*, A1*)``,
``V(S1*)``, ``ρ_1(A1*, S1*)`` equal Theorem 1's objects only on the Markov
manifold), and the laws include genuinely history-dependent ones (``π^b_1``, the transition and the reward depending on
``(s_0, a_0)``), where the Markov readings are wrong and only the full-history ones
are right. The lowered target and the compiled derivative are the ones F02 has (one
derivation, two models: F05 certifies it on the full tangent space; F02 projects it onto the Markov tangent space); the trace hashes are pinned in
``tests/test_policy_value_nonmarkov_two_stage.py``.

The numerical layer: the paired Markov-law control (F02's three laws) and three
history-dependent laws; every atom read at its full-history definition; the
point-mass path is legal (M_1 contains every mixture); the affine check walks a full
basis of ``L²₀(P)`` (the M_1 tangent space; G2); and the raw derivative, before any
renaming, is read literally by ``RawAtomEvaluator`` and checked against the same
reference, so a renaming error cannot pass the ordinary lane.

The same terminal-reward restriction as F02 applies (``r_0 ≡ 0``, ``r_1 = R``): a
member of M_1 with a degenerate emission factor. On this observation (no intermediate
reward) M_1 is every law, which is also why the paper's exclusion of
reward-dependent histories (Remark 4, p. 10) does not bite here.

The proof lane reaches Lean through the semantic lift to the typed kind
``trajectory_policy_value`` (two stages, model ``nmdp``) and
``lean/proofs/NMDP2Value.lean``, under Kallus and Uehara's Assumptions 1 and 2.
"""
from __future__ import annotations

from fractions import Fraction

from ..harness.case import DslBundle, NumericPlan, SymbolicPlan, case
from ..references import F_rl as ref
from .F00_rl_common import (
    RawAtomEvaluator,
    full_tangent_basis,
    history_trajectory_laws,
    joint_order_for_horizon,
    markov_trajectory_laws,
    traj,
)

F = Fraction

#: AutoEIF's refolded atoms -> the paper's objects. Every identification is the
#: definition AutoEIF itself attaches, as an assumption string, to the identity that
#: introduced the name (quoted beside it); every one reads the full history.
NOTATION = {
    "R_star": ref.R,                                        # the realised terminal reward
    "rho_0(A0_star, S0_star)": ref.eta0,                    # "ρ_0(A0, S0) = π^e(A0 | S0) / π^b_0(A0 | S0)"
    "rho_1(A1_star, S0_star, A0_star, S1_star)": ref.eta1,  # "ρ_1(A1, S0, A0, S1) = π^e(A1 | S1) / π^b_1(A1 | S0, A0, S1)"
    "Q_1(S0_star, A0_star, S1_star, A1_star)": ref.q1,      # "Q_1(S0, A0, S1, A1) = E_P[R | S0, A0, S1, A1]"
    "V_1(S0_star, A0_star, S1_star)": ref.v1,               # "V_1(S0, A0, S1) = E_P[R · ρ_1 | S0, A0, S1]"
    "Q_0(S0_star, A0_star)": ref.q0,                        # "Q_0(S0, A0) = E_P[V_1(S0, A0, S1) | S0, A0]"
    "U(S0_star)": ref.v0,                                   # "U(S0) = E_P[ρ_0 · V_1(S0, A0, S1) | S0]"
    "psi": ref.Psi,                                         # "Ψ(P) = E_P[ρ_0 · ρ_1 · R]"
}

ALPHABET = [ref.Psi, ref.R, ref.eta0, ref.eta1, ref.q0, ref.q1, ref.v0, ref.v1]

#: The laws: F02's three Markov laws (the paired control: same seed, same draws) and
#: three history-dependent laws.
MARKOV_SEED = 20260918
HISTORY_SEED = 20261007


def laws():
    return (markov_trajectory_laws(2, n_laws=3, seed=MARKOV_SEED)
            + history_trajectory_laws(2, n_laws=3, seed=HISTORY_SEED))


def _build() -> DslBundle:
    from autoeif.mdp import mdp_dr_ope_model

    m = mdp_dr_ope_model(horizon=2, history="full")
    return DslBundle(estimand=m.estimand, identities=m.identities())


def _symbolic() -> SymbolicPlan:
    return SymbolicPlan(
        reference=ref.H2_NMDP,
        notation_map=NOTATION,
        alphabet=ALPHABET,
        reference_centered=ref.CENTERED,
    )


def _numeric() -> NumericPlan:
    order = joint_order_for_horizon(2)

    def psi(law):
        """ρ^{π^e} = E[v_0(s_0)], from the paper's full-history definitions."""
        return traj(law, 2).rho

    def phi_ref(law, o):
        """JMLR Thm. 1, Eq. (1) at T = 1 with r_0 ≡ 0, r_1 = R."""
        t = traj(law, 2)
        return (-t.rho + t.v_t(o, 0)
                + t.eta(o, 0) * (t.v_t(o, 1) - t.q_t(o, 0))
                + t.lam(o, 1) * (F(o["R"]) - t.q_t(o, 1)))

    def atom_values(law, obs, atoms):
        """Each refolded atom at its full-history definition, from the exact oracle."""
        t = traj(law, 2)
        return {
            "R_star": F(obs["R"]),
            "rho_0(A0_star, S0_star)": t.eta(obs, 0),
            "rho_1(A1_star, S0_star, A0_star, S1_star)": t.eta(obs, 1),
            "Q_1(S0_star, A0_star, S1_star, A1_star)": t.q_t(obs, 1),
            "V_1(S0_star, A0_star, S1_star)": t.v_t(obs, 1),
            "Q_0(S0_star, A0_star)": t.q_t(obs, 0),
            "U(S0_star)": t.v_t(obs, 0),
            "psi": t.rho,
        }

    def raw_atom_values(law, obs, atoms):
        """The derivative BEFORE refolding, read literally."""
        return RawAtomEvaluator(law, obs, order).mapping(atoms)

    return NumericPlan(
        laws=laws(), psi=psi, phi_ref=phi_ref, atom_values=atom_values,
        # M_1 is the nonparametric model over the whole trajectory: its tangent
        # space is all of L²₀(P), walked here along a full basis; and every
        # point-mass mixture is a legal submodel -- unlike in F02.
        tangent_scores=full_tangent_basis,
        point_mass_path_legal=True,
        raw_atom_values=raw_atom_values,
    )


CASE = case(
    benchmark_id="F05_finite_h2_nmdp",
    surface="mdp",
    build=_build,
    symbolic_factory=_symbolic,
    numeric_factory=_numeric,
)
