"""F02 — finite-horizon **Markov** MDP, H = 2, against JMLR Theorem 3.

What AutoEIF is asked: ``mdp_dr_ope_model(horizon=2)`` (``history="markov"``, the
default), then ``autoeif.derive(model.estimand, identities=model.identities())`` --
F02's OWN builder, model and rule set. The model is Kallus and
Uehara's Markov decision process M2 (JMLR p. 3), and the builder DECLARES it on the
estimand, with the stage record its factorisation
``p(s_0) π^b_0(a_0 | s_0) p(s_1 | s_0, a_0) π^b_1(a_1 | s_1) p(R | s_1, a_1)`` is
generated from. The derivation is the one F05 has (one lowered target, one compiled
derivative: Theorem 1's function); the rule set is the stage-generic refold plus M2's
almost-sure identities (the Markov readings ``ρ_1(a_1, s_1)``, ``Q_1(s_1, a_1)``,
``V_1(s_1)``); and ``derive`` then PROJECTS the result onto the tangent space the
factorisation compiler derives from M2's factorisation, replacing the cumulative
ratio ``λ_1 = ρ_0 ρ_1`` by the Markov ratio ``μ_1 = E[λ_1 | s_1, a_1]`` (Table 4,
p. 36) -- a projection with proof obligations, never a rewrite. The output

    R_star·μ_1(S1*, A1*) − psi − Q_0(S0*, A0*)·ρ_0 − Q_1(S1*, A1*)·μ_1(S1*, A1*)
        + U(S0*) + V_1(S1*)·ρ_0

is JMLR Theorem 3, Eq. (3), at ``T = 1`` after renaming.

Without the projection the row would return the Markov-NAMED Theorem 1 function
(``ρ_0ρ_1`` as the stage-1 weight): an influence function of M2 but not its
efficient one (level E, ``(λ_1 − μ_1)(R − q_1)`` off). The paired
control is F05 (Theorem 1, the non-Markov model M1, ``history="full"``), which shares
the compiled derivative and is never projected.

The numerical layer runs on Markov laws only (the model's own laws), checks the
derivative's representation along a full BASIS of ``T_M2`` (13 directions; G2),
not one direction per block, and declares the point-mass path illegal (a point
mass leaves M2).

Terminal-vs-per-step rewards
----------------------------
The paper's estimand is ``ρ^{π^e} = E_{π^e}[Σ_{t=0}^{T} r_t]``; AutoEIF's
finite-horizon surface carries a single undiscounted terminal ``R`` and no
per-step reward at all. The comparison is therefore restricted to the submodel
``r_0 ≡ 0, r_1 = R``, which is a legitimate member of M_1 and M_2 and leaves
the EIF's algebraic shape untouched. It is a restriction, not a coincidence,
and it is recorded in the reference LaTeX, in the manifest ``notes`` and here.
AutoEIF cannot state the per-step-reward estimand, so nothing in this corpus
tests it.
"""
from __future__ import annotations

from fractions import Fraction

from ..harness.case import DslBundle, NumericPlan, SymbolicPlan, case
from ..references import F_rl as ref
from .F00_rl_common import markov_tangent_basis, markov_trajectory_laws, traj

F = Fraction

#: AutoEIF's refolded atoms -> the paper's objects. Every identification is
#: licensed by the ``assumptions`` string AutoEIF itself attaches to the
#: identity (or the projection) that introduced the name, quoted beside it.
NOTATION = {
    "R_star": ref.R,                              # the realised terminal reward
    "rho_0(A0_star, S0_star)": ref.eta0,          # "ρ_0(A0, S0) = π^e(A0 | S0) / π^b_0(A0 | S0)"
    "mu_1(S1_star, A1_star)": ref.mu1,            # "mu_1(S1, A1) = E_P[ρ_0 · ρ_1 | S1, A1]" (Table 4)
    "Q_1(S1_star, A1_star)": ref.q1,              # "M2: Q_1(S0, A0, S1, A1) = E_P[R | S0, A0, S1, A1] = Q_1(S1, A1)"
    "V_1(S1_star)": ref.v1,                       # "M2: V_1(S0, A0, S1) = E_{π^e}[Q_1 | S0, A0, S1] = V_1(S1)"
    "Q_0(S0_star, A0_star)": ref.q0,              # "Q_0(S0, A0) = E_P[V_1(S0, A0, S1) | S0, A0]"
    "U(S0_star)": ref.v0,                         # "U(S0) = E_P[ρ_0 · V_1(S0, A0, S1) | S0]"
    "psi": ref.Psi,                               # "Ψ(P) = E_P[ρ_0 · ρ_1 · R]"
}

ALPHABET = [ref.Psi, ref.R, ref.eta0, ref.eta1, ref.q0, ref.q1, ref.v0,
            ref.v1, ref.mu1]


def build_h2() -> DslBundle:
    """The H = 2 Markov model M2 and its full public identity bundle (F02's own;
    F05 has its own full-history one)."""
    from autoeif.mdp import mdp_dr_ope_model

    m = mdp_dr_ope_model(horizon=2)
    return DslBundle(estimand=m.estimand, identities=m.identities())


def h2_numeric(phi_ref, *, seed: int = 20260918) -> NumericPlan:
    """F02's numeric plan: three Markov laws (the paired control F05 runs the same
    three, same seed, same draws, besides history-dependent laws of its own), every
    atom read at its Markov definition, and the derivative's representation checked
    along a full basis of ``T_M2``."""
    laws = markov_trajectory_laws(2, n_laws=3, seed=seed)

    def psi(law):
        """ρ^{π^e} = E[v_0(s_0)] under the paper's own definition.

        Computed with full-history q and v, so it remains the M_1 functional off
        the Markov manifold; at a Markov law it coincides with the M_2 one.
        """
        return traj(law, 2).rho

    def atom_values(law, obs, atoms):
        t = traj(law, 2)
        return {
            "R_star": F(obs["R"]),
            "rho_0(A0_star, S0_star)": t.eta(obs, 0),
            "mu_1(S1_star, A1_star)": t.mu_t(obs, 1),
            "Q_1(S1_star, A1_star)": t.q_t(obs, 1),
            "V_1(S1_star)": t.v_t(obs, 1),
            "Q_0(S0_star, A0_star)": t.q_t(obs, 0),
            "U(S0_star)": t.v_t(obs, 0),
            "psi": t.rho,
        }

    return NumericPlan(
        laws=laws, psi=psi, phi_ref=phi_ref, atom_values=atom_values,
        # A BASIS of the M_2 tangent space (G2): the affine tilts along it stay in
        # M_2. A point-mass mixture leaves the Markov model, so it is not a legal
        # path here.
        tangent_scores=lambda law: markov_tangent_basis(law, 2),
        point_mass_path_legal=False,
    )


def _symbolic() -> SymbolicPlan:
    return SymbolicPlan(
        reference=ref.H2_MDP,
        notation_map=NOTATION,
        alphabet=ALPHABET,
        reference_centered=ref.CENTERED,
    )


def _numeric() -> NumericPlan:
    def phi_ref(law, o):
        """JMLR Thm. 3, Eq. (3) at T = 1 with r_0 ≡ 0, r_1 = R."""
        t = traj(law, 2)
        return (-t.rho + t.v_t(o, 0)
                + t.eta(o, 0) * (t.v_t(o, 1) - t.q_t(o, 0))
                + t.mu_t(o, 1) * (F(o["R"]) - t.q_t(o, 1)))

    return h2_numeric(phi_ref)


CASE = case(
    benchmark_id="F02_finite_h2_mdp",
    surface="mdp",
    build=build_h2,
    symbolic_factory=_symbolic,
    numeric_factory=_numeric,
)
