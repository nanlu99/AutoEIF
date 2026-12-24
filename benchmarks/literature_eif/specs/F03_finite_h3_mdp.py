"""F03 — the three-stage **Markov** decision process (JMLR Theorem 3 at T = 2), the stage-generic registration.

What AutoEIF is asked: ``mdp_dr_ope_model(horizon=3)`` -- the Markov model M_2, the
default -- then ``autoeif.derive(model.estimand, identities=model.identities())``.
The reference is Kallus and Uehara's Theorem 3, Eq. (3), at ``T = 2``: the efficient
influence function in M_2, whose stage-1 and stage-2 weights are the MARGINAL ratios
``μ_1 = E[η_0 η_1 | s_1, a_1]`` and ``μ_2 = E[η_0 η_1 η_2 | s_2, a_2]``.

The joint density is laid out as ``(S0, A0, S1, A1, S2, A2, R)`` and the derivation
reads it positionally against the registration order, so the builder registers the
coordinates in trajectory order (refusing any other registry) and generates the
stage-generic full-history rules at ``t = 0, 1, 2``. The refold alone is JMLR Theorem 1 at
``T = 2`` -- the UNPROJECTED gradient, an influence function of M_2 but not its efficient
one (Remark 6, p. 11): it would give ``REFERENCE_MISMATCH`` by exactly ``(λ_1 − μ_1)(v_2 −
q_1) + (λ_2 − μ_2)(R − q_2)``, the projection gap.

The builder DECLARES M_2 at three stages as it does at two (F02): the
bundle is the stage-generic refold followed by M_2's almost-sure identities at every stage
``t ≥ 1`` (the Markov readings ``ρ_t(a_t, s_t)``, ``Q_t(s_t, a_t)``, ``V_t(s_t)``), and
``derive`` then PROJECTS the result onto the tangent space the factorisation compiler
derives from M_2's factorisation, stage by stage: every cumulative ratio ``λ_t =
ρ_0⋯ρ_t`` with ``t ≥ 1`` becomes ``μ_t = E[λ_t | s_t, a_t]`` (Table 4, p. 36) -- a
projection with proof obligations, never a rewrite. The output

    R_star·μ_2 − psi − Q_0·ρ_0 − Q_1·μ_1 − Q_2·μ_2 + U + V_1·ρ_0 + V_2·μ_1

(``μ_1(S1*, A1*)``, ``μ_2(S2*, A2*)``, ``Q_t(S_t*, A_t*)``, ``V_t(S_t*)``) is JMLR
Theorem 3, Eq. (3), at ``T = 2`` after renaming. The target, the expected label
(``DERIVE_AND_MATCH``) and the reference (``H3_MDP``) are fixed.

The notation map is valid only inside M_2: it reads the Markov names
(``Q_1(S1*, A1*)`` is ``q_1``) by their Markov definitions, which are the paper's
full-history objects only at a law of M_2. ``atom_values`` therefore refuses a law that is
not Markov (behaviour policy, transitions or reward reading the past), and ``_symbolic``
refuses an estimand that does not declare M_2.

Numerics: three Markov laws (F03's model),
every refolded atom read at its Markov definition by the exact oracle, and a full BASIS of
the Markov tangent space ``T_M2`` (19 model-preserving tilts per law; the point-mass path
leaves M_2 and is not used). The raw derivative is not read for this row: it is the
unprojected gradient (``derive`` without the bundle returns it with an ``[unverified]``
statement), whose Theorem 1 check is in ``tests/test_policy_value_three_stage.py``.

Terminal-vs-per-step reward: the same restriction as F02 (``r_0 = r_1 ≡ 0``,
``r_2 = R``), recorded in the reference LaTeX.
"""
from __future__ import annotations

from fractions import Fraction

from ..harness.case import DslBundle, NumericPlan, SymbolicPlan, case
from ..references import F_rl as ref
from .F00_rl_common import (
    PI_E,
    is_history_dependent,
    markov_tangent_basis,
    markov_trajectory_laws,
    traj,
)

F = Fraction

#: AutoEIF's projected, refolded atoms -> the paper's objects (Eq. (3)'s alphabet). Each
#: name is the definition AutoEIF attaches to the rule or the projection that introduced
#: it (quoted beside it). The Markov readings are the paper's objects only inside M_2
#:: the map is used at Markov laws only (``atom_values`` refuses
#: any other law).
NOTATION = {
    "R_star": ref.R,                              # the realised terminal reward
    "rho_0(A0_star, S0_star)": ref.eta0,          # "ρ_0(A0, S0) = π^e(A0 | S0) / π^b_0(A0 | S0)"
    "mu_1(S1_star, A1_star)": ref.mu1,            # "mu_1(S1, A1) = E_P[ρ_0 · ρ_1 | S1, A1]" (Table 4)
    "mu_2(S2_star, A2_star)": ref.mu2,            # "mu_2(S2, A2) = E_P[ρ_0 · ρ_1 · ρ_2 | S2, A2]"
    "Q_2(S2_star, A2_star)": ref.q2,              # "M2: Q_2(S0, A0, S1, A1, S2, A2) = E_P[R | …] = Q_2(S2, A2)"
    "V_2(S2_star)": ref.v2,                       # "M2: V_2(S0, A0, S1, A1, S2) = E_{π^e}[Q_2 | …] = V_2(S2)"
    "Q_1(S1_star, A1_star)": ref.q1,              # "M2: Q_1(S0, A0, S1, A1) = E_P[V_2 | …] = Q_1(S1, A1)"
    "V_1(S1_star)": ref.v1,                       # "M2: V_1(S0, A0, S1) = E_{π^e}[Q_1 | …] = V_1(S1)"
    "Q_0(S0_star, A0_star)": ref.q0,              # "Q_0(S0, A0) = E_P[V_1(S0, A0, S1) | S0, A0]"
    "U(S0_star)": ref.v0,                         # "U(S0) = E_P[ρ_0 · V_1(S0, A0, S1) | S0]"
    "psi": ref.Psi,                               # "Ψ(P) = E_P[ρ_0 · ρ_1 · ρ_2 · R]"
}

ALPHABET = [ref.Psi, ref.R, ref.eta0, ref.eta1, ref.eta2, ref.q0, ref.q1, ref.q2,
            ref.v0, ref.v1, ref.v2, ref.mu1, ref.mu2]

#: The laws: three Markov laws (F03's model M_2).
MARKOV_SEED = 20260918


def laws():
    return markov_trajectory_laws(3, n_laws=3, seed=MARKOV_SEED, rewards=(0, 1))


def _build() -> DslBundle:
    from autoeif.mdp import mdp_dr_ope_model

    m = mdp_dr_ope_model(horizon=3)
    return DslBundle(estimand=m.estimand, identities=m.identities())


def _symbolic() -> SymbolicPlan:
    # The map names the Markov readings; it is valid only for an estimand that declares
    # Kallus and Uehara's Markov model M_2.
    model = getattr(_build().estimand, "statistical_model", "")
    if model != "M2":
        raise ValueError(f"F03's notation map reads the Markov model M_2's names; the "
                         f"estimand declares {model or 'no model'}")
    return SymbolicPlan(
        reference=ref.H3_MDP,
        notation_map=NOTATION,
        alphabet=ALPHABET,
        reference_centered=ref.CENTERED,
    )


def _markov_values(law):
    """Eq. (3)'s objects by their MARKOV definitions (JMLR p. 10, at T = 2, terminal
    reward): ``q_2(s, a) = E[R | s_2, a_2]``, ``v_t(s) = Σ_a π^e(a | s) q_t(s, a)``,
    ``q_t(s, a) = E[v_{t+1}(s_{t+1}) | s_t, a_t]`` -- conditioning on the current state
    and action only. Refuses a law outside M_2, where these are not the paper's
    full-history objects and the notation map does not apply."""
    bad = [k for k, v in is_history_dependent(law, 3).items() if v]
    if bad:
        raise ValueError(f"law {getattr(law, 'name', law)!r} is outside the Markov model "
                         f"M_2 ({', '.join(bad)} read the past): F03's notation map, which "
                         f"reads the Markov names, is valid only inside M_2")
    t = traj(law, 3)
    q2 = t._cond_mean(["S2", "A2"], lambda o: o["R"])

    def value(q):
        out = {}
        for (s, a), val in q.items():
            out[s] = out.get(s, F(0)) + PI_E(a, s) * val
        return out

    v2 = value(q2)
    q1 = t._cond_mean(["S1", "A1"], lambda o: v2[o["S2"]])
    v1 = value(q1)
    q0 = t._cond_mean(["S0", "A0"], lambda o: v1[o["S1"]])
    v0 = value(q0)
    return {"q2": q2, "v2": v2, "q1": q1, "v1": v1, "q0": q0, "v0": v0}


def _numeric() -> NumericPlan:
    def psi(law):
        """ρ^{π^e} = E[v_0(s_0)], from the paper's full-history definitions."""
        return traj(law, 3).rho

    def phi_ref(law, o):
        """JMLR Thm. 3, Eq. (3) at T = 2 with r_0 = r_1 ≡ 0, r_2 = R (full-history
        objects; at a law of M_2 they are the Markov ones)."""
        t = traj(law, 3)
        return (-t.rho + t.v_t(o, 0)
                + t.eta(o, 0) * (t.v_t(o, 1) - t.q_t(o, 0))
                + t.mu_t(o, 1) * (t.v_t(o, 2) - t.q_t(o, 1))
                + t.mu_t(o, 2) * (F(o["R"]) - t.q_t(o, 2)))

    def atom_values(law, obs, atoms):
        """Each refolded atom at its Markov definition (valid inside M_2 only)."""
        t = traj(law, 3)
        m = _markov_values(law)
        s0, a0, s1, a1, s2, a2 = (obs[c] for c in ("S0", "A0", "S1", "A1", "S2", "A2"))
        return {
            "R_star": F(obs["R"]),
            "rho_0(A0_star, S0_star)": t.eta(obs, 0),
            "mu_1(S1_star, A1_star)": t.mu_t(obs, 1),
            "mu_2(S2_star, A2_star)": t.mu_t(obs, 2),
            "Q_2(S2_star, A2_star)": m["q2"][(s2, a2)],
            "V_2(S2_star)": m["v2"][s2],
            "Q_1(S1_star, A1_star)": m["q1"][(s1, a1)],
            "V_1(S1_star)": m["v1"][s1],
            "Q_0(S0_star, A0_star)": m["q0"][(s0, a0)],
            "U(S0_star)": m["v0"][s0],
            "psi": t.rho,
        }

    return NumericPlan(
        laws=laws(), psi=psi, phi_ref=phi_ref, atom_values=atom_values,
        # A basis of M_2's tangent space (every block, every parent value); a
        # point-mass mixture leaves M_2, so it is not a legal path here.
        tangent_scores=lambda law: markov_tangent_basis(law, 3),
        point_mass_path_legal=False,
    )


CASE = case(
    benchmark_id="F03_finite_h3_mdp",
    surface="mdp",
    build=_build,
    symbolic_factory=_symbolic,
    numeric_factory=_numeric,
)
