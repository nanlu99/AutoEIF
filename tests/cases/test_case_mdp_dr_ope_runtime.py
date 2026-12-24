"""30-seed numerical coverage test for the MDP DR-OPE add-on.

Lambdify the post-identity ``res.raw`` (for two stages, the Markov projection: Kallus and Uehara's Theorem 3,
the efficient influence function of their Markov model, verified symbolically in
``test_case_mdp_dr_ope_refold.py``) and evaluate it against the closed-form (and,
for ``μ_1``, quadrature) nuisances of ``MDPDRDGP``. Assert ≥27 of 30 seeds cover
``Ψ`` within ±2·SE.
"""
import numpy as np
import sympy as sp

from autoeif import derive
from autoeif.mdp import mdp_dr_ope_model
from autoeif.mdp._identities import (
    mdp_dr_ope_identities,
    mdp_dr_ope_textbook_form,
)
from cases._mdp_dgp import MDPDRDGP


def _build_eif_lambda(model):
    """Lambdify res.raw against star symbols + named-nuisance functions."""
    res = derive(
        model.estimand,
        identities=[
            *mdp_dr_ope_identities(model=model),
            *mdp_dr_ope_textbook_form(model=model),
        ],
    )

    S0s, A0s = model.S_list[0].star(), model.A_list[0].star()
    S1s, A1s = model.S_list[1].star(), model.A_list[1].star()
    Rs = model.R.star()
    Q_1, V_1, U_fn = sp.Function("Q_1"), sp.Function("V_1"), sp.Function("U")
    Q_0 = sp.Function("Q_0")
    rho_0, mu_1 = sp.Function("rho_0"), sp.Function("mu_1")
    psi = sp.Symbol("psi")

    # Bind opaque scalar inputs for each named-nuisance value at the
    # observed star coordinates. We replace each function-application
    # ``Q_1(S1*, A1*)`` etc. with a fresh dummy symbol; the user supplies
    # the corresponding NumPy array at evaluation time.
    Q_v = sp.Symbol("Q_v")
    V_v = sp.Symbol("V_v")
    U_v = sp.Symbol("U_v")
    EV_v = sp.Symbol("EV_v")
    rho0_v = sp.Symbol("rho0_v")
    mu1_v = sp.Symbol("mu1_v")

    expr = res.raw.xreplace(
        {
            Q_1(S1s, A1s): Q_v,
            V_1(S1s): V_v,
            U_fn(S0s): U_v,
            Q_0(S0s, A0s): EV_v,
            rho_0(A0s, S0s): rho0_v,
            mu_1(S1s, A1s): mu1_v,
        }
    )

    fn = sp.lambdify(
        (Rs, Q_v, V_v, U_v, EV_v, rho0_v, mu1_v, psi),
        expr,
        modules="numpy",
    )
    return fn


def test_mdp_dr_ope_runtime_coverage_30_seeds():
    m = mdp_dr_ope_model(horizon=2)
    eif_fn = _build_eif_lambda(m)

    dgp = MDPDRDGP(n=5_000)
    psi_truth = dgp.truth_psi()

    n_covered = 0
    n_seeds = 30
    for s in range(n_seeds):
        rng = np.random.default_rng(s)
        sample = dgp.sample(rng)
        rho0 = dgp.pi_e_prob(sample["A0"], sample["S0"]) / sample["pi_b_0"]
        mu1 = dgp.mu_1(sample["S1"], sample["A1"])
        Q = dgp.Q(sample["S1"], sample["A1"])
        V = dgp.V(sample["S1"])
        U = dgp.U(sample["S0"])
        EV = dgp.EV_S0A0(sample["S0"], sample["A0"])

        eif = eif_fn(sample["R"], Q, V, U, EV, rho0, mu1, psi_truth)
        psi_one = psi_truth + float(np.mean(eif))
        se = float(np.std(eif, ddof=1) / np.sqrt(len(eif)))
        if abs(psi_one - psi_truth) <= 2.0 * se:
            n_covered += 1

    assert n_covered >= 27, (
        f"coverage {n_covered}/30 below threshold (expected >= 27)"
    )
