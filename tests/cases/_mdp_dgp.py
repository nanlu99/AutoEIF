"""Synthetic DGP for the finite-horizon (H=2) MDP DR-OPE add-on.

Synthetic trajectories and closed-form nuisances. Used by ``tests/cases/test_case_mdp_dr_ope_runtime.py``.

DGP
---
* ``S_0 ~ N(0, 1)``
* ``A_0 | S_0 ~ Bern(σ(0.5 · S_0))``                  (behavior policy)
* ``S_1 = S_0 + A_0 + η,  η ~ N(0, 1)``
* ``A_1 | S_1 ~ Bern(σ(0.5 · S_1))``
* ``R = S_1 + 2 · A_1 + ε,  ε ~ N(0, 1)``

Evaluation policy: ``π^e(1 | s) = σ(s)``.

Closed-form nuisances
---------------------
* ``Q(s_1, a_1) = s_1 + 2 a_1``
* ``V(s_1) = s_1 + 2 σ(s_1)``
* ``E[V(S_1) | S_0, A_0] = S_0 + A_0 + 2 E_η[σ(S_0 + A_0 + η)]``
* ``U(s_0) = Σ_{a_0 ∈ {0,1}} π^e(a_0 | s_0) E_η[V(s_0 + a_0 + η)]``
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _trapezoid(f: np.ndarray, x: np.ndarray) -> np.ndarray:
    """The trapezoid rule along the last axis (``np.trapezoid`` needs numpy ≥ 2)."""
    return ((f[..., 1:] + f[..., :-1]) * np.diff(x) / 2.0).sum(axis=-1)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


@dataclass
class MDPDRDGP:
    """Closed-form synthetic DGP for the H=2 MDP DR-OPE coverage test."""

    n: int = 5_000
    seed: int = 7

    # Monte-Carlo budget for the analytic E_η[σ(c + η)] integration.
    n_eta: int = 4_000
    eta_seed: int = 1

    # ------------------------------------------------------------------
    # Policy
    # ------------------------------------------------------------------
    @staticmethod
    def pi_e_prob(action: np.ndarray, state: np.ndarray) -> np.ndarray:
        """Evaluation policy ``π^e(action | state) = σ(state)`` for ``action=1``."""
        p1 = _sigmoid(state)
        return np.where(action == 1, p1, 1.0 - p1)

    # ------------------------------------------------------------------
    # Trajectories
    # ------------------------------------------------------------------
    def sample(self, rng: np.random.Generator | None = None) -> dict:
        if rng is None:
            rng = np.random.default_rng(self.seed)

        S0 = rng.standard_normal(self.n)
        pi_b0 = _sigmoid(0.5 * S0)
        A0 = (rng.uniform(size=self.n) < pi_b0).astype(int)

        eta = rng.standard_normal(self.n)
        S1 = S0 + A0 + eta

        pi_b1 = _sigmoid(0.5 * S1)
        A1 = (rng.uniform(size=self.n) < pi_b1).astype(int)

        eps = rng.standard_normal(self.n)
        R = S1 + 2.0 * A1 + eps

        return {
            "S0": S0, "A0": A0, "S1": S1, "A1": A1, "R": R,
            "pi_b_0": np.where(A0 == 1, pi_b0, 1.0 - pi_b0),
            "pi_b_1": np.where(A1 == 1, pi_b1, 1.0 - pi_b1),
        }

    # ------------------------------------------------------------------
    # Closed-form nuisances
    # ------------------------------------------------------------------
    def _E_sigmoid_shifted(self, c: np.ndarray) -> np.ndarray:
        """``E_η[σ(c + η)]`` via fixed-seed Monte Carlo."""
        rng = np.random.default_rng(self.eta_seed)
        eta = rng.standard_normal(self.n_eta)
        return _sigmoid(c[:, None] + eta[None, :]).mean(axis=1)

    @staticmethod
    def Q(S1: np.ndarray, A1: np.ndarray) -> np.ndarray:
        return S1 + 2.0 * A1

    @staticmethod
    def V(S1: np.ndarray) -> np.ndarray:
        return S1 + 2.0 * _sigmoid(S1)

    def EV_S0A0(self, S0: np.ndarray, A0: np.ndarray) -> np.ndarray:
        return S0 + A0 + 2.0 * self._E_sigmoid_shifted(S0 + A0)

    def mu_1(self, S1: np.ndarray, A1: np.ndarray, n_grid: int = 2001) -> np.ndarray:
        """``μ_1(s_1, a_1) = E[ρ_0 ρ_1 | S_1 = s_1, A_1 = a_1] = ρ_1(a_1, s_1) · E[ρ_0 |
        S_1 = s_1]`` (Kallus and Uehara, Table 4 and Eq. (5); ``A_1 ⟂ (S_0, A_0) | S_1``
        in this Markov DGP), with ``E[ρ_0 | s_1] = Σ_{a_0} ∫ π^e(a_0 | s_0) φ(s_0)
        φ(s_1 − s_0 − a_0) ds_0 / Σ_{a_0} ∫ π^b(a_0 | s_0) φ(s_0) φ(s_1 − s_0 − a_0) ds_0``
        by the trapezoid rule on a fixed grid."""
        grid = np.linspace(-8.0, 8.0, n_grid)
        phi = np.exp(-0.5 * grid ** 2)
        num = np.zeros_like(S1, dtype=float)
        den = np.zeros_like(S1, dtype=float)
        for a0 in (0, 1):
            pe = self.pi_e_prob(np.full_like(grid, a0), grid)
            pb1 = _sigmoid(0.5 * grid)
            pb = pb1 if a0 == 1 else 1.0 - pb1
            kern = np.exp(-0.5 * (S1[:, None] - grid[None, :] - a0) ** 2) * phi[None, :]
            num += _trapezoid(kern * pe[None, :], grid)
            den += _trapezoid(kern * pb[None, :], grid)
        pb1_obs = _sigmoid(0.5 * S1)
        rho_1 = self.pi_e_prob(A1, S1) / np.where(A1 == 1, pb1_obs, 1.0 - pb1_obs)
        return rho_1 * num / den

    def U(self, S0: np.ndarray) -> np.ndarray:
        EV_a0_eq_0 = S0 + 0.0 + 2.0 * self._E_sigmoid_shifted(S0 + 0.0)
        EV_a0_eq_1 = S0 + 1.0 + 2.0 * self._E_sigmoid_shifted(S0 + 1.0)
        return (
            self.pi_e_prob(0, S0) * EV_a0_eq_0
            + self.pi_e_prob(1, S0) * EV_a0_eq_1
        )

    # ------------------------------------------------------------------
    # Ground-truth Ψ via Monte-Carlo over S_0 ~ N(0, 1)
    # ------------------------------------------------------------------
    def truth_psi(
        self, n_grid: int = 200_000, batch: int = 4_000, seed: int = 99,
    ) -> float:
        """Ψ = E_{π^e}[R] = E[U(S_0)] under S_0 ~ N(0, 1)."""
        rng = np.random.default_rng(seed)
        psi_acc = 0.0
        n_done = 0
        while n_done < n_grid:
            b = min(batch, n_grid - n_done)
            S0_b = rng.standard_normal(b)
            psi_acc += self.U(S0_b).sum()
            n_done += b
        return psi_acc / n_done


if __name__ == "__main__":
    # Smoke check: boxed-form EIF mean ≈ truth on n = 20_000.
    dgp = MDPDRDGP(n=20_000)
    psi_truth = dgp.truth_psi()

    sample = dgp.sample(np.random.default_rng(7))
    rho_0 = dgp.pi_e_prob(sample["A0"], sample["S0"]) / sample["pi_b_0"]
    rho_1 = dgp.pi_e_prob(sample["A1"], sample["S1"]) / sample["pi_b_1"]
    Q = dgp.Q(sample["S1"], sample["A1"])
    V = dgp.V(sample["S1"])
    EV = dgp.EV_S0A0(sample["S0"], sample["A0"])
    U = dgp.U(sample["S0"])

    psi_plug = float(U.mean())
    phi = (
        U
        + rho_0 * (V - EV)
        + rho_0 * rho_1 * (sample["R"] - Q)
        - psi_plug
    )
    psi_dr = psi_plug + float(phi.mean())
    print(f"psi_plug = {psi_plug:+.4f}")
    print(f"psi_dr   = {psi_dr:+.4f}")
    print(f"truth    = {psi_truth:+.4f}")
