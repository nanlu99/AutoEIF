"""End-to-end DML demo: derive the AIPW EIF symbolically and evaluate it.

The script needs no machine-learning library: synthetic data are drawn from a
closed-form generator and the nuisance values are constants (``pi=0.5``,
``mu=0``). It prints the derived EIF, the plug-in and one-step estimates, the
influence-function standard error and a 95% confidence interval.

Usage
-----
    python examples/python/aipw_dml.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import sympy as sp

import autoeif
from autoeif import RV, E, Prob, Nuisance, Estimand
from autoeif.symbols import reset_registry


def derive_aipw():
    """Build the canonical AIPW estimand and derive its EIFResult."""
    reset_registry()
    Y = RV("Y", continuous=True)
    R = RV("R", continuous=False)
    Z = RV("Z", continuous=True)
    Yv, Rv, Zv = Y.symbol(), R.symbol(), Z.symbol()

    mu = Nuisance("mu1", E(Y | (sp.Eq(Rv, 1), Zv)))
    pi = Nuisance("pi", Prob(sp.Eq(Rv, 1), given=(Zv,)))
    fz = Nuisance("fZ", ("marginal", (Z,)))
    psi = Estimand(E(E(Y | (sp.Eq(Rv, 1), Zv)), over=(Z,)))

    return autoeif.derive(psi, nuisances=[mu, pi, fz])


def synthetic_data(n: int = 5_000, seed: int = 42) -> pd.DataFrame:
    """Outcome MAR data: Z ~ N(0,1); R ~ Bern(0.5); Y ~ N(0,1) (so μ_1 = 0)."""
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal(n)
    R = rng.integers(0, 2, size=n)
    Y = rng.standard_normal(n)
    return pd.DataFrame({"Y": Y, "R": R, "Z": Z})


def main() -> None:
    res = derive_aipw()
    print("Derived EIF (LaTeX):\n" + "-" * 60)
    print(res.to_latex())
    print("-" * 60)

    df = synthetic_data()
    n = len(df)
    nuisances = {
        "pi": np.full(n, 0.5),
        "mu1": np.zeros(n),
        "fZ": np.full(n, 1.0),  # arbitrary; cancels in AIPW
    }

    # Plug-in estimate of Ψ = E[ E[Y | R=1, Z] ].
    R = df["R"].to_numpy()
    Y = df["Y"].to_numpy()
    psi_plug = float(np.mean(Y[R == 1])) if (R == 1).any() else 0.0

    # One-call evaluator: lambdify + apply on the DataFrame (no ``exec()``).
    eif = res.evaluate(df, nuisances=nuisances, psi_plug=psi_plug)

    psi_one_step = psi_plug + float(np.mean(eif))
    se = float(np.std(eif, ddof=1) / np.sqrt(n))

    print(f"\nPlug-in   Ψ̂_plug = {psi_plug:+.6f}")
    print(f"One-step  Ψ̂_dml  = {psi_one_step:+.6f}")
    print(f"Influence-function SE = {se:.6f}")
    ci_lo = psi_one_step - 1.96 * se
    ci_hi = psi_one_step + 1.96 * se
    print(f"95% CI: [{ci_lo:+.6f}, {ci_hi:+.6f}]")


if __name__ == "__main__":
    main()
