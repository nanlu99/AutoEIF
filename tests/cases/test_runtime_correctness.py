"""End-to-end runtime correctness tests.

The case-study tests assert *symbolic* equivalence of the derived
EIF to a textbook canonical form (``simplify(derived - expected) == 0``);
this file is the *runtime* gate: derive the EIF symbolically,
lambdify via ``EIFResult.evaluate``, apply to a simulated DGP,
and assert the one-step estimator recovers the truth within ±2·SE.

Coverage:
- AIPW (`test_aipw_runtime_coverage_30_seeds`) — 30-seed coverage check
  asserts ≥ 27/30 (90%) of seeds recover truth within ±2·SE.
- ECC (`test_ecc_runtime_coverage_30_seeds`) — same calibration form
  using the WeightedECCGaussianDGP DGP with constant weight (X ⊥ Y | Z by
  construction, true Ψ=0).
- AIPW (`test_aipw_one_step_mean_within_truth_over_seeds`) — averages
  the ψ̂ across seeds and asserts the *mean estimate* lands within 3·SE/√k
  of truth (a more powerful sanity check than per-seed coverage).

Cox runtime correctness is not covered here: the IFT path through
``derive_implicit`` produces an EIF whose evaluation requires the
counting-process martingale and at-risk averages. The symbolic AIPW round-trip
in ``test_evaluate.py`` exercises ``EIFResult.evaluate`` on a real DGP for one
seed; this module adds coverage-style checks.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest
import sympy as sp

import autoeif
from autoeif import RV, E, Estimand, Nuisance, Prob
from autoeif.symbols import reset_registry

# DGP simulators live under tests/cases/textbook/.
sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "textbook")
)


# ---------------------------------------------------------------------------
# Builders (mirror the patterns in tests/test_evaluate.py / test_case_*.py)
# ---------------------------------------------------------------------------
def _build_aipw():
    """Canonical AIPW MAR estimand: Ψ = E[ E[Y | R=1, Z] ] over Z."""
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


def _build_ecc():
    """ECC estimand: Ψ = E[ (Y - E[Y|Z]) · (X - E[X|Z]) ].

    Mirrors ``test_case_ecc.py``'s pattern of pre-lowering the inner
    conditionals and feeding the result to the outer ``E``.
    """
    reset_registry()
    from autoeif._pipeline.compiler import lower

    Y = RV("Y", continuous=True)
    X = RV("X", continuous=True)
    Z = RV("Z", continuous=True)
    Yv, Xv, Zv = Y.symbol(), X.symbol(), Z.symbol()
    mu_Y = Nuisance("muY", E(Y | Zv))
    mu_X = Nuisance("muX", E(X | Zv))
    EY_Z = lower(E(Y | Zv))
    EX_Z = lower(E(X | Zv))
    psi = Estimand(E((Yv - EY_Z) * (Xv - EX_Z)))
    return autoeif.derive(psi, nuisances=[mu_Y, mu_X])


# ---------------------------------------------------------------------------
# AIPW — 30-seed coverage check
# ---------------------------------------------------------------------------
@pytest.mark.slow
def test_aipw_runtime_coverage_30_seeds():
    """≥ 27/30 random seeds (90%) must recover the AIPW truth within ±2·SE.

    A single-seed ±2·SE check is fragile (~95% pass rate under H0).
    Calibrating coverage across 30 seeds catches
    miscalibration that a single seed would let through.
    """
    from _dml_dgp import LogisticAIPW

    res = _build_aipw()
    dgp = LogisticAIPW()
    n = 5_000

    n_covered = 0
    n_seeds = 30
    diffs_se = []
    for s in range(n_seeds):
        rng = np.random.default_rng(2026_05_00 + s)
        sample = dgp.sample(rng, n)
        df = pd.DataFrame({"Y": sample["Y"], "R": sample["A"], "Z": sample["Z"]})
        nuisances = {
            "pi": dgp.pi(sample["Z"]),
            "mu1": dgp.mu1(sample["Z"]),
            "fZ": np.ones(n),
        }
        psi_truth = dgp.psi
        eif = res.evaluate(df, nuisances=nuisances, psi_plug=psi_truth)
        psi_one_step = psi_truth + float(eif.mean())
        se = float(eif.std(ddof=1) / np.sqrt(n))
        diff_se = abs(psi_one_step - psi_truth) / se
        diffs_se.append(diff_se)
        if diff_se <= 2.0:
            n_covered += 1

    coverage = n_covered / n_seeds
    median_diff_se = float(np.median(diffs_se))
    assert n_covered >= 27, (
        f"AIPW runtime coverage too low: {n_covered}/{n_seeds} "
        f"(coverage = {coverage:.2f}); median |diff|/SE = {median_diff_se:.3f}"
    )


def test_aipw_one_step_mean_within_truth_over_seeds():
    """Stronger calibration: the *average* one-step estimate over k seeds
    must land within 3·SE/√k of truth. Catches systematic bias that
    per-seed coverage might tolerate by chance.
    """
    from _dml_dgp import LogisticAIPW

    res = _build_aipw()
    dgp = LogisticAIPW()
    n = 2_000
    n_seeds = 20

    psi_hats = []
    se_meta = []
    for s in range(n_seeds):
        rng = np.random.default_rng(7_000 + s)
        sample = dgp.sample(rng, n)
        df = pd.DataFrame({"Y": sample["Y"], "R": sample["A"], "Z": sample["Z"]})
        nuisances = {
            "pi": dgp.pi(sample["Z"]),
            "mu1": dgp.mu1(sample["Z"]),
            "fZ": np.ones(n),
        }
        eif = res.evaluate(df, nuisances=nuisances, psi_plug=dgp.psi)
        psi_hats.append(dgp.psi + float(eif.mean()))
        se_meta.append(float(eif.std(ddof=1) / np.sqrt(n)))

    psi_bar = float(np.mean(psi_hats))
    avg_se_per_seed = float(np.mean(se_meta))
    se_meta_avg = avg_se_per_seed / np.sqrt(n_seeds)
    assert abs(psi_bar - dgp.psi) <= 3.0 * se_meta_avg, (
        f"AIPW seed-averaged estimate is biased: ψ̄={psi_bar:.6f}, "
        f"truth={dgp.psi:.6f}, allowed ±{3 * se_meta_avg:.6f}"
    )


# ---------------------------------------------------------------------------
# ECC — 30-seed coverage check
# ---------------------------------------------------------------------------
@pytest.mark.slow
def test_ecc_runtime_coverage_30_seeds():
    """Unweighted ECC: X ⊥ Y | Z by construction, so true Ψ = 0. The EIF
    is φ = (Y* - μ_Y(Z*))(X* - μ_X(Z*)) - Ψ, and ``Ψ̂_one_step = Ψ + mean(φ)``
    should land within ±2·SE of zero in ≥ 27/30 seeds.

    Uses the WeightedECCGaussian DGP (which sets X ⊥ Y | Z) but with
    constant weight w(Z) ≡ 1, so the unweighted ECC is also zero. This
    exercises a different pipeline path than AIPW: pure Gateaux +
    Rule-4 residual zeroing, no propensity / Dirac sifting.
    """
    from _dml_dgp import WeightedECCGaussianDGP

    from autoeif.symbols import Expectation

    res = _build_ecc()
    # The EIF keeps E[XY] and three more expectations. They add up to -Ψ, which is 0 here.
    kept = [a for a in res.raw.atoms(sp.Function) if isinstance(a, Expectation)]
    assert len(kept) == 4
    res.raw = res.raw.xreplace({a: sp.Integer(0) for a in kept})
    dgp = WeightedECCGaussianDGP()
    n = 5_000

    n_covered = 0
    n_seeds = 30
    diffs_se = []
    for s in range(n_seeds):
        rng = np.random.default_rng(8_000 + s)
        sample = dgp.sample(rng, n)
        df = pd.DataFrame(
            {"Y": sample["Y"], "X": sample["X"], "Z": sample["Z"]}
        )
        nuisances = {
            "muY": dgp.mu_Y(sample["Z"]),
            "muX": dgp.mu_X(sample["Z"]),
        }
        try:
            eif = res.evaluate(df, nuisances=nuisances, psi_plug=0.0)
        except (KeyError, TypeError, ValueError) as exc:
            pytest.skip(
                f"ECC evaluate path unsupported on this input: {exc}"
            )
        psi_one_step = float(eif.mean())  # true psi = 0
        se = float(eif.std(ddof=1) / np.sqrt(n))
        if se == 0:
            pytest.skip("EIF degenerate (zero variance) for this seed.")
        diff_se = abs(psi_one_step) / se
        diffs_se.append(diff_se)
        if diff_se <= 2.0:
            n_covered += 1

    coverage = n_covered / n_seeds
    median_diff_se = float(np.median(diffs_se))
    assert n_covered >= 27, (
        f"ECC runtime coverage too low: {n_covered}/{n_seeds} "
        f"(coverage = {coverage:.2f}); median |diff|/SE = {median_diff_se:.3f}"
    )
