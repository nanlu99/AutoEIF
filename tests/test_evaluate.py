"""Tests for ``EIFResult.evaluate``.

End-to-end coverage of the lambdify-then-apply convenience method:

- AIPW round-trip on a 5k-row simulated DGP recovers the truth within
  ±2·SE (sanity gate; uses a fixed seed for reproducibility).
- Caching: ``evaluate`` lambdifies once and reuses the callable.
- Error paths: missing DataFrame column / missing nuisance dict key.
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


# ---------------------------------------------------------------------------
# 1. Smoke test — AIPW round-trip on a closed-form DGP
# ---------------------------------------------------------------------------
def test_evaluate_aipw_round_trip_recovers_truth():
    """Simulate from LogisticAIPW, evaluate the derived EIF with oracle
    nuisances, and check that ``Ψ_plug + mean(EIF)`` lands within ±2·SE
    of the true ATE.

    The ±2·SE check is a sanity gate (~95% pass rate under the null);
    using a single fixed seed here for reproducibility.
    """
    sys.path.insert(
        0, os.path.join(os.path.dirname(__file__), "cases", "textbook")
    )
    from _dml_dgp import LogisticAIPW

    res = _build_aipw()

    dgp = LogisticAIPW()
    rng = np.random.default_rng(2026_04_28)
    n = 5_000
    s = dgp.sample(rng, n)
    # AIPW DSL uses RV "R" as the treatment indicator; the DGP exposes A.
    df = pd.DataFrame({"Y": s["Y"], "R": s["A"], "Z": s["Z"]})
    nuisances = {
        "pi": dgp.pi(s["Z"]),
        "mu1": dgp.mu1(s["Z"]),
        "fZ": np.ones(n),
    }
    psi_truth = dgp.psi
    eif = res.evaluate(df, nuisances=nuisances, psi_plug=psi_truth)

    assert isinstance(eif, np.ndarray)
    assert eif.shape == (n,)
    psi_one_step = psi_truth + float(eif.mean())
    se = float(eif.std(ddof=1) / np.sqrt(n))
    assert abs(psi_one_step - psi_truth) <= 2.0 * se, (
        f"AIPW round-trip failed: |psi_hat - psi_truth| = "
        f"{abs(psi_one_step - psi_truth):.6f} > 2·SE = {2 * se:.6f} "
        f"(psi_one_step={psi_one_step:.6f}, psi_truth={psi_truth:.6f})"
    )


# ---------------------------------------------------------------------------
# 2. Cache test — second call must NOT re-lambdify
# ---------------------------------------------------------------------------
def test_evaluate_caches_lambdified_callable(monkeypatch):
    """``evaluate`` must lambdify exactly once per EIFResult instance.

    Counts ``sp.lambdify`` invocations across two ``evaluate`` calls on
    the same result; the second call must be a cache hit.
    """
    res = _build_aipw()

    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame(
        {
            "Y": rng.standard_normal(n),
            "R": rng.integers(0, 2, size=n),
            "Z": rng.standard_normal(n),
        }
    )
    nuisances = {
        "pi": np.full(n, 0.5),
        "mu1": np.zeros(n),
        "fZ": np.ones(n),
    }

    import sympy as sp_mod

    counter = {"n": 0}
    real_lambdify = sp_mod.lambdify

    def counting_lambdify(*args, **kwargs):
        counter["n"] += 1
        return real_lambdify(*args, **kwargs)

    # Patch the symbol resolved inside autoeif.result so the call site
    # (which does ``import sympy as sp; sp.lambdify``) hits our counter.
    import autoeif.result as result_mod

    monkeypatch.setattr(result_mod.sp, "lambdify", counting_lambdify)

    # Force a fresh build by clearing any pre-existing cache.
    if hasattr(res, "_evaluate_cache"):
        del res._evaluate_cache

    out1 = res.evaluate(df, nuisances=nuisances, psi_plug=0.0)
    after_first = counter["n"]
    assert after_first == 1, f"first call must lambdify once, got {after_first}"

    out2 = res.evaluate(df, nuisances=nuisances, psi_plug=0.0)
    after_second = counter["n"]
    assert after_second == 1, (
        f"second call must reuse cache, got {after_second} total lambdify calls"
    )
    np.testing.assert_array_equal(out1, out2)


# ---------------------------------------------------------------------------
# 3. Missing-column error
# ---------------------------------------------------------------------------
def test_evaluate_raises_on_missing_dataframe_column():
    res = _build_aipw()
    rng = np.random.default_rng(0)
    n = 50
    # Drop "Z" — the EIF references Z_star.
    df = pd.DataFrame(
        {
            "Y": rng.standard_normal(n),
            "R": rng.integers(0, 2, size=n),
        }
    )
    nuisances = {
        "pi": np.full(n, 0.5),
        "mu1": np.zeros(n),
        "fZ": np.ones(n),
    }
    with pytest.raises(KeyError) as exc:
        res.evaluate(df, nuisances=nuisances, psi_plug=0.0)
    assert "Z" in str(exc.value)


# ---------------------------------------------------------------------------
# 4. Missing-nuisance error
# ---------------------------------------------------------------------------
def test_evaluate_raises_on_missing_nuisance_key():
    res = _build_aipw()
    rng = np.random.default_rng(0)
    n = 50
    df = pd.DataFrame(
        {
            "Y": rng.standard_normal(n),
            "R": rng.integers(0, 2, size=n),
            "Z": rng.standard_normal(n),
        }
    )
    with pytest.raises(KeyError) as exc:
        res.evaluate(df, nuisances={}, psi_plug=0.0)
    msg = str(exc.value)
    # AIPW EIF needs pi, mu1; either name is sufficient evidence.
    assert "pi" in msg or "mu1" in msg
