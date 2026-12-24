"""Tests for the inference helpers.

Covers:
- ``point_estimate`` returns ψ_plug + mean(EIF).
- ``confidence_interval`` produces an asymptotic-normal CI; for the
  null DGP the truth lies inside ≥ 88/100 simulations (loose 95%
  finite-sample lower bound).
- ``bootstrap_ci`` returns a CI; its center and width agree with the
  normal CI within tolerance for n=5000 AIPW.
- ``cross_fit`` with *oracle* nuisance models returns arrays equal to
  the analytic truth — proves the cross-fit plumbing routes data
  correctly.
- ``cross_fit`` with sklearn (skipped if not installed): smoke test
  recovers the AIPW one-step within ±3·SE on n=5000.
- ``EIFResult.confidence_interval`` convenience method delegates
  correctly.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest
import sympy as sp

import autoeif
from autoeif import (
    RV,
    E,
    Estimand,
    Nuisance,
    Prob,
    bootstrap_ci,
    confidence_interval,
    cross_fit,
    point_estimate,
)
from autoeif.symbols import reset_registry

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "cases", "textbook"))


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------
def _build_aipw():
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


def _aipw_data(seed: int, n: int):
    from _dml_dgp import LogisticAIPW
    dgp = LogisticAIPW()
    rng = np.random.default_rng(seed)
    s = dgp.sample(rng, n)
    df = pd.DataFrame({"Y": s["Y"], "R": s["A"], "Z": s["Z"]})
    nuisances = {
        "pi": dgp.pi(s["Z"]),
        "mu1": dgp.mu1(s["Z"]),
        "fZ": np.ones(n),
    }
    return df, nuisances, dgp


# ---------------------------------------------------------------------------
# 1. point_estimate
# ---------------------------------------------------------------------------
def test_point_estimate_matches_plus_mean_eif():
    res = _build_aipw()
    df, nuisances, dgp = _aipw_data(seed=42, n=2_000)
    psi_plug = dgp.psi
    psi_hat = point_estimate(res, df, nuisances, psi_plug)
    eif = res.evaluate(df, nuisances=nuisances, psi_plug=psi_plug)
    assert abs(psi_hat - (psi_plug + float(eif.mean()))) < 1e-12


# ---------------------------------------------------------------------------
# 2. confidence_interval — coverage at nominal 95% on null DGP
# ---------------------------------------------------------------------------
@pytest.mark.slow
def test_confidence_interval_coverage_aipw():
    """Run 100 simulated AIPW datasets; the 95% CI should contain the
    true ATE in ≥ 88 of them (loose lower bound on nominal-95% coverage
    to allow finite-sample slack)."""
    res = _build_aipw()
    n = 2_000
    n_sims = 100
    n_covered = 0
    for s in range(n_sims):
        df, nuisances, dgp = _aipw_data(seed=10_000 + s, n=n)
        psi_hat, lower, upper = confidence_interval(
            res, df, nuisances, psi_plug=dgp.psi, alpha=0.05
        )
        if lower <= dgp.psi <= upper:
            n_covered += 1
    coverage = n_covered / n_sims
    assert coverage >= 0.88, (
        f"95% CI empirical coverage {coverage:.2f} below 0.88 lower bound"
    )


def test_confidence_interval_basic_shape():
    """Smoke: psi_hat between lower and upper, width > 0."""
    res = _build_aipw()
    df, nuisances, dgp = _aipw_data(seed=99, n=1_000)
    psi_hat, lo, hi = confidence_interval(res, df, nuisances, psi_plug=dgp.psi)
    assert lo < psi_hat < hi
    assert (hi - lo) > 0


# ---------------------------------------------------------------------------
# 3. bootstrap_ci agrees with normal CI for moderate-n AIPW
# ---------------------------------------------------------------------------
def test_bootstrap_ci_matches_normal_for_large_n():
    res = _build_aipw()
    df, nuisances, dgp = _aipw_data(seed=2024, n=5_000)
    psi_n, lo_n, hi_n = confidence_interval(
        res, df, nuisances, psi_plug=dgp.psi, alpha=0.05
    )
    psi_b, lo_b, hi_b = bootstrap_ci(
        res, df, nuisances, psi_plug=dgp.psi, B=500, alpha=0.05, seed=7
    )
    # Centers must agree (they're both psi_plug + mean(eif) with no resampling
    # of the EIF inside the central computation).
    assert abs(psi_n - psi_b) < 1e-12
    # CI widths within 30% of each other.
    width_n = hi_n - lo_n
    width_b = hi_b - lo_b
    rel = abs(width_n - width_b) / width_n
    assert rel < 0.30, (
        f"bootstrap and normal CI widths differ by {rel:.2%}: "
        f"normal=[{lo_n:.5f},{hi_n:.5f}], boot=[{lo_b:.5f},{hi_b:.5f}]"
    )


# ---------------------------------------------------------------------------
# 4. cross_fit with oracle "models"
# ---------------------------------------------------------------------------
class _OracleConstantModel:
    """Returns a fixed array for any X — used to simulate a perfect oracle."""

    def __init__(self, fn):
        self._fn = fn

    def fit(self, X, y):
        return self

    def predict(self, X):
        # X is shape (n, n_features); for AIPW the feature is just Z.
        z = np.asarray(X)[:, 0]
        return self._fn(z)


def test_cross_fit_with_oracle_models_recovers_truth():
    res = _build_aipw()
    df, _, dgp = _aipw_data(seed=11, n=2_000)
    models = {
        "pi": (_OracleConstantModel(dgp.pi), {"X": ["Z"], "y": "Z"}),
        "mu1": (_OracleConstantModel(dgp.mu1), {"X": ["Z"], "y": "Y"}),
    }
    out = cross_fit(res, df, models, folds=5, seed=42)
    assert set(out.keys()) == {"pi", "mu1"}
    # Oracle predictions ignore training data; assert exact equality
    # against analytic nuisances.
    np.testing.assert_allclose(out["pi"], dgp.pi(np.asarray(df["Z"])))
    np.testing.assert_allclose(out["mu1"], dgp.mu1(np.asarray(df["Z"])))


# ---------------------------------------------------------------------------
# 5. cross_fit with sklearn (skipped if sklearn not installed)
# ---------------------------------------------------------------------------
def test_cross_fit_with_sklearn_smoke():
    sklearn = pytest.importorskip("sklearn")
    from sklearn.linear_model import LinearRegression, LogisticRegression
    res = _build_aipw()
    df, _, dgp = _aipw_data(seed=2026, n=5_000)
    models = {
        "pi": (LogisticRegression(), {"X": ["Z"], "y": "R"}),
        "mu1": (LinearRegression(), {"X": ["Z"], "y": "Y"}),
    }
    out = cross_fit(res, df, models, folds=5, seed=2026)
    # Fill nuisance arrays for evaluation: include the ones cross_fit
    # didn't produce (fZ is constant=1 in the DGP).
    nuisances = {**out, "fZ": np.ones(len(df))}
    # Filter to rows where treatment is observed (not strictly required —
    # the AIPW EIF handles untreated rows via the (1-R) branch — but
    # using the oracle psi_plug we just expect mean(EIF) ≈ 0 within ±3·SE.
    eif = res.evaluate(df, nuisances=nuisances, psi_plug=dgp.psi)
    psi_hat = dgp.psi + float(eif.mean())
    se = float(eif.std(ddof=1) / np.sqrt(len(df)))
    assert abs(psi_hat - dgp.psi) <= 3.0 * se, (
        f"sklearn cross-fitted AIPW one-step off truth: "
        f"|{psi_hat:.4f} - {dgp.psi:.4f}| = {abs(psi_hat - dgp.psi):.4f} > 3·SE = {3 * se:.4f}"
    )


# ---------------------------------------------------------------------------
# 6. EIFResult convenience methods
# ---------------------------------------------------------------------------
def test_eifresult_confidence_interval_method():
    res = _build_aipw()
    df, nuisances, dgp = _aipw_data(seed=55, n=1_000)
    psi_hat, lo, hi = res.confidence_interval(df, nuisances, dgp.psi)
    psi_hat2, lo2, hi2 = confidence_interval(res, df, nuisances, dgp.psi)
    assert (psi_hat, lo, hi) == (psi_hat2, lo2, hi2)


def test_eifresult_bootstrap_ci_method():
    res = _build_aipw()
    df, nuisances, dgp = _aipw_data(seed=56, n=500)
    out_a = res.bootstrap_ci(df, nuisances, dgp.psi, B=100, seed=11)
    out_b = bootstrap_ci(res, df, nuisances, dgp.psi, B=100, seed=11)
    assert out_a == out_b


def test_eifresult_cross_fit_method():
    res = _build_aipw()
    df, _, dgp = _aipw_data(seed=57, n=500)
    models = {
        "pi": (_OracleConstantModel(dgp.pi), {"X": ["Z"], "y": "Z"}),
        "mu1": (_OracleConstantModel(dgp.mu1), {"X": ["Z"], "y": "Y"}),
    }
    out = res.cross_fit(df, models, folds=5, seed=42)
    assert set(out.keys()) == {"pi", "mu1"}


# ---------------------------------------------------------------------------
# 7. z-critical lookup
# ---------------------------------------------------------------------------
def test_z_critical_table_values():
    from autoeif.inference import _z_critical
    assert abs(_z_critical(0.05) - 1.959963984540054) < 1e-12
    assert abs(_z_critical(0.10) - 1.6448536269514722) < 1e-12
    assert abs(_z_critical(0.01) - 2.5758293035489004) < 1e-12


# ---------------------------------------------------------------------------
# 8. cross_fit validates nuisance names against the result
# ---------------------------------------------------------------------------
def test_cross_fit_rejects_unknown_nuisance_name():
    res = _build_aipw()
    df, _, dgp = _aipw_data(seed=58, n=200)
    models = {
        "pi": (_OracleConstantModel(dgp.pi), {"X": ["Z"], "y": "R"}),
        "not_a_nuisance": (_OracleConstantModel(dgp.mu1), {"X": ["Z"], "y": "Y"}),
    }
    with pytest.raises(ValueError, match="not_a_nuisance is not a nuisance"):
        cross_fit(res, df, models, folds=2, seed=1)
    # ``result=None`` skips the check.
    out = cross_fit(None, df, models, folds=2, seed=1)
    assert set(out) == {"pi", "not_a_nuisance"}


# ---------------------------------------------------------------------------
# 9. classifier predictions: binary default, multiclass needs a level
# ---------------------------------------------------------------------------
class _FixedProbaClassifier:
    """Fixed class probabilities per row, with sklearn-style ``classes_``."""

    def __init__(self, classes, proba_row):
        self.classes_ = np.asarray(classes)
        self._row = np.asarray(proba_row, dtype=float)

    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        return np.tile(self._row, (len(X), 1))


def test_predict_binary_classifier_defaults_to_second_class():
    from autoeif.inference import _predict
    X = np.zeros((4, 1))
    clf = _FixedProbaClassifier([0, 1], [0.3, 0.7])
    np.testing.assert_allclose(_predict(clf, X), np.full(4, 0.7))
    np.testing.assert_allclose(_predict(clf, X, 0), np.full(4, 0.3))


def test_predict_multiclass_classifier_requires_level():
    from autoeif.inference import _predict
    X = np.zeros((5, 1))
    clf = _FixedProbaClassifier(["a", "b", "c"], [0.2, 0.5, 0.3])
    with pytest.raises(ValueError, match="'level'"):
        _predict(clf, X)
    out = _predict(clf, X, "c")
    assert out.shape == (5,)
    np.testing.assert_allclose(out, np.full(5, 0.3))
    with pytest.raises(ValueError, match="not one of the model's classes"):
        _predict(clf, X, "z")


def test_cross_fit_multiclass_level_gives_one_value_per_row():
    df = pd.DataFrame({"Z": np.arange(9.0), "A": [0, 1, 2] * 3})
    clf = _FixedProbaClassifier([0, 1, 2], [0.1, 0.6, 0.3])
    out = cross_fit(None, df, {"g": (clf, {"X": ["Z"], "y": "A", "level": 2})},
                    folds=3, seed=0)
    assert out["g"].shape == (9,)
    np.testing.assert_allclose(out["g"], np.full(9, 0.3))
    with pytest.raises(ValueError, match="'level'"):
        cross_fit(None, df, {"g": (clf, {"X": ["Z"], "y": "A"})}, folds=3, seed=0)
