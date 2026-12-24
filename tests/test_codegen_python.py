"""Tests for autoeif.codegen.to_python."""
import numpy as np
import pandas as pd
import pytest
import sympy as sp

import autoeif
from autoeif import RV, E, Estimand, Nuisance, Prob
from autoeif.codegen import to_python
from autoeif.symbols import reset_registry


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


def _substitute_psi(expr: sp.Expr) -> sp.Expr:
    """Map every leftover Integral node onto the user-supplied psi_plug symbol."""
    psi_plug = sp.Symbol("psi_plug", real=True)
    return expr.xreplace({it: psi_plug for it in expr.atoms(sp.Integral)})


def test_to_python_emits_compute_eif_function():
    res = _build_aipw()
    src = to_python(_substitute_psi(res.raw))
    assert "def compute_eif(df, nuisances, psi_plug):" in src
    # Top-level numpy import for the lambdified bare names.
    assert "import numpy as np" in src
    # Star symbols become DataFrame columns.
    assert "df['Y']" in src
    assert "df['R']" in src
    assert "df['Z']" in src
    # Nuisances actually used by the canonical AIPW form. f_Z is not a
    # top-level factor — it lives inside the centring integral, which the test
    # pre-substitutes with psi_plug.
    assert "nuisances['pi']" in src
    assert "nuisances['mu1']" in src


def test_to_python_raises_on_unresolved_integral():
    """The trivial estimand E[Y] with no nuisances leaves a residual ∫ Y f(Y) dY.

    to_python refuses to lambdify it and points the user at the workaround.
    """
    reset_registry()
    Y = RV("Y", continuous=True)
    res = autoeif.derive(Estimand(E(Y.symbol())))
    with pytest.raises(NotImplementedError) as exc:
        to_python(res.raw)
    assert "psi_plug" in str(exc.value)


def test_to_python_executes_aipw_bartlett_on_dgp():
    """Generated ``compute_eif`` produces a Bartlett-zero EIF on a closed-
    form AIPW DGP with correctly-specified nuisances.

    A comparison against a manually typed AIPW formula would be circular:
    both could share a sign error and still pass. The witness here is
    independent of the generator: the test samples from a logistic AIPW DGP, supplies the analytic
    ``(π_a, μ_a, ψ)``, run the generated EIF on the sample, and verify
    Bartlett (|E[φ]|<6·SE) + efficiency-bound saturation
    (|Var(φ)·Ĩ_analytic − 1| < 0.1) using ``assert_eif_witnesses``.
    """
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "cases", "textbook"))
    from _dml_dgp import LogisticAIPW
    from _witness import assert_eif_witnesses

    res = _build_aipw()
    src = to_python(_substitute_psi(res.raw))
    ns: dict = {}
    exec(src, ns)
    compute_eif = ns["compute_eif"]

    dgp = LogisticAIPW()
    rng = np.random.default_rng(2026_05_15)
    n = 16384
    s = dgp.sample(rng, n)
    # The AIPW estimand built in _build_aipw uses RV "R" as the
    # treatment indicator (binary). The DGP exposes A; map it through.
    df = pd.DataFrame({"Y": s["Y"], "R": s["A"], "Z": s["Z"]})
    pi_hat = dgp.pi(s["Z"])
    mu_hat = dgp.mu1(s["Z"])
    nuisances = {"pi": pi_hat, "mu1": mu_hat, "fZ": np.ones(n)}
    psi_plug = dgp.psi
    eif = compute_eif(df, nuisances, psi_plug)
    assert eif.shape == (n,)
    var_eff = dgp.var_eff_analytic(s)
    assert_eif_witnesses(
        derived=sp.Symbol("phi_codegen"),
        phi_values=eif,
        fisher_eff=1.0 / var_eff,
        var_eff_analytic=var_eff,
        msg="codegen AIPW Bartlett+efficiency",
    )


def test_to_python_kronecker_delta_vectorises():
    """KroneckerDelta(1, R_star) must lower to an array-friendly Piecewise."""
    R = sp.Symbol("R_star", real=True)
    Y = sp.Symbol("Y_star", real=True)
    expr = Y * sp.KroneckerDelta(1, R)
    src = to_python(expr)
    ns: dict = {}
    exec(src, ns)
    df = pd.DataFrame({"Y": np.array([10.0, 20.0, 30.0, 40.0]),
                       "R": np.array([0, 1, 1, 0])})
    out = ns["compute_eif"](df, {}, 0.0)
    np.testing.assert_array_equal(out, np.array([0.0, 20.0, 30.0, 0.0]))
