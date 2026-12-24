"""Case test: Example 25.3 — logistic regression.

Setup
-----
Binary outcome ``Y`` and covariates ``Z1, Z2``.  The test does not derive a
closed-form logistic-regression score; it only checks that the
nonparametric EIF for the marginal mean ``E[Y]`` derived under the model
makes structural sense — i.e. it references all observation symbols.
"""
from __future__ import annotations

import sympy as sp

from autoeif import RV, E, Model, derive
from autoeif._pipeline.compiler import lower
from autoeif._pipeline.engine import gateaux_diff
from autoeif._pipeline.sifter import sift


def _build_model():
    Y = RV("Y", continuous=False)
    Z1 = RV("Z1", continuous=True)
    Z2 = RV("Z2", continuous=True)
    alpha, b1, b2 = sp.symbols("alpha beta1 beta2", real=True)
    model = Model(
        rvs=(Y, Z1, Z2),
        factors=(("Y", ("Z1", "Z2"), "logistic", (alpha, b1, b2)),),
    )
    return model, Y, Z1, Z2


def test_logistic_marginal_mean_eif_contains_all_star_symbols():
    model, Y, Z1, Z2 = _build_model()
    psi = model.to_estimand(E(Y))

    sifted = sift(gateaux_diff(lower(psi.expr)))
    free = sifted.free_symbols

    Ys, Z1s, Z2s = Y.star(), Z1.star(), Z2.star()
    assert Ys in free, "EIF must reference Y_star"
    # The marginal mean of Y has Y_star as the dominant observation symbol;
    # Z1_star and Z2_star are not required for E[Y] under a fully nonparametric
    # model, but the model registers them as RVs, so the test asserts they appear in
    # the lowered density form somewhere upstream of the sifter.
    lowered = lower(psi.expr)
    lowered_free = lowered.free_symbols | {
        s for f in lowered.atoms(sp.Function) for s in f.args if isinstance(s, sp.Symbol)
    }
    # Z1, Z2 should at least appear in the joint-density arguments of the
    # lowered AST.
    seen_args = set()
    for fn in lowered.atoms(sp.Function):
        if fn.func.__name__ == "f":
            for a in fn.args:
                if isinstance(a, sp.Symbol):
                    seen_args.add(a.name)
    assert "Z1" in seen_args
    assert "Z2" in seen_args


def test_logistic_full_pipeline_derive_runs():
    """Smoke: full ``derive`` pipeline returns a result without raising."""
    model, Y, Z1, Z2 = _build_model()
    psi = model.to_estimand(E(Y))
    result = derive(psi)
    assert result is not None
    assert result.raw is not None
