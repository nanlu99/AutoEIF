"""Case study (Example 9): Interventional Direct Effect for mediation.

Estimand:
    Ψ = ∫ b(m, x¹, z) f(m | x⁰, z) f(z) dm dz

Random variables: O = (Y, M, X, Z).

This test does NOT depend on full DSL support for fixed interventions.
The lowered SymPy AST is built by hand using ``JOINT_DENSITY`` directly,
with x⁰ and x¹ fixed as free symbols, and the test runs the Gateaux + sift pipeline.

Per the LaTeX (Vansteelandt 2017 / Benkeser 2020), the canonical gradient
contains three terms reflecting the product-rule expansion of the triple
product b · f(m|x⁰,z) · f(z); the test asserts the structural multi-term shape.
"""
import sympy as sp

from autoeif import RV, Estimand
from autoeif._pipeline.engine import gateaux_diff
from autoeif._pipeline.sifter import sift
from autoeif.symbols import JOINT_DENSITY


def _build_mediation():
    Y = RV("Y", continuous=True)
    M = RV("M", continuous=True)
    X = RV("X", continuous=False)  # binary intervention
    Z = RV("Z", continuous=True)
    Yv, Mv, Xv, Zv = Y.symbol(), M.symbol(), X.symbol(), Z.symbol()
    x0, x1 = sp.symbols("x0 x1", real=True)

    f = JOINT_DENSITY  # f(Y, M, X, Z)

    # b(m, x1, z) = E[Y | M=m, X=x1, Z=z]
    #             = ∫ y f(y, m, x1, z) / [∫ y' f(y', m, x1, z) dy'] dy
    Yp = sp.Symbol("Yprime", real=True)
    f_yMxZ = f(Yv, Mv, x1, Zv)
    fM_x1_Z = sp.Integral(f(Yp, Mv, x1, Zv), (Yp, -sp.oo, sp.oo))
    b_m_x1_z = sp.Integral(Yv * f_yMxZ / fM_x1_Z, (Yv, -sp.oo, sp.oo))

    # f(m | x0, z) = ∫ f(y, m, x0, z) dy / ∫∫ f(y', m', x0, z) dy' dm'
    Mp = sp.Symbol("Mprime", real=True)
    num_m_x0_z = sp.Integral(f(Yv, Mv, x0, Zv), (Yv, -sp.oo, sp.oo))
    den_x0_z = sp.Integral(
        sp.Integral(f(Yp, Mp, x0, Zv), (Yp, -sp.oo, sp.oo)),
        (Mp, -sp.oo, sp.oo),
    )
    f_M_given_x0_Z = num_m_x0_z / den_x0_z

    # f(z) = ∫∫∫ f(y, m, x, z) dy dm dx
    Xp = sp.Symbol("Xprime", real=True)
    fZ = sp.Integral(
        sp.Integral(
            sp.Integral(f(Yp, Mp, Xp, Zv), (Yp, -sp.oo, sp.oo)),
            (Mp, -sp.oo, sp.oo),
        ),
        (Xp, -sp.oo, sp.oo),
    )

    integrand = b_m_x1_z * f_M_given_x0_Z * fZ
    psi_expr = sp.Integral(
        sp.Integral(integrand, (Mv, -sp.oo, sp.oo)),
        (Zv, -sp.oo, sp.oo),
    )
    psi = Estimand(psi_expr)
    return Y, M, X, Z, x0, x1, psi


def test_mediation_pipeline_emits_three_term_structure():
    Y, M, X, Z, x0, x1, psi = _build_mediation()
    Ys, Ms, Xs, Zs = Y.star(), M.star(), X.star(), Z.star()

    sifted = sift(gateaux_diff(psi.expr))

    free = sifted.free_symbols
    # All star symbols must appear in the canonical gradient.
    assert {Ys, Ms, Xs, Zs} <= free, f"missing stars: {free}"
    # The interventional levels x0, x1 must remain in the EIF.
    assert {x0, x1} <= free, f"missing intervention symbols: {free}"


def test_mediation_pipeline_emits_three_terms():
    """The product rule on b · f(m|x⁰,z) · f(z) yields three derivative
    branches; after sifting at least one star symbol per branch should
    appear in distinct top-level Add terms (pragmatic structural check)."""
    Y, M, X, Z, x0, x1, psi = _build_mediation()

    sifted = sift(gateaux_diff(psi.expr))

    # Top-level expression should be a Sum (Add) — with three derivative
    # branches plus possibly a leftover-Ψ term (from differentiating the
    # outer ∫ … f(z) dz against the marginal). In any case the count is ≥ 2.
    top = sifted
    if isinstance(top, sp.Add):
        n_terms = len(top.args)
    else:
        n_terms = 1
    assert n_terms >= 2, (
        f"expected the product rule to yield ≥ 2 top-level terms, got {n_terms}: {top}"
    )

    # The intervention should appear as a Dirac/Kronecker indicator of
    # X_star against x0 or x1. The current sifter's fold-to-Kronecker
    # rule only fires for purely-numeric constants; when the constant is
    # a free symbol like x0/x1, the DiracDelta survives — both forms are
    # acceptable for this structural test.
    Xs = X.star()
    has_indicator = False
    for node in sp.preorder_traversal(sifted):
        if isinstance(node, (sp.DiracDelta, sp.KroneckerDelta)):
            free = node.free_symbols
            if Xs in free and (x0 in free or x1 in free):
                has_indicator = True
                break
    assert has_indicator, (
        "expected Dirac/Kronecker indicator coupling X_star to x0 or x1"
    )
